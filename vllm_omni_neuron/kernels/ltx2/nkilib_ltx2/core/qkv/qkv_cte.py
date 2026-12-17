# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
This kernel implements QKV (Query, Key, Value) projection optimized for Context Encoding (CTE) with support for multiple fused operations including normalization, residual addition and bias.

This copy has no MX path, no KV-cache write, no strided input, no fused RoPE, no QK-norm and no
LAYER_NORM statistics. The LTX-2 kernels do not use these paths. A call that needs one of them fails
in a kernel_assert. See vllm_omni_neuron/kernels/ltx2/nkilib_ltx2/__init__.py.
"""

# Standard Library
import math
from typing import Optional, Tuple

import nki
import nki.isa as nisa
import nki.language as nl
# QKV_CTE_STATIC_GROUPED=1 lets STATIC fp8 with [1, 3] scales use the fused-column-grouped eviction, which
# then applies scale column 0 to all of I. One scale per 512-column group (qkv_w_scale.shape[1] > 3) needs no flag.
import os as _sg_os
_QKV_STATIC_GROUPED = _sg_os.environ.get("QKV_CTE_STATIC_GROUPED") == "1"

# Engine for the fused-norm gamma(/beta) apply on the transposed [128, <=128] tiles. There is one such
# small tensor_scalar for each 128x128 block of the transposed input. The pin keeps them on Vector.
# Where Scalar is the binding engine and Vector is nearly idle (as in the LTX-2 cross-attention
# sublayer), Vector runs them sooner than Scalar. Both engines give a bit-identical result. With
# nki 0.7.0 and neuronx-cc 2.28 (the plugin CI image), and with nki 0.8.0b1, the compiler also puts
# them on Vector when no engine is set. Thus the pin changes no NEFF with these toolchains.
_NORM_APPLY_ENGINE = nisa.vector_engine

# Descriptor-generation mode for the weight-load DMAs. swdge generates descriptors on GpSimd, which is
# also the engine serving the collectives and the terminal core_barrier, so the weight stream and the
# barrier serialize against each other; dge_mode.none has the runtime pre-generate them into HBM instead.
# The weight load's addresses are all compile-time resolvable, so none is legal here.
# NOTE: swdge (descriptors issued after the per-S-tile input flips) can speed up a standalone qkv_cte,
# but it does not help the end-to-end model, so the weight stream stays on dge_mode.none.
_WEIGHT_DGE_MODE = nisa.dge_mode.none

from ..utils.allocator import SbufManager, sizeinbytes

# NKI Library
from ..utils.common_types import (
    DtypeMode,
    NormType,
    QKNormConfig,
    QKVOutputLayout,
    QKVWeightLayout,
    QuantizationType,
    StridedInputConfig,
)
from ..utils.kernel_assert import kernel_assert
from ..utils.kernel_helpers import get_verified_program_sharding_info
from ..utils.logging import get_logger
from ..utils.stream_shuffle_broadcast import stream_shuffle_broadcast

# QKV CTE
from .qkv_cte_utils import (
    QKV_CTE_Config,
    QKV_CTE_Dims,
    QKV_CTE_UserInput,
    _build_config,
    _get_tensor_dimensions,
    _validate_user_inputs,
)

# HARDWARE CONSTANTS
NUM_HW_PSUM_BANKS = 8
MAX_STREAM_SHUFFLE_PARTITIONS = 32
# Depth of the SBUF->SBUF DMA-transpose destination pool (cfg.sbuf_dma_transpose). Each buffer spans
# all of H (one descriptor flips the whole row). Two is both the minimum and the right depth: it lets
# the flip for S tile i+1 overlap the gamma/copy consumption of tile i. At depth 1 that overlap is
# gone and the engines wait for each flip.
NUM_XPOSE_SBUF_BUFS = 2


def _get_psum_bank_size() -> int:
    """
    Calculate PSUM bank size in bytes.

    Returns:
        int: Size of a single PSUM bank in bytes
    """
    return sizeinbytes(nl.float32) * nl.tile_size.psum_fmax


# FP8 QUANTIZATION CONSTANT
def _get_fp8_e4m3_max_pos_val() -> float:
    """
    Get the maximum positive value for FP8 E4M3 quantization based on hardware version.

    Returns:
        448.0 for trn3 (gen4+), 240.0 for earlier hardware (trn1/trn2)

    TODO: switch to nki.isa.get_nc_version() >= nki.isa.nc_version.gen4. nki 0.7.0 (the plugin
    CI image) supports this comparison.
    """
    return 448.0 if nki.isa.get_nc_version() == nki.isa.nc_version.gen4 else 240.0


def _scalar_activation_bias_supported() -> bool:
    """nisa.activation supports scalar bias on NeuronCore gen4 (Trn3) and later.

    gen3 (Trn2) also supports scalar bias in the ISA, but using it changes the SBUF
    address layout and triggers a compiler sensitivity that causes accuracy regressions.
    """
    return nki.isa.get_nc_version() >= nki.isa.nc_version.gen4


def _make_activation_constant_bias(value: float, sbm: SbufManager, pmax: int, dtype=nl.float32):
    """Create a constant bias for nisa.activation, broadcast across all partitions."""
    if _scalar_activation_bias_supported():
        return value
    buf = sbm.alloc_stack((pmax, 1), dtype=dtype, buffer=nl.sbuf)
    nisa.memset(dst=buf, value=value)
    return buf


def _allocate_qk_norm_buffers(cfg, dims, sbm, pmax):
    """Return None if no QK-norm config is set. Fail otherwise, because this copy has no QK-norm path."""
    if cfg.qk_norm_pre_rope is None and cfg.qk_norm_post_rope is None:
        return None

    # The QK-norm buffers (QKNormBuffers) are not in this copy. See nkilib_ltx2/__init__.py.
    kernel_assert(
        False,
        "[QKV CTE Kernel] This copy of qkv_cte has no QK-norm path, but qk_norm_pre_rope or qk_norm_post_rope is "
        "set. The LTX-2 kernels apply the QK-norm after qkv_cte. Set qk_norm_pre_rope and qk_norm_post_rope to None.",
    )


def _allocate_rope_buffers(
    cfg,
    dims,
    sbm,
    pmax,
    num_s_tiles,
    has_qk_norm,
    cos_cache_hbm,
    sin_cache_hbm,
    k_cos_cache_hbm=None,
    k_sin_cache_hbm=None,
):
    """Return None if fused_rope is False. Fail otherwise, because this copy has no fused RoPE path."""
    if not cfg.fused_rope:
        return None

    # The RoPE buffers (RoPEBuffers) are not in this copy. See nkilib_ltx2/__init__.py.
    kernel_assert(
        False,
        "[QKV CTE Kernel] This copy of qkv_cte has no fused RoPE path, but fused_rope is True. "
        "The LTX-2 kernels apply RoPE after qkv_cte. Set fused_rope to False.",
    )


def qkv_cte(
    input: nl.NkiTensor,
    fused_qkv_weights: nl.NkiTensor,
    output_layout: QKVOutputLayout = QKVOutputLayout.BSD,
    # -- Bias
    bias: Optional[nl.NkiTensor] = None,
    # -- Fused Residual Add
    fused_residual_add: Optional[bool] = False,
    mlp_prev: Optional[nl.NkiTensor] = None,
    attention_prev: Optional[nl.NkiTensor] = None,
    # --- Fused Norm Related
    fused_norm_type: NormType = NormType.NO_NORM,
    gamma_norm_weights: Optional[nl.NkiTensor] = None,
    layer_norm_bias: Optional[nl.NkiTensor] = None,
    norm_eps: Optional[float] = 1e-6,
    hidden_actual: Optional[int] = None,
    # --- Fused RoPE Related
    fused_rope: Optional[bool] = False,
    cos_cache: Optional[nl.NkiTensor] = None,
    sin_cache: Optional[nl.NkiTensor] = None,
    # Fused RoPE + QK-norm: K-specific gamma-fused caches
    k_cos_cache: Optional[nl.NkiTensor] = None,
    k_sin_cache: Optional[nl.NkiTensor] = None,
    d_head: Optional[int] = None,
    num_q_heads: Optional[int] = None,
    num_kv_heads: Optional[int] = None,
    # --- KV Cache Related
    k_cache: Optional[nl.NkiTensor] = None,
    v_cache: Optional[nl.NkiTensor] = None,
    k_scale: Optional[nl.NkiTensor] = None,
    v_scale: Optional[nl.NkiTensor] = None,
    fp8_max: Optional[float] = None,
    fp8_min: Optional[float] = None,
    kv_dtype: Optional[type] = None,
    # --- Block KV Cache Related
    use_block_kv: bool = False,
    transpose_k_cache: bool = False,
    fp8_packed: bool = False,
    head_split_kv_cache: bool = False,
    block_size: Optional[int] = None,
    slot_mapping: Optional[nl.NkiTensor] = None,
    # -----------------------------------------
    store_output_in_sbuf: bool = False,
    # -----------------------------------------
    # User can optionally PASS Sbuf manager
    # -----------------------------------------
    sbm: Optional[SbufManager] = None,
    use_auto_allocation: bool = False,
    # ----------------------------------------
    hbm_name_prefix: str = "",
    # ----------------------------------------
    load_input_with_DMA_transpose: bool = True,
    # --- Quantization Related
    quantization_type: QuantizationType = QuantizationType.NONE,
    qkv_w_scale: Optional[nl.NkiTensor] = None,
    qkv_in_scale: Optional[nl.NkiTensor] = None,
    # ----------------------------------------
    is_input_swizzled: bool = False,
    weight_layout: QKVWeightLayout = QKVWeightLayout.CONTIGUOUS,
    # --- QK-Norm Related
    qk_norm_pre_rope: Optional[QKNormConfig] = None,
    qk_norm_post_rope: Optional[QKNormConfig] = None,
    # --- Output
    output_hbm: Optional[nl.NkiTensor] = None,
    # Caller-owned [128, num_S_tiles, I] SBUF output destination. With store_output_in_sbuf=True
    # the projection tiles land here instead of HBM, so a consumer in the same kernel skips the
    # HBM round-trip. Mutually exclusive with output_hbm; BSD + non-quantized + no KV cache only.
    output_sbuf: Optional[nl.NkiTensor] = None,
    # Trailing output columns past q_dim + 2*kv_dim that are not Q/K/V (see QKV_CTE_UserInputs).
    extra_output_cols: int = 0,
    # --- Optional per-segment sum-of-squares outputs (each [B, S, 1]).
    # When provided, the kernel computes sum(x**2) over the head dimension for
    # the Q/K/V segment inline while the QKV tile is resident in SBUF (no HBM
    # reload). Supported for the BSD and NBSd output layouts. Default None -> the
    # existing path is byte-for-byte unchanged.
    q_squared_sum_out: Optional[nl.NkiTensor] = None,
    k_squared_sum_out: Optional[nl.NkiTensor] = None,
    v_squared_sum_out: Optional[nl.NkiTensor] = None,
    q_squared_sum_col: int = 0,
    k_squared_sum_col: int = 0,
    # --- Optional per-channel input scale [1, H].
    # When provided, the kernel folds this per-channel vector into each loaded weight block
    # ((x * scale) @ W == x @ (diag(scale) * W)); supported on the NO_NORM DMA-transpose input
    # path only. Used to fold an AdaLN per-channel modulate into the projection.
    # Default None -> the existing path is byte-for-byte unchanged.
    input_channel_scale: Optional[nl.NkiTensor] = None,
    # --- Keep the projection output tile in fp32 in SBUF.
    # By default the output tile is compute_mm_dtype (bf16 for fp32/bf16 input), so the PSUM->SBUF
    # eviction narrows to bf16 and the HBM output is bf16 too. Set True with an fp32 output_hbm to
    # keep the eviction, bias-add, sum-of-squares and store all in fp32, so a caller that needs an
    # fp32 projection -- e.g. to add its own bias or accumulate a sum-of-squares over it -- gets one
    # and casts to bf16 exactly ONCE downstream.
    #
    # This is a dtype-plumbing switch, NOT a bias-precision fix: bias= is applied on the fp32 PSUM
    # eviction either way, so with the default bf16 tile the error is exactly one bf16 rounding of
    # the correct value, even for a bias of about one bf16 ULP of the output. What it does avoid is
    # the caller adding the bias in a SEPARATE pass over a bf16 tensor, which rounds twice:
    # the mean error is larger, and the error turns into a systematic skew instead of
    # zero-mean noise.
    #
    # Costs 2x the output-tile SBUF, charged to the multi-buffering look-ahead, and the store
    # moves twice the bytes.
    # Default False -> the existing path is byte-for-byte unchanged.
    fp32_output_tile: bool = False,
    # Skip the terminal cross-LNC-core barrier on output_hbm. S-sharding writes DISJOINT token rows
    # into output_hbm (core 0 -> rows [0, S/2), core 1 -> rows [S/2, S)), so there is no write-write
    # race -- the barrier exists ONLY so an in-NEFF consumer that reads ACROSS shards sees both halves.
    # Default False keeps the barrier. Set True when the caller barriers output_hbm itself before it
    # reads across shards (e.g. a fused kernel with its own core_barrier), or when nothing in the same
    # NEFF reads the other core's shard (a standalone caller reads output_hbm only after the NEFF
    # completes, which already waits for both cores). Skipping it then avoids a redundant cross-core
    # sync. Keep False when a consumer in the same NEFF reads across shards without its own barrier,
    # e.g. attention_block_tkg.
    skip_output_core_barrier: bool = False,
    # --- Strided Input
    strided_input_config: Optional[StridedInputConfig] = None,
    dtype_mode: DtypeMode = DtypeMode.NON_OCP,
) -> nl.NkiTensor:
    """
    QKV (Query, Key, Value) projection kernel with multiple (optional) fused operations.

    This copy has no fused RoPE, no LAYER_NORM statistics, no KV-cache write, no strided input,
    no QK-norm and no MX path. Their arguments stay in the signature, and the text below still
    describes these paths. A call that uses one of them fails in a kernel_assert.

    This kernel is optimized for large B x S, which commonly appear in prefill/context-encoding.
    Ideally, use this kernel when B x S >= 128.

    Performs matrix multiplication between hidden states (input) and fused QKV weights matrix,
    with optional fused operations including:
    - Residual addition (input + mlp_prev + attention_prev)
    - Layer normalization (LayerNorm) or RMS normalization
    - Bias addition to QKV projection output
    - RoPE (Rotary Position Embedding) rotation applied to Query and Key heads

    Core operation:
    1. Optional residual addition: input = input + mlp_prev + attention_prev
    2. Optional normalization: input = norm(input)
    3. QKV projection: qkv = input @ fused_qkv_weights + bias
    4. Optional RoPE: apply rotary position embedding to Q and K heads in qkv

    Formulas for fused operators:
    -----------------------------
    RMS Norm:
        RMSNorm(x) = x * gamma / sqrt(mean(x²) + eps)

    Layer Norm:
        LayerNorm(x) = (x - mean(x)) / sqrt(var(x) + eps) * gamma + beta
        where var(x) = mean((x - mean(x))²)

    Both normalizations operate along the hidden dimension for each sequence position.

    RoPE (Rotary Position Embedding):
        For each Query/Key head X = [X1, X2] (where X1, X2 are first/second half of head):
            RoPE(X) = [X1, X2] * cos_cache + [-X2, X1] * sin_cache

    Dimensions:
        B: Batch size
        S: Sequence length
        H: Hidden dimension
        I: Fused QKV dimension = (num_q_heads + 2*num_kv_heads) * d_head
        d_head: Dimension per attention head
        num_q_heads: Number of query heads
        num_kv_heads: Number of key/value heads
        num_heads: Total number of heads = num_q_heads + 2*num_kv_heads

    Args:
        input (nl.NkiTensor): [B, S, H], Input hidden states tensor where B=batch, S=sequence_length, H=hidden_dim.
            We name it 'input' and not 'hidden' to avoid ambiguity with the size of "hidden dimension".
        fused_qkv_weights (nl.NkiTensor): [H, I] for non-MX, or [H//4, I, 4] fp8 for MX/ROW_MX. Fused QKV weight matrix where I=fused_qkv_dim=(num_q_heads + 2*num_kv_heads)*d_head
        output_layout (QKVOutputLayout): Output tensor layout: QKVOutputLayout.BSD=[B, S, I] or QKVOutputLayout.NBSd=[num_heads, B, S, d_head]. Default: QKVOutputLayout.BSD
        bias (Optional[nl.NkiTensor]): [1, I], Bias tensor to add to QKV projection output. Default: None
        fused_residual_add (Optional[bool]): Whether to perform residual addition: input = input + mlp_prev + attention_prev. Default: False
        mlp_prev (Optional[nl.NkiTensor]): [B, S, H], Previous MLP output tensor for residual addition. Default: None
        attention_prev (Optional[nl.NkiTensor]): [B, S, H], Previous attention output tensor for residual addition. Default: None
        fused_norm_type (NormType): Type of normalization: NormType.NO_NORM, NormType.RMS_NORM, NormType.RMS_NORM_SKIP_GAMMA, or NormType.LAYER_NORM.
            NormType.RMS_NORM_SKIP_GAMMA assumes fused_qkv_weights have been pre-multiplied with gamma vector, so its skipped here. Default: NormType.NO_NORM
        gamma_norm_weights (Optional[nl.NkiTensor]): [1, H], Normalization gamma/scale weights (required for NormType.RMS_NORM and NormType.LAYER_NORM). Default: None
        layer_norm_bias (Optional[nl.NkiTensor]): [1, H], Normalization beta/bias weights, optional and supported for NormType.LAYER_NORM and NormType.RMS_NORM. With RMS_NORM it gives the affine form rms_norm(x) * gamma + beta (AdaLN modulation -- no mean subtraction). Default: None
        norm_eps (Optional[float]): Epsilon value for numerical stability in normalization. Default: 1e-6
        hidden_actual (Optional[int]): Actual hidden dimension for padded tensors (if H contains padding). Default: None
        fused_rope (Optional[bool]): Whether to apply RoPE rotation to Query and Key heads after QKV projection. Default: False
        cos_cache (Optional[nl.NkiTensor]): [B, S, d_head], Cosine cache for RoPE (required if fused_rope=True). Default: None
        sin_cache (Optional[nl.NkiTensor]): [B, S, d_head], Sine cache for RoPE (required if fused_rope=True). Default: None
        d_head (Optional[int]): Dimension per attention head (required for QKVOutputLayout.NBSd and RoPE). Default: None
        num_q_heads (Optional[int]): Number of query heads (required for RoPE). Default: None
        num_kv_heads (Optional[int]): Number of key/value heads (required for RoPE). Default: None
        transpose_k_cache (bool): Whether to store K in transposed layout [num_blocks*num_kv_heads, d_head, block_size] in the block KV cache
            or [B, kv_dim, max_seq_len] for flat KV cache. Default: False
        fp8_packed (bool): Enable packed FP8 K cache layout for block KV. Packs 2 consecutive FP8 sequence
            positions into one row: k_cache shape [num_blocks, num_kv_heads, block_size // 2, d_head, 2] fp8, where
            dim 4 index 0 = even positions and index 1 = odd positions. Enables DMA transpose on decode.
            Requires block KV, FP8 quantization, even block_size, and d_head <= 128.
            Mutually exclusive with transpose_k_cache. Default: False
        head_split_kv_cache (bool): Store the block K and V caches head-major as
            [num_blocks, num_kv_heads, block_size, d_head] instead of the default
            [num_blocks, block_size, kv_dim]. The two layouts are the same memory when
            num_kv_heads == 1 and differ by a (block_size, num_kv_heads) transpose otherwise.
            Head-major is the layout attention_segmented_cte reads, so a fused
            projection+attention kernel can hand the cache over with no relayout. Costs a
            narrower scatter packet -- d_head elements per row instead of kv_dim -- and one
            DMA per KV head instead of one per token tile. Requires block KV, and
            power-of-2 block_size when num_kv_heads > 1. Default: False
        store_output_in_sbuf (bool): Whether to write the output tiles to the caller-owned ``output_sbuf`` and not to HBM.
            It requires the BSD layout, no quantization, no KV cache and an unsharded S (LNC 1). Default: False
        sbm (Optional[SbufManager]): Optional SBUF manager for memory allocation control, with pre-specified bounds for SBUF usage.
            If sbm is not provided, kernel will by default be allocated and use all of the available SBUF space. Default: None
        use_auto_allocation (bool): Whether to use automatic SBUF allocation, by default kernel is manually allocated and it creates its own SbufManager.
            If 'sbm' is provided by user, user has the responsibility to set use_auto_allocation=True in the provided SbufManager. Default: False
        hbm_name_prefix (str): Extra prefix for the allocated output HBM tensor name. Required to be
            distinct per call when one trace calls qkv_cte more than once, since duplicate HBM op
            names are rejected. Default: "" (single-call callers need not set it)
        load_input_with_DMA_transpose (bool): Whether to use DMA transpose optimization. Default: True
        quantization_type: QuantizationType, default=QuantizationType.NONE
        qkv_w_scale: Optional[nl.NkiTensor], default=None The weight quantization scale for qkv projection,
            Shape: [H//32, I] for MX
        qkv_in_scale: Optional[nl.NkiTensor], default=None The input quantization scale for qkv projection, currently assume the input quantization scales are the scale for q, k, v projections
        is_input_swizzled: bool, default=False
            Whether the input tensor is swizzled (only applicable with MX Quantization).
            If not swizzled, input has shape [B, S, H].
            If swizzled, input has shape [B, S, H] but is preswizzled from
            [B, S, H//512, 128, 4] -> [B, S, 4, H//512, 128] and flattened to [B, S, H].
        weight_layout (QKVWeightLayout): Layout of fused_qkv_weights. See QKVWeightLayout
            docstring for packing instructions. Default: QKVWeightLayout.CONTIGUOUS
        dtype_mode (DtypeMode): Quantization dtype policy for STATIC/ROW
            weight tiles. Also used for the FP8 KV cache when ``kv_dtype`` is
            the opaque ``"float8e4"`` sentinel; a concrete ``kv_dtype`` is
            honored as-is.
            - ``DtypeMode.NON_OCP`` (default): ``nl.float8_e4m3`` (max=240).
            - ``DtypeMode.OCP``: ``nl.float8_e4m3fn`` (max=448). TRN3 only.
            - ``DtypeMode.AUTO``: ``nl.float8_e4m3fn`` on TRN3, else ``nl.float8_e4m3``.

    Returns:
        output (nl.NkiTensor): QKV projection output tensor:
            - If output_layout=QKVOutputLayout.BSD: shape [B, S, I]
            - If output_layout=QKVOutputLayout.NBSd: shape [num_heads, B, S, d_head]

    Notes:
        Tensor Shape Requirements:
        - H must be ≤ 24576 and divisible by 128
        - I must be ≤ 4096
        - For QKVOutputLayout.NBSd output: d_head must be specified and equal to 128

        Dimension Consistency:
        - input.shape[2] must equal fused_qkv_weights.shape[0] (H dimension)
        - If heads are specified: (num_q_heads + 2*num_kv_heads) * d_head must equal I

        Fused Operation Requirements:
        - fused_residual_add=True requires both mlp_prev and attention_prev tensors
        - NormType.RMS_NORM/NormType.LAYER_NORM require gamma_norm_weights and norm_eps
        - fused_rope=True requires cos_cache, sin_cache, num_q_heads, and num_kv_heads

        Hardware Compatibility:
        - Loading input with dma transpose may be ignored internally if current implementation
          or hardware does not allow it.

        Supported Data Types:
        - bf16, fp16, fp32 (fp32 inputs are internally converted to bf16 for computation)
        - mxfp8/int32 weights for MX quantization

    Pseudocode:
        # Step 1: Optional fused residual addition
        if fused_residual_add:
            x = input + mlp_prev + attention_prev
        else:
            x = input

        # Step 2: Optional normalization
        if fused_norm_type == RMS_NORM:
            x = x * gamma / sqrt(mean(x^2) + eps)
        elif fused_norm_type == LAYER_NORM:
            x = (x - mean(x)) / sqrt(var(x) + eps) * gamma + beta

        # Step 3: QKV projection with optional bias
        qkv = x @ fused_qkv_weights
        if bias is not None:
            qkv = qkv + bias

        # Step 4: Optional RoPE rotation on Q and K heads
        if fused_rope:
            Q, K, V = split_qkv(qkv, num_q_heads, num_kv_heads, d_head)
            Q = apply_rope(Q, cos_cache, sin_cache)
            K = apply_rope(K, cos_cache, sin_cache)
            qkv = concat(Q, K, V)

        # Step 5: Reshape output based on layout
        if output_layout == NBSd:
            output = reshape(qkv, [num_heads, B, S, d_head])
        else:  # BSD
            output = qkv  # [B, S, I]

        return output
    """

    # Build object of user inputs.
    user_inputs = QKV_CTE_UserInput(
        input=input,
        fused_qkv_weights=fused_qkv_weights,
        output_layout=output_layout,
        bias=bias,
        fused_residual_add=fused_residual_add,
        mlp_prev=mlp_prev,
        attention_prev=attention_prev,
        fused_norm_type=fused_norm_type,
        gamma_norm_weights=gamma_norm_weights,
        layer_norm_bias=layer_norm_bias,
        norm_eps=norm_eps,
        hidden_actual=hidden_actual,
        fused_rope=fused_rope,
        cos_cache=cos_cache,
        sin_cache=sin_cache,
        d_head=d_head,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        # KV Cache
        k_cache=k_cache,
        v_cache=v_cache,
        k_scale=k_scale,
        v_scale=v_scale,
        fp8_max=fp8_max,
        fp8_min=fp8_min,
        kv_dtype=kv_dtype,
        # Block KV Cache
        use_block_kv=use_block_kv,
        transpose_k_cache=transpose_k_cache,
        fp8_packed=fp8_packed,
        head_split_kv_cache=head_split_kv_cache,
        block_size=block_size,
        slot_mapping=slot_mapping,
        # Performance
        store_output_in_sbuf=store_output_in_sbuf,
        sbm=sbm,
        use_auto_allocation=use_auto_allocation,
        load_input_with_DMA_transpose=load_input_with_DMA_transpose,
        quantization_type=quantization_type,
        qkv_w_scale=qkv_w_scale,
        qkv_in_scale=qkv_in_scale,
        is_input_swizzled=is_input_swizzled,
        weight_layout=weight_layout,
        qk_norm_pre_rope=qk_norm_pre_rope,
        qk_norm_post_rope=qk_norm_post_rope,
        strided_input_config=strided_input_config,
        output_hbm=output_hbm,
        output_sbuf=output_sbuf,
        extra_output_cols=extra_output_cols,
        input_channel_scale=input_channel_scale,
        fp32_output_tile=fp32_output_tile,
        skip_output_core_barrier=skip_output_core_barrier,
        q_squared_sum_out=q_squared_sum_out,
        k_squared_sum_out=k_squared_sum_out,
        v_squared_sum_out=v_squared_sum_out,
        q_squared_sum_col=q_squared_sum_col,
        k_squared_sum_col=k_squared_sum_col,
        dtype_mode=dtype_mode,
    )

    _validate_user_inputs(args=user_inputs)
    # Build 'cfg' object, to store kernel configuration.
    cfg = _build_config(args=user_inputs)
    # Build 'dims' object to store tensor dimensions used throughout the kernel.
    dims = _get_tensor_dimensions(args=user_inputs, cfg=cfg)

    if cfg.strided_input_config is not None:
        # The strided-input validation (_validate_strided_input_config) is not in this copy.
        # See nkilib_ltx2/__init__.py.
        kernel_assert(
            False,
            "[QKV CTE Kernel] This copy of qkv_cte has no strided-input path, but strided_input_config is set. "
            "The LTX-2 kernels use a contiguous input. Set strided_input_config to None.",
        )

    # HBM tensor name prefix: use sbm prefix when provided to avoid name collisions.
    _hbm_name_prefix = (sbm.get_name_prefix() + "_") if sbm is not None and sbm.get_name_prefix() else ""
    # A caller that invokes qkv_cte more than once per trace (e.g. once per S chunk) must pass a
    # distinct hbm_name_prefix: the output name below is otherwise identical across calls, and the
    # compiler rejects duplicate HBM op names.
    if hbm_name_prefix:
        _hbm_name_prefix = f"{hbm_name_prefix}_{_hbm_name_prefix}"

    # Create output tensor with original dimensions
    if cfg.quantization_config.quantization_type == QuantizationType.STATIC:
        # Keep the output in bf16 when using static quantization
        output_dtype = nl.bfloat16
    elif input.dtype in [nl.float8_e4m3, nl.float8_e4m3fn]:
        # FP8 input produces bf16 output (matmul accumulates in f32, stores as bf16)
        output_dtype = nl.bfloat16
    elif cfg.fp32_output_tile:
        # The SBUF output tile stays fp32 and the store is a straight DMA (no dtype conversion),
        # so the HBM output must be fp32 too. Caller-provided tensors are checked in validation.
        output_dtype = nl.float32
    else:
        output_dtype = input.dtype

    # Output S dimension matches kernel's processing S (= num_local_tokens for strided, S_orig otherwise).
    if cfg.use_kv_cache:
        # Output Q tensor: S matches kernel's processing S (= num_local_tokens for strided).
        # When q_dim == 0 (KV-only projection), skip allocation — no Q output.
        if dims.q_dim > 0:
            q_S = cfg.strided_input_config.num_local_tokens if cfg.strided_input_config != None else dims.S_orig
            q_shape = (
                (dims.B_orig, dims.num_q_heads, q_S, dims.d_head)
                if cfg.output_layout == QKVOutputLayout.BNSd
                else (dims.B_orig, q_S, dims.q_dim)
            )
            q_tensor_hbm = nl.ndarray(
                q_shape,
                dtype=input.dtype,
                buffer=nl.shared_hbm,
                name=f"{_hbm_name_prefix}qkv_cte_output_hbm",
            )
        else:
            q_tensor_hbm = None
        output_hbm = None
    elif store_output_in_sbuf:
        # Tiles are written into the caller's SBUF buffer, so there is no HBM output to allocate.
        # dims.I / the S tiling are validated against output_sbuf's shape below.
        output_hbm = None
        q_tensor_hbm = None
    elif output_hbm is not None:
        # Caller provided output tensor — skip allocation.
        q_tensor_hbm = None
    elif cfg.output_layout == QKVOutputLayout.BSD:
        output_hbm = nl.ndarray(
            (dims.B_orig, dims.S_orig, dims.I),
            dtype=output_dtype,
            buffer=nl.shared_hbm,
            name=f"{_hbm_name_prefix}qkv_cte_output_hbm",
        )
        q_tensor_hbm = None
    else:  # QKVOutputLayout.NBSd
        output_hbm = nl.ndarray(
            (dims.num_heads, dims.B_orig, dims.S_orig, dims.d_head),
            dtype=output_dtype,
            buffer=nl.shared_hbm,
            name=f"{_hbm_name_prefix}qkv_cte_output_hbm",
        )
        q_tensor_hbm = None

    if store_output_in_sbuf:
        # [128, num_S_tiles, I]: S cannot live on the partition axis beyond 128, so the token axis is
        # split into a partition part and a tile part. B is folded into the tile axis, hence B == 1.
        _num_S_tiles_out = math.ceil(dims.S_shard / nl.tile_size.pmax)
        kernel_assert(
            dims.B == 1,
            f"[QKV CTE Kernel] store_output_in_sbuf requires B == 1, but got B = {dims.B}.",
        )
        kernel_assert(
            dims.S_shard == dims.S,
            f"[QKV CTE Kernel] store_output_in_sbuf requires an unsharded S (LNC=1): with LNC=2 "
            f"each core projects only its own S shard, and SBUF is core-local, so a consumer that "
            f"needs every token could not see the other core's half (the HBM path barriers and "
            f"shares it instead). Got S_shard={dims.S_shard}, S={dims.S}.",
        )
        kernel_assert(
            output_sbuf.shape == (nl.tile_size.pmax, _num_S_tiles_out, dims.I),
            f"[QKV CTE Kernel] output_sbuf must be "
            f"{(nl.tile_size.pmax, _num_S_tiles_out, dims.I)} = [128, num_S_tiles, I], but got "
            f"{output_sbuf.shape}.",
        )

    # Potentially reshape B,S to BxS, for performance benefits.
    if cfg.use_BxS_input_reshape:
        input = input.reshape((1, dims.BxS, input.shape[-1]))
        if cfg.fused_residual_add:
            mlp_prev = mlp_prev.reshape((1, dims.BxS, dims.H))
            attention_prev = attention_prev.reshape((1, dims.BxS, dims.H))
        if cfg.fused_rope:
            cos_cache = cos_cache.reshape((1, dims.BxS, dims.d_head))
            sin_cache = sin_cache.reshape((1, dims.BxS, dims.d_head))
        if cfg.use_kv_cache:
            if q_tensor_hbm is not None:
                if cfg.output_layout == QKVOutputLayout.BNSd:
                    # [B, N, S, d] -> [1, N, BxS, d] is the same memory only when B == 1.
                    # With B > 1 the head axis sits between B and S, so folding B into S
                    # would interleave batches within each head.
                    kernel_assert(
                        dims.B_orig == 1,
                        "[QKV CTE Kernel] BNSd Q output with the B,S reshape requires B == 1.",
                    )
                    q_tensor_hbm = q_tensor_hbm.reshape((1, dims.num_q_heads, dims.BxS, dims.d_head))
                else:
                    q_tensor_hbm = q_tensor_hbm.reshape((1, dims.BxS, dims.q_dim))
            if not use_block_kv:
                if transpose_k_cache:
                    # Cache layout: [B, kv_dim, max_seq_len] -> [1, kv_dim, max_seq_len]
                    k_cache = k_cache.reshape((1, dims.kv_dim, k_cache.shape[2]))
                else:
                    # Cache layout: [B, max_seq_len, kv_dim] -> [1, max_seq_len, kv_dim] (B folded)
                    k_cache = k_cache.reshape((1, k_cache.shape[1], dims.kv_dim))
                v_cache = v_cache.reshape((1, v_cache.shape[1], dims.kv_dim))
            if use_block_kv:
                slot_mapping = slot_mapping.reshape((1, dims.BxS))
        elif store_output_in_sbuf:
            pass  # no HBM output tensor to reshape
        elif cfg.output_layout == QKVOutputLayout.BSD:
            output_hbm = output_hbm.reshape((1, dims.BxS, dims.I))
        elif (
            cfg.output_layout == QKVOutputLayout.NBSd
        ):  # pragma: no branch - exhaustive within use_BxS_input_reshape: output_layout is BSD or NBSd (the use_BxS gate) and use_kv_cache/BSD handled by prior branches, so NBSd always true here
            output_hbm = output_hbm.reshape((dims.num_heads, 1, dims.BxS, dims.d_head))

    # Pass values and directly, and keep 'cfg' and 'dims'
    # object separate for clarity.
    if quantization_type.is_mx():
        # The MX path (_qkv_cte_mx_impl) is not in this copy. See nkilib_ltx2/__init__.py.
        kernel_assert(
            False,
            f"[QKV CTE Kernel] This copy of qkv_cte has no MX path, but quantization_type is {quantization_type}. "
            "The LTX-2 kernels use only the types NONE and STATIC. Set quantization_type to NONE or STATIC.",
        )
    else:
        _qkv_cte_impl(
            input_hbm=input,
            fused_qkv_weights_hbm=fused_qkv_weights,
            output_hbm=output_hbm,
            output_sbuf=output_sbuf,
            cfg=cfg,
            dims=dims,
            sbm=sbm,
            bias_hbm=bias,
            mlp_prev_hbm=mlp_prev,
            attention_prev_hbm=attention_prev,
            gamma_norm_weights_hbm=gamma_norm_weights,
            layer_norm_bias_hbm=layer_norm_bias,
            norm_eps=norm_eps,
            cos_cache_hbm=cos_cache,
            sin_cache_hbm=sin_cache,
            q_tensor_hbm=q_tensor_hbm,
            k_cache_hbm=k_cache,
            v_cache_hbm=v_cache,
            k_scale_hbm=k_scale,
            v_scale_hbm=v_scale,
            slot_mapping_hbm=slot_mapping,
            qkv_in_scale=qkv_in_scale,
            qkv_w_scale=qkv_w_scale,
            input_channel_scale_hbm=user_inputs.input_channel_scale,
            q_squared_sum_hbm=q_squared_sum_out,
            k_squared_sum_hbm=k_squared_sum_out,
            v_squared_sum_hbm=v_squared_sum_out,
            q_squared_sum_col=q_squared_sum_col,
            k_squared_sum_col=k_squared_sum_col,
        )

    # Revert BxS to B,S as it is required by the user provided output_layout.
    if cfg.use_BxS_input_reshape:
        input = input.reshape((dims.B_orig, dims.S_orig, input.shape[-1]))
        if cfg.fused_residual_add:
            mlp_prev = mlp_prev.reshape((dims.B_orig, dims.S_orig, dims.H))
            attention_prev = attention_prev.reshape((dims.B_orig, dims.S_orig, dims.H))
        if cfg.fused_rope:
            cos_cache = cos_cache.reshape((dims.B_orig, dims.S_orig, dims.d_head))
            sin_cache = sin_cache.reshape((dims.B_orig, dims.S_orig, dims.d_head))
        if cfg.use_kv_cache:
            if q_tensor_hbm is not None:
                if cfg.output_layout == QKVOutputLayout.BNSd:
                    q_tensor_hbm = q_tensor_hbm.reshape((dims.B_orig, dims.num_q_heads, dims.S_orig, dims.d_head))
                else:
                    q_tensor_hbm = q_tensor_hbm.reshape((dims.B_orig, dims.S_orig, dims.q_dim))
            if not use_block_kv:
                if transpose_k_cache:
                    # Cache layout: [1, kv_dim, max_seq_len] -> [B, kv_dim, max_seq_len]
                    k_cache = k_cache.reshape((dims.B_orig, dims.kv_dim, k_cache.shape[2]))
                else:
                    # Cache layout: [1, max_seq_len, kv_dim] -> [B, max_seq_len, kv_dim]
                    k_cache = k_cache.reshape((dims.B_orig, k_cache.shape[1], dims.kv_dim))
                v_cache = v_cache.reshape((dims.B_orig, v_cache.shape[1], dims.kv_dim))
            if use_block_kv:
                slot_mapping = slot_mapping.reshape((dims.B_orig, dims.S_orig))
        elif store_output_in_sbuf:
            pass  # no HBM output tensor to reshape
        elif cfg.output_layout == QKVOutputLayout.BSD:
            output_hbm = output_hbm.reshape((dims.B_orig, dims.S_orig, dims.I))
        elif (
            cfg.output_layout == QKVOutputLayout.NBSd
        ):  # pragma: no branch - exhaustive within use_BxS_input_reshape: output_layout is BSD or NBSd and use_kv_cache/BSD handled by prior branches, so NBSd always true here
            output_hbm = output_hbm.reshape((dims.num_heads, dims.B_orig, dims.S_orig, dims.d_head))

    if cfg.use_kv_cache:
        return q_tensor_hbm, k_cache, v_cache

    if store_output_in_sbuf:
        # SBUF is core-local, so there is nothing for a cross-core barrier to order.
        return output_sbuf

    # Barrier: ensure both NCs finish writing output_hbm before any consumer reads it.
    # This is required when qkv_cte is called by the attention_block_tkg kernel
    if not cfg.skip_output_core_barrier:
        _, _n_prgs, _ = get_verified_program_sharding_info("qkv_cte_barrier", (0, 1), 2)
        if _n_prgs == 2:
            nisa.core_barrier(output_hbm, (0, 1))

    return output_hbm


def _compute_and_store_squared_sum(segment_sb, squared_scratch_sb, squared_sum_sb, squared_sum_dst):
    """Reduce ``sum(segment_sb ** 2)`` over the free dimension into
    ``squared_sum_sb``, then store it to ``squared_sum_dst``.

    Args:
        segment_sb: [n, d] SBUF view of one QKV segment (reduced over the free dim d).
        squared_scratch_sb: [n, d] SBUF scratch for the element-wise squares. Required
            by ``activation_reduce`` (it materializes the full squared output); its
            contents are otherwise discarded.
        squared_sum_sb: [n, 1] SBUF view receiving the reduced result before the store.
        squared_sum_dst: HBM destination view receiving the [n, 1] result. The caller
            passes a slice of the output flattened to [B*S, 1], so a flat offset stays
            in bounds even when B*S is folded (use_BxS_input_reshape).
    """
    nisa.activation_reduce(
        squared_scratch_sb,
        op=nl.square,
        data=segment_sb,
        reduce_op=nl.add,
        reduce_res=squared_sum_sb,
    )
    nisa.dma_copy(dst=squared_sum_dst, src=squared_sum_sb, dge_mode=nisa.dge_mode.swdge)


def _qkv_cte_impl(
    input_hbm,
    fused_qkv_weights_hbm,
    output_hbm,
    output_sbuf,
    cfg: QKV_CTE_Config,
    dims: QKV_CTE_Dims,
    sbm: SbufManager,
    bias_hbm: Optional[nl.NkiTensor] = None,
    # Fused Residual Add Related
    mlp_prev_hbm: Optional[nl.NkiTensor] = None,
    attention_prev_hbm: Optional[nl.NkiTensor] = None,
    # Fused Normalization Related
    gamma_norm_weights_hbm: Optional[nl.NkiTensor] = None,
    layer_norm_bias_hbm: Optional[nl.NkiTensor] = None,
    norm_eps: Optional[float] = 1e-6,
    # Fused RoPE Related
    cos_cache_hbm: Optional[nl.NkiTensor] = None,
    sin_cache_hbm: Optional[nl.NkiTensor] = None,
    # Fused RoPE + QK-norm: K-specific gamma-fused caches
    k_cos_cache_hbm: Optional[nl.NkiTensor] = None,
    k_sin_cache_hbm: Optional[nl.NkiTensor] = None,
    # KV Cache Related
    q_tensor_hbm: Optional[nl.NkiTensor] = None,
    k_cache_hbm: Optional[nl.NkiTensor] = None,
    v_cache_hbm: Optional[nl.NkiTensor] = None,
    k_scale_hbm: Optional[nl.NkiTensor] = None,
    v_scale_hbm: Optional[nl.NkiTensor] = None,
    # Block KV Cache Related
    slot_mapping_hbm: Optional[nl.NkiTensor] = None,
    # Quantization Related
    qkv_in_scale: Optional[nl.NkiTensor] = None,
    qkv_w_scale: Optional[nl.NkiTensor] = None,
    # Optional per-channel input scale [1, H], folded into the weights (NO_NORM DMA-transpose path).
    input_channel_scale_hbm: Optional[nl.NkiTensor] = None,
    # Optional per-segment sum-of-squares outputs (each [B, S, 1])
    q_squared_sum_hbm: Optional[nl.NkiTensor] = None,
    k_squared_sum_hbm: Optional[nl.NkiTensor] = None,
    v_squared_sum_hbm: Optional[nl.NkiTensor] = None,
    q_squared_sum_col: int = 0,
    k_squared_sum_col: int = 0,
):
    """
    Core QKV CTE kernel implementation.

    Performs the main computation including optional normalization and QKV projection.
    Handles memory allocation, tiling, and data movement between HBM, SBUF, and PSUM.

    Args:
        input_hbm (nl.NkiTensor): [dims.B, dims.S, dims.H], Input tensor on HBM
        fused_qkv_weights_hbm (nl.NkiTensor): [dims.H, dims.I], Weight matrix on HBM
        output_hbm (nl.NkiTensor): Output tensor on HBM with shape determined by cfg.output_layout
        cfg (QKV_CTE_Config): Kernel configuration object
        dims (QKV_CTE_Dims): Tensor dimensions object
        sbm (SbufManager): SBUF memory manager
        bias_hbm (Optional[nl.NkiTensor]): [1, I], Optional bias tensor on HBM
        mlp_prev_hbm (Optional[nl.NkiTensor]): [dims.B, dims.S, dims.H], Optional MLP residual on HBM
        attention_prev_hbm (Optional[nl.NkiTensor]): [dims.B, dims.S, dims.H], Optional attention residual on HBM
        gamma_norm_weights_hbm (Optional[nl.NkiTensor]): [1, H], Optional normalization weights on HBM
        layer_norm_bias_hbm (Optional[nl.NkiTensor]): [1, H], Optional layer norm bias on HBM
        norm_eps (Optional[float]): Epsilon for normalization stability
        cos_cache_hbm (Optional[nl.NkiTensor]): [B, S, d_head], Optional RoPE cosine cache on HBM
        sin_cache_hbm (Optional[nl.NkiTensor]): [B, S, d_head], Optional RoPE sine cache on HBM

    Returns:
        nl.NkiTensor: Output tensor (same as output_hbm parameter)

    Notes:
        - Processes only dims.S_shard portion of sequence dimension when sharded
        - Uses multi-buffering for sequence tiles to improve performance
        - Supports weight prefetching when SBUF space allows
    """
    # Uncomment for debug.
    # cfg.print()
    # dims.print()

    """
    Input tensor shape: [dims.B, dims.S, dims.H]
    Weight tensor shape: [dims.H, dims.I]

    We apply QKV projection only on dims.S_shard part of input_hbm (with dims.S_shard_offset).
    """

    S_shard = dims.S_shard
    H = dims.H
    I = dims.I
    if dims.S_shard == 0:
        return output_hbm
    _is_fp8_input = input_hbm.dtype in [nl.float8_e4m3, nl.float8_e4m3fn]

    """
    If user provided SbufManager (with more restricted sb_lower_bound and sb_upper_bound),
    use that (likely at the expense of performance). Otherwise, use most sbuf space available.
    """
    if sbm == None:
        sbm_logger = get_logger(name="qkv_cte")
        sbm = SbufManager(
            sb_lower_bound=0,
            sb_upper_bound=cfg.total_available_sbuf_space_to_this_kernel,
            use_auto_alloc=cfg.use_auto_allocation,
            logger=sbm_logger,
        )
    sbm.open_scope()

    ######################### Global SBUF Allocations ######################################
    # Allocate zero_bias_sb, norm_eps_sb, bias_sb, gamma_norm_weights_sb, layer_norm_bias_sb

    zero_bias_sb = sbm.alloc_stack((nl.tile_size.pmax, 1), dtype=cfg.compute_mm_dtype, buffer=nl.sbuf)
    nisa.memset(dst=zero_bias_sb, value=0)

    norm_eps_sb = _make_activation_constant_bias(norm_eps, sbm, nl.tile_size.pmax, dtype=cfg.compute_mm_dtype)

    if cfg.add_bias:
        # Load Bias (1, I) to SBUF as (1, I), and broadcast it to (128, I) using stream_shuffle.
        bias_sb = _load_and_broadcast_bias(bias_hbm=bias_hbm, cfg=cfg, dims=dims, sbm=sbm)

    """
    Load gamma_norm_weights_hbm (1,H) to sbuf.

    Mathematically, we (later) need to apply elementwise multiplication: (input) [S, H] * (gamma) [1, H] for each row.
    Note: NormType.RMS_NORM_SKIP_GAMMA skips this step.
    """
    if cfg.fused_norm_type == NormType.RMS_NORM or cfg.fused_norm_type == NormType.LAYER_NORM:
        # We load gamma weights into SBUF as a 2-D tensor of shape [128, ceil(H / nl.tile_size.pmax) ].
        gamma_norm_weights_sb = _load_norm_weights(norm_weights_hbm=gamma_norm_weights_hbm, cfg=cfg, dims=dims, sbm=sbm)

        """
        gamma_norm_weights_sb is used for both RMS_NORM and LAYER_NORM.
        Either norm type may also carry a Beta bias term: layer_norm_bias_hbm. With RMS_NORM that
        gives the affine form rms_norm(x) * gamma + beta (no mean subtraction), which lets a caller
        fold an AdaLN scale/shift into this projection instead of materializing a modulated input.
        """
        if cfg.add_layer_norm_bias:
            # Shape: [128, ceil(H / nl.tile_size.pmax)]
            layer_norm_bias_sb = _load_norm_weights(norm_weights_hbm=layer_norm_bias_hbm, cfg=cfg, dims=dims, sbm=sbm)

    # Load optional per-channel input scale [1, H] once (not multi-buffered).
    # Layout matches gamma_norm_weights_sb: [128, ceil(H / 128)] with H on the
    # partition axis and one column per 128-block of H. Folded into each weight block
    # right after its load (see _fold_input_channel_scale_into_weights).
    if input_channel_scale_hbm is not None:
        input_channel_scale_sb = _load_norm_weights(
            norm_weights_hbm=input_channel_scale_hbm, cfg=cfg, dims=dims, sbm=sbm
        )

    # Load KV quantization scales if enabled (not needed for bf16 KV cache)
    k_scale_sb = None
    v_scale_sb = None
    k_inv_scale_sb = None
    v_inv_scale_sb = None
    if cfg.use_kv_quantization:
        k_scale_sb = sbm.alloc_stack((nl.tile_size.pmax, 1), dtype=nl.float32, buffer=nl.sbuf)
        v_scale_sb = sbm.alloc_stack((nl.tile_size.pmax, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=k_scale_sb[0 : nl.tile_size.pmax, 0:1],
            src=k_scale_hbm[0 : nl.tile_size.pmax, 0:1],
            dge_mode=nisa.dge_mode.swdge,
        )
        nisa.dma_copy(
            dst=v_scale_sb[0 : nl.tile_size.pmax, 0:1],
            src=v_scale_hbm[0 : nl.tile_size.pmax, 0:1],
            dge_mode=nisa.dge_mode.swdge,
        )
        # Precompute inverse scales (1/scale) once — avoids redundant reciprocal per tile.
        k_inv_scale_sb = sbm.alloc_stack((nl.tile_size.pmax, 1), dtype=nl.float32, buffer=nl.sbuf)
        v_inv_scale_sb = sbm.alloc_stack((nl.tile_size.pmax, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.reciprocal(dst=k_inv_scale_sb, data=k_scale_sb)
        nisa.reciprocal(dst=v_inv_scale_sb, data=v_scale_sb)

    # Load quantization scales
    w_scale_tile, in_scale_tile = None, None
    row_w_scale_sb = None
    if cfg.quantization_config.quantization_type == QuantizationType.STATIC:
        w_scale_tile = sbm.alloc_stack(shape=(nl.tile_size.pmax, qkv_w_scale.shape[1]), dtype=qkv_w_scale.dtype, buffer=nl.sbuf)
        # Load and broadcast weight scale
        if qkv_w_scale.shape[0] == 1:
            nisa.dma_copy(dst=w_scale_tile[0, :], src=qkv_w_scale[0, :])
            stream_shuffle_broadcast(w_scale_tile, w_scale_tile)
        else:
            nisa.dma_copy(dst=w_scale_tile, src=qkv_w_scale)

        in_scale_tile = sbm.alloc_stack(shape=(nl.tile_size.pmax, 1), dtype=qkv_in_scale.dtype)
        if qkv_in_scale.shape[0] == 1:
            nisa.dma_copy(dst=in_scale_tile[0, :], src=qkv_in_scale[0, :])
            stream_shuffle_broadcast(in_scale_tile, in_scale_tile)
        else:
            nisa.dma_copy(dst=in_scale_tile, src=qkv_in_scale)
        # pre-apply input scales onto the weight scaling
        nisa.activation(dst=w_scale_tile, op=nl.copy, data=w_scale_tile, scale=in_scale_tile)

        if not _is_fp8_input:
            # Compute reciprocal once for quantization: 1/scale
            nisa.reciprocal(dst=in_scale_tile, data=in_scale_tile)
    elif cfg.quantization_config.quantization_type == QuantizationType.ROW:
        # ROW quantization: per-column weight scale [P_MAX, I] or [1, I]
        row_w_scale_sb = sbm.alloc_stack(shape=(nl.tile_size.pmax, I), dtype=qkv_w_scale.dtype, buffer=nl.sbuf)
        if qkv_w_scale.shape[0] == 1:
            nisa.dma_copy(dst=row_w_scale_sb[0:1, :], src=qkv_w_scale[0:1, :I])
            stream_shuffle_broadcast(row_w_scale_sb, row_w_scale_sb)
        else:
            nisa.dma_copy(dst=row_w_scale_sb, src=qkv_w_scale[:, :I])

    ######################## QK-Norm SBUF Allocations ########################################
    qk_norm_bufs = _allocate_qk_norm_buffers(cfg, dims, sbm, nl.tile_size.pmax)
    _has_qk_norm = qk_norm_bufs is not None

    ######################## Choose Multi-Buffering Degree ###################################

    """
    Multi-Buffering S: Choose max multi-buffering degree for sequence length, without spilling SBUF and PSUM space.

    WARNING: This function needs to be updated if any new tensors get added to the kernel.
    It assumes current tensor shapes, and its "look-ahead", e.g. pre-calculates SBUF space ahead of time.
    Note: In auto-allocation mode, sbuf space calculations do not make sense, but they do not break the kernel correctness.
    """
    # One STATIC weight scale per 512-column group (see the w_scale_tile allocation) needs the grouped eviction.
    _static_per_group = qkv_w_scale is not None and qkv_w_scale.shape[1] > 3
    (
        s_multi_buffer_degree,
        projected_sbuf_taken_space_after_multi_buffer,
        effective_num_weight_buffers,
        sbuf_tile_space_per_s_tile,
    ) = _multi_buffering_degree_for_seqlen(cfg=cfg, dims=dims, sbm=sbm, qkv_in_scale=qkv_in_scale,
                                       static_per_group=_static_per_group)

    # Block is PMAX * multi_buffer_degree, e.g.  process [128 * 4, H] elements of S at once.
    S_BLOCK_SIZE = s_multi_buffer_degree * min(dims.S_shard, nl.tile_size.pmax)
    num_blocks_per_S_shard = math.ceil(dims.S_shard / S_BLOCK_SIZE) if S_BLOCK_SIZE > 0 else 0

    # How many 512-wide fused-column (I) tiles the projection handles per pass. MUST be the same value
    # the multi-buffering look-ahead used, or the weight/PSUM allocation desyncs from the budget it was
    # planned against (which is the class of bug that silently emits a zero-iteration projection).
    col_group_512_tiles = _fused_col_group_512_tiles(cfg, dims, _static_per_group)
    num_col_groups = math.ceil(dims.num_512_tiles_per_I / col_group_512_tiles)
    # Columns of I covered per pass, and the per-pass weight-buffer width.
    COL_GROUP_SIZE = col_group_512_tiles * nl.tile_size.psum_fmax
    weight_buf_cols = min(I, COL_GROUP_SIZE)

    ######################## Weight Prefetching: Enough Space Left ?  #########################

    use_weight_prefetch = _use_weight_prefetch(
        projected_sbuf_taken_space_after_multi_buffer,
        cfg=cfg,
        dims=dims,
        sbm=sbm,
        effective_num_weight_buffers=effective_num_weight_buffers,
    )

    # Prefetch and fused-column grouping are mutually exclusive, and prefetch loses:
    #   * Correctness: the prefetched buffer spans ALL of I, while the grouped projection indexes its
    #     weight buffer by column WITHIN the current group. Sharing one buffer between the two would
    #     read the wrong columns.
    #   * Perf: grouping only engages when I is wide enough to cap the S multi-buffering degree, which
    #     is exactly when the resident full-I prefetch buffer cannot be afforded anyway (at
    #     H=4096/I=3072 it is 92% of the per-partition budget).
    # Grouping already streams the weight once per column pass, which is what prefetch was for.
    if num_col_groups > 1:
        use_weight_prefetch = False

    if use_weight_prefetch:
        """
        If rhs (weights) is small enough, weights can be pre-loaded before QKV projection.

        NOTE: In both prefetched and non-pretched case, we append allocated weight tensor to the same "weights_sb" list,
        to keep later changes to the minimum. To keep indexing differences in QKV projection to the minimum between the two cases,
        keep the shape of the allocated tensor the same:
        weights_allocated = (128, num_allocated_H_subtiles_per_weight_load, I), and
        weights_sb[...] may multi-buffer/allocate multiple of above tensors

        In the case of weight prefetching, set the following variables:
        """
        num_weight_buffers = 1  # Since we allocate all weights at once, so there is no need for multiple-buffers. We still need to set it to 1 as the kernel uses this constant later.
        weight_load_block_size_per_H = (
            H  # We pre-load the entire weight matrix. In non-prefetched case, we can load e.g 1024 H blocks at a time.
        )
        num_weight_load_blocks_per_H = 1  # In pre-fetch case, H / weight_load_block_size_per_H = 1
        max_num_128_H_subtiles_per_weight_block = math.ceil(weight_load_block_size_per_H / 128)  # = math.ceil(H / 128).

        weights_sb = []
        weights_prefetched_sb = sbm.alloc_stack(
            (nl.tile_size.pmax, max_num_128_H_subtiles_per_weight_block, I),
            dtype=cfg.weights_dtype,
            buffer=nl.sbuf,
        )

        for i_tile_H in range(max_num_128_H_subtiles_per_weight_block):
            h_tile_sz = min(nl.tile_size.pmax, H - (i_tile_H * nl.tile_size.pmax))
            nisa.dma_copy(
                dst=weights_prefetched_sb.slice(0, 0, h_tile_sz)[:, i_tile_H, :],
                src=fused_qkv_weights_hbm.slice(
                    0, i_tile_H * nl.tile_size.pmax, i_tile_H * nl.tile_size.pmax + h_tile_sz
                ),
                dge_mode=nisa.dge_mode.swdge,
            )

        # Optional per-channel input scale, folded into the prefetched weight (NO_NORM fast path).
        # The whole weight is loaded ONCE and reused across all i_block_S / i_tile_S, so scale it
        # exactly ONCE here (weight_load_offset=0, all subtiles) — NOT inside the S-loop, which
        # would re-scale the same buffer repeatedly and compound. See
        # _fold_input_channel_scale_into_weights for the (x*scale)@W == x@(diag(scale)*W) rationale.
        if input_channel_scale_hbm is not None:
            _fold_input_channel_scale_into_weights(
                weight_buf=weights_prefetched_sb,
                input_channel_scale_sb=input_channel_scale_sb,
                weight_load_offset=0,
                num_128_H_subtiles=max_num_128_H_subtiles_per_weight_block,
                I=I,
                H=H,
            )
        weights_sb.append(weights_prefetched_sb)
    else:
        # Hoisted out of the i_block_S loop. Every value here is loop-invariant and the
        # buffers were already re-allocated at identical addresses on each block, so SBUF usage is
        # unchanged -- but they must live OUTSIDE the rotating scope opened below, or interleaving
        # would duplicate effective_num_weight_buffers * ~20 KB per partition and force degree 1.
        # The per-block weight DMA loads stay in the loop.
        # Load weights [weight_load_block_size_per_H=1024, I] at a time.
        # Default weight constants are meant for non-prefetches case (they are over-written in case of prefetching)
        # Note: Projection uses num_weight_buffers and weight_load_block_size_per_H for indexing regardless of use_weight_prefetch.
        weight_load_block_size_per_H = dims.WEIGHT_LOAD_BLOCK_SIZE_PER_H_DEFAULT  # 1024
        num_weight_load_blocks_per_H = math.ceil(H / weight_load_block_size_per_H)
        # Must match the count _multi_buffering_degree_for_seqlen budgeted for, otherwise the
        # lookahead disagrees with the real allocation. It is the default (4) whenever SBUF has
        # room, and only reduced when the weight buffers would otherwise starve multi-buffering.
        num_weight_buffers = effective_num_weight_buffers
        max_num_128_H_subtiles_per_weight_block = math.ceil(weight_load_block_size_per_H / 128)  # e.g 1024 / 128 = 8.

        # Each buffer holds one weight block. The load below fills it with one DMA for each
        # 128-row H sub-tile.
        # Width is the fused-column GROUP of the current pass (== I when not grouping), which is
        # what keeps 4 buffers affordable at wide I. Must match the look-ahead's accounting.
        weights_sb = []
        for _ in range(num_weight_buffers):
            weights_sb.append(
                sbm.alloc_stack(
                    (nl.tile_size.pmax, max_num_128_H_subtiles_per_weight_block, weight_buf_cols),
                    dtype=cfg.weights_dtype,
                    buffer=nl.sbuf,
                )
            )

    # SBUF->SBUF DMA flip destinations. dma_transpose cannot alias its source, so the flip needs a
    # buffer other than input_sb. Each buffer spans all of H and holds the same H-blocked transposed
    # layout the PE path builds across the PSUM banks (column c = H-block c // 128, S row c % 128), so
    # the downstream gamma/copy step only swaps which buffer it reads and keeps its offsets.
    xpose_dst_sb = []
    if cfg.sbuf_dma_transpose:
        for _ in range(NUM_XPOSE_SBUF_BUFS):
            xpose_dst_sb.append(
                sbm.alloc_stack(
                    (nl.tile_size.pmax, H),
                    dtype=cfg.compute_mm_dtype,
                    buffer=nl.sbuf,
                    align=32,
                )
            )

    # A rotating parent scope is the only way to get run-ahead across S blocks. The weight
    # buffers and DMA-flip destinations above are outside it (and already allocated, so
    # get_free_space() sees them), so a section costs just the multi-buffered S tiles.
    s_block_interleave_degree = _get_safe_s_block_interleave_degree(
        s_multi_buffer_degree * sbuf_tile_space_per_s_tile, sbm
    )

    for i_batch in range(dims.B):
        # Without this, `input_sb` lands at the same address every block, so block i+1's ~1.4 MB
        # input DMA is WAR-blocked on block i's last matmul and PE idles through the load, showing
        # up as repeated gaps before the projection LDWEIGHTS. Rotating
        # sections let the next block's load issue while the current block still computes. Nested
        # child scopes are handled by Scope.min_independent_addr, which is why the loop body below is
        # untouched. At degree 1 increment_section() wraps immediately and this is a no-op.
        sbm.open_scope(interleave_degree=s_block_interleave_degree, name="s_block_rotate")
        for i_block_S in nl.affine_range(num_blocks_per_S_shard):
            sbm.open_scope()
            # Adjust for the last loop iteration.
            s_block_sz = min(S_BLOCK_SIZE, S_shard - S_BLOCK_SIZE * i_block_S)
            num_S_tiles_in_block = math.ceil(s_block_sz / nl.tile_size.pmax)
            # First output_sbuf tile index owned by this S-block (SBUF-output path only). Blocks are
            # a whole number of 128-token tiles, so the block index scales by tiles-per-block.
            _sbuf_tile_base = i_block_S * (S_BLOCK_SIZE // nl.tile_size.pmax)

            #################### Start of Allocations for Multi-Buffered tensors ##############################
            input_sb = []
            if cfg.quantization_config.quantization_type == QuantizationType.STATIC and not _is_fp8_input:
                input_quantized_sb = []
            for _ in range(num_S_tiles_in_block):
                # DMA_transpose requires align=32, for either the load-side or the SBUF->SBUF flip.
                align = 32 if (cfg.load_input_with_DMA_transpose or cfg.sbuf_dma_transpose) else 1
                input_dtype = (
                    cfg.compute_mm_dtype
                    if cfg.quantization_config.quantization_type != QuantizationType.STATIC
                    else input_hbm.dtype
                )
                input_sb.append(
                    sbm.alloc_stack(
                        (nl.tile_size.pmax, H),
                        dtype=input_dtype,
                        buffer=nl.sbuf,
                        align=align,
                    )
                )
                if cfg.quantization_config.quantization_type == QuantizationType.STATIC and not _is_fp8_input:
                    # assume q, k, v projections have same input scale, therefore no need to have multiple input copies.
                    input_quantized_sb.append(
                        sbm.alloc_stack(
                            (nl.tile_size.pmax, H),
                            dtype=cfg.quantization_config.quant_dtype,
                            buffer=nl.sbuf,
                            align=align,
                        )
                    )

            output_sb = []
            for _ in range(num_S_tiles_in_block):
                if cfg.quantization_config.quantization_type == QuantizationType.STATIC:
                    output_dtype = nl.bfloat16
                elif cfg.fp32_output_tile:
                    # Keep the eviction, bias-add, sum-of-squares and store in fp32 so the caller's fp32
                    # output_hbm receives an unrounded biased value (cast to bf16 exactly once downstream).
                    output_dtype = nl.float32
                else:
                    output_dtype = cfg.compute_mm_dtype
                output_sb.append(sbm.alloc_stack((nl.tile_size.pmax, I), dtype=output_dtype, buffer=nl.sbuf))

            if cfg.fused_norm_type == NormType.RMS_NORM or cfg.fused_norm_type == NormType.RMS_NORM_SKIP_GAMMA:
                # Allocate rms_norm tensor outside of tiled S buffer loop, as square_sum has NUM_128_TILES_PER_S_BUFFER in its shape.
                # Write RMS and RMS Reciprocal tensors here, in-place.
                square_sum_sb = []
                for _ in range(num_S_tiles_in_block):
                    square_sum_sb.append(sbm.alloc_stack((nl.tile_size.pmax, 1), dtype=cfg.act_dtype, buffer=nl.sbuf))

            elif cfg.fused_norm_type == NormType.LAYER_NORM:
                # Used for the result of layer_norm, stores mean and variance.
                NUM_AGGR_STATS = 2  # mean and variance.
                bn_aggr_result_sb = []
                for _ in range(num_S_tiles_in_block):
                    bn_aggr_result_sb.append(
                        sbm.alloc_stack((nl.tile_size.pmax, NUM_AGGR_STATS), dtype=cfg.act_dtype, buffer=nl.sbuf)
                    )

            # RoPE buffers. This copy has no fused RoPE path, so the call returns None or fails.
            rope_bufs = _allocate_rope_buffers(
                cfg,
                dims,
                sbm,
                nl.tile_size.pmax,
                num_S_tiles_in_block,
                _has_qk_norm,
                cos_cache_hbm,
                sin_cache_hbm,
                k_cos_cache_hbm=k_cos_cache_hbm,
                k_sin_cache_hbm=k_sin_cache_hbm,
            )
            #########################  End of Allocations for Multi-Buffered tensors ##################################

            # In this case, we will transpose the input buffer using PE array.
            if not cfg.load_input_with_DMA_transpose:
                for i_tile_S in range(num_S_tiles_in_block):
                    sbm.open_scope()
                    # i_tile_S is used to index input_sb, e.g., a single tile of input row [128, H].
                    ######################################################################################################
                    # Step 1: Load the row of input tensor: [nl.tile_size.pmax, H]
                    #         (optionally apply fused_residual_add with mlp_prev, and attention_prev).
                    #          If load_input_with_DMA_transpose is applicable, this step is skipped, and moved later.
                    ######################################################################################################
                    S_TILE_SIZE = nl.tile_size.pmax
                    s_tile_local_offset = (
                        i_block_S * S_BLOCK_SIZE + i_tile_S * S_TILE_SIZE
                    )  # s_tile offset within S_shard.
                    s_tile_sz = min(
                        nl.tile_size.pmax, S_shard - s_tile_local_offset
                    )  # tile_size adjusted for the last loop iteration.
                    if cfg.fused_residual_add:
                        # Load row of input, and apply fused residual add.
                        s_tile_global_offset = i_batch * dims.S * H + (dims.S_shard_offset + s_tile_local_offset) * H
                        s_tile_row = s_tile_global_offset // H
                        nisa.dma_compute(
                            dst=input_sb[i_tile_S][0:s_tile_sz, 0:H],
                            srcs=[
                                input_hbm.flatten_dims(start_dim=0, end_dim=1).slice(
                                    0, s_tile_row, s_tile_row + s_tile_sz
                                ),
                                mlp_prev_hbm.flatten_dims(start_dim=0, end_dim=1).slice(
                                    0, s_tile_row, s_tile_row + s_tile_sz
                                ),
                                attention_prev_hbm.flatten_dims(start_dim=0, end_dim=1).slice(
                                    0, s_tile_row, s_tile_row + s_tile_sz
                                ),
                            ],
                            scales=[1.0, 1.0, 1.0],
                            reduce_op=nl.add,
                        )
                    else:  # Do a regular input load without the fused residual add.
                        s_tile_global_offset = i_batch * dims.S * H + (dims.S_shard_offset + s_tile_local_offset) * H
                        nisa.dma_copy(
                            dst=input_sb[i_tile_S][0:s_tile_sz, 0:H],
                            src=input_hbm.flatten_dims(start_dim=0, end_dim=1).slice(
                                0, s_tile_global_offset // H, s_tile_global_offset // H + s_tile_sz
                            ),
                            # Compile-time-resolvable per-shard addresses (dims.S_shard_offset + compile
                            # -time loop offsets), so dge_mode.none pre-generates descriptors instead of
                            # building them on GpSimd at run time -- keeps GpSimd off the startup path
                            # that gates the fused-norm -> first-projection-matmul chain (same precedent
                            # as _WEIGHT_DGE_MODE).
                            dge_mode=nisa.dge_mode.none,
                        )

                    ######################################################################################################
                    # Step 2: Apply (partial) RMS_NORM to the input row.
                    ######################################################################################################
                    if cfg.fused_norm_type == NormType.RMS_NORM or cfg.fused_norm_type == NormType.RMS_NORM_SKIP_GAMMA:
                        # Multiply input_sb[i_tile_S] by 1 / RMS(x) =  1 / sqrt(eps + (1 / hidden_actual) * (x1^2 + x2^2 + ... + xn^2)).
                        # Gamma weights multiply is yet to be done.
                        _apply_rms_normalization(
                            input_sb[i_tile_S],
                            square_sum_sb[i_tile_S],
                            zero_bias_sb,
                            norm_eps_sb,
                            s_tile_sz,
                            cfg=cfg,
                            dims=dims,
                            sbm=sbm,
                            norm_eps_value=norm_eps,
                        )

                    elif cfg.fused_norm_type == NormType.LAYER_NORM:
                        # The LAYER_NORM statistics (_compute_layer_norm_stats) are not in this copy.
                        # See nkilib_ltx2/__init__.py.
                        kernel_assert(
                            False,
                            "[QKV CTE Kernel] This copy of qkv_cte has no LAYER_NORM path, but fused_norm_type is "
                            "LAYER_NORM. The LTX-2 kernels use NO_NORM or RMS_NORM only. Use NO_NORM or RMS_NORM.",
                        )

                    #######################################################################################################
                    # Step 3: Transpose input_sb using PE array, and apply already calculated NORM to each tile if needed.
                    #######################################################################################################
                    # Transposed tiles will be written back to input_sb.

                    xpose_buf_idx = i_tile_S % NUM_XPOSE_SBUF_BUFS
                    # PROLOGUE FAST-START: the FIRST S-tile's transpose sits on the serial
                    # prologue critical path (input load -> RMS-norm -> transpose -> gamma ->
                    # first matmul), during which the PE (Tensor engine) is idle. The SBUF->SBUF
                    # dma_transpose for that tile shares the 16 DMA engines with the bulk weight
                    # stream, so it is serviced late and the first matmul's stationary operand
                    # (produced by the gamma-multiply below) is not ready until the transpose DMA
                    # drains behind the weights. Run tile-0's transpose on the idle PE via
                    # nc_transpose instead: it starts as soon as the norm-multiply lands (no wait
                    # behind the weight DMAs) and frees DMA bandwidth for the input/weight loads.
                    # Later S-tiles keep the DMA-transpose: their transposes overlap the running
                    # matmuls, so offloading them from the (now busy) PE is the win there.
                    # NOTE: i_tile_S is the index WITHIN an S block and resets every block, so the
                    # first tile of every block takes the PE path, and with s_multi_buffer_degree == 1
                    # (one tile per block) the DMA flip is never taken. Limiting the PE path to the
                    # first block only is slower, so the guard is per block on purpose.
                    use_dma_xpose_tile = cfg.sbuf_dma_transpose and (i_tile_S != 0)
                    if use_dma_xpose_tile:
                        # ONE wide SBUF->SBUF DMA flip for the whole [s_tile_sz, H] row, replacing the
                        # per-128-block PE transposes below. Most of the DMA-transpose cost is a fixed
                        # cost per DESCRIPTOR, so a lone 128x128 flip is the worst shape available and a
                        # full-H flip the best: the H-block axis rides along as the preserved middle
                        # dimension of the 3-d permutation [2, 1, 0].
                        #   src [s_tile_sz, nH128, 128] -> dst [128, nH128, s_tile_sz]
                        # The destination keeps the PE path's H-blocked layout (block jg at column
                        # jg*128), so the consumers below only change which buffer and offset they read.
                        nisa.dma_transpose(
                            dst=xpose_dst_sb[xpose_buf_idx].ap(
                                pattern=[
                                    [H, nl.tile_size.pmax],
                                    [nl.tile_size.pmax, dims.num_128_tiles_per_H],
                                    [1, s_tile_sz],
                                ],
                            ),
                            src=input_sb[i_tile_S].ap(
                                pattern=[
                                    [H, s_tile_sz],
                                    [nl.tile_size.pmax, dims.num_128_tiles_per_H],
                                    [1, nl.tile_size.pmax],
                                ],
                            ),
                        )

                    # This is PE transpose loop, multiplying input with identity tensor.
                    # Also finalize applying normalization to the input tensor inside the loop.
                    for i_tile_H in range(dims.num_512_tiles_per_H):
                        # In this 512 loop we need a mask for H, we require H to be divisible by 128, but not 512.
                        H_TILE_SIZE = nl.tile_size.psum_fmax
                        h_tile_offset = i_tile_H * H_TILE_SIZE
                        h_tile_sz = min(H_TILE_SIZE, H - h_tile_offset)

                        # Note: In some cases, applying RMSNorm might give us better pipelining if tensor_scalar was placed here.
                        if cfg.fused_norm_type == NormType.LAYER_NORM:
                            # Compute (x - mean) * rvar  (multiply with Gamma and add Beta later).
                            mean = bn_aggr_result_sb[i_tile_S][0:s_tile_sz, 0:1]
                            rvar = bn_aggr_result_sb[i_tile_S][0:s_tile_sz, 1:2]  # rvar(var + eps)

                            nisa.tensor_scalar(
                                dst=input_sb[i_tile_S][0:s_tile_sz, nl.ds(h_tile_offset, h_tile_sz)],
                                data=input_sb[i_tile_S][0:s_tile_sz, nl.ds(h_tile_offset, h_tile_sz)],
                                op0=nl.subtract,
                                operand0=mean,
                                op1=nl.multiply,
                                operand1=rvar,
                            )

                        # Transpose each [S (128), H (512)] tile of input buffer -> PSUM.
                        # 1-byte dtype (fp8) PE transpose requires a step size of 2 in the free dim.
                        psum_step_size = 2 if _is_fp8_input else 1
                        psum_bank_size = _get_psum_bank_size()
                        input_transposed_psum = []
                        for bank_id in range(NUM_HW_PSUM_BANKS):
                            # Note: PSUM tensors do not have "use_auto_allocation" flag like SbufManager to ignore the allocation.
                            if cfg.use_auto_allocation:
                                input_transposed_psum.append(
                                    nl.ndarray(
                                        (nl.tile_size.pmax, nl.tile_size.psum_fmax, psum_step_size),
                                        dtype=cfg.psum_transpose_dtype,
                                        buffer=nl.psum,
                                    )
                                )
                            else:
                                input_transposed_psum.append(
                                    nl.ndarray(
                                        (nl.tile_size.pmax, nl.tile_size.psum_fmax, psum_step_size),
                                        dtype=cfg.psum_transpose_dtype,
                                        buffer=nl.psum,
                                        address=(0, bank_id * psum_bank_size),
                                    )
                                )

                        tp_psum_bank_idx = (i_tile_S * dims.num_512_tiles_per_H + i_tile_H) % NUM_HW_PSUM_BANKS

                        # (Transpose) nisa.nc_matmul(...) returns result of [128, 128] shape, we need FOUR of these for a single [128, 512] tile.
                        num_128_subtiles_per_H_tile = math.ceil(h_tile_sz / 128)  # At most FMAX/PMAX = 4
                        # On the DMA-flip path the whole row was already flipped above in one descriptor.
                        if not use_dma_xpose_tile:
                            for j_subtile_H in nl.affine_range(num_128_subtiles_per_H_tile):
                                H_SUBTILE_SIZE = nl.tile_size.pmax
                                h_subtile_offset_src = h_tile_offset + j_subtile_H * H_SUBTILE_SIZE  # src SBUF
                                h_subtile_offset_dst = j_subtile_H * H_SUBTILE_SIZE  # dst PSUM
                                h_subtile_sz = min(H_SUBTILE_SIZE, H - h_subtile_offset_src)

                                nisa.nc_transpose(
                                    data=input_sb[i_tile_S][
                                        0:s_tile_sz,
                                        nl.ds(h_subtile_offset_src, h_subtile_sz),
                                    ],
                                    dst=input_transposed_psum[tp_psum_bank_idx][
                                        0:h_subtile_sz,
                                        nl.ds(h_subtile_offset_dst, s_tile_sz),
                                        0,
                                    ],
                                )

                        # Copy transposed [128 (H), 512 (S)] tile from PSUM -> SBUF, and apply gamma_weights.
                        if cfg.fused_norm_type == NormType.RMS_NORM or cfg.fused_norm_type == NormType.LAYER_NORM:
                            # Note: NormType.RMS_NORM_SKIP_GAMMA skips this step.

                            # -- INPUT_TRANSPOSED * GAMMA_WEIGHTS elementwise-multiply ---
                            # Multiply each PSUM sub-tile [128(H), 128 (S)] with [128 (H), 1] column of gamma (with offsets).
                            # Recall that gamma_weights_hbm (H) was broadcasted to [128, H // nl.tile_size.pmax].
                            for j_subtile_H in nl.affine_range(num_128_subtiles_per_H_tile):
                                h_subtile_offset_sbuf = h_tile_offset + j_subtile_H * nl.tile_size.pmax
                                h_subtile_sz = min(nl.tile_size.pmax, H - h_subtile_offset_sbuf)

                                s_tile_offset_psum = j_subtile_H * nl.tile_size.pmax  # src
                                s_tile_offset_sbuf = h_subtile_offset_sbuf  # dst

                                # Index the right column of gamma_norm_weights_sb.
                                # i_tile_H is current 512th tile of H, we need current 128th tile of H for gamma column index.
                                gamma_tile_index = (
                                    i_tile_H * (nl.tile_size.psum_fmax // nl.tile_size.pmax) + j_subtile_H
                                )

                                # The transposed tile lives in one PSUM bank per 512-block on the PE
                                # path and in a single full-H SBUF buffer on the DMA-flip path, so the
                                # latter indexes by the global 128-block (gamma_tile_index) instead.
                                if use_dma_xpose_tile:
                                    xposed_src = xpose_dst_sb[xpose_buf_idx][
                                        0:h_subtile_sz,
                                        nl.ds(gamma_tile_index * nl.tile_size.pmax, s_tile_sz),
                                    ]
                                else:
                                    # The PSUM tile is 3-D (pmax, psum_fmax, psum_step_size), so the
                                    # trailing index is required; step_size is 2 on the fp8-input path,
                                    # where a 2-index slice yields an invalid [128, 512, 2] source.
                                    xposed_src = input_transposed_psum[tp_psum_bank_idx][
                                        0:h_subtile_sz,
                                        nl.ds(s_tile_offset_psum, s_tile_sz),
                                        0,
                                    ]
                                if not cfg.add_layer_norm_bias:  # Multiply gamma weights only.
                                    nisa.tensor_scalar(
                                        dst=input_sb[i_tile_S][
                                            0:h_subtile_sz,
                                            nl.ds(s_tile_offset_sbuf, s_tile_sz),
                                        ],
                                        data=xposed_src,
                                        op0=nl.multiply,
                                        operand0=gamma_norm_weights_sb[0:h_subtile_sz, nl.ds(gamma_tile_index, 1)],
                                        engine=_NORM_APPLY_ENGINE,
                                    )
                                else:  # In addition to gamma weights, multiply with beta weights as well (layer_norm_bias).
                                    beta_tile_index = gamma_tile_index
                                    nisa.tensor_scalar(
                                        dst=input_sb[i_tile_S][
                                            0:h_subtile_sz,
                                            nl.ds(s_tile_offset_sbuf, s_tile_sz),
                                        ],
                                        data=xposed_src,
                                        op0=nl.multiply,
                                        operand0=gamma_norm_weights_sb[0:h_subtile_sz, nl.ds(gamma_tile_index, 1)],
                                        op1=nl.add,
                                        operand1=layer_norm_bias_sb[0:h_subtile_sz, nl.ds(beta_tile_index, 1)],
                                        engine=_NORM_APPLY_ENGINE,
                                    )

                                # Input quantization after norm
                                if cfg.quantization_config.quantization_type == QuantizationType.STATIC:
                                    nisa.tensor_scalar(
                                        dst=input_quantized_sb[i_tile_S][
                                            0:h_subtile_sz, nl.ds(s_tile_offset_sbuf, s_tile_sz)
                                        ],
                                        data=input_sb[i_tile_S][0:h_subtile_sz, nl.ds(s_tile_offset_sbuf, s_tile_sz)],
                                        op0=nl.multiply,
                                        operand0=in_scale_tile,
                                    )

                                    fp8_max_val = _get_fp8_e4m3_max_pos_val()
                                    nisa.tensor_scalar(
                                        dst=input_quantized_sb[i_tile_S][
                                            0:h_subtile_sz, nl.ds(s_tile_offset_sbuf, s_tile_sz)
                                        ],
                                        data=input_quantized_sb[i_tile_S][
                                            0:h_subtile_sz, nl.ds(s_tile_offset_sbuf, s_tile_sz)
                                        ],
                                        op0=nl.minimum,
                                        operand0=fp8_max_val,
                                        op1=nl.maximum,
                                        operand1=-fp8_max_val,
                                    )

                        else:  # In NO_NORM, RMS_NORM_SKIP_GAMMA, we just copy the transposed PSUM tile to SBUF.
                            # We copy [128, 512] elements in single tensor copy for performance.
                            # -> for S % 128 !=0, we'll copy some garbage memory (to be masked later).
                            # Otherwise, we need extra nl.tile_size.psum_fmax/nl.tile_size.pmax loop here.
                            # The DMA flip writes the same H-blocked layout the PE path builds in PSUM,
                            # but in one full-H buffer, so this 512-column window starts at h_tile_offset
                            # (= 4 consecutive 128-blocks) instead of at column 0 of a bank.
                            if use_dma_xpose_tile:
                                xposed_tile_src = xpose_dst_sb[xpose_buf_idx][
                                    0 : nl.tile_size.pmax, nl.ds(h_tile_offset, h_tile_sz)
                                ]
                            else:
                                xposed_tile_src = input_transposed_psum[tp_psum_bank_idx][
                                    0 : nl.tile_size.pmax, 0:h_tile_sz, 0
                                ]
                            nisa.tensor_copy(
                                dst=input_sb[i_tile_S][0 : nl.tile_size.pmax, nl.ds(h_tile_offset, h_tile_sz)],
                                src=xposed_tile_src,
                            )

                            if cfg.quantization_config.quantization_type == QuantizationType.STATIC:
                                if _is_fp8_input:
                                    # Input is already fp8, so there is nothing to quantize and no
                                    # separate buffer was allocated for it: alias the copy the matmul reads.
                                    input_quantized_sb = input_sb
                                else:
                                    # perform quantization for the input
                                    # input_quantized = clip(input / in_scale_tile, _FP8_E4M3_MAX_POS_VAL, -_FP8_E4M3_MAX_POS_VAL)
                                    nisa.tensor_scalar(
                                        dst=input_quantized_sb[i_tile_S][
                                            0 : nl.tile_size.pmax, nl.ds(h_tile_offset, h_tile_sz)
                                        ],
                                        data=xposed_tile_src,
                                        op0=nl.multiply,
                                        operand0=in_scale_tile,
                                    )

                                    fp8_max_val = _get_fp8_e4m3_max_pos_val()
                                    nisa.tensor_scalar(
                                        dst=input_quantized_sb[i_tile_S][
                                            0 : nl.tile_size.pmax, nl.ds(h_tile_offset, h_tile_sz)
                                        ],
                                        data=input_quantized_sb[i_tile_S][
                                            0 : nl.tile_size.pmax, nl.ds(h_tile_offset, h_tile_sz)
                                        ],
                                        op0=nl.minimum,
                                        operand0=fp8_max_val,
                                        op1=nl.maximum,
                                        operand1=-fp8_max_val,
                                    )

                        # End of i_tile_H loop.
                    # End of i_tile_S loop.
                    sbm.close_scope()  # act is the only allocated tensor in this scope.
                # End of cfg.load_input_with_DMA_transpose conditional

            #######################################################################################################
            # Step 4: (QKV Projection) Multiply transposed input buffer (potentially with norm pre-applied) with weights.
            #######################################################################################################

            # PSUM bank geometry for the QKV matmult results. Each column of 512 size of rhs (weights) is
            # accumulated to a distinct PSUM bank. Only the fused-column group of the CURRENT pass needs
            # banks (col_group_512_tiles <= num_512_tiles_per_I); a narrower group is what keeps S
            # multi-buffering alive at wide I. The banks themselves are allocated per column group below.
            psum_bank_size = _get_psum_bank_size()
            qkv_MM_num_psum_banks_needed = col_group_512_tiles * num_S_tiles_in_block

            """
            Multiply transposed input_sb @ weight tensor.

            The following loop reads from transposed input_sb(i_tile_S, 128, H),
            and outputs to psum_buffer(psum_banks_used, 128, 512).

            * Loop Structure of QKV Projection (in the case of non-prefetched weights):
            * Here,  weight_load_block_size_per_H = 1024.
            for each WEIGHT_BLOCK of 1024 size (along H):
                Load [1024, I] of weights to SBUF at once.
                * We have 8 * [128, I] sub-tiles of H in a single load.

                for each row of S buffer:                  ( e.g. 1, [128, H] sized rows)
                    for jth_subtile 0 to 8:                       (1024 / 128 = 8)
                        for each 512 column tile of weights (along I)
                            Multiply (weights) tile [128, 512] with the corresponding (input) tile in transposes_input_row [128, 128].
                            * Each of 512 tiles (columns in I) is accumulated to a different PSUM bank.
            """

            # Weight buffers and their loop constants are allocated once before the batch loop,
            # so that the rotating S-block scope does not duplicate them.

            # Fused-column (I) grouping: one pass per group of col_group_512_tiles 512-wide tiles.
            # num_col_groups == 1 is the single whole-I pass.
            for i_col_group in range(num_col_groups):
              col_group_offset = i_col_group * COL_GROUP_SIZE
              curr_col_group_sz = min(COL_GROUP_SIZE, I - col_group_offset)
              curr_col_group_512_tiles = math.ceil(curr_col_group_sz / nl.tile_size.psum_fmax)

              # Fresh PSUM tiles PER COLUMN GROUP. nc_matmul is called with accumulate=None, whose
              # auto-detect only overwrites on the FIRST write to a PSUM location; a group reusing the
              # previous group's tiles would ADD to the residue the previous group already evicted.
              # Re-declaring the tiles here starts a new accumulation group for every column group of
              # every S block.
              qkv_MM_output_psum = []
              for bank_id in nl.affine_range(qkv_MM_num_psum_banks_needed):
                  if cfg.use_auto_allocation:
                      qkv_MM_output_psum.append(
                          nl.ndarray((nl.tile_size.pmax, nl.tile_size.psum_fmax), dtype=nl.float32, buffer=nl.psum)
                      )
                  else:
                      qkv_MM_output_psum.append(
                          nl.ndarray(
                              (nl.tile_size.pmax, nl.tile_size.psum_fmax),
                              dtype=nl.float32,
                              buffer=nl.psum,
                              address=(0, bank_id * psum_bank_size),
                          )
                      )

              # If use_weight_prefetch, then NUM_WEIGHT_LOADS_PER_H == 1.
              for i_weight_load in nl.affine_range(num_weight_load_blocks_per_H):
                weight_load_offset = i_weight_load * weight_load_block_size_per_H
                curr_num_128_H_subtiles_per_weight_block = min(
                    max_num_128_H_subtiles_per_weight_block,
                    math.ceil((H - weight_load_offset) / 128),
                )

                if not use_weight_prefetch:
                    # If we did not prefetch weights on top, load a section of weights -> compute -> load a section of weights -> etc.
                    # Example of the weight load in the comment below.
                    # Only this column group's slice of each H row is loaded (full row when not grouping),
                    # so the whole weight is still streamed exactly once per column pass.
                    weight_buf = weights_sb[i_weight_load % num_weight_buffers]
                    # One DMA per 128-row H sub-tile rather than one strided DMA for the whole block. A
                    # single burst lets one LNC core monopolize the shared HBM port while the other core
                    # stalls mid-projection, which stretches the stalled core's span and leaves the first
                    # core waiting at the terminal barrier.
                    # Per-sub-tile DMAs let the two cores' requests interleave at an equal rate -- same
                    # total bytes, same destination layout, same buffer count.
                    for i_subtile in range(curr_num_128_H_subtiles_per_weight_block):
                        subtile_h_offset = weight_load_offset + i_subtile * 128
                        subtile_rows = min(nl.tile_size.pmax, H - subtile_h_offset)
                        nisa.dma_copy(
                            dst=weight_buf.ap(
                                pattern=[
                                    [
                                        max_num_128_H_subtiles_per_weight_block * weight_buf_cols,
                                        subtile_rows,
                                    ],
                                    [weight_buf_cols, 1],
                                    [1, curr_col_group_sz],
                                ],
                                offset=i_subtile * weight_buf_cols,
                            ),
                            src=fused_qkv_weights_hbm.ap(
                                pattern=[
                                    [I, subtile_rows],
                                    [128 * I, 1],
                                    [1, curr_col_group_sz],
                                ],
                                offset=subtile_h_offset * I + col_group_offset,
                            ),
                            dge_mode=_WEIGHT_DGE_MODE,
                        )

                    # Optional per-channel input scale, folded into the weight (NO_NORM fast path).
                    # (x * scale) @ W == x @ (diag(scale) * W); H is the contraction axis, so scaling
                    # each H-row of this freshly-loaded weight block is identical to scaling the input,
                    # and adds ZERO extra input SBUF (unlike a separate scaled-input buffer, which would
                    # collapse the S multi-buffering degree at large I). Scale in place right after the
                    # DMA and before any matmul reads this block: weight_buf is reloaded fresh each
                    # i_weight_load, so the fold is applied exactly once per load.
                    if input_channel_scale_hbm is not None:
                        _fold_input_channel_scale_into_weights(
                            weight_buf=weight_buf,
                            input_channel_scale_sb=input_channel_scale_sb,
                            weight_load_offset=weight_load_offset,
                            num_128_H_subtiles=curr_num_128_H_subtiles_per_weight_block,
                            I=curr_col_group_sz,  # buffer only spans this column group
                            H=H,
                        )

                    """
                    HBM->SBUF weights load example, if loading 1024 x I weights at a time.
                    Here, weight_load_block_size_per_H  = 1024.

                    HBM Weights
                    ------------
                                        I
                             -----------------------------
                        128 |       H_1                  |
                    1024 128|       H_2                  | H
                        ...                            ...
                            |       H_8                  |
                             -----------------------------
                                        ....

                    SBUF Weights
                    ------------
                                                8 * I
                            -------------------------------------------------
                        128|  H_1   |  H_2 |      ....              |  H_8   |
                            -------------------------------------------------

                    Note: One DMA loads each [128, I] sub-tile H_k into column block k of SBUF.
                        Thus each partition holds HBM rows that are 128 apart:
                            [0, 0:I], [128, 0:I], [256, 0:I], ...   ( 8 rows of I elements)
                            [1, 0:I], [129, 0:I], [257, 0:I], ...   ( 8 rows of I elements)

                    On SBUF side,
                            1st row of H_1, and 1st row H_2 will be both partition=0, etc.
                    """

                for i_tile_S in nl.affine_range(num_S_tiles_in_block):
                    s_tile_local_offset = i_block_S * S_BLOCK_SIZE + i_tile_S * nl.tile_size.pmax
                    s_tile_sz = min(nl.tile_size.pmax, S_shard - s_tile_local_offset)

                    if cfg.load_input_with_DMA_transpose:
                        # Recall we did not use PE Array to transpose input buffer in case of loadWithTranspose.
                        # Use nisa.dma_transpose(...) to load/transpose just enough of input for this round of matmult.
                        # Load/transpose only [128, 1024] elements of input.

                        # NOTE: To drop H divisible by 128 constraint, update AP below with valid "num_h" for the last iteration.
                        if cfg.strided_input_config is None:
                            _dma_xpose_input_non_strided(
                                input_sb,
                                input_hbm,
                                i_tile_S,
                                dims,
                                i_batch,
                                weight_load_offset,
                                s_tile_local_offset,
                                s_tile_sz,
                                curr_num_128_H_subtiles_per_weight_block,
                                H,
                            )
                        else:
                            # The strided DMA transposes (_dma_xpose_input_strided_*) are not in this copy.
                            # See nkilib_ltx2/__init__.py.
                            kernel_assert(
                                False,
                                "[QKV CTE Kernel] This copy of qkv_cte has no strided-input path, but "
                                "strided_input_config is set. The LTX-2 kernels use a contiguous input. "
                                "Set strided_input_config to None.",
                            )

                        if cfg.quantization_config.quantization_type == QuantizationType.STATIC:
                            # perform quantization for the input
                            # input_quantized = clip(input / in_scale_tile, _FP8_E4M3_MAX_POS_VAL, -_FP8_E4M3_MAX_POS_VAL)
                            # qkv proj input quantization

                            nisa.tensor_scalar(
                                dst=input_quantized_sb[i_tile_S]
                                .reshape_dim(1, [H // nl.tile_size.pmax, nl.tile_size.pmax])
                                .slice(
                                    1,
                                    weight_load_offset // nl.tile_size.pmax,
                                    weight_load_offset // nl.tile_size.pmax + curr_num_128_H_subtiles_per_weight_block,
                                )
                                .slice(2, 0, s_tile_sz),
                                data=input_sb[i_tile_S]
                                .reshape_dim(1, [H // nl.tile_size.pmax, nl.tile_size.pmax])
                                .slice(
                                    1,
                                    weight_load_offset // nl.tile_size.pmax,
                                    weight_load_offset // nl.tile_size.pmax + curr_num_128_H_subtiles_per_weight_block,
                                )
                                .slice(2, 0, s_tile_sz),
                                op0=nl.multiply,
                                operand0=in_scale_tile,
                            )

                            fp8_max_val = _get_fp8_e4m3_max_pos_val()
                            nisa.tensor_scalar(
                                dst=input_quantized_sb[i_tile_S]
                                .reshape_dim(1, [H // nl.tile_size.pmax, nl.tile_size.pmax])
                                .slice(
                                    1,
                                    weight_load_offset // nl.tile_size.pmax,
                                    weight_load_offset // nl.tile_size.pmax + curr_num_128_H_subtiles_per_weight_block,
                                )
                                .slice(2, 0, s_tile_sz),
                                data=input_quantized_sb[i_tile_S]
                                .reshape_dim(1, [H // nl.tile_size.pmax, nl.tile_size.pmax])
                                .slice(
                                    1,
                                    weight_load_offset // nl.tile_size.pmax,
                                    weight_load_offset // nl.tile_size.pmax + curr_num_128_H_subtiles_per_weight_block,
                                )
                                .slice(2, 0, s_tile_sz),
                                op0=nl.minimum,
                                operand0=fp8_max_val,
                                op1=nl.maximum,
                                operand1=-fp8_max_val,
                            )

                    if cfg.quantization_config.quantization_type == QuantizationType.STATIC:
                        # NOTE: for fp8 input and weights, we need to run double row mode for matmul
                        curr_num_of_256_H_subtiles_per_weight_block = math.ceil(
                            curr_num_128_H_subtiles_per_weight_block / 2
                        )
                        for j_256_subtile_of_weight_load in nl.affine_range(
                            curr_num_of_256_H_subtiles_per_weight_block
                        ):
                            for k_tile_I in nl.affine_range(curr_col_group_512_tiles):
                                # Each nl.tile_size.psum_fmax column of I is accumulated to a different PSUM bank.
                                # Column-group local (the whole-I pass when num_col_groups == 1).
                                psum_accumulation_bank_id = i_tile_S * col_group_512_tiles + k_tile_I

                                h_subtile_offset = (
                                    weight_load_block_size_per_H * i_weight_load
                                    + nl.tile_size.pmax * j_256_subtile_of_weight_load
                                )
                                i_offset = col_group_offset + nl.tile_size.psum_fmax * k_tile_I

                                h_subtile_sz = min(nl.tile_size.pmax, H - h_subtile_offset)
                                i_tile_sz = min(nl.tile_size.psum_fmax, I - i_offset)

                                input_offset = (
                                    max_num_128_H_subtiles_per_weight_block * i_weight_load
                                    + j_256_subtile_of_weight_load * 2
                                ) * nl.tile_size.pmax
                                weight_offset = j_256_subtile_of_weight_load * 2 * I + k_tile_I * nl.tile_size.psum_fmax
                                # Stationary PSUM tile is input tile:  offset_in_transposed_input_row   + [nl.tile_size.pmax,nl.tile_size.pmax].
                                # Moving PSUM tile is weights_sb tile: offset_in_weights_sbuf           + [nl.tile_size.pmax,nl.tile_size.psum_fmax].

                                nisa.nc_matmul(
                                    stationary=input_quantized_sb[i_tile_S]
                                    .reshape_dim(1, [H // nl.tile_size.pmax, nl.tile_size.pmax])
                                    .slice(0, 0, h_subtile_sz)
                                    .slice(1, input_offset // nl.tile_size.pmax, input_offset // nl.tile_size.pmax + 2)
                                    .slice(2, 0, s_tile_sz),
                                    moving=weights_sb[i_weight_load % num_weight_buffers]
                                    .slice(0, 0, h_subtile_sz)
                                    .slice(1, j_256_subtile_of_weight_load * 2, j_256_subtile_of_weight_load * 2 + 2)
                                    .slice(
                                        2,
                                        k_tile_I * nl.tile_size.psum_fmax,
                                        k_tile_I * nl.tile_size.psum_fmax + i_tile_sz,
                                    ),
                                    dst=qkv_MM_output_psum[psum_accumulation_bank_id][0:s_tile_sz, 0:i_tile_sz],
                                    perf_mode="double_row",
                                )
                    else:
                        for j_128_subtile_of_weight_load in nl.affine_range(curr_num_128_H_subtiles_per_weight_block):
                            for k_tile_I in nl.affine_range(curr_col_group_512_tiles):
                                # Each nl.tile_size.psum_fmax column of I is accumulated to a different PSUM
                                # bank. Banks are indexed WITHIN the current column group.
                                psum_accumulation_bank_id = i_tile_S * col_group_512_tiles + k_tile_I

                                h_subtile_offset = (
                                    weight_load_block_size_per_H * i_weight_load
                                    + nl.tile_size.pmax * j_128_subtile_of_weight_load
                                )
                                # Column offset within this group's weight buffer, and within all of I.
                                i_offset = nl.tile_size.psum_fmax * k_tile_I
                                i_offset_global = col_group_offset + i_offset

                                h_subtile_sz = min(nl.tile_size.pmax, H - h_subtile_offset)
                                i_tile_sz = min(nl.tile_size.psum_fmax, I - i_offset_global)

                                # Stationary PSUM tile is input tile:  offset_in_transposed_input_row   + [nl.tile_size.pmax,nl.tile_size.pmax].
                                # Moving PSUM tile is weights_sb tile: offset_in_weights_sbuf           + [nl.tile_size.pmax,nl.tile_size.psum_fmax].
                                nisa.nc_matmul(
                                    stationary=input_sb[i_tile_S][
                                        0:h_subtile_sz, nl.ds(h_subtile_offset, s_tile_sz)
                                    ],  # Use h_subtile_offset as [S,H]->[H,S] was transposed in-place.
                                    moving=weights_sb[i_weight_load % num_weight_buffers][
                                        0:h_subtile_sz,
                                        j_128_subtile_of_weight_load,
                                        nl.ds(nl.tile_size.psum_fmax * k_tile_I, i_tile_sz),
                                    ],
                                    dst=qkv_MM_output_psum[psum_accumulation_bank_id][0:s_tile_sz, 0:i_tile_sz],
                                )
                # End of i_weight_load loop

              # Step 5a (grouped path only): drain THIS column group's PSUM banks into output_sb before
              # the next group reuses them. Only the plain and STATIC fp8 evictions are reachable here --
              # the per-head (RoPE / QK-norm), KV-cache and other quantized paths force num_col_groups == 1 (see
              # _fused_col_group_512_tiles), which Step 5 below handles.
              if num_col_groups > 1:
                  for i_tile_S in nl.affine_range(num_S_tiles_in_block):
                      s_tile_local_offset = i_block_S * S_BLOCK_SIZE + i_tile_S * nl.tile_size.pmax
                      s_tile_sz = min(nl.tile_size.pmax, S_shard - s_tile_local_offset)
                      for k_tile_I in nl.affine_range(curr_col_group_512_tiles):
                          psum_accumulation_bank_id = i_tile_S * col_group_512_tiles + k_tile_I
                          col_off = col_group_offset + nl.tile_size.psum_fmax * k_tile_I
                          num_i = min(nl.tile_size.psum_fmax, I - col_off)
                          _wsc_col = (col_off // nl.tile_size.psum_fmax) if (w_scale_tile is not None and w_scale_tile.shape[1] > 3) else 0
                          if cfg.quantization_config.quantization_type == QuantizationType.STATIC and cfg.add_bias:
                              nisa.scalar_tensor_tensor(
                                  dst=output_sb[i_tile_S][0:s_tile_sz, nl.ds(col_off, num_i)],
                                  data=qkv_MM_output_psum[psum_accumulation_bank_id][0:s_tile_sz, 0:num_i],
                                  op0=nl.multiply,
                                  operand0=w_scale_tile[0:s_tile_sz, _wsc_col:_wsc_col + 1],
                                  op1=nl.add,
                                  operand1=bias_sb[0:s_tile_sz, nl.ds(col_off, num_i)],
                              )
                          elif cfg.quantization_config.quantization_type == QuantizationType.STATIC:
                              nisa.tensor_scalar(
                                  dst=output_sb[i_tile_S][0:s_tile_sz, nl.ds(col_off, num_i)],
                                  data=qkv_MM_output_psum[psum_accumulation_bank_id][0:s_tile_sz, 0:num_i],
                                  op0=nl.multiply,
                                  operand0=w_scale_tile[0:s_tile_sz, _wsc_col:_wsc_col + 1],
                              )
                          elif cfg.add_bias:
                              nisa.tensor_tensor(
                                  dst=output_sb[i_tile_S][0:s_tile_sz, nl.ds(col_off, num_i)],
                                  data1=qkv_MM_output_psum[psum_accumulation_bank_id][0:s_tile_sz, 0:num_i],
                                  data2=bias_sb[0:s_tile_sz, nl.ds(col_off, num_i)],
                                  op=nl.add,
                              )
                          else:
                              nisa.tensor_copy(
                                  dst=output_sb[i_tile_S][0:s_tile_sz, nl.ds(col_off, num_i)],
                                  src=qkv_MM_output_psum[psum_accumulation_bank_id][0:s_tile_sz, 0:num_i],
                              )
            # End of i_col_group loop

            #######################################################################################################
            # Step 5: Copy PSUM results from matmult back to SBUF.
            #######################################################################################################
            # Store results to SBUF before copying them to HBM output_tensor.

            # We have one matmult result per each 512 tile/column of weights stored in psum_buffer[bank_index].
            # Skipped when the fused-column grouping already drained PSUM per group above.
            for i_tile_S in nl.affine_range(0 if num_col_groups > 1 else num_S_tiles_in_block):
                s_tile_local_offset = i_block_S * S_BLOCK_SIZE + i_tile_S * nl.tile_size.pmax
                s_tile_sz = min(nl.tile_size.pmax, S_shard - s_tile_local_offset)

                # Per-head processing (RoPE and/or QK-norm) of the PSUM results.
                if cfg.fused_rope or _has_qk_norm:
                    # The per-head eviction (_evict_and_postprocess_per_head) is not in this copy.
                    # See nkilib_ltx2/__init__.py.
                    kernel_assert(
                        False,
                        "[QKV CTE Kernel] This copy of qkv_cte has no per-head eviction path, but fused_rope is True "
                        "or a QK-norm config is set. The LTX-2 kernels apply RoPE and the QK-norm after qkv_cte. "
                        "Set fused_rope to False. Set qk_norm_pre_rope and qk_norm_post_rope to None.",
                    )
                # Copy results PSUM -> SBUF, (optionally) add_bias.
                else:
                    if cfg.quantization_config.quantization_type == QuantizationType.STATIC:
                        kernel_assert(w_scale_tile.shape[1] <= 3,
                                      "[qkv_cte] per-512-group fp8 weight scales need the grouped eviction (I split into column groups, num_col_groups > 1).")
                        for k_tile_I in nl.affine_range(dims.num_512_tiles_per_I):
                            psum_accumulation_bank_id = i_tile_S * dims.num_512_tiles_per_I + k_tile_I
                            num_i = min(nl.tile_size.psum_fmax, I - nl.tile_size.psum_fmax * k_tile_I)

                            nisa.tensor_copy(
                                dst=output_sb[i_tile_S][0:s_tile_sz, nl.ds(nl.tile_size.psum_fmax * k_tile_I, num_i)],
                                src=qkv_MM_output_psum[psum_accumulation_bank_id][0:s_tile_sz, 0:num_i],
                            )

                        if cfg.add_bias:
                            # dequantize the qkv output
                            nisa.scalar_tensor_tensor(
                                dst=output_sb[i_tile_S][0:s_tile_sz, : dims.num_q_heads * dims.d_head],
                                data=output_sb[i_tile_S][0:s_tile_sz, : dims.num_q_heads * dims.d_head],
                                op0=nl.multiply,
                                operand0=w_scale_tile[0:s_tile_sz, 0],
                                op1=nl.add,
                                operand1=bias_sb[0:s_tile_sz, : dims.num_q_heads * dims.d_head],
                            )

                            nisa.scalar_tensor_tensor(
                                dst=output_sb[i_tile_S][
                                    0:s_tile_sz, nl.ds(dims.num_q_heads * dims.d_head, dims.num_kv_heads * dims.d_head)
                                ],
                                data=output_sb[i_tile_S][
                                    0:s_tile_sz, nl.ds(dims.num_q_heads * dims.d_head, dims.num_kv_heads * dims.d_head)
                                ],
                                op0=nl.multiply,
                                operand0=w_scale_tile[0:s_tile_sz, 1],
                                op1=nl.add,
                                operand1=bias_sb[
                                    0:s_tile_sz, nl.ds(dims.num_q_heads * dims.d_head, dims.num_kv_heads * dims.d_head)
                                ],
                            )

                            nisa.scalar_tensor_tensor(
                                dst=output_sb[i_tile_S][
                                    0:s_tile_sz,
                                    nl.ds(
                                        (dims.num_q_heads + dims.num_kv_heads) * dims.d_head,
                                        dims.num_kv_heads * dims.d_head,
                                    ),
                                ],
                                data=output_sb[i_tile_S][
                                    0:s_tile_sz,
                                    nl.ds(
                                        (dims.num_q_heads + dims.num_kv_heads) * dims.d_head,
                                        dims.num_kv_heads * dims.d_head,
                                    ),
                                ],
                                op0=nl.multiply,
                                operand0=w_scale_tile[0:s_tile_sz, 2],
                                op1=nl.add,
                                operand1=bias_sb[
                                    0:s_tile_sz,
                                    nl.ds(
                                        (dims.num_q_heads + dims.num_kv_heads) * dims.d_head,
                                        dims.num_kv_heads * dims.d_head,
                                    ),
                                ],
                            )

                        else:
                            # dequantize the qkv output
                            nisa.tensor_scalar(
                                dst=output_sb[i_tile_S][0:s_tile_sz, : dims.num_q_heads * dims.d_head],
                                data=output_sb[i_tile_S][0:s_tile_sz, : dims.num_q_heads * dims.d_head],
                                op0=nl.multiply,
                                operand0=w_scale_tile[0:s_tile_sz, 0],
                            )

                            nisa.tensor_scalar(
                                dst=output_sb[i_tile_S][
                                    0:s_tile_sz, nl.ds(dims.num_q_heads * dims.d_head, dims.num_kv_heads * dims.d_head)
                                ],
                                data=output_sb[i_tile_S][
                                    0:s_tile_sz, nl.ds(dims.num_q_heads * dims.d_head, dims.num_kv_heads * dims.d_head)
                                ],
                                op0=nl.multiply,
                                operand0=w_scale_tile[0:s_tile_sz, 1],
                            )

                            nisa.tensor_scalar(
                                dst=output_sb[i_tile_S][
                                    0:s_tile_sz,
                                    nl.ds(
                                        (dims.num_q_heads + dims.num_kv_heads) * dims.d_head,
                                        dims.num_kv_heads * dims.d_head,
                                    ),
                                ],
                                data=output_sb[i_tile_S][
                                    0:s_tile_sz,
                                    nl.ds(
                                        (dims.num_q_heads + dims.num_kv_heads) * dims.d_head,
                                        dims.num_kv_heads * dims.d_head,
                                    ),
                                ],
                                op0=nl.multiply,
                                operand0=w_scale_tile[0:s_tile_sz, 2],
                            )

                    else:
                        for k_tile_I in nl.affine_range(dims.num_512_tiles_per_I):
                            psum_accumulation_bank_id = i_tile_S * dims.num_512_tiles_per_I + k_tile_I
                            num_i = min(nl.tile_size.psum_fmax, I - nl.tile_size.psum_fmax * k_tile_I)

                            if cfg.add_bias:
                                nisa.tensor_tensor(
                                    dst=output_sb[i_tile_S][
                                        0:s_tile_sz, nl.ds(nl.tile_size.psum_fmax * k_tile_I, num_i)
                                    ],
                                    data1=qkv_MM_output_psum[psum_accumulation_bank_id][0:s_tile_sz, 0:num_i],
                                    data2=bias_sb[0:s_tile_sz, nl.ds(nl.tile_size.psum_fmax * k_tile_I, num_i)],
                                    op=nl.add,
                                )
                            else:
                                nisa.tensor_copy(
                                    dst=output_sb[i_tile_S][
                                        0:s_tile_sz, nl.ds(nl.tile_size.psum_fmax * k_tile_I, num_i)
                                    ],
                                    src=qkv_MM_output_psum[psum_accumulation_bank_id][0:s_tile_sz, 0:num_i],
                                )

                        # ROW dequantization: element-wise multiply with per-column weight scale
                        if row_w_scale_sb is not None:
                            nisa.tensor_tensor(
                                dst=output_sb[i_tile_S][0:s_tile_sz, :I],
                                data1=output_sb[i_tile_S][0:s_tile_sz, :I],
                                data2=row_w_scale_sb[0:s_tile_sz, :I],
                                op=nl.multiply,
                            )

                # End of i_tile_S loop.

            #######################################################################################################
            # Step 6: Store SBUF results back to HBM, using given output layout.
            #######################################################################################################
            # This parts reads from output_matmult_sbuf and writes to out_tensor.

            if cfg.use_kv_cache and cfg.output_layout in (QKVOutputLayout.BSD, QKVOutputLayout.BNSd):
                # The KV-cache write (_store_q_output, _store_kv_cache) is not in this copy.
                # See nkilib_ltx2/__init__.py.
                kernel_assert(
                    False,
                    "[QKV CTE Kernel] This copy of qkv_cte has no KV-cache write path, but k_cache or v_cache is "
                    "set. The LTX-2 kernels write no KV cache. Set k_cache and v_cache to None.",
                )

            elif cfg.output_layout == QKVOutputLayout.BSD:
                # output_tensor shape: [B, S, I].
                # output_matmult_sbuf contains [128 (S), I].
                for i_tile_S in range(num_S_tiles_in_block):
                    s_tile_local_offset = i_block_S * S_BLOCK_SIZE + i_tile_S * nl.tile_size.pmax
                    s_tile_sz = min(nl.tile_size.pmax, S_shard - s_tile_local_offset)

                    if output_sbuf != None:
                        # SBUF output: keep the tile on-core. The token axis is already split the
                        # way output_sbuf expects (partition = row within tile, middle dim = tile),
                        # so this is a straight tile-to-tile copy -- no descriptors, no HBM, and no
                        # write-all-then-read-all barrier before the consumer runs.
                        nisa.tensor_copy(
                            output_sbuf[0:s_tile_sz, _sbuf_tile_base + i_tile_S, 0:I],
                            output_sb[i_tile_S][0:s_tile_sz, 0:I],
                        )
                    else:
                        nisa.dma_copy(
                            dst=output_hbm.flatten_dims(start_dim=0, end_dim=1).slice(
                                0,
                                i_batch * dims.S + dims.S_shard_offset + s_tile_local_offset,
                                i_batch * dims.S + dims.S_shard_offset + s_tile_local_offset + s_tile_sz,
                            ),
                            src=output_sb[i_tile_S][0:s_tile_sz, 0:I],
                            # This BSD store sits on the tail (after the last PSUM eviction), so its
                            # descriptor-gen latency is exposed. Its dst addresses are all compile-time
                            # resolvable per shard (dims.S_shard_offset + compile-time loop offsets), so
                            # dge_mode.none pre-generates the descriptors instead of building them on
                            # GpSimd at run time -- same precedent as the _WEIGHT_DGE_MODE load. This
                            # keeps GpSimd off the output-write tail.
                            dge_mode=nisa.dge_mode.none,
                        )

            else:  # NBSd = [heads, B, S, head_dim], I = heads * head_dim
                d_head = int(dims.d_head)  # Safe due to validation
                for i_head in range(dims.num_heads):
                    for i_tile_S in range(num_S_tiles_in_block):
                        s_tile_local_offset = i_block_S * S_BLOCK_SIZE + i_tile_S * nl.tile_size.pmax
                        s_tile_sz = min(nl.tile_size.pmax, S_shard - s_tile_local_offset)
                        num_d = min(d_head, I - (i_head * d_head))

                        nbsd_row = (
                            i_head * dims.B * dims.S + i_batch * dims.S + dims.S_shard_offset + s_tile_local_offset
                        )
                        nisa.dma_copy(
                            dst=output_hbm.flatten_dims(start_dim=0, end_dim=2).slice(
                                0, nbsd_row, nbsd_row + s_tile_sz
                            ),
                            src=output_sb[i_tile_S]
                            .slice(0, 0, s_tile_sz)
                            .slice(1, i_head * d_head, i_head * d_head + num_d),
                            dge_mode=nisa.dge_mode.swdge,
                        )

            # Optional: per-segment sum of squares over the head dimension,
            # computed inline while the QKV tile is still resident in SBUF.
            # output_sb[i_tile_S] holds [s_tile_sz, I] = [Q|K|V] for both the BSD
            # and NBSd layouts (the layout only changes the HBM store above), so
            # this is layout-independent. Skipped on the KV-cache path. This copy has
            # no KV-cache write, so that path fails before this point.
            _want_squared_sum = (
                q_squared_sum_hbm is not None or k_squared_sum_hbm is not None or v_squared_sum_hbm is not None
            )
            if _want_squared_sum and not cfg.use_kv_cache:
                for i_tile_S in range(num_S_tiles_in_block):
                    s_tile_local_offset = i_block_S * S_BLOCK_SIZE + i_tile_S * nl.tile_size.pmax
                    s_tile_sz = min(nl.tile_size.pmax, S_shard - s_tile_local_offset)
                    s_tile_global_offset = dims.S_shard_offset + s_tile_local_offset
                    # Flat element offset into the [B, S, 1] output viewed as [B * S, 1].
                    # Folding i_batch in here keeps the destination a plain numpy slice
                    # that stays in bounds even when B*S is folded (use_BxS_input_reshape).
                    sq_flat_offset = i_batch * dims.S + s_tile_global_offset
                    if q_squared_sum_hbm is not None:
                        q_sq_scratch_sb = sbm.alloc_stack(
                            (nl.tile_size.pmax, dims.q_dim), dtype=nl.float32, buffer=nl.sbuf
                        )
                        q_sq_reduced_sb = sbm.alloc_stack(
                            (nl.tile_size.pmax, 1), dtype=q_squared_sum_hbm.dtype, buffer=nl.sbuf
                        )
                        # Flatten to [B*S, C] and pick this segment's column, so several sums can
                        # share one packed tensor (see q_squared_sum_col).
                        q_sq_cols = q_squared_sum_hbm.shape[2]
                        q_sq_col = q_squared_sum_col
                        q_sq_flat = q_squared_sum_hbm.reshape((dims.B * dims.S, q_sq_cols))
                        _compute_and_store_squared_sum(
                            segment_sb=output_sb[i_tile_S][0:s_tile_sz, nl.ds(0, dims.q_dim)],
                            squared_scratch_sb=q_sq_scratch_sb[0:s_tile_sz, 0 : dims.q_dim],
                            squared_sum_sb=q_sq_reduced_sb[0:s_tile_sz, 0:1],
                            squared_sum_dst=q_sq_flat[
                                sq_flat_offset : sq_flat_offset + s_tile_sz, q_sq_col : q_sq_col + 1
                            ],
                        )
                    if k_squared_sum_hbm is not None:
                        k_sq_scratch_sb = sbm.alloc_stack(
                            (nl.tile_size.pmax, dims.kv_dim), dtype=nl.float32, buffer=nl.sbuf
                        )
                        k_sq_reduced_sb = sbm.alloc_stack(
                            (nl.tile_size.pmax, 1), dtype=k_squared_sum_hbm.dtype, buffer=nl.sbuf
                        )
                        # Flatten to [B*S, C] and pick this segment's column, so several sums can
                        # share one packed tensor (see k_squared_sum_col).
                        k_sq_cols = k_squared_sum_hbm.shape[2]
                        k_sq_col = k_squared_sum_col
                        k_sq_flat = k_squared_sum_hbm.reshape((dims.B * dims.S, k_sq_cols))
                        _compute_and_store_squared_sum(
                            segment_sb=output_sb[i_tile_S][0:s_tile_sz, nl.ds(dims.q_dim, dims.kv_dim)],
                            squared_scratch_sb=k_sq_scratch_sb[0:s_tile_sz, 0 : dims.kv_dim],
                            squared_sum_sb=k_sq_reduced_sb[0:s_tile_sz, 0:1],
                            squared_sum_dst=k_sq_flat[
                                sq_flat_offset : sq_flat_offset + s_tile_sz, k_sq_col : k_sq_col + 1
                            ],
                        )
                    if v_squared_sum_hbm is not None:
                        v_sq_scratch_sb = sbm.alloc_stack(
                            (nl.tile_size.pmax, dims.kv_dim), dtype=nl.float32, buffer=nl.sbuf
                        )
                        v_sq_reduced_sb = sbm.alloc_stack(
                            (nl.tile_size.pmax, 1), dtype=v_squared_sum_hbm.dtype, buffer=nl.sbuf
                        )
                        # Flatten to [B*S, C]; V always writes column 0 (no packed-column caller).
                        v_sq_cols = v_squared_sum_hbm.shape[2]
                        v_sq_col = 0
                        v_sq_flat = v_squared_sum_hbm.reshape((dims.B * dims.S, v_sq_cols))
                        _compute_and_store_squared_sum(
                            segment_sb=output_sb[i_tile_S][0:s_tile_sz, nl.ds(dims.q_dim + dims.kv_dim, dims.kv_dim)],
                            squared_scratch_sb=v_sq_scratch_sb[0:s_tile_sz, 0 : dims.kv_dim],
                            squared_sum_sb=v_sq_reduced_sb[0:s_tile_sz, 0:1],
                            squared_sum_dst=v_sq_flat[
                                sq_flat_offset : sq_flat_offset + s_tile_sz, v_sq_col : v_sq_col + 1
                            ],
                        )

            sbm.close_scope()  # Deallocate all multi-buffered tensors.
            # Advance to the next section so the following block allocates above this one
            # instead of on top of it. Wraps back to the scope start every
            # s_block_interleave_degree blocks; at degree 1 that is every block, i.e. the previous
            # behaviour exactly.
            sbm.increment_section()
            # End of i_buffer_s loop
        sbm.close_scope()  # Close the rotating S-block scope.
        # End of batch loop
    sbm.close_scope()
    return output_hbm


def _dma_xpose_input_non_strided(
    input_sb: nl.NkiTensor,
    input_hbm: nl.NkiTensor,
    i_tile_S: int,
    dims: QKV_CTE_Dims,
    i_batch: int,
    weight_load_offset: int,
    s_tile_local_offset: int,
    s_tile_sz: int,
    curr_num_128_H_subtiles_per_weight_block: int,
    H: int,
) -> None:
    """DMA-transpose one contiguous S tile of input from HBM into SBUF."""
    pmax = nl.tile_size.pmax
    H_subtiles = curr_num_128_H_subtiles_per_weight_block
    src_offset = i_batch * dims.S * H + (dims.S_shard_offset + s_tile_local_offset) * H + weight_load_offset
    nisa.dma_transpose(
        dst=input_sb[i_tile_S].ap(
            pattern=[[H, pmax], [1, 1], [pmax, H_subtiles], [1, s_tile_sz]],
            offset=weight_load_offset,
        ),
        src=input_hbm.ap(
            pattern=[[H, s_tile_sz], [1, 1], [pmax, H_subtiles], [1, pmax]],
            offset=src_offset,
        ),
    )


def _load_and_broadcast_bias(
    bias_hbm: nl.NkiTensor, cfg: QKV_CTE_Config, dims: QKV_CTE_Dims, sbm: SbufManager
) -> nl.NkiTensor:
    """
    Loads bias to SBUF and broadcasts it to [nl.tile_size.pmax, I], using stream_shuffle.

    Accepts bias with shape [1, I] (broadcast required) or [pmax, I] (already broadcast,
    skip stream_shuffle).

    Returns allocated SBUF bias tensor.
    Note: User is responsible for deallocating SBUF tensor.
    """
    bias_sb = sbm.alloc_stack((nl.tile_size.pmax, dims.I), dtype=cfg.compute_mm_dtype, buffer=nl.sbuf)

    if bias_hbm.shape[0] == nl.tile_size.pmax:
        # Bias is already [pmax, I] — load directly, no broadcast needed.
        nisa.dma_copy(
            dst=bias_sb[0 : nl.tile_size.pmax, 0 : dims.I],
            src=bias_hbm[0 : nl.tile_size.pmax, 0 : dims.I],
            dge_mode=nisa.dge_mode.swdge,
        )
    else:
        # Bias is [1, I] — load and broadcast to [pmax, I] using stream_shuffle.
        nisa.dma_copy(
            dst=bias_sb[0:1, 0 : dims.I],
            src=bias_hbm[0:1, 0 : dims.I],
            dge_mode=nisa.dge_mode.swdge,
        )
        # Stream Shuffle works on 32 partitions only, apply it nl.tile_size.pmax // 32 = 4 times.
        NUM_BROADCASTS = nl.tile_size.pmax // MAX_STREAM_SHUFFLE_PARTITIONS
        for broadcast_idx in nl.affine_range(NUM_BROADCASTS):
            nisa.nc_stream_shuffle(
                dst=bias_sb[
                    nl.ds(broadcast_idx * MAX_STREAM_SHUFFLE_PARTITIONS, MAX_STREAM_SHUFFLE_PARTITIONS),
                    0 : dims.I,
                ],
                src=bias_sb[0:1, 0 : dims.I],
                shuffle_mask=[0] * MAX_STREAM_SHUFFLE_PARTITIONS,
            )
    return bias_sb


def _fold_input_channel_scale_into_weights(
    weight_buf: nl.ndarray,
    input_channel_scale_sb: nl.ndarray,
    weight_load_offset: int,
    num_128_H_subtiles: int,
    I: int,
    H: int,
) -> None:
    """
    Fold the per-channel input scale into a freshly-loaded weight block, in place.

    Mathematically, (x * scale) @ W == x @ (diag(scale) * W). Since scale[c] is
    per-channel (per-H-row) and H is the contraction/partition axis of the QKV matmul,
    scaling each H-row of the weight by scale[h] is identical to scaling the input.

    The weight buffer layout is [pmax (128 H-rows), num_128_H_subtiles, I] with H on the
    partition + subtile axes and I on the free axis. For subtile j the matching scale
    column is (weight_load_offset // 128 + j) in input_channel_scale_sb
    [pmax, num_128_tiles_per_H]; that column is a per-partition (H) scalar broadcast over
    the I free axis.

    This is the weight (MOVING) operand, so scaling it does NOT alias the matmul stationary
    (input_sb) and needs no extra input buffer. It must run right after the weight DMA and
    before any matmul reads the buffer (natural code order at both call sites), so the
    producer(DMA + scale) -> consumer(matmul) chain on weight_buf is unambiguous.

    Args:
        weight_buf (nl.ndarray): [pmax, num_128_H_subtiles, I] weight buffer to scale in place.
        input_channel_scale_sb (nl.ndarray): [pmax, num_128_tiles_per_H] per-channel scale (float32).
        weight_load_offset (int): H offset of this block's first row (0 in the prefetch case).
        num_128_H_subtiles (int): Number of 128-wide H subtiles in this block.
        I (int): Fused QKV output dimension (free axis of the weight).
        H (int): Hidden dimension.
    """
    for j_subtile_H in nl.affine_range(num_128_H_subtiles):
        h_subtile_offset = weight_load_offset + j_subtile_H * nl.tile_size.pmax
        h_sz = min(nl.tile_size.pmax, H - h_subtile_offset)
        # Scale column = 128-block index of H = weight_load_offset // 128 + j.
        scale_col_index = weight_load_offset // nl.tile_size.pmax + j_subtile_H
        nisa.tensor_scalar(
            dst=weight_buf[0:h_sz, j_subtile_H, 0:I],
            data=weight_buf[0:h_sz, j_subtile_H, 0:I],
            op0=nl.multiply,
            operand0=input_channel_scale_sb[0:h_sz, nl.ds(scale_col_index, 1)],
        )


def _load_norm_weights(
    norm_weights_hbm: nl.NkiTensor,
    cfg: QKV_CTE_Config,
    dims: QKV_CTE_Dims,
    sbm: SbufManager,
) -> nl.NkiTensor:
    """
    Loads norm_weights with shape [H] to SBUF as [nl.tile_size.pmax, H // nl.tile_size.pmax].

    Returns allocated SBUF norm_weights tensor.
    Note: User is responsible for deallocating SBUF tensor.

    Used by RMS_NORM and LAYER_NORM to load gamma_weights_hbm to SBUF.
    In addition, may be used in LAYER_NORM to load layer_norm_bias to SBUF.
    """
    # We load norm_weights into SBUF as a 2-D tensor of shape [128, H // nl.tile_size.pmax].
    # Note: We later do the multiplication on transposed input [H, S], so the math works out.
    norm_elements_in_free_dim = dims.num_128_tiles_per_H
    norm_weights_sb = sbm.alloc_stack(
        (nl.tile_size.pmax, norm_elements_in_free_dim), dtype=cfg.act_dtype, buffer=nl.sbuf
    )

    # SBUF target: norm_weights_sb[p, t] = norm_weights_hbm[t * 128 + p], i.e. partition p walks
    # the contiguous H axis (stride 1) and the free column t strides by 128.
    #
    # A single partition-strided DMA (partition stride 1, free stride 128) is layout-correct but
    # pathologically slow: the free axis is non-contiguous, so the DMA expands to one ~4-byte
    # descriptor per (partition, column) -- H/128 * 128 == H tiny reads (e.g. 4096 for H=4096),
    # which use a tiny fraction of the DMA bandwidth. That load sits on the fused-norm critical
    # path: the transposed-input * gamma multiply (and thus the first projection matmul) cannot
    # start until gamma is resident, so its latency delays the whole projection.
    #
    # Instead load the block CONTIGUOUSLY as [H/128, 128] (partition t' walks H in strides of 128,
    # each partition reads 128 contiguous elements -> H/128 fat descriptors, full bandwidth) and
    # flip it to [128, H/128] with one Tensor-Engine transpose at setup time, before the matmul
    # loop, where PE is idle. gamma is fp32; nc_transpose preserves dtype and is bit-accurate on
    # gen3+. Guard on H/128 <= 128 (the transpose input's partition dim); H is always a multiple of
    # 128, so the contiguous reshape is exact. Wider H falls back to the strided load.
    pmax = nl.tile_size.pmax
    if norm_elements_in_free_dim <= pmax:
        gamma_tmp_sb = sbm.alloc_stack((norm_elements_in_free_dim, pmax), dtype=cfg.act_dtype, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=gamma_tmp_sb[0:norm_elements_in_free_dim, 0:pmax],
            src=norm_weights_hbm.reshape((norm_elements_in_free_dim, pmax)),
            # Contiguous, offset-0 load -> addresses are compile-time resolvable, so dge_mode.none
            # pre-generates descriptors rather than building them on GpSimd. This gamma load sits on
            # the fused-norm critical path (see comment above), so keeping GpSimd off it lets the
            # transposed-input*gamma multiply -- and thus the first matmul -- start sooner.
            dge_mode=nisa.dge_mode.none,
        )
        gamma_tp_psum = nl.ndarray((pmax, norm_elements_in_free_dim), dtype=cfg.act_dtype, buffer=nl.psum)
        nisa.nc_transpose(
            dst=gamma_tp_psum[0:pmax, 0:norm_elements_in_free_dim],
            data=gamma_tmp_sb[0:norm_elements_in_free_dim, 0:pmax],
        )
        nisa.tensor_copy(
            dst=norm_weights_sb[0:pmax, 0:norm_elements_in_free_dim],
            src=gamma_tp_psum[0:pmax, 0:norm_elements_in_free_dim],
        )
    else:
        # NOTE: reshape to [H, 1] (row pitch 1) so the partition stride of 1 equals the row pitch --
        # the source of a partition-strided DMA must walk by the row pitch.
        norm_weights_hbm = norm_weights_hbm.reshape((dims.H, 1))
        nisa.dma_copy(
            dst=norm_weights_sb[0:pmax, 0:norm_elements_in_free_dim],
            src=norm_weights_hbm.ap(
                pattern=[[1, pmax], [pmax, norm_elements_in_free_dim]],
                offset=0,
            ),
            dge_mode=nisa.dge_mode.swdge,
        )
    return norm_weights_sb


def _get_safe_s_block_interleave_degree(space_needed_per_block: int, sbm: SbufManager, max_degree: int = 2) -> int:
    """
    Choose how many S blocks may hold live SBUF at once, bounded by the space actually left.

    Mirrors `_get_safe_batch_interleave_degree` in core/attention/attention_tkg.py: ask the
    allocator for real free space instead of predicting it, and fall back to 1 when a second
    section does not fit, so the caller can never overflow SBUF.

    Separate knob from `s_multi_buffer_degree`, which sets how many 128-row S tiles are in
    flight inside ONE block and is capped by PSUM rather than SBUF:
    MAX_PSUM_TILING_GROUPS = NUM_HW_PSUM_BANKS // num_512_tiles_per_I, so I = 1280 needs
    ceil(1280/512) = 3 banks per tile and 8 // 3 = 2. Rotation ACROSS blocks escapes that cap,
    because `qkv_MM_output_psum` is re-allocated at fixed bank addresses on every block, so
    only SBUF has to grow.
    """
    if sbm.is_auto_alloc():
        # Addresses are compiler-assigned here, so the interleave hint is ignored anyway.
        return 1
    if space_needed_per_block <= 0:
        return 1
    # Section 0 is space the loop would have consumed regardless; each extra section is new space.
    return max(1, min(max_degree, sbm.get_free_space() // space_needed_per_block))


def _multi_buffering_degree_for_seqlen(
    cfg: QKV_CTE_Config, dims: QKV_CTE_Dims, sbm: SbufManager, qkv_in_scale: Optional[nl.NkiTensor] = None,
    static_per_group: bool = False,
) -> Tuple[int, int, int, int]:
    """
    Compute maximum multi-buffering degree that we can use for SEQLEN without over-flowing SBUF or PSUM space.

    WARNING: This is not independently useful function, its correctness is based on the tensor allocation that comes after it.
    This is a 'lookahead' function.
    NOTE: If any additional tensors are added in the kernel, this function needs to be updated.

    Goal is to find the MAX "multi_buffer_degree" such that:
    (multi_buffer_degree * X) + Y < sbuf_space (per_partition), where
    X = sbuf_space_taken_by_tensors_about_to_be_multi_buffered (per_partition)
    Y = sbuf_space_taken_by_live_non_buffered_tensors (per_partition)

    Note: cfg.total_available_sbuf_space_to_this_kernel gives SBUF space PER_PARTITION.

    Assumes:
        * Weight prefetching decision is made after we choose multi-buffering degree.
        * For SBUF space calculations, we take into account the space taken by non-prefeched weights.
        * All globally allocated tensors have already been allocated, so that we can use sbm.get_free_space().
            Note: Still need to do look-ahead calculation for the tensors after call to this function is made.

    Returns: multi_buffer_degree, projected_total_sbuf_space_taken (including all tensors),
             effective_num_weight_buffers (what the non-prefetched weight allocation must use).
    """

    # Cannot multi-buffer more than dims.S_shard / nl.tile_size.pmax, e.g. if S_shard=256, best we can do is 2.
    # _s_degree_wanted picks the depth that minimizes weight re-streaming (one per S block); SBUF and
    # PSUM clamps below still have the final say.
    s_multi_buffer_degree = 1
    s_multi_buffer_degree = _s_degree_wanted(dims)

    # ------------------- Make sure multi-buffering does not cause SBUF overflow --------------------#

    # ------------------------ SBUF Space Taken by Non Buffered Tensors ----------------------------#
    #     This is the space that will be consumed by tensors we will not multi-buffer
    #     This calculation assumes we are not pre-fetching weights (this can be decided after buffering)
    #     These same constants are used in the allocation of weight tensor.

    # Sum up sizes of: # zero_bias_sb, norm_eps_sb, bias_sb, gamma_weights_sb, l
    #   layer_norm_bias_sb, act_reduce_sum, bn_stats_result, and weights_sb (non-prefetched)
    sbuf_tile_space_non_buffered = 0
    # zero_bias_sb, norm_eps_sb, bias_sb, gamma_weights_sb, layer_norm_bias_sb, act_reduce_sum, bn_stats_result.
    sbuf_tile_space_non_buffered += 1 * sizeinbytes(cfg.compute_mm_dtype)  # zero_bias_sb (nl.tile_size.pmax, 1)
    if not _scalar_activation_bias_supported():
        sbuf_tile_space_non_buffered += 1 * sizeinbytes(cfg.compute_mm_dtype)  # norm_eps_sb (nl.tile_size.pmax, 1)
    if cfg.add_bias:
        sbuf_tile_space_non_buffered += dims.I * sizeinbytes(
            cfg.compute_mm_dtype
        )  # bias_sb (nl.tile_size.pmax, dims.I)
    if cfg.fused_norm_type == NormType.RMS_NORM or cfg.fused_norm_type == NormType.LAYER_NORM:
        # gamma_weights_sb (nl.tile_size.pmax, num_128_tiles_per_H)
        sbuf_tile_space_non_buffered += dims.num_128_tiles_per_H * sizeinbytes(cfg.act_dtype)
        if cfg.add_layer_norm_bias:
            # layer_norm_bias_sb (nl.tile_size.pmax, num_128_tiles_per_H)
            sbuf_tile_space_non_buffered += dims.num_128_tiles_per_H * sizeinbytes(cfg.act_dtype)
    if cfg.input_channel_scale_present:
        # input_channel_scale_sb (nl.tile_size.pmax, num_128_tiles_per_H), allocated once
        # like gamma_norm_weights_sb (not multi-buffered).
        sbuf_tile_space_non_buffered += dims.num_128_tiles_per_H * sizeinbytes(cfg.act_dtype)
    if cfg.sbuf_dma_transpose:
        # xpose_dst_sb: NUM_XPOSE_SBUF_BUFS x [pmax, H], allocated once outside the S loops
        # (the SBUF stand-in for the PSUM transpose banks; each buffer spans all of H so one
        # descriptor flips a whole row).
        sbuf_tile_space_non_buffered += NUM_XPOSE_SBUF_BUFS * dims.H * sizeinbytes(cfg.compute_mm_dtype)

    # act_reduce_sum and bn_stats_result_sb appear in the loop.
    # sbuf_tile_space_non_buffered = nl.tile_size.total_available_sbuf_size - sbm.get_free_space() # space taken so far.
    if cfg.fused_norm_type == NormType.RMS_NORM or cfg.fused_norm_type == NormType.RMS_NORM_SKIP_GAMMA:
        sbuf_tile_space_non_buffered += 1 * sizeinbytes(cfg.act_dtype)  # act_reduce_sum (nl.tile_size.pmax, 1)
    if cfg.fused_norm_type == NormType.LAYER_NORM:
        # bn_stats_result_sb (nl.tile_size.pmax, 6*NUM_512_BN_STATS_TILES_H)
        BN_STATS_FMAX = 512  # nl.tile_size.bn_stats_fmax  # 512
        NUM_512_BN_STATS_TILES_H = math.ceil(dims.H / BN_STATS_FMAX)
        sbuf_tile_space_non_buffered += 6 * NUM_512_BN_STATS_TILES_H * sizeinbytes(cfg.act_dtype)

    # Weight buffers only span the fused-column GROUP the projection handles per pass, not all of I.
    # Must match the allocation in the projection (both call _fused_col_group_512_tiles).
    _col_group_512_tiles = _fused_col_group_512_tiles(cfg, dims, static_per_group)
    _weight_buf_cols = min(dims.I, _col_group_512_tiles * nl.tile_size.psum_fmax)
    single_weight_buf_space = (
        _weight_buf_cols * math.ceil(dims.WEIGHT_LOAD_BLOCK_SIZE_PER_H_DEFAULT / 128)
    ) * sizeinbytes(cfg.compute_mm_dtype)
    # Buffers past the number of weight-load iterations are never indexed, so with small H (e.g. H=1280,
    # block=1024 -> 2 loads) the extras are dead space. Budget for what will actually be allocated.
    effective_num_weight_buffers = min(
        dims.NUM_WEIGHT_BUFFERS_DEFAULT, math.ceil(dims.H / dims.WEIGHT_LOAD_BLOCK_SIZE_PER_H_DEFAULT)
    )

    # QK-norm: gamma weights [pmax, d_head] broadcast + scratch [pmax, 1]
    _has_qk_norm = cfg.qk_norm_pre_rope is not None or cfg.qk_norm_post_rope is not None
    if _has_qk_norm:
        sbuf_tile_space_non_buffered += 3 * sizeinbytes(nl.float32)  # norm_scratch_sb [pmax, 1] × 3 (triple-buffered)
        sbuf_tile_space_non_buffered += 1 * sizeinbytes(nl.float32)  # norm_zero_bias_sb [pmax, 1]
        if cfg.qk_norm_pre_rope is not None:
            if not _scalar_activation_bias_supported():
                sbuf_tile_space_non_buffered += 1 * sizeinbytes(nl.float32)  # qk_norm_pre_rope_eps_sb [pmax, 1]
            if cfg.qk_norm_pre_rope.q_gamma_norm_weights is not None:
                sbuf_tile_space_non_buffered += dims.d_head * sizeinbytes(cfg.compute_mm_dtype)
            if cfg.qk_norm_pre_rope.k_gamma_norm_weights is not None:
                sbuf_tile_space_non_buffered += dims.d_head * sizeinbytes(cfg.compute_mm_dtype)
        if cfg.qk_norm_post_rope is not None:
            if not _scalar_activation_bias_supported():
                sbuf_tile_space_non_buffered += 1 * sizeinbytes(nl.float32)  # qk_norm_post_rope_eps_sb [pmax, 1]
            if cfg.qk_norm_post_rope.q_gamma_norm_weights is not None:
                sbuf_tile_space_non_buffered += dims.d_head * sizeinbytes(cfg.compute_mm_dtype)
            if cfg.qk_norm_post_rope.k_gamma_norm_weights is not None:
                sbuf_tile_space_non_buffered += dims.d_head * sizeinbytes(cfg.compute_mm_dtype)

    # --------------------SBUF Space Taken By Tensors We Will be Multi-Buffering ---------------------#

    sbuf_tile_space_pre_buffering = _get_sbuf_space_taken_by_tensors_about_to_be_multi_buffered(
        cfg=cfg, dims=dims, sbm=sbm, qkv_in_scale=qkv_in_scale
    )

    # ------------------------------- Size The Weight Buffers --------------------------------------#
    #     Weight buffers are pure prefetch depth: they are indexed `i_weight_load % num_weight_buffers`,
    #     so any count >= 1 is functionally correct and fewer buffers only costs load/compute overlap.
    #     Spend on them only what is left after every other tensor, keeping room for at least one
    #     multi-buffered unit. At large H the default 4 buffers can otherwise claim the whole SBUF
    #     budget and starve multi-buffering down to degree 0.
    effective_num_weight_buffers = 1
    for candidate in range(dims.NUM_WEIGHT_BUFFERS_DEFAULT, 0, -1):
        if (
            sbuf_tile_space_non_buffered + candidate * single_weight_buf_space + sbuf_tile_space_pre_buffering
            <= cfg.total_available_sbuf_space_to_this_kernel
        ):
            effective_num_weight_buffers = candidate
            break
    sbuf_tile_space_non_buffered += effective_num_weight_buffers * single_weight_buf_space
    kernel_assert(
        sbuf_tile_space_non_buffered + sbuf_tile_space_pre_buffering <= cfg.total_available_sbuf_space_to_this_kernel,
        f"SBUF budget exceeded even with a single weight buffer: "
        f"sbuf_tile_space_non_buffered={sbuf_tile_space_non_buffered}, "
        f"sbuf_tile_space_pre_buffering={sbuf_tile_space_pre_buffering}, "
        f"available={cfg.total_available_sbuf_space_to_this_kernel}",
    )

    # Note: cfg.total_available_sbuf_space_to_this_kernel is total_available_sbuf_space PER PARTITION.
    max_s_buffer_without_exceeding_sbuf = (
        cfg.total_available_sbuf_space_to_this_kernel - sbuf_tile_space_non_buffered
    ) // sbuf_tile_space_pre_buffering
    # Floor at 1: degree 0 yields S_BLOCK_SIZE=0 and open_scope(interleave_degree=0), which silently
    # aliases buffers instead of failing. The weight sizing above guarantees degree 1 fits.
    s_multi_buffer_degree = min(s_multi_buffer_degree, max(1, max_s_buffer_without_exceeding_sbuf))

    # Step (3) Ensure multi-buffering does not exceed number of PSUM banks.
    # The projection needs one bank per (S tile in flight x 512-wide fused-column tile IN THE CURRENT
    # PASS), so the cap is set by the column GROUP size, not by all of I. Splitting I into groups is
    # what lets a wide-I shape keep any S depth at all (see _fused_col_group_512_tiles).
    MAX_PSUM_TILING_GROUPS = NUM_HW_PSUM_BANKS // _col_group_512_tiles
    s_multi_buffer_degree = min(s_multi_buffer_degree, MAX_PSUM_TILING_GROUPS)

    # For fp8_packed, round down to even degree so tiles pair cleanly for the
    # two-tile transpose optimization (full 128-partition transpose 2 and DMA).
    if cfg.fp8_packed:
        s_multi_buffer_degree = max(2 * (s_multi_buffer_degree // 2), 1)

    projected_sbuf_taken_space = s_multi_buffer_degree * sbuf_tile_space_pre_buffering + sbuf_tile_space_non_buffered
    # sbuf_tile_space_pre_buffering is also returned so the caller can size the S-block interleave
    # degree from the same lookahead this function already trusts, instead of re-deriving it.
    return (
        s_multi_buffer_degree,
        projected_sbuf_taken_space,
        effective_num_weight_buffers,
        sbuf_tile_space_pre_buffering,
    )


def _get_sbuf_space_taken_by_tensors_about_to_be_multi_buffered(
    cfg: QKV_CTE_Config,
    dims: QKV_CTE_Dims,
    sbm: SbufManager,
    is_fp8_dma_xpose: bool = False,
    qkv_in_scale: Optional[nl.NkiTensor] = None,
) -> int:
    """
    Compute the total SBUF space taken (per partition) by simultaneously live tensors that will be multi-buffered in the kernel.

    WARNING: This is not independently useful function, its correctness is based on the tensor allocation that comes after it.
    This is a 'lookahead' function.
    NOTE: If any additional tensors are added in the kernel, this function needs to be updated.

    Current tensors inside a loop that will get buffered are:
    'input_sb', 'output_sb'                                      (unless FP8 DMA transpose: no input_sb)
    'square_sum_sb',                                             (if cfg.fused_norm_type.RMS_NORM or cfg.fused_norm_type.RMS_NORM_GAMMA)
    'bn_aggr_result_sb'                                          (if cfg.fused_norm_type.LAYER_NORM)
    """

    pre_buffer_tile_space_per_partition = 0

    if cfg.quantization_config.quantization_type == QuantizationType.STATIC:
        # 'input_sb  [nl.tile_size.pmax, H]' + 'input_quantized_sb [nl.tile_size.pmax, H]'
        pre_buffer_tile_space_per_partition += dims.H * sizeinbytes(cfg.input_dtype)
        pre_buffer_tile_space_per_partition += dims.H * sizeinbytes(cfg.quantization_config.quant_dtype)

        # 'in_scale_tile' + 'w_scale_tile'
        pre_buffer_tile_space_per_partition += 3 * sizeinbytes(cfg.quantization_config.qkv_w_scale.dtype) + sizeinbytes(
            qkv_in_scale.dtype
        )
    else:
        # 'input_sb  [nl.tile_size.pmax, H]' — not allocated on FP8 DMA transpose path
        if not is_fp8_dma_xpose:
            pre_buffer_tile_space_per_partition += dims.H * sizeinbytes(cfg.compute_mm_dtype)

    # 'output_sb [nl.tile_size.pmax, I]' -- fp32 when the caller opted into an fp32 output tile.
    _output_tile_dtype = nl.float32 if cfg.fp32_output_tile else cfg.compute_mm_dtype
    pre_buffer_tile_space_per_partition += dims.I * sizeinbytes(_output_tile_dtype)

    if cfg.fused_norm_type == NormType.RMS_NORM or cfg.fused_norm_type == NormType.RMS_NORM_SKIP_GAMMA:
        pre_buffer_tile_space_per_partition += 1 * sizeinbytes(cfg.act_dtype)  # 'square_sum_sb [nl.tile_size.pmax, 1]'

    if cfg.fused_norm_type == NormType.LAYER_NORM:
        NUM_AGGR_STATS = 2
        # 'bn_aggr_result_sb [nl.tile_size.pmax, NUM_AGGR_STATS]'
        pre_buffer_tile_space_per_partition += NUM_AGGR_STATS * sizeinbytes(cfg.act_dtype)

    if cfg.fused_rope:
        # The fused RoPE path is not in this copy. See nkilib_ltx2/__init__.py.
        kernel_assert(
            False,
            "[QKV CTE Kernel] This copy of qkv_cte has no fused RoPE path, but fused_rope is True. "
            "The LTX-2 kernels apply RoPE after qkv_cte. Set fused_rope to False.",
        )

    # Optional sum-of-squares outputs: each requested one allocates a [pmax, q_dim/kv_dim] fp32 squaring
    # scratch plus a [pmax, 1] reduction buffer inside the multi-buffered scope. Skipped on the KV-cache
    # path, matching the guard on the compute block itself.
    if not cfg.use_kv_cache:
        _SQ_REDUCED_FDIM = 1  # [pmax, 1] reduction result, stored as fp32
        if cfg.q_squared_sum_present:
            pre_buffer_tile_space_per_partition += (dims.q_dim + _SQ_REDUCED_FDIM) * sizeinbytes(nl.float32)
        if cfg.k_squared_sum_present:
            pre_buffer_tile_space_per_partition += (dims.kv_dim + _SQ_REDUCED_FDIM) * sizeinbytes(nl.float32)
        if cfg.v_squared_sum_present:
            pre_buffer_tile_space_per_partition += (dims.kv_dim + _SQ_REDUCED_FDIM) * sizeinbytes(nl.float32)

    return pre_buffer_tile_space_per_partition


def _s_degree_wanted(dims: QKV_CTE_Dims) -> int:
    """
    S multi-buffering degree to aim for, in S tiles of nl.tile_size.pmax rows.

    The weight is re-streamed from HBM once per S BLOCK, and a block holds ``degree`` S tiles, so a
    degree that does not divide the shard leaves a partial trailing block that pays a FULL extra
    weight stream. At S_shard=768 (6 tiles) the MAX_S_MULTI_BUFFER_DEGREE=5 cap gives blocks of 5+1
    -- two streams for six tiles' worth of work, i.e. 2x the weight traffic of a single 6-tile block. Covering
    the whole shard in one block is strictly better, so allow the degree to reach the tile count when
    doing so removes a stream; otherwise fall back to the largest divisor at or below the cap, and
    only then to the cap itself.
    Callers still clamp this by SBUF space and PSUM banks -- this only sets the target.
    """
    s_tiles_available = math.ceil(dims.S_shard / nl.tile_size.pmax)
    if s_tiles_available <= dims.MAX_S_MULTI_BUFFER_DEGREE:
        return s_tiles_available
    # One block for the whole shard: the fewest possible weight streams (one per column pass).
    if s_tiles_available <= NUM_HW_PSUM_BANKS:
        return s_tiles_available
    # Shard too deep for a single block; pick the largest degree at or below the cap that divides it
    # evenly, so no block is partial and no stream is spent on a fractional block.
    for degree in range(dims.MAX_S_MULTI_BUFFER_DEGREE, 1, -1):
        if s_tiles_available % degree == 0:
            return degree
    return dims.MAX_S_MULTI_BUFFER_DEGREE


def _fused_col_group_512_tiles(cfg: QKV_CTE_Config, dims: QKV_CTE_Dims, static_per_group: bool = False) -> int:
    """
    Number of 512-wide fused-column (I) tiles the projection handles per pass.

    The projection accumulates each 512-wide column tile of I into its OWN PSUM bank, for every
    S tile in flight: banks = num_512_tiles_per_I * num_S_tiles_in_block. With only
    NUM_HW_PSUM_BANKS=8 banks, a wide I caps the S multi-buffering degree at
    ``8 // num_512_tiles_per_I`` -- and at I=3072 that is ``8 // 6 == 1``. Degree 1 means
    S_BLOCK_SIZE=128, so the ENTIRE fused weight is re-streamed from HBM once per 128-row
    block: a shard of N blocks reads the whole weight N times instead of once, which adds
    HBM traffic and DMA time in proportion.

    Splitting I into groups of ``g`` 512-tiles fixes both halves of that:
      * PSUM per S tile drops to ``g``, so the degree cap rises to ``8 // g`` and the whole shard
        can sit in ONE S block -> the weight streams once per pass.
      * Each weight buffer narrows from [.., I] to [.., g*512], which is what makes the degree
        actually reachable in SBUF (at I=3072 the 4 full-width buffers alone are 92% of the
        per-partition budget).
    The cost is that the input tile is re-read from SBUF once per column group; input is already
    resident in SBUF (not HBM), so this trades a cheap SBUF re-read for a large HBM re-stream.
    The loop order is column group OUTER, S tile INNER, so each column group's weight slice is
    loaded once per S block.

    Returns num_512_tiles_per_I (a single whole-I pass) when grouping cannot help or is
    unsafe.
    """
    num_512_tiles_per_I = dims.num_512_tiles_per_I

    # Only the plain and STATIC fp8 PSUM->SBUF evictions can split by column. STATIC needs one weight
    # scale per 512-column group; QKV_CTE_STATIC_GROUPED=1 also allows [1, 3] scales, but the grouped
    # eviction then applies scale column 0 to all of I. The per-head (RoPE / QK-norm), KV-cache and
    # other quantized evictions would need their own column-range plumbing, so they keep one whole-I pass.
    _splittable_eviction = (
        not cfg.fused_rope
        and cfg.qk_norm_pre_rope is None
        and cfg.qk_norm_post_rope is None
        and not cfg.use_kv_cache
        and (cfg.quantization_config.quantization_type == QuantizationType.NONE
             or ((_QKV_STATIC_GROUPED or static_per_group)
                 and cfg.quantization_config.quantization_type == QuantizationType.STATIC))
    )
    if not _splittable_eviction:
        return num_512_tiles_per_I

    # Only worth splitting when a whole-I pass would actually cap the degree below what S offers.
    # (num_512_tiles_per_I <= 4 already leaves >=2 banks of S depth at I<=2048.)
    degree_wanted = _s_degree_wanted(dims)
    if num_512_tiles_per_I * degree_wanted <= NUM_HW_PSUM_BANKS:
        return num_512_tiles_per_I  # whole-I pass already fits the wanted depth; nothing to gain.

    # Pick the WIDEST group that still lets every wanted S tile hold a bank, so we do as few
    # column passes (and as few input SBUF re-reads) as possible.
    group = max(1, NUM_HW_PSUM_BANKS // degree_wanted)
    return min(group, num_512_tiles_per_I)


def _use_weight_prefetch(
    projected_sbuf_taken_space_after_multi_buffer: int,
    cfg: QKV_CTE_Config,
    dims: QKV_CTE_Dims,
    sbm: SbufManager,
    effective_num_weight_buffers: int,
) -> bool:
    """
    Returns True if we can afford weight prefetching, given projected space requirements post multi-buffering.
    """
    # This is how much space we need to prefetch weights, and keep them on SBUF through the entire kernel.
    weights_NEW_space_needed = (dims.I * dims.num_128_tiles_per_H) * sizeinbytes(cfg.compute_mm_dtype)
    # Subtract the weights_OLD_space (non-prefetched), which was taken into account by multi-buffering space
    # calculation.
    weights_OLD_space_taken = (
        effective_num_weight_buffers
        * (dims.I * math.ceil(dims.WEIGHT_LOAD_BLOCK_SIZE_PER_H_DEFAULT / nl.tile_size.pmax))
        * sizeinbytes(cfg.compute_mm_dtype)
    )
    # Note: In auto-allocation mode, sbuf space calculations do not make sense, but they do not break kernel correctness.
    can_weight_prefetch = (
        projected_sbuf_taken_space_after_multi_buffer - weights_OLD_space_taken
    ) + weights_NEW_space_needed < cfg.total_available_sbuf_space_to_this_kernel

    # Prefetch loads the ENTIRE weight matrix upfront, THEN computes (serial). That upfront DMA is only
    # hidden when there are enough S-tiles (S_shard/128) of matmul work to overlap it with. For SMALL
    # S_shard it can't be hidden -> the matmuls stall on the weight DMA, while the interleaved
    # multi-buffer path (which loads a weight block -> computes -> loads next) overlaps the two
    # and gives the same result.
    #
    # A large fused width I is NOT a reason to prefetch: a larger I means MORE weight to load
    # upfront, which makes the small-S stall worse, not better. So prefetch is gated on S_shard
    # alone (the documented-safe threshold) and runs only when S_shard is large enough to
    # amortize the upfront load.
    weight_prefetch_heuristic = dims.S_shard >= 1024
    return can_weight_prefetch and weight_prefetch_heuristic


def _apply_rms_normalization(
    input_row_sb: nl.NkiTensor,
    square_sum_row_sb: nl.NkiTensor,
    zero_bias: nl.NkiTensor,
    norm_eps: nl.NkiTensor,
    s_tile_sz: int,
    cfg: QKV_CTE_Config,
    dims: QKV_CTE_Dims,
    sbm: SbufManager,
    norm_eps_value: float = 1e-6,
) -> None:
    """
    Apply RMS normalization to input tile in-place (no gamma weights applied yet).
    Multiply input_row_sb by 1 / RMS(x) =  1 / sqrt(eps + (1 / hidden_actual) * (x1^2 + x2^2 + ... + xn^2)).
    Src tensors: input_row_sb (+ norm_eps) [s_tile_sz, dims.H]
                 square_sum_row_sb         [s_tile_sz, dims.H] , temporary buffer pre-allocated.
    Dst tensors: input_row_sb (+ norm_eps) [s_tile_sz, dims.H] (multiplied by 1/RMS(x) ).
    """

    # NOTE: "act" tensor is not used, we only use reduce_res=square_sum from activation_reduce output, but NKI ISA requires dst tensor.
    # nisa.activation_reduce(...) requires src and dst APs shapes to be of equal size, but (input_sb[i_tile_S] has shape [128, H]).
    # To get around this, we broadcast the [pmax, 1] dst over H with a 0-stride view (dst[..].broadcast(dim=1, size=H)).
    # Keeping "act" shape as [pmax, H] would waste valuable SBUF space and potentally limit multi-buffering and weight-prefetching.

    # Temporary tensor allocation
    act_reduce_sbm = sbm.alloc_stack((nl.tile_size.pmax, 1), dtype=cfg.act_dtype, buffer=nl.sbuf)

    # Sum of squares: x1^2 + x2^2 + ... + xn^2 ( sum of squares of the input row ).
    nisa.activation_reduce(
        dst=act_reduce_sbm[0:s_tile_sz, 0:1].broadcast(dim=1, size=dims.H),
        op=nl.square,
        data=input_row_sb[0:s_tile_sz, 0 : dims.H],
        reduce_op=nl.add,
        reduce_res=square_sum_row_sb[0:s_tile_sz, 0:1],
        bias=zero_bias[0:s_tile_sz, 0:1],
    )

    # Reciprocal square root: 1 / RMS(x) =  1 / sqrt(eps + (1 / hidden_actual) * (x1^2 + x2^2 + ... + xn^2)).
    #
    # PROLOGUE FAST-START: keep this rsqrt OFF the Scalar (Act) engine. The square-sum above is a
    # Scalar op, and with several S-tiles in a block the scheduler batches ALL tiles' square-sums
    # back-to-back on the Scalar engine, so a Scalar rsqrt for tile-0 is engine-serialized BEHIND
    # the later tiles' square-sums -- delaying tile-0's norm -> transpose -> gamma -> first-matmul
    # critical path by the length of one extra square-sum.
    # Instead compute (sumsq/H + eps) as one fused Vector tensor_scalar, then take rsqrt on the
    # GpSimd engine (the only engine tensor_scalar's rsqrt runs on); both engines are idle in the
    # prologue, so tile-0's rsqrt fires as soon as its square-sum lands rather than waiting for the
    # Scalar queue to drain. fp32 math throughout; within the kernel's bf16 (rtol=2e-2) tolerance.
    nisa.tensor_scalar(
        dst=square_sum_row_sb[0:s_tile_sz, 0:1],
        data=square_sum_row_sb[0:s_tile_sz, 0:1],
        op0=nl.multiply,
        operand0=float(1.0 / dims.H_actual),
        op1=nl.add,
        operand1=float(norm_eps_value),
        engine=nisa.vector_engine,
    )
    nisa.tensor_scalar(
        dst=square_sum_row_sb[0:s_tile_sz, 0:1],
        data=square_sum_row_sb[0:s_tile_sz, 0:1],
        op0=nl.rsqrt,
        operand0=0.0,
        engine=nisa.gpsimd_engine,
    )

    # Apply normalization: Multiply input_sb by 1 / RMS(x).
    nisa.tensor_scalar(
        dst=input_row_sb[0:s_tile_sz, :],
        data=input_row_sb[0:s_tile_sz, :],
        op0=nl.multiply,
        operand0=square_sum_row_sb[0:s_tile_sz, 0:1],
        engine=nisa.vector_engine,
    )
