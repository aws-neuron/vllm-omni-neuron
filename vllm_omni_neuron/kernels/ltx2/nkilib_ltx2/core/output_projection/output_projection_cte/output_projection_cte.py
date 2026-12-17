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

"""Output projection CTE kernel for context encoding scenarios with LNC sharding support.

This copy has no quantized path, no BNdS or BNSd attention layout and no head_gate. The LTX-2
output projection does not use these paths. A call that needs one of them fails in a
kernel_assert. See vllm_omni_neuron/kernels/ltx2/nkilib_ltx2/__init__.py.
"""

from typing import Optional

import nki
import nki.language as nl

from ...utils.common_types import DtypeMode, OProjAttentionLayout, QuantizationType
from ...utils.kernel_assert import kernel_assert
from ...utils.kernel_helpers import get_program_sharding_info
from .output_projection_cte_float import perform_float_projection
from .output_projection_cte_parameters import (
    build_quantization_config,
    build_tiling_config,
    resolve_attention_layout,
    unpack_attention_shape,
    validate_output_projection_inputs,
)

# pylint: disable=too-many-locals


@nki.jit
def output_projection_cte(
    attention: nl.NkiTensor,
    weight: nl.NkiTensor,
    bias: Optional[nl.NkiTensor] = None,
    quantization_type: QuantizationType = QuantizationType.NONE,
    input_scales: Optional[nl.NkiTensor] = None,
    weight_scales: Optional[nl.NkiTensor] = None,
    output_dtype: Optional[type] = None,
    dtype_mode: DtypeMode = DtypeMode.NON_OCP,
    out_gate: Optional[nl.ndarray] = None,
    compact_weight_scales: bool = False,
    attention_layout: Optional[OProjAttentionLayout] = None,
    out: Optional[nl.NkiTensor] = None,
    out_s_offset: int = 0,
    head_gate: Optional[nl.ndarray] = None,
) -> nl.NkiTensor:
    """
    Output projection kernel optimized for Context Encoding (CTE/Prefill) scenarios.

    Computes out = attention @ weight + bias, typically used to project output scores
    after attention blocks in transformer models. Optimized for large sequence lengths
    (S >= 512). Using this kernel with S < 512 may result in degraded performance.

    Dimensions:
        B: Batch size
        N: Number of heads
        S: Sequence length
        H: Hidden dimension size
        D: Head dimension size

    Args:
        attention (nl.NkiTensor): [B, S, N, D] (BSNd), Input tensor in HBM from attention block.
            This copy has no BNdS or BNSd path.
        weight (nl.NkiTensor): [N * D, H], Weight tensor in HBM.
        bias (Optional[nl.NkiTensor]): [1, H], Optional bias tensor in HBM.
        quantization_type (QuantizationType): Type of quantization. This copy has only the float
            path (NONE). Another type fails in a kernel_assert. With NONE, the kernel ignores
            input_scales, weight_scales, dtype_mode and compact_weight_scales.
        input_scales (Optional[nl.NkiTensor]): [128, 1], Input scale tensor for FP8 quantization.
        weight_scales (Optional[nl.NkiTensor]): [128, 1], Weight scale tensor for FP8 quantization.
        output_dtype (Optional[type]): Output data type. Defaults to attention.dtype for non-MX,
            or nl.bfloat16 for MX quantization. Can be set to nl.float16 for higher precision.
        dtype_mode (DtypeMode): Quantization dtype policy for STATIC/ROW
            attention and weight-tile allocation.
            - ``DtypeMode.NON_OCP`` (default): ``nl.float8_e4m3`` (max=240).
            - ``DtypeMode.OCP``: ``nl.float8_e4m3fn`` (max=448). TRN3 only.
            - ``DtypeMode.AUTO``: ``nl.float8_e4m3fn`` on TRN3, else ``nl.float8_e4m3``.
        compact_weight_scales (bool): When True (and quantization_type is MX),
            ``weight_scales`` is interpreted as the block-128 compact
            layout ``[N*D // 128, H // 128]`` uint8, with one scale per 128x128
            weight block. The kernel expands the compact scales to the hardware
            MX layout on-device. Defaults to False (block-32 dense layout).
        out_gate (Optional[nl.ndarray]): [1, H], Optional per-output-channel gate
            (e.g. an AdaLN output gate alpha). When provided, ``out = out_gate * (attention
            @ weight + bias)``, folded into the weight/bias tiles along the free (H) axis --
            a transpose-free scale applied once per h_block, avoiding a torch-level
            ``weight * out_gate`` that would rewrite the [N*D, H] weight to HBM each call.
            Float (non-quantized) path only.
        head_gate (Optional[nl.ndarray]): This copy has no head_gate path. A value other than
            None fails in a kernel_assert.
        attention_layout (Optional[OProjAttentionLayout]): Dimension order of ``attention``.
            This copy supports only ``OProjAttentionLayout.BSNd`` ([B, S, N, D]). The default
            None gives BNdS, so None, BNdS and BNSd fail in a kernel_assert. Every layout is 4D,
            so a tag that does not describe the tensor passed in permutes N, D, and S rather
            than failing; the caller owns getting this right.

        out (Optional[nl.NkiTensor]): [B, S_total, H], caller-allocated output. When
            given, results are written here instead of into a freshly allocated tensor,
            and the same tensor is returned. Lets a caller project several S chunks into
            one result without a stitching copy.
        out_s_offset (int): Row offset into ``out``'s S dimension for this call's chunk.
            Only meaningful together with ``out``. Float (non-quantized) path only.

    Returns:
        out (nl.NkiTensor): [B, S, H], Output tensor in HBM.

    Notes:
        - Product B * S must not exceed 131072.
        - Head dimension D > 128 is supported by folding D back into N (D must have a divisor that brings it to <= 128).
        - Hidden dimension H must not exceed 20705 (not fully tested beyond).
        - Number of heads N must not exceed 17 (not fully tested beyond).
        - Hidden dimension H must be divisible by LNC (1 or 2).

    Pseudocode:
        out = zeros([B, S, H])
        h_sharded = H // LNC
        for h_block in range(num_h_blocks):
            w_sbuf = load_weights(weight, h_block)
            bias_sbuf = load_bias(bias, h_block) if bias else None
            for b in range(B):
                for s_block in range(num_s_blocks):
                    attn_sbuf = load_attention(attention, b, s_block)
                    for s_subtile in range(s_subtiles):
                        for h_subtile in range(h_subtiles):
                            res_psum = zeros()
                            for n in range(N):
                                res_psum += attn_sbuf[n] @ w_sbuf[n]
                            out[b, s_block, h_block] = res_psum + bias_sbuf
        return out
    """
    attention_layout = resolve_attention_layout(attention_layout, quantization_type)
    b_size, n_size, d_size, s_size = unpack_attention_shape(attention, attention_layout)
    _, h_size = weight.shape

    _, n_prgs, prg_id = get_program_sharding_info()

    # Default to 1 program if not in SPMD context (e.g., simulation)
    if n_prgs == None:  # pragma: no cover - defensive: get_program_sharding_info returns (0,1,0), never None for n_prgs
        n_prgs = 1
        prg_id = 0

    # Validation
    validate_output_projection_inputs(
        b_size=b_size,
        n_size=n_size,
        d_size=d_size,
        s_size=s_size,
        h_size=h_size,
        n_prgs=n_prgs,
        attention_dtype=attention.dtype,
        weight_dtype=weight.dtype,
        quantization_type=quantization_type,
        input_scales=input_scales,
        weight_scales=weight_scales,
        compact_weight_scales=compact_weight_scales,
    )

    kernel_assert(
        out_gate == None or quantization_type == QuantizationType.NONE,
        "out_gate is only supported on the float (non-quantized) projection path.",
    )
    if out_gate != None:
        kernel_assert(
            len(out_gate.shape) == 2 and out_gate.shape[0] == 1 and out_gate.shape[1] == h_size,
            f"out_gate must have shape [1, H={h_size}], got {tuple(out_gate.shape)}.",
        )

    kernel_assert(
        head_gate == None or quantization_type == QuantizationType.NONE,
        "This copy of output_projection_cte has no head_gate path, but head_gate is set. "
        "Set head_gate to None.",
    )
    if head_gate != None:
        kernel_assert(
            len(head_gate.shape) == 3
            and head_gate.shape[0] == b_size
            and head_gate.shape[1] == n_size
            and head_gate.shape[2] == s_size,
            f"head_gate must have shape [B={b_size}, N={n_size}, S={s_size}], got {tuple(head_gate.shape)}.",
        )
        kernel_assert(
            attention_layout == OProjAttentionLayout.BNdS,
            "This copy of output_projection_cte has no head_gate path, but head_gate is set. "
            "LTX-2 applies the per-head gate before the output projection. "
            "Set head_gate to None.",
        )

    # Configuration
    quant_config = build_quantization_config(
        quantization_type=quantization_type,
        input_scales=input_scales,
        weight_scales=weight_scales,
        input_data_type=attention.dtype,
        weight_data_type=weight.dtype,
        dtype_mode=dtype_mode,
        compact_weight_scales=compact_weight_scales,
    )

    tiling_config = build_tiling_config(
        b_size=b_size,
        n_size=n_size,
        d_size=d_size,
        s_size=s_size,
        h_size=h_size,
        n_prgs=n_prgs,
        quant_config=quant_config,
        weight_dtype=weight.dtype,
    )

    # Execution
    if output_dtype != None:
        out_dtype = output_dtype
    elif quantization_type in (QuantizationType.MX, QuantizationType.ROW_MX):
        out_dtype = nl.bfloat16
    else:
        out_dtype = attention.dtype
    if out is None:
        kernel_assert(out_s_offset == 0, "out_s_offset requires a caller-supplied out")
        out = nl.ndarray((b_size, s_size, h_size), dtype=out_dtype, buffer=nl.shared_hbm)
    else:
        kernel_assert(
            quantization_type == QuantizationType.NONE,
            "caller-supplied out is only wired up for the float path",
        )
        out_b, out_s, out_h = out.shape
        kernel_assert(out_b == b_size, "out batch must match attention batch")
        kernel_assert(out_h == h_size, "out hidden must match weight hidden")
        kernel_assert(
            out_s_offset >= 0 and out_s_offset + s_size <= out_s,
            "out_s_offset + S must fit inside out's S dimension",
        )

    if quant_config.is_enabled and quantization_type == QuantizationType.STATIC:
        kernel_assert(
            False,
            "This copy of output_projection_cte has no quantized path, but quantization_type is STATIC. "
            "The LTX-2 output projection uses only the float path. Set quantization_type to NONE.",
        )
    elif quant_config.is_enabled and quantization_type == QuantizationType.STATIC_MX:
        kernel_assert(
            False,
            "This copy of output_projection_cte has no quantized path, but quantization_type is STATIC_MX. "
            "The LTX-2 output projection uses only the float path. Set quantization_type to NONE.",
        )
    elif quant_config.is_enabled and quantization_type == QuantizationType.ROW_MX:
        kernel_assert(
            False,
            "This copy of output_projection_cte has no quantized path, but quantization_type is ROW_MX. "
            "The LTX-2 output projection uses only the float path. Set quantization_type to NONE.",
        )
    elif quant_config.is_enabled and quantization_type == QuantizationType.MX:
        kernel_assert(
            False,
            "This copy of output_projection_cte has no quantized path, but quantization_type is MX. "
            "The LTX-2 output projection uses only the float path. Set quantization_type to NONE.",
        )
    elif quant_config.is_enabled and quantization_type == QuantizationType.ROW:
        kernel_assert(
            False,
            "This copy of output_projection_cte has no quantized path, but quantization_type is ROW. "
            "The LTX-2 output projection uses only the float path. Set quantization_type to NONE.",
        )
    else:
        perform_float_projection(
            attention_hbm=attention,
            weight_hbm=weight,
            bias_hbm=bias,
            out_hbm=out,
            cfg=tiling_config,
            prg_id=prg_id,
            attention_layout=attention_layout,
            out_s_offset=out_s_offset,
            out_gate_hbm=out_gate,
            head_gate_hbm=head_gate,
        )

    return out
