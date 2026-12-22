# SPDX-License-Identifier: Apache-2.0
"""MiniMaxH3Transformer3DModel (diffusers 0.40.0) for Neuron — follows the Wan port.

Raw ``nn.Parameter`` with the shared TP weight loaders, as in ``wan2_2_transformer.py``.
Replicated modules (RoPE, timestep embedding, the output AdaLN) are the diffusers ones.

Neuron changes from upstream:
  * TP: the fused Q/K/V and both SwiGLU halves are column-sharded; the o-projection and the
    FFN down projection are row-sharded and all-reduced. Each block's AdaLN projection is
    column-sharded over every rank, not only TP: it depends on ``temb`` alone.
  * CP: the block stack, ``norm_out`` and the output heads run on each rank's slice of the
    packed sequence; only the heads' outputs are gathered back. The text refiner runs before
    the split, on the full text sequence. A sequence CP x LNC does not divide is padded at the
    end, and the pad rows are excluded as keys.
  * SP (``tp_sequence_parallel``): each TP rank further keeps 1/TP of its CP slice through
    the norms, modulation and residuals; attention and the FFN all-gather their input rows
    and reduce-scatter their output instead of all-reducing it.
  * Upstream scatters every modality into a zeroed full-length packed sequence
    (``index_copy``). Each rank instead gathers only the rows it keeps from the modality
    inputs, and projects just those. The rows' positions are offset by the stamped rank
    tensors, so every rank traces one graph.
  * ``block_modulations`` computes the 50 blocks' AdaLN projections with one all-gather, as
    its own graph, and ``forward`` takes one tensor per block. In the DiT graph the gather
    interleaves with the SP collectives and corrupts the result (NaN, no error); sliced there
    from one tensor, each block gets its own offsets and the stack is no longer compiled
    once (768p NEFF 38 to 409 MB, which no longer fits next to the VAE).
  * Kernels: self-attention and the o-projection run the shared ``cp_attention`` NKI
    kernels (const-max ring under CP), the FFN the nkilib MLP via ``NF.mlp``. Under SP, the
    vendored FGCC kernels hide the all-gather behind the Q/K/V and FFN gate/up matmuls and
    the reduce-scatter behind the o- and down projections. Blocks
    whose QK-norm gains break the ring kernel's bound attend over gathered K/V instead.
    Each block's two norms and their modulation run the AdaLN NKI kernel
    (``adaln_modulate``) with one modulation row per token, the attention's gated residual
    add fused into norm2. Under SP both gated residual adds — norm2's modulation with the
    first — instead ride the epilogue of the reduce-scatter that ends their sub-layer
    (``AdaLNEpilogue``), so neither waits for the whole scattered result.
  * Both gated residual adds accumulate in FP32 and round once to BF16; upstream adds in BF16.
  * ``rope.inv_freq`` is kept fp32 with the ``_keep_in_fp32_modules`` parameters.
  * ``rope_by_matmul`` (opt-in): the partial rotate-half RoPE as ``x * cos' + (x @ R) * sin'``,
    bit-exact, instead of strided slices and concatenations. TP=4 / CP=1 only (slower at TP8 x CP8).
"""

import copy
import logging
import math
from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import vllm_neuron.functional as NF
from diffusers.models.embeddings import TimestepEmbedding, Timesteps
from diffusers.models.transformers.transformer_minimax_h3 import (
    MINIMAX_H3_MODALITY_NUM,
    MiniMaxH3AdaLayerNormOut,
    MiniMaxH3RotaryPosEmbed,
    _apply_rotary_emb,
)
from diffusers.models.transformers.transformer_minimax_h3 import (
    MiniMaxH3Transformer3DModel as DiffusersMiniMaxH3Transformer3DModel,
)
from diffusers.modular_pipelines.minimax_h3.modular_pipeline import MINIMAX_H3_AUDIO_TAG
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.distributed.parallel_state import get_tp_group
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.weight_loader import (
    fused_qkv_weight_loader,
    get_weight_loader,
    set_weight_loader,
    with_rank_override,
)

from vllm_omni_neuron.diffusion.attention.cp_attention import (
    cp_self_attention,
    nki_attend,
    o_proj,
)
from vllm_omni_neuron.diffusion.device import can_run_kernel
from vllm_omni_neuron.diffusion.distributed.parallel_state import (
    get_cp_group,
    get_cp_replica_groups,
    get_tp_replica_groups,
    register_replica_groups,
)
from vllm_omni_neuron.diffusion.distributed.sequence_parallel import (
    sp_entry,
    sp_exit,
    sp_padded_len,
)
from vllm_omni_neuron.diffusion.distributed.tp_loaders import (
    cast_weight_loader,
    col_bias_loader,
    col_weight_loader,
    row_weight_loader,
)
from vllm_omni_neuron.diffusion.quantization.adaln_kernels import adaln_modulate
from vllm_omni_neuron.kernels.kernel_choice import device_reason, record_kernel_choice
from vllm_omni_neuron.lite_compat import get_platform_target, wrap_nki_kernel

logger = logging.getLogger(__name__)

# Max ``sqrt(head_dim) * max|g_q| * max|g_k|`` the ring kernel's const-max tolerates; H3 blocks
# 45, 48 and 49 (1100+ nats) exceed it and attend over gathered K/V.
_RING_MAX_SCORE_NATS = 255.0

# NF.qkv_proj's NKI kernel exceeds the SBUF budget past this fused QKV width.
_NF_QKV_MAX_WIDTH = 2048

_FP32_MODULES = frozenset(DiffusersMiniMaxH3Transformer3DModel._keep_in_fp32_modules)


def _load_adaln_kernel():
    """MiniMax-H3's vendored ``adaln_quant`` module, for ``adaln_modulate``.

    The bridge calls this on its kernel path only, so the import stays lazy.
    """
    from vllm_omni_neuron.kernels.minimax_h3.nkilib.experimental.norm import adaln_quant

    return adaln_quant


def _load_ring_kernel():
    """MiniMax-H3's vendored ``ring_attention_const_max_fwd`` module, for ``cp_self_attention``.

    The bridge calls this on its ring path only, so the import stays lazy.
    """
    from vllm_omni_neuron.kernels.minimax_h3.nkilib.experimental.attention import (
        ring_attention_const_max_fwd,
    )

    return ring_attention_const_max_fwd


def _load_qkv_kernel():
    """MiniMax-H3's vendored ``qkv_shim`` module, for ``row_mx_qkv_proj`` (the FP8 linears)."""
    from vllm_omni_neuron.kernels.minimax_h3 import qkv_shim

    return qkv_shim


class AdaLNEpilogue(NamedTuple):
    """The AdaLN that follows a row-sharded projection, for the reduce-scatter to run on each chunk
    of rows it receives: ``Norm(residual + gate * scattered) * mul + add``.

    ``mul`` / ``add`` / ``gate`` are one row per token, or with ``row_indices`` (one table row per
    token) tables the kernel gathers from; without ``mul`` / ``add`` (and with
    ``norm_type="none"``) the epilogue is the plain gated residual add, whose outputs both hold the
    sum.
    """

    residual: torch.Tensor
    gate: torch.Tensor
    norm_type: str = "none"
    eps: float = 0.0
    mul: torch.Tensor | None = None
    add: torch.Tensor | None = None
    row_indices: torch.Tensor | None = None


# ===================================================================
# Config
# ===================================================================


@dataclass
class MiniMaxH3Config:
    num_attention_heads: int = 56
    attention_head_dim: int = 128
    hidden_size: int = 5376
    num_layers: int = 50
    num_refiner_layers: int = 2
    ffn_dim: int = 14336
    in_channels: int = 24
    audio_in_channels: int = 32
    patch_size: tuple = (1, 2, 2)
    text_dim: int = 5120
    freq_dim: int = 256
    time_embed_hidden_dim: int = 5376
    time_embed_dim: int = 2688
    rope_freq_dim: int = 16
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    qk_norm_eps: float = 1e-5
    final_norm_eps: float = 1e-5
    # Pruned (curve-form) checkpoints, diffusers' `MiniMaxH3PrunedTransformer3DModel` layout
    # (e.g. multimodalart/MiniMax-H3-Pruned): a `(time_table_size, adaln_rank)` table,
    # `time_embedder.table`, replaces silu(time_embedder(t)) and is linearly interpolated at
    # t in [0, 1]; every AdaLN projection takes its `adaln_rank` coordinates without a SiLU and
    # adds an FP32 `folded_bias`. None = the released checkpoints.
    time_table_size: int | None = None
    adaln_rank: int | None = None
    # Not diffusers config fields: set from the stage config's model_config overrides.
    tp_sequence_parallel: bool = False
    # The pipeline precomputes block_modulations for every step of a schedule once and reuses
    # them across requests (see NeuronMiniMaxH3Pipeline.denoise).
    adaln_cache: bool = False
    # One device (TP4, CP1): the 50 blocks' AdaLN projections (13B parameters, 6.5 GB per rank at
    # TP4) stay on the host, and block_modulations runs there; the DiT never holds them in HBM.
    adaln_on_host: bool = False
    # One device: the DiT runs as a prologue, one graph per transformer block and an epilogue.
    # The blocks are identical, so they share one NEFF, and the whole-model graph's working set
    # (which does not fit one device at 768p) is never built.
    compile_per_block: bool = False
    # Partial rotate-half RoPE as one full-head-width expression, x * cos' + (x @ R) * sin', with R
    # the signed rotate-half permutation of the rotary channels and cos'/sin' padded with 1/0.
    # Bit-exact against the slice/cat form; the compiler lowers it as a [*, D] x [D, D] matmul and
    # two elementwise ops instead of strided slices and concatenations, which at 768p on one device
    # are ~145K tiny DMAs and ~170 ms of each block. Single device (TP=4, CP=1) only: at TP8 x CP8
    # each core holds 1/16 of those rows x heads and the extra matmul makes denoise 55 % slower.
    rope_by_matmul: bool = False
    # CP=1: attention_cte over this many heads per launch instead of all of them (0 = all). The
    # kernel is Scalar/Vector-bound at 37K rows; smaller launches throttle less.
    attention_heads_per_call: int = 0

    def __post_init__(self):
        # The rotary span must fit inside head_dim.
        assert 2 * MINIMAX_H3_MODALITY_NUM * self.rope_freq_dim <= self.attention_head_dim
        if (self.time_table_size is None) != (self.adaln_rank is None):
            raise ValueError(
                "A pruned checkpoint sets both time_table_size and adaln_rank, got "
                f"time_table_size={self.time_table_size}, adaln_rank={self.adaln_rank}"
            )

    @property
    def pruned(self) -> bool:
        """Whether the checkpoint is pruned: the AdaLN path runs on the interpolated table."""
        return self.time_table_size is not None

    @property
    def adaln_in_features(self) -> int:
        """Width of the AdaLN projections' input: the table's rank, or the time embedding."""
        return self.adaln_rank if self.pruned else self.time_embed_dim


def _select_fp8_modules(quant_config, cfg: MiniMaxH3Config) -> frozenset[str]:
    """The modules vLLM-Omni's ``fp8`` quantizes: those of upstream's quantized linears, each
    module unless ``ignored_layers`` matches one of its linears (vLLM's rule, on upstream's names)."""
    from vllm.model_executor.layers.quantization.compressed_tensors.utils import (
        should_ignore_layer,
    )

    linears = {
        "context_embedder": ["condition_proj"],
        "norm_out.linear": ["final_layer.adaln_proj.linear"],
    }
    blocks = [(f"transformer_blocks.{i}", f"blocks.{i}") for i in range(cfg.num_layers)]
    refiners = [
        (f"token_refiner.refiner_blocks.{i}", f"token_refiner.blocks.{i}")
        for i in range(cfg.num_refiner_layers)
    ]
    for ours, theirs in blocks + refiners:
        linears[f"{ours}.attn"] = [f"{theirs}.attn.qkv_proj", f"{theirs}.attn.out_proj"]
        linears[f"{ours}.ff"] = [f"{theirs}.mlp.fc1", f"{theirs}.mlp.fc2"]
    if cfg.pruned:
        # The pruned AdaLN projections are rank-adaln_rank and run in FP32 (no FP8 variant).
        del linears["norm_out.linear"]
    else:
        for ours, theirs in blocks:
            linears[f"{ours}.adaln_proj"] = [f"{theirs}.adaln_proj.linear"]
    ignored = quant_config.ignored_layers
    return frozenset(
        module
        for module, names in linears.items()
        if not any(should_ignore_layer(n, ignore=ignored, use_fnmatch=True) for n in names)
    )


def _validate_fp8(quant_config, adaln_on_host: bool) -> None:
    """Reject what the Neuron DiT cannot run: methods other than ``fp8``, hosts other than Trn3, and
    host-resident AdaLN projections."""
    from vllm_omni_neuron.lite_compat import is_trn3_platform

    if quant_config.get_name() != "fp8":
        raise NotImplementedError(
            f"MiniMax-H3 on Neuron supports quantization 'fp8' only, got {quant_config.get_name()!r}"
        )
    target = get_platform_target()
    if not is_trn3_platform(target):
        raise ValueError(f"MiniMax-H3 FP8 runs on Trn3 only, got platform target {target!r}")
    if adaln_on_host:
        raise ValueError("MiniMax-H3 FP8 requires the AdaLN projections on the device")


# ===================================================================
# Modules
# ===================================================================


class MiniMaxH3SwiGLU(nn.Module):
    """Upstream ``FeedForward(activation_fn="swiglu", bias=False)``, TP-sharded on ``NF.mlp``,
    or under SP on the FGCC all-gather + SwiGLU and down + reduce-scatter kernels (on FP8, one
    kernel for the whole FFN).

    ``NF.mlp`` computes ``silu(x @ gate) * (x @ up)``, so ``ff.net.0.proj``'s value half
    loads as ``up_proj_weight`` and its gate half as ``gate_proj_weight``.
    """

    def __init__(self, dim: int, ffn_dim: int):
        super().__init__()
        tp_size = get_tensor_model_parallel_world_size()
        if ffn_dim % tp_size != 0:
            raise ValueError(f"ffn_dim {ffn_dim} is not divisible by TP {tp_size}.")
        self.tp_size = tp_size
        self.tp_group = get_tp_group().device_group
        inner_per_rank = ffn_dim // tp_size

        # ff.net.0.proj, stored [value(ffn); gate(ffn)], is 2*TP column shards: rank r's
        # value slice is shard r, its gate slice shard TP + r.
        proj_loader = col_weight_loader(inner_per_rank, 2 * tp_size)
        tp_rank = get_tensor_model_parallel_rank()
        self.gate_proj_weight = nn.Parameter(torch.empty(dim, inner_per_rank))
        set_weight_loader(self.gate_proj_weight, with_rank_override(proj_loader, tp_size + tp_rank))
        self.up_proj_weight = nn.Parameter(torch.empty(dim, inner_per_rank))
        set_weight_loader(self.up_proj_weight, with_rank_override(proj_loader, tp_rank))
        self.down_proj_weight = nn.Parameter(torch.empty(inner_per_rank, dim))
        set_weight_loader(self.down_proj_weight, row_weight_loader(inner_per_rank, tp_size))
        # FP8 weights' column scales (minimax_h3_fp8_modules); BF16 has none.
        self.gate_proj_scale = self.up_proj_scale = self.down_proj_scale = None
        self.tp_replica_groups = None
        if tp_size > 1:
            self.tp_replica_groups = get_tp_replica_groups(tp_size, get_cp_group().world_size)

    def forward(
        self,
        x: torch.Tensor,
        sp_lengths: tuple[int, int] | None = None,
        adaln: AdaLNEpilogue | None = None,
    ) -> torch.Tensor:
        """The SwiGLU FFN with its TP collectives. With ``adaln`` — the gated residual add that
        follows it, no norm or modulation at this site — the return is the block's new hidden
        states."""
        # SP: rows are independent, so the FFN runs on all the (padded) gathered rows and
        # reduce-scatters them back without trimming.
        fp8 = self.down_proj_scale is not None
        if (
            sp_lengths is not None
            and self.tp_replica_groups is not None
            and _can_use_sp_gather_kernel(
                "minimax_h3_sp_ffn",
                x,
                self.gate_proj_weight,
                self.up_proj_weight,
                down=self.down_proj_weight if fp8 else None,
            )
            and _can_use_sp_scatter_kernel(
                "minimax_h3_sp_ffn", x, self.down_proj_weight, sp_lengths[1], self.tp_size
            )
        ):
            hidden = (
                x
                if fp8
                else _sp_gather_matmul(
                    x, self.gate_proj_weight, self.tp_replica_groups, self.up_proj_weight
                )
            )
            out = _sp_matmul_reduce_scatter(
                hidden,
                self.down_proj_weight,
                self.tp_replica_groups,
                sp_lengths[1],
                adaln=adaln,
                scale=self.down_proj_scale,
                gather=(
                    (
                        self.gate_proj_weight,
                        self.gate_proj_scale,
                        self.up_proj_weight,
                        self.up_proj_scale,
                    )
                    if fp8
                    else None
                ),
            )
            return out if adaln is None else out[0]
        if sp_lengths is not None:
            x = sp_entry(x, self.tp_group, self.tp_size, True)
        out = sp_exit(self._mlp(x), self.tp_group, self.tp_size, sp_lengths is not None)
        if adaln is None:
            return out
        gate = adaln.gate
        if adaln.row_indices is not None:
            gate = gate.index_select(0, adaln.row_indices)
        return (adaln.residual.float() + gate.float() * out.float()).type_as(adaln.residual)

    def _mlp(self, x: torch.Tensor) -> torch.Tensor:
        """This rank's partial SwiGLU of ``x``'s rows, before the TP reduction."""
        shape = x.shape
        x = x.reshape(-1, shape[-1])
        num_rows = x.shape[0]
        # NF.mlp's CTE kernel splits the rows over the LNC cores and fails validation when they
        # do not divide, which its eligibility check does not test. The text refiner's rows and an
        # unsplit sequence's can be odd. Rows are independent, so pad and drop them.
        pad = -num_rows % get_logical_nc_config()
        if pad:
            x = F.pad(x, (0, 0, 0, pad))
        out = NF.mlp(
            x,
            self.gate_proj_weight,
            self.up_proj_weight,
            self.down_proj_weight,
        )
        return out[:num_rows].reshape(*shape[:-1], out.shape[-1])


@torch._dynamo.assume_constant_result
def _is_trn2_or_trn3() -> bool:
    return get_platform_target() in ("trn2", "trn3")


# FGCC kernel limits for the LNC 2 launch, mirrored from fgcc.py's _sbuf_bytes and
# _scatter_bytes: the gates run before tracing, where nl.tile_size.sbuf_fmax_bytes is unavailable.
_FGCC_SBUF_BYTES = 224 * 1024 - 16384 - 8
_FGCC_PSUM_BANKS = 8
# Weight columns one PSUM bank accumulates, and the width of the reduce-scatter's result tiles.
_FGCC_BANK_COLS = 512
# Partitions, and rows per stationary tile.
_FGCC_TILE = 128
# Gathered row tiles in flight.
_FGCC_ROW_BUFFERS = 3


def _can_use_sp_gather_kernel(
    name: str,
    x: torch.Tensor,
    *weights: torch.Tensor,
    eviction_bytes: int = 0,
    down: torch.Tensor | None = None,
) -> bool:
    """Whether ``allgather_matmul`` (or ``allgather_swiglu`` for two ``weights``) runs on a rank's
    rows of ``x``: each LNC core takes half the rows and half of every weight's columns, and keeps
    its share of the weights resident in SBUF and its accumulators in PSUM. ``eviction_bytes``: the
    SBUF a fused eviction adds per partition. With ``down`` (the FP8 down projection),
    ``allgather_mlp_reduce_scatter_mx`` runs the whole SwiGLU FFN, its down share resident too."""
    if not can_run_kernel(x):
        return record_kernel_choice(name, False, device_reason(x))
    if not _is_trn2_or_trn3():
        return record_kernel_choice(name, False, "platform is not trn2 or trn3", by_design=True)
    if x.shape[0] != 1:
        return record_kernel_choice(name, False, "batch != 1")

    lnc = get_logical_nc_config()
    # FP8 weights ([K / 4, N, 4], minimax_h3_fp8_modules) run the MXFP8 kernels.
    mx = weights[0].dim() == 3
    contraction, columns = (
        (4 * weights[0].shape[0], weights[0].shape[1]) if mx else weights[0].shape
    )
    if x.shape[1] % lnc:
        return record_kernel_choice(name, False, "rows do not split over the LNC cores")
    if columns % lnc:
        return record_kernel_choice(name, False, "weight columns do not split over the LNC cores")
    cols = columns // lnc
    # The fused down projection accumulates in one more PSUM bank.
    banks = len(weights) * math.ceil(cols / _FGCC_BANK_COLS) + (down is not None)
    if banks > _FGCC_PSUM_BANKS:
        return record_kernel_choice(name, False, "a core's weight columns exceed the PSUM banks")
    k_tiles = math.ceil(contraction / _FGCC_TILE)
    # The weight share, the row tiles in flight and two K-major copies, the result, the identity.
    elements = (
        len(weights) * k_tiles * cols
        + (_FGCC_ROW_BUFFERS + 2) * k_tiles * _FGCC_TILE
        + cols
        + _FGCC_TILE
    )
    nbytes = elements * weights[0].element_size()
    if mx:
        mx_tiles = math.ceil(contraction / _FGCC_BANK_COLS)
        # FP8 words and FP32 column scales of the weight shares; the MXFP8 row tiles in flight with
        # their MX scales; this core's BF16 rows and their MX lanes; the SwiGLU's two FP32 groups;
        # the BF16 result; the neutral MX scales.
        nbytes = (
            4 * len(weights) * (mx_tiles + 1) * cols
            + 5 * _FGCC_ROW_BUFFERS * mx_tiles * _FGCC_TILE
            + 2 * (contraction + mx_tiles * _FGCC_BANK_COLS)
            + 8 * (len(weights) - 1) * _FGCC_BANK_COLS
            + 2 * cols
            + _FGCC_BANK_COLS
        )
    if mx and down is not None:
        # Each core's half of the intermediate (``cols``) tiles on its own; its last MX tile must
        # fill the 128 partitions (a 96-lane tile pads to 128, a 64-lane one does not).
        tail = cols % _FGCC_BANK_COLS
        if tail and tail // 4 <= _FGCC_TILE // 2:
            return record_kernel_choice(
                name, False, "a core's intermediate half does not end in a full MX tile"
            )
        half_tiles = math.ceil(cols / _FGCC_BANK_COLS)
        down_tiles, down_cols = lnc * half_tiles, down.shape[1] // lnc
        # FP8 words and FP32 column scales of the down weight share; a SwiGLU tile's BF16 MX lanes
        # and its MXFP8 words and MX scales; the BF16 result; the down matmul's wider neutral MX
        # scales.
        nbytes += (
            4 * (down_tiles + 1) * down_cols
            + 2 * half_tiles * _FGCC_BANK_COLS
            + 5 * down_tiles * _FGCC_TILE
            + 2 * down_cols
            + _FGCC_BANK_COLS
        )
    if nbytes + eviction_bytes > _FGCC_SBUF_BYTES:
        return record_kernel_choice(name, False, "a core's weight share does not fit SBUF")
    return record_kernel_choice(name, True, "eligible")


def _can_use_sp_scatter_kernel(
    name: str,
    x: torch.Tensor,
    weight: torch.Tensor,
    padded_len: int,
    tp_size: int,
    transpose_a: bool = False,
) -> bool:
    """Whether ``matmul_reduce_scatter`` runs ``a @ weight`` (``a`` K-major with ``transpose_a``)
    scattered over ``padded_len`` rows: the rows split over the ranks, the weight's columns over the
    LNC cores, and one core's share stays resident in SBUF beside at least one row block of ``a``."""
    if not can_run_kernel(x):
        return record_kernel_choice(name, False, device_reason(x))
    if not _is_trn2_or_trn3():
        return record_kernel_choice(name, False, "platform is not trn2 or trn3", by_design=True)
    if x.shape[0] != 1:
        return record_kernel_choice(name, False, "batch != 1")

    lnc = get_logical_nc_config()
    # FP8 weights ([K / 4, N, 4], minimax_h3_fp8_modules) run the MXFP8 kernel.
    mx = weight.dim() == 3
    contraction, columns = (4 * weight.shape[0], weight.shape[1]) if mx else weight.shape
    if padded_len % tp_size:
        return record_kernel_choice(name, False, "padded rows do not split over the TP ranks")
    if columns % lnc:
        return record_kernel_choice(name, False, "weight columns do not split over the LNC cores")
    k_tiles = math.ceil(contraction / _FGCC_TILE)
    # One row block of ``a``: K-major as given, or token-major with its transpose and the identity.
    a_block = (
        k_tiles * _FGCC_TILE if transpose_a else contraction + k_tiles * _FGCC_TILE + _FGCC_TILE
    )
    # The weight share, that row block, the result tile of the share's columns, and the zero tile.
    elements = k_tiles * (columns // lnc) + a_block + columns // lnc + _FGCC_BANK_COLS
    nbytes = elements * weight.element_size()
    if mx:
        cols, mx_tiles = columns // lnc, math.ceil(contraction / _FGCC_BANK_COLS)
        # FP8 words and FP32 column scales of the weight share; one row block's BF16 MX lanes, MXFP8
        # words and MX scales, and its BF16 rows as loaded; the BF16 result and zero tiles; the
        # neutral MX scales of two PSUM banks' columns.
        nbytes = (
            4 * (mx_tiles + 1) * cols
            + 2 * mx_tiles * _FGCC_BANK_COLS
            + 5 * mx_tiles * _FGCC_TILE
            + (2 * mx_tiles * _FGCC_BANK_COLS if transpose_a else 2 * contraction)
            + 2 * (cols + _FGCC_BANK_COLS)
            + 2 * _FGCC_BANK_COLS
        )
    if nbytes > _FGCC_SBUF_BYTES:
        return record_kernel_choice(name, False, "a core's weight share does not fit SBUF")
    return record_kernel_choice(name, True, "eligible")


def _sp_gather_matmul(hidden_states, weight, tp_replica_groups, up_weight=None, scale=None):
    """``sp_all_gather_seq(hidden_states) @ weight``, or with BF16 ``up_weight`` its SwiGLU
    ``silu(... @ weight) * (... @ up_weight)``, on the vendored FGCC kernel; with ``scale`` (an FP8
    weight's column scales, see ``minimax_h3_fp8_modules``) on its MXFP8 variant."""
    from vllm_omni_neuron.kernels.minimax_h3.nkilib.experimental.collectives.fgcc import (
        allgather_matmul,
        allgather_matmul_mx,
        allgather_swiglu,
    )

    _, rows, dim = hidden_states.shape
    x = hidden_states.reshape(rows, dim)
    if up_weight is None:
        kernel, weights = (
            (allgather_matmul, (weight,))
            if scale is None
            else (allgather_matmul_mx, (weight, scale))
        )
    else:
        kernel, weights = allgather_swiglu, (weight, up_weight)
    out = wrap_nki_kernel(kernel, supported_lnc=(2,))(x, *weights, groups=tp_replica_groups)
    return out.unsqueeze(0)


def _sp_gather_qkv_norm_rope(hidden_states, attn, rotary_emb):
    """``attn``'s ``_sp_gather_matmul`` of its fused Q/K/V with its per-head Q/K RMSNorm and partial
    RoPE in the kernel's eviction. The kernel reads ``rotary_emb`` (the CP slice's real rows) by
    gathered row, so the tables are padded to the gathered rows."""
    from vllm_omni_neuron.kernels.minimax_h3.nkilib.experimental.collectives.fgcc import (
        allgather_qkv_norm_rope,
        allgather_qkv_norm_rope_mx,
    )

    _, rows, dim = hidden_states.shape
    gathered = rows * attn.tp_size
    cos, sin = (
        F.pad(t.to(hidden_states.dtype), (0, 0, 0, gathered - t.shape[0])) for t in rotary_emb
    )
    kernel, weights = (
        (allgather_qkv_norm_rope, (attn.qkv_proj_weight,))
        if attn.qkv_proj_scale is None
        else (allgather_qkv_norm_rope_mx, (attn.qkv_proj_weight, attn.qkv_proj_scale))
    )
    out = wrap_nki_kernel(kernel, supported_lnc=(2,))(
        hidden_states.reshape(rows, dim),
        *weights,
        groups=attn.tp_replica_groups,
        q_gamma=attn.norm_q.weight.float()[None],
        k_gamma=attn.norm_k.weight.float()[None],
        num_heads=attn.num_heads,
        head_dim=attn.head_dim,
        eps=attn.norm_q.eps,
        cos=cos,
        sin=sin,
    )
    return out.unsqueeze(0)


def _sp_matmul_reduce_scatter(
    a,
    weight,
    tp_replica_groups,
    padded_len,
    transpose_a=False,
    adaln: AdaLNEpilogue | None = None,
    scale=None,
    gather=None,
):
    """``sp_exit(a @ weight, padded_len)`` (``a.mT`` with ``transpose_a``) on the vendored FGCC
    kernel, or with ``scale`` (an FP8 weight's column scales) on its MXFP8 variant; with ``gather``
    (the FP8 gate/up weights and their scales), ``a`` is this rank's rows and the whole MXFP8
    SwiGLU FFN runs in one kernel. With ``adaln`` the return is the epilogue's
    ``(residual_out, modulated)`` pair."""
    from vllm_omni_neuron.kernels.minimax_h3.nkilib.core.utils.common_types import NormType
    from vllm_omni_neuron.kernels.minimax_h3.nkilib.experimental.collectives.fgcc import (
        allgather_mlp_reduce_scatter_mx,
        matmul_reduce_scatter,
        matmul_reduce_scatter_mx,
    )
    from vllm_omni_neuron.kernels.minimax_h3.nkilib.experimental.norm.adaln_quant import (
        AdaLNQuantKernelArgs,
    )

    epilogue = {}
    if adaln is not None:
        epilogue = {
            "adaln": AdaLNQuantKernelArgs(
                norm_type={"rms_norm": NormType.RMS_NORM, "none": NormType.NO_NORM}[
                    adaln.norm_type
                ],
                eps=adaln.eps,
            ),
            "residual": adaln.residual.squeeze(0),
            "mul": adaln.mul,
            "add": adaln.add,
            "gate": adaln.gate,
        }
        if adaln.row_indices is not None:
            epilogue["row_indices"] = adaln.row_indices.reshape(-1, 1).to(torch.int32)
    if gather is not None:
        out = wrap_nki_kernel(allgather_mlp_reduce_scatter_mx, supported_lnc=(2,))(
            a.squeeze(0), *gather, weight, scale, groups=tp_replica_groups, **epilogue
        )
    else:
        kernel, weights = (
            (matmul_reduce_scatter, (weight,))
            if scale is None
            else (matmul_reduce_scatter_mx, (weight, scale))
        )
        out = wrap_nki_kernel(kernel, supported_lnc=(2,))(
            a.squeeze(0),
            *weights,
            groups=tp_replica_groups,
            padded_rows=padded_len,
            transpose_a=transpose_a,
            **epilogue,
        )
    if adaln is None:
        return out.unsqueeze(0)
    residual_out, modulated = out
    return residual_out.unsqueeze(0), modulated.unsqueeze(0)


#: Rows per RoPE matmul: one flat (rows, D) x (D, D) over every head (530K rows at TP4) overflows
#: an access-pattern count in the backend (NCC_IBTN021).
_ROPE_CHUNK_ROWS = 32768


def _rope_rotate_matrix(head_dim: int, rotary_dim: int) -> torch.Tensor:
    """``R`` with ``x @ R`` = rotate-half of ``x``'s first ``rotary_dim`` channels, 0 elsewhere."""
    half = rotary_dim // 2
    mat = torch.zeros(head_dim, head_dim)
    index = torch.arange(half)
    mat[index + half, index] = -1.0  # out[i]        = -x[i + half]
    mat[index, index + half] = 1.0  # out[i + half] =  x[i]
    return mat


def _rope_by_matmul(hidden_states, cos, sin, rotate):
    """``_apply_rotary_emb`` for ``[..., S, N, D]``, with ``cos``/``sin`` ``(S, rotary_dim)``."""
    head_dim = hidden_states.shape[-1]
    pad = head_dim - cos.shape[-1]
    dtype = hidden_states.dtype
    cos = torch.cat([cos, cos.new_ones(cos.shape[0], pad)], dim=-1).to(dtype)[:, None, :]
    sin = torch.cat([sin, sin.new_zeros(sin.shape[0], pad)], dim=-1).to(dtype)[:, None, :]
    flat = hidden_states.reshape(-1, head_dim)
    rotate = rotate.to(dtype)
    rotated = torch.cat(
        [torch.matmul(piece, rotate) for piece in torch.split(flat, _ROPE_CHUNK_ROWS, dim=0)],
        dim=0,
    ).reshape(hidden_states.shape)
    return hidden_states * cos + rotated * sin


class MiniMaxH3Attention(nn.Module):
    """Upstream ``MiniMaxH3Attention``, TP-sharded (column fused Q/K/V, row o-proj), on the
    shared ``cp_attention`` kernels.

    ``use_cp=False`` is for the text refiner, which runs before the sequence is split.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        head_dim: int,
        eps: float = 1e-5,
        use_cp: bool = True,
    ):
        super().__init__()
        tp_size = get_tensor_model_parallel_world_size()
        if num_heads % tp_size != 0:
            raise ValueError(f"num_attention_heads {num_heads} is not divisible by TP {tp_size}.")
        self.tp_size = tp_size
        self.tp_group = get_tp_group().device_group
        self.num_heads = num_heads // tp_size
        self.head_dim = head_dim
        tp_inner = self.num_heads * head_dim

        cp_group = get_cp_group()
        self.cp_size = cp_group.world_size if use_cp else 1
        self.cp_group = cp_group if self.cp_size > 1 else None
        self.cp_replica_groups = None
        if self.cp_size > 1:
            self.cp_replica_groups = get_cp_replica_groups(tp_size, self.cp_size)
        self.tp_replica_groups = None
        if tp_size > 1:
            self.tp_replica_groups = get_tp_replica_groups(tp_size, cp_group.world_size)

        self.qkv_split = [tp_inner, 2 * tp_inner]
        self._use_nf_qkv_proj = 3 * tp_inner <= _NF_QKV_MAX_WIDTH
        self.qkv_proj_weight = nn.Parameter(torch.empty(dim, 3 * tp_inner))
        set_weight_loader(
            self.qkv_proj_weight,
            fused_qkv_weight_loader(
                q_size=tp_inner,
                kv_size=tp_inner,
                shard_dim=1,
                num_shards=tp_size,
                is_storage_transposed=True,
            ),
        )

        self.norm_q = nn.RMSNorm(head_dim, eps=eps)
        self.norm_k = nn.RMSNorm(head_dim, eps=eps)

        self.o_proj_weight = nn.Parameter(torch.empty(tp_inner, dim))
        set_weight_loader(self.o_proj_weight, row_weight_loader(tp_inner, tp_size))
        # FP8 weights' column scales (minimax_h3_fp8_modules); BF16 has none.
        self.qkv_proj_scale = self.o_proj_scale = None
        # The checkpoint's to_out has no bias; o_proj takes one.
        self.register_buffer("o_proj_bias", torch.zeros(1, dim), persistent=False)

        self.scale = 1.0 / (head_dim**0.5)
        self.ring_bound_holds = True
        self.heads_per_call = 0  # attention_heads_per_call; set by the model
        # rope_by_matmul's rotate matrix (see use_rope_by_matmul); None keeps the slice/cat RoPE.
        self.register_buffer("rope_rotate", None, persistent=False)

    def use_rope_by_matmul(self, rotary_dim: int) -> None:
        """``rope_by_matmul``: a ``(D, D)`` buffer, so every block graph takes it as an input."""
        self.register_buffer(
            "rope_rotate", _rope_rotate_matrix(self.head_dim, rotary_dim), persistent=False
        )

    def update_ring_bound(self) -> None:
        g_q = self.norm_q.weight.detach().to("cpu", torch.float32).abs().max()
        g_k = self.norm_k.weight.detach().to("cpu", torch.float32).abs().max()
        self.ring_bound_holds = float(self.head_dim**0.5 * g_q * g_k) <= _RING_MAX_SCORE_NATS

    def project_qkv(
        self, hidden_states: torch.Tensor, sp_lengths: tuple[int, int] | None = None
    ) -> torch.Tensor:
        """Fused Q/K/V of the rows this rank attends: under SP, the TP group's gathered rows
        without the SP padding, so pad rows never act as keys."""
        if (
            sp_lengths is not None
            and not self._use_nf_qkv_proj
            and self.tp_replica_groups is not None
            and _can_use_sp_gather_kernel("minimax_h3_sp_qkv", hidden_states, self.qkv_proj_weight)
        ):
            qkv = _sp_gather_matmul(
                hidden_states,
                self.qkv_proj_weight,
                self.tp_replica_groups,
                scale=self.qkv_proj_scale,
            )
            return qkv[:, : sp_lengths[0]]
        if sp_lengths is not None:
            hidden_states = sp_entry(
                hidden_states, self.tp_group, self.tp_size, True, sp_lengths[0]
            )
        return self._qkv(hidden_states)

    def _qkv(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """This rank's fused Q/K/V of ``hidden_states``."""
        if self._use_nf_qkv_proj:
            return NF.qkv_proj(hidden_states, self.qkv_proj_weight)
        return torch.matmul(hidden_states, self.qkv_proj_weight)

    def _fuses_qk_prologue(self, hidden_states, rotary_emb, sp_lengths) -> bool:
        """Whether the SP QKV gather also runs the Q/K norm and RoPE (``_sp_gather_qkv_norm_rope``)."""
        name = "minimax_h3_sp_qkv_norm_rope"
        if (
            self._use_nf_qkv_proj
            or sp_lengths is None
            or self.tp_replica_groups is None
            or rotary_emb is None
            or self.rope_rotate is not None
        ):
            return record_kernel_choice(name, False, "not the SP gather with slice/cat RoPE", True)
        rotary = rotary_emb[0].shape[-1]
        # FP32 gammas, epsilon and the three head-wide norm and RoPE tiles; BF16 scratch, cos and
        # sin rows.
        eviction_bytes = (
            4 * (self.num_heads * self.head_dim + 1 + 3 * self.head_dim)
            + 2 * self.head_dim
            + 4 * rotary
        )
        return _can_use_sp_gather_kernel(
            name, hidden_states, self.qkv_proj_weight, eviction_bytes=eviction_bytes
        )

    def project_out(
        self,
        attn: torch.Tensor,
        sp_lengths: tuple[int, int] | None = None,
        adaln: AdaLNEpilogue | None = None,
    ) -> torch.Tensor:
        """o_proj of the d-major attention output, then its TP reduction (under SP, the
        reduce-scatter of the padded rows). The SP kernel skips the zero ``o_proj_bias``. With
        ``adaln`` the return is its ``(residual_out, modulated)`` pair, which the unfused path
        computes with the standalone AdaLN kernel."""
        if (
            sp_lengths is not None
            and self.tp_replica_groups is not None
            and _can_use_sp_scatter_kernel(
                "minimax_h3_sp_out",
                attn,
                self.o_proj_weight,
                sp_lengths[1],
                self.tp_size,
                transpose_a=True,
            )
        ):
            return _sp_matmul_reduce_scatter(
                attn.flatten(1, 2),
                self.o_proj_weight,
                self.tp_replica_groups,
                sp_lengths[1],
                transpose_a=True,
                adaln=adaln,
                scale=self.o_proj_scale,
            )
        out = self._o_proj(attn)
        if sp_lengths is not None:
            out = sp_exit(out, self.tp_group, self.tp_size, True, sp_lengths[1])
        else:
            out = sp_exit(out, self.tp_group, self.tp_size, False)
        if adaln is None:
            return out
        return adaln_modulate(
            out,
            adaln.mul,
            adaln.add,
            eps=adaln.eps,
            norm_type=adaln.norm_type,
            residual=adaln.residual,
            gate=adaln.gate,
            row_indices=adaln.row_indices,
            load_kernel=_load_adaln_kernel,
        )

    def _o_proj(self, attn: torch.Tensor) -> torch.Tensor:
        """This rank's partial o_proj of the d-major attention output, before the TP reduction."""
        return o_proj(attn, self.o_proj_weight, self.o_proj_bias)

    def forward(
        self,
        hidden_states: torch.Tensor,
        rotary_emb=None,
        kv_valid=None,
        num_pad: int = 0,
        sp_lengths: tuple[int, int] | None = None,
        adaln: AdaLNEpilogue | None = None,
    ) -> torch.Tensor:
        """``adaln`` is passed through to :meth:`project_out`, whose return it then takes."""
        fused = self._fuses_qk_prologue(hidden_states, rotary_emb, sp_lengths)
        if fused:
            qkv = _sp_gather_qkv_norm_rope(hidden_states, self, rotary_emb)[:, : sp_lengths[0]]
        else:
            qkv = self.project_qkv(hidden_states, sp_lengths)
        q, k, v = (
            t.unflatten(2, (self.num_heads, self.head_dim))
            for t in torch.tensor_split(qkv, self.qkv_split, dim=-1)
        )

        if not fused:
            q = self.norm_q(q)
            k = self.norm_k(k)

        if rotary_emb is not None and not fused:
            cos, sin = rotary_emb
            if self.rope_rotate is not None:
                q = _rope_by_matmul(q, cos, sin, self.rope_rotate)
                k = _rope_by_matmul(k, cos, sin, self.rope_rotate)
            else:
                q = _apply_rotary_emb(q, cos, sin)
                k = _apply_rotary_emb(k, cos, sin)

        # Both paths return d-major [B, N, D, S], the layout o_proj takes. Without CP they are the
        # same attention, and one path keeps every block on one graph (compile_per_block).
        if self.cp_size == 1 and self.heads_per_call and self.heads_per_call < q.shape[2]:
            # [B, S, N, D] -> d-major [B, N, D, S], one attention_cte launch per head group.
            q, k, v = (t.transpose(1, 2) for t in (q, k, v))
            group = self.heads_per_call
            attn = torch.cat(
                [
                    nki_attend(
                        q[:, i : i + group], k[:, i : i + group], v[:, i : i + group], self.scale
                    )
                    for i in range(0, q.shape[1], group)
                ],
                dim=1,
            )
        elif self.ring_bound_holds or self.cp_size == 1:
            attn = cp_self_attention(
                q,
                k,
                v,
                self.scale,
                self.cp_size,
                self.cp_group,
                self.cp_replica_groups,
                kv_valid,
                num_pad,
                load_kernel=_load_ring_kernel,
            )
        else:
            # RoPE is applied per rank, so the gathered keys are already rotated. Gathered
            # token-major, the pad slice is a prefix and the transpose the only relayout.
            if self.cp_size > 1:
                k = self.cp_group.all_gather(k.contiguous(), dim=1)
                v = self.cp_group.all_gather(v.contiguous(), dim=1)
            if num_pad:
                k, v = k[:, :-num_pad], v[:, :-num_pad]
            q, k, v = (t.transpose(1, 2) for t in (q, k, v))
            attn = nki_attend(q, k, v, self.scale)

        return self.project_out(attn, sp_lengths, adaln)


class MiniMaxH3AdaLayerNormModulation(nn.Module):
    """Upstream ``MiniMaxH3AdaLayerNormModulation`` with its projection column-sharded over the
    TP x CP ranks of one replica and gathered back. At 96768 outputs it is the block's largest
    tensor.

    Shard ``cp_rank * tp + tp_rank`` holds the columns; gathering over TP and then CP restores
    their order. The two groups span exactly the ranks that share a request's timesteps, unlike
    the world group, which would also take in other CFG or DP replicas.
    """

    def __init__(self, time_embed_dim: int, hidden_size: int, apply_silu: bool = True):
        super().__init__()
        self.hidden_size = hidden_size
        self.apply_silu = apply_silu
        self.tp_coord = get_tp_group()
        self.cp_coord = get_cp_group()
        tp_size, cp_size = self.tp_coord.world_size, self.cp_coord.world_size
        num_shards = tp_size * cp_size
        out_features = 6 * hidden_size * MINIMAX_H3_MODALITY_NUM
        assert out_features % num_shards == 0, (
            f"adaln_proj out_features={out_features} not divisible by TP x CP {num_shards}"
        )
        out_per_rank = out_features // num_shards
        shard = self.cp_coord.rank_in_group * tp_size + self.tp_coord.rank_in_group
        self.num_shards = num_shards
        self.weight = nn.Parameter(torch.empty(time_embed_dim, out_per_rank))
        set_weight_loader(
            self.weight, with_rank_override(col_weight_loader(out_per_rank, num_shards), shard)
        )
        self.bias = nn.Parameter(torch.empty(out_per_rank))
        set_weight_loader(
            self.bias, with_rank_override(col_bias_loader(out_per_rank, num_shards), shard)
        )

    def gather(self, local: torch.Tensor, dim: int) -> torch.Tensor:
        """Every shard's ``local`` along ``dim``, in shard order: over TP, then over CP."""
        if self.tp_coord.world_size > 1:
            local = self.tp_coord.all_gather(local, dim=dim)
        if self.cp_coord.world_size > 1:
            local = self.cp_coord.all_gather(local, dim=dim)
        return local

    def forward(self, temb: torch.Tensor):
        return self.split(self.gather(self.local(temb), dim=-1))

    def local(self, temb: torch.Tensor) -> torch.Tensor:
        """This rank's column shard of the projection, before the gather."""
        if not self.apply_silu:
            # Pruned: the rank-adaln_rank projection and the folded bias in FP32, rounded once
            # to the BF16 the gather and the AdaLN kernel take (the released path's dtype too).
            out = torch.matmul(temb.float(), self.weight.float()) + self.bias.float()
            return out.to(torch.bfloat16)
        return torch.matmul(F.silu(temb).to(self.weight.dtype), self.weight) + self.bias

    def split(self, temb: torch.Tensor):
        """The gathered projection as the six modulation tensors."""
        temb = temb.reshape(-1, 6 * self.hidden_size)
        return temb.chunk(6, dim=-1)


def _regroup_block_columns(
    gathered: torch.Tensor, num_shards: int, num_blocks: int
) -> tuple[torch.Tensor, ...]:
    """``(shards * T, num_blocks * C)`` -> one ``(T, shards * C)`` tensor per block.

    Each rank contributes its ``C`` columns for every block, block-major; one all-gather
    stacks the ranks along dim 0. Per block this restores the order a per-block all-gather
    gives: rank 0's ``C`` columns, then rank 1's. Built from slices only: gathering along the
    last dim and permuting are DRAM-to-DRAM transposes, which neuronx-cc fails at i2va's three
    timestep rows ([NCC_IDDT901]).
    """
    rows = gathered.shape[0] // num_shards
    by_rank = gathered.reshape(num_shards, rows, num_blocks, -1)
    return tuple(
        torch.cat([by_rank[:, row, block] for row in range(rows)]).reshape(rows, -1)
        for block in range(num_blocks)
    )


def _local_rows(
    seq_len: int,
    device: torch.device,
    cp_size: int,
    cp_rank: torch.Tensor | int,
    tp_size: int = 1,
    tp_rank: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, tuple[int, int] | None]:
    """This rank's positions in the packed sequence.

    Returns its CP slice, the rows it keeps and, under SP (``tp_rank`` given), the CP slice's
    ``(real, padded)`` length. Under SP it keeps 1/TP of the CP slice padded to a multiple of
    TP x LNC (for the SP FGCC kernels); the pad rows repeat the slice's last row and never reach
    Q/K/V.
    """
    if seq_len % cp_size:
        raise ValueError(f"The packed sequence ({seq_len} rows) does not divide CP {cp_size}.")
    cp_len = seq_len // cp_size
    cp_start = cp_rank * cp_len
    cp_rows = cp_start + torch.arange(cp_len, device=device)
    if tp_rank is None:
        return cp_rows, cp_rows, None
    padded_len = sp_padded_len(cp_len, tp_size * get_logical_nc_config())
    sp_len = padded_len // tp_size
    sp_rows = (tp_rank * sp_len + torch.arange(sp_len, device=device)).clamp(max=cp_len - 1)
    return cp_rows, cp_start + sp_rows, (cp_len, padded_len)


def _packed_sources(
    text_indices: torch.Tensor, video_indices: torch.Tensor, audio_indices: torch.Tensor
) -> torch.Tensor:
    """Each packed row's index into ``cat([text, video, audio])``, for any layout.

    The inverse of upstream's ``index_copy`` packing, which writes text, video and audio rows at
    their indices. Unlike a fixed ``[text | video | audio]`` order it also covers layouts that
    interleave the modalities, such as ref2va's reference rows.
    """
    order = torch.cat([text_indices, video_indices, audio_indices])
    positions = torch.arange(order.numel(), device=order.device, dtype=order.dtype)
    return torch.zeros_like(order).index_copy_(0, order, positions)


class _PrunedTimeEmbedder(nn.Module):
    """diffusers ``MiniMaxH3PrunedTimeEmbedder``: the AdaLN coordinates of the activated time
    embedding, sampled at ``table_size`` uniform timesteps and linearly interpolated.

    ``table`` is a parameter rather than the reference's buffer, so the rank-sharded loader,
    which loads parameters, reads it from any checkpoint path.
    """

    def __init__(self, table_size: int, adaln_rank: int):
        super().__init__()
        self.table = nn.Parameter(torch.zeros(table_size, adaln_rank, dtype=torch.float32))

    def forward(self, timestep: torch.Tensor) -> torch.Tensor:
        """The table at ``clamp(t, 0, 1) * (table_size - 1)``, blending the two neighbouring
        rows as the reference's ``floor`` + ``lerp`` does. Written as hat-function weights times
        the table, so the traced graph has no floor or integer gather; equal at every t,
        including t = 1."""
        table = self.table
        steps = table.shape[0] - 1
        position = timestep.float().clamp(0.0, 1.0)[:, None] * steps
        nodes = torch.arange(steps + 1, dtype=torch.float32, device=timestep.device)[None, :]
        weights = torch.clamp(1.0 - torch.abs(position - nodes), min=0.0)
        return weights @ table.float()


class _PrunedAdaLayerNormOut(nn.Module):
    """diffusers ``MiniMaxH3PrunedAdaLayerNormOut``: no SiLU, a bias-free rank-``adaln_rank``
    projection plus the FP32 ``folded_bias``.

    Unlike the blocks' modulation, which the AdaLN kernel takes in BF16, shift / scale stay FP32
    through the modulation and only its result is rounded to the hidden states' dtype. On the
    published pruned weights, rounding them first (the reference's bf16 path) raises norm_out's
    output error 1.7x; for the blocks it costs 1-4%.
    """

    def __init__(self, hidden_size: int, adaln_rank: int, eps: float):
        super().__init__()
        self.norm = nn.RMSNorm(hidden_size, eps=eps)
        self.linear = nn.Linear(adaln_rank, 2 * hidden_size, bias=False)
        self.folded_bias = nn.Parameter(torch.zeros(2 * hidden_size))

    def forward(self, hidden_states, temb, timestep_indices):
        mod = torch.matmul(temb.float(), self.linear.weight.float().t()) + self.folded_bias.float()
        shift, scale = mod.chunk(2, dim=-1)
        normed = self.norm(hidden_states).float()
        out = normed * (1.0 + scale.index_select(0, timestep_indices)) + shift.index_select(
            0, timestep_indices
        )
        return out.to(hidden_states.dtype)


class MiniMaxH3Block(nn.Module):
    """Upstream ``MiniMaxH3TransformerBlock`` built from the TP modules above; ``fp8``: which of
    ``attn``, ``ff`` and ``adaln_proj`` are FP8."""

    def __init__(self, cfg: MiniMaxH3Config, fp8: frozenset[str] = frozenset()):
        super().__init__()
        dim = cfg.hidden_size
        if fp8:
            # The FP8 leaves subclass the ones above, so their import waits for this module.
            from vllm_omni_neuron.diffusion.quantization.minimax_h3_fp8_modules import (
                MiniMaxH3AdaLayerNormModulationFP8,
                MiniMaxH3AttentionFP8,
                MiniMaxH3SwiGLUFP8,
            )
        attn_cls = MiniMaxH3AttentionFP8 if "attn" in fp8 else MiniMaxH3Attention
        ff_cls = MiniMaxH3SwiGLUFP8 if "ff" in fp8 else MiniMaxH3SwiGLU
        if "adaln_proj" in fp8:
            self.adaln_proj = MiniMaxH3AdaLayerNormModulationFP8(cfg.time_embed_dim, dim)
        else:
            self.adaln_proj = MiniMaxH3AdaLayerNormModulation(
                cfg.adaln_in_features, dim, apply_silu=not cfg.pruned
            )
        self.norm1 = nn.RMSNorm(dim, eps=cfg.norm_eps)
        self.norm2 = nn.RMSNorm(dim, eps=cfg.norm_eps)
        self.attn = attn_cls(
            dim, cfg.num_attention_heads, cfg.attention_head_dim, eps=cfg.qk_norm_eps
        )
        self.ff = ff_cls(dim, cfg.ffn_dim)

    def forward(
        self,
        hidden_states,
        temb,
        adaln_indices,
        rotary_emb,
        kv_valid=None,
        num_pad=0,
        sp_lengths=None,
        modulation=None,
    ):
        """``kv_valid`` / ``num_pad``: this CP slice's pad keys and the sequence's pad count (see
        ``cp_self_attention``). ``sp_lengths``: ``(real, padded)`` CP-slice length under SP,
        else None. ``modulation``: this block's six AdaLN tensors when precomputed
        (``block_modulations``); otherwise they are projected from ``temb`` here."""
        if modulation is None:
            modulation = self.adaln_proj(temb)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = modulation

        h = adaln_modulate(
            hidden_states,
            self._mul(self.norm1, scale_msa),
            shift_msa,
            eps=self.norm1.eps,
            norm_type="rms_norm",
            fold_mul=False,
            row_indices=adaln_indices,
            load_kernel=_load_adaln_kernel,
        )
        hidden_states, h = self.attn(
            h,
            rotary_emb,
            kv_valid,
            num_pad,
            sp_lengths,
            AdaLNEpilogue(
                residual=hidden_states,
                gate=gate_msa,
                norm_type="rms_norm",
                eps=self.norm2.eps,
                mul=self._mul(self.norm2, scale_mlp),
                add=shift_mlp,
                row_indices=adaln_indices,
            ),
        )
        return self.ff(
            h,
            sp_lengths,
            AdaLNEpilogue(residual=hidden_states, gate=gate_mlp, row_indices=adaln_indices),
        )

    @staticmethod
    def _mul(norm, scale):
        """``norm``'s gain folded into ``1 + scale``: the kernel's RMSNorm has no weight."""
        return (norm.weight.float() * (1.0 + scale.float())).type_as(scale)


class _RefinerBlock(nn.Module):
    """Upstream ``MiniMaxH3TokenRefinerBlock`` built from the TP modules above; ``fp8``: which of
    ``attn`` and ``ff`` are FP8."""

    def __init__(self, cfg: MiniMaxH3Config, fp8: frozenset[str] = frozenset()):
        super().__init__()
        dim = cfg.hidden_size
        if fp8:
            from vllm_omni_neuron.diffusion.quantization.minimax_h3_fp8_modules import (
                MiniMaxH3AttentionFP8,
                MiniMaxH3SwiGLUFP8,
            )
        attn_cls = MiniMaxH3AttentionFP8 if "attn" in fp8 else MiniMaxH3Attention
        ff_cls = MiniMaxH3SwiGLUFP8 if "ff" in fp8 else MiniMaxH3SwiGLU
        self.norm1 = nn.RMSNorm(dim, eps=cfg.norm_eps)
        # The refiner runs before the CP split.
        self.attn = attn_cls(
            dim, cfg.num_attention_heads, cfg.attention_head_dim, eps=cfg.qk_norm_eps, use_cp=False
        )
        self.norm2 = nn.RMSNorm(dim, eps=cfg.norm_eps)
        self.ff = ff_cls(dim, cfg.ffn_dim)

    def forward(self, hidden_states):
        hidden_states = hidden_states + self.attn(self.norm1(hidden_states))
        return hidden_states + self.ff(self.norm2(hidden_states))


class _TokenRefiner(nn.Module):
    """Upstream ``MiniMaxH3TokenRefiner`` built from ``_RefinerBlock``; ``fp8``: each block's FP8
    leaves."""

    def __init__(self, cfg: MiniMaxH3Config, fp8: list[frozenset[str]]):
        super().__init__()
        self.refiner_blocks = nn.ModuleList([_RefinerBlock(cfg, f) for f in fp8])
        self.final_norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.final_norm_eps)

    def forward(self, hidden_states):
        for block in self.refiner_blocks:
            hidden_states = block(hidden_states)
        return self.final_norm(hidden_states)


#: Per-block graphs launched before the oldest one's probe is read back (see ``_Probed``). The
#: Lite runtime's execution queue holds about eight, but each launch in flight keeps its input
#: and output hidden states (0.4 GB each at 768p on one device), so stay close to one.
_MAX_BLOCKS_IN_FLIGHT = 2


class _Probed(nn.Module):
    """``block``'s output plus one element of it, for the host to read back (see
    ``MiniMaxH3Transformer3DModel._compile_stages``).

    Takes the block's gathered modulation tensor whole and splits it inside the graph: a graph
    input must be a contiguous device tensor, which ``split``'s chunks are not."""

    def __init__(self, block: nn.Module):
        super().__init__()
        self.block = block

    def forward(self, *args):
        *args, modulation = args
        out = self.block(*args, self.block.adaln_proj.split(modulation))
        return out, out.reshape(-1)[:1] * 1


def checkpoint_mappings(cfg: MiniMaxH3Config) -> dict[str, str | list[str]]:
    """This port's parameter names that differ from the checkpoint's, mapped to the checkpoint
    tensors they load from.

    Args:
        cfg: The DiT config; a pruned one maps each block's AdaLN bias to its ``folded_bias``.

    Returns:
        Parameter name to checkpoint name, or to the names fused into it (Q, K and V).
    """
    mappings: dict[str, str | list[str]] = {}
    blocks = [f"token_refiner.refiner_blocks.{i}" for i in range(cfg.num_refiner_layers)]
    blocks += [f"transformer_blocks.{i}" for i in range(cfg.num_layers)]
    for b in blocks:
        mappings[f"{b}.attn.qkv_proj_weight"] = [
            f"{b}.attn.{proj}.weight" for proj in ("to_q", "to_k", "to_v")
        ]
        mappings[f"{b}.attn.o_proj_weight"] = f"{b}.attn.to_out.0.weight"
        mappings[f"{b}.ff.gate_proj_weight"] = f"{b}.ff.net.0.proj.weight"
        mappings[f"{b}.ff.up_proj_weight"] = f"{b}.ff.net.0.proj.weight"
        mappings[f"{b}.ff.down_proj_weight"] = f"{b}.ff.net.2.weight"
    # A pruned checkpoint stores each projection's bias as an FP32 `folded_bias`.
    bias_name = "folded_bias" if cfg.pruned else "linear.bias"
    for i in range(cfg.num_layers):
        b = f"transformer_blocks.{i}.adaln_proj"
        mappings[f"{b}.weight"] = f"{b}.linear.weight"
        mappings[f"{b}.bias"] = f"{b}.{bias_name}"
    return mappings


class MiniMaxH3Transformer3DModel(nn.Module):
    """Neuron MiniMax-H3 DiT, used for both ``transformer`` and ``transformer_ref``."""

    def __init__(self, quant_config=None, **kwargs):
        """``quant_config``: vLLM-Omni's resolved quantization config for the transformer, or None
        for BF16."""
        super().__init__()
        # Drop diffusers-only config keys.
        known = {f for f in MiniMaxH3Config.__dataclass_fields__ if not f.startswith("_")}
        cfg_kwargs = {
            k: (tuple(v) if k == "patch_size" else v) for k, v in kwargs.items() if k in known
        }
        self.config = MiniMaxH3Config(**cfg_kwargs)
        cfg = self.config
        dim = cfg.hidden_size

        cp_group = get_cp_group()
        self.cp_size = cp_group.world_size
        self.cp_group = cp_group if self.cp_size > 1 else None
        self.tp_size = get_tensor_model_parallel_world_size()
        self.tp_coord = get_tp_group()
        self.sequence_parallel = cfg.tp_sequence_parallel and self.tp_size > 1
        fp8 = frozenset()
        if quant_config is not None:
            _validate_fp8(quant_config, cfg.adaln_on_host)
            fp8 = _select_fp8_modules(quant_config, cfg)

        register_replica_groups(
            tp_size=get_tensor_model_parallel_world_size(),
            cp_size=self.cp_size,
        )

        video_in = cfg.in_channels * math.prod(cfg.patch_size)
        self.proj_in = nn.Linear(video_in, dim, bias=True)
        self.audio_proj_in = nn.Linear(cfg.audio_in_channels, dim, bias=True)
        linear_fp8 = None
        if fp8:
            from vllm_omni_neuron.diffusion.quantization.minimax_h3_fp8_modules import (
                MiniMaxH3LinearFP8 as linear_fp8,
            )
        context_cls = linear_fp8 if "context_embedder" in fp8 else nn.Linear
        self.context_embedder = context_cls(cfg.text_dim, dim)
        if cfg.pruned:
            self.time_embedder = _PrunedTimeEmbedder(cfg.time_table_size, cfg.adaln_rank)
        else:
            self.time_proj = Timesteps(
                num_channels=cfg.freq_dim, flip_sin_to_cos=True, downscale_freq_shift=0
            )
            self.time_embedder = TimestepEmbedding(
                in_channels=cfg.freq_dim,
                time_embed_dim=cfg.time_embed_hidden_dim,
                out_dim=cfg.time_embed_dim,
            )
        self.rope = MiniMaxH3RotaryPosEmbed(cfg.rope_freq_dim, cfg.rope_theta)

        def leaves(block: str, names: tuple[str, ...]) -> frozenset[str]:
            return frozenset(n for n in names if f"{block}.{n}" in fp8)

        self.token_refiner = _TokenRefiner(
            cfg,
            [
                leaves(f"token_refiner.refiner_blocks.{i}", ("attn", "ff"))
                for i in range(cfg.num_refiner_layers)
            ],
        )

        self.transformer_blocks = nn.ModuleList(
            [
                MiniMaxH3Block(cfg, leaves(f"transformer_blocks.{i}", ("attn", "ff", "adaln_proj")))
                for i in range(cfg.num_layers)
            ]
        )
        if cfg.rope_by_matmul:
            rotary_dim = 2 * MINIMAX_H3_MODALITY_NUM * cfg.rope_freq_dim
            for block in self.transformer_blocks:
                block.attn.use_rope_by_matmul(rotary_dim)
        for block in self.transformer_blocks:
            block.attn.heads_per_call = int(cfg.attention_heads_per_call or 0)

        if cfg.pruned:
            self.norm_out = _PrunedAdaLayerNormOut(dim, cfg.adaln_rank, cfg.final_norm_eps)
        else:
            self.norm_out = MiniMaxH3AdaLayerNormOut(
                hidden_size=dim, time_embed_dim=cfg.time_embed_dim, eps=cfg.final_norm_eps
            )
            if "norm_out.linear" in fp8:
                self.norm_out.linear = linear_fp8(cfg.time_embed_dim, 2 * dim)
        self.proj_out = nn.Linear(dim, video_in, bias=True)
        self.audio_proj_out = nn.Linear(dim, cfg.audio_in_channels, bias=True)
        # compile_per_block's compiled stages (see _compile_stages).
        self._stages = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        audio_hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        timestep_indices: torch.Tensor,
        token_tags: torch.Tensor,
        position_ids: torch.Tensor,
        video_indices: torch.Tensor,
        audio_indices: torch.Tensor,
        packed_sources: torch.Tensor,
        block_modulations: tuple[torch.Tensor, ...],
        return_dict: bool = True,
        _return_block_output: bool = False,
        _blocks_only: bool = False,
    ):
        """Upstream ``MiniMaxH3Transformer3DModel.forward``, with the block stack under CP and
        ``packed_sources`` (:func:`_packed_sources`, once per request) in place of ``text_indices``.

        ``block_modulations`` is
        ``block_modulations(timestep)``, run as its own graph (see ``compile``).

        ``_return_block_output`` adds the last block's output on this rank's rows to the two
        outputs, as a third: what Spectrum stores (see ``_compile_spectrum``). ``_blocks_only``
        returns that output alone, without the epilogue.
        """
        if position_ids.ndim != 2 or position_ids.shape[-1] != 3:
            raise ValueError(
                f"`position_ids` must be (seq_len, 3), got {list(position_ids.shape)}."
            )
        num_pad, sp_lengths = self._static_geometry(position_ids.shape[0])
        if self._stages is not None:
            return self._forward_staged(
                hidden_states,
                audio_hidden_states,
                encoder_hidden_states,
                timestep,
                timestep_indices,
                token_tags,
                position_ids,
                video_indices,
                audio_indices,
                packed_sources,
                block_modulations,
                num_pad,
                sp_lengths,
                return_dict,
            )
        hidden_states, temb, adaln_indices, timestep_indices, rotary_emb, kv_valid = self._prologue(
            hidden_states,
            audio_hidden_states,
            encoder_hidden_states,
            timestep,
            timestep_indices,
            token_tags,
            position_ids,
            video_indices,
            audio_indices,
            packed_sources,
        )
        for block, modulation in zip(self.transformer_blocks, block_modulations, strict=True):
            hidden_states = block(
                hidden_states,
                temb,
                adaln_indices,
                rotary_emb,
                kv_valid,
                num_pad,
                sp_lengths,
                block.adaln_proj.split(modulation),
            )
        if _blocks_only:
            return hidden_states
        outputs = self._epilogue(
            hidden_states, temb, timestep_indices, video_indices, audio_indices, sp_lengths
        )
        if _return_block_output:
            return (*outputs, hidden_states)
        return self._finish(outputs, return_dict)

    def _static_geometry(self, seq_len: int) -> tuple[int, tuple[int, int] | None]:
        """The pad count and, under SP, the CP slice's ``(real, padded)`` length: Python values
        of the sequence length alone, which every stage specializes on."""
        # Pad the packed sequence to divide CP x LNC, so each rank's slice splits evenly over its
        # LNC cores: rows past seq_len are zero, at position 0, and never attended as keys.
        num_pad = -seq_len % (self.cp_size * (get_logical_nc_config() if self.cp_size > 1 else 1))
        if not self.sequence_parallel:
            return num_pad, None
        cp_len = (seq_len + num_pad) // self.cp_size
        return num_pad, (cp_len, sp_padded_len(cp_len, self.tp_size * get_logical_nc_config()))

    def _rank_rows(self, padded_len: int, device) -> tuple[torch.Tensor, torch.Tensor]:
        """This rank's rows of a padded sequence of ``padded_len`` rows: its CP slice, and the
        rows of the slice the blocks carry (1/TP of it under SP, else all of it)."""
        cp_rank = 0
        if self.cp_size > 1:
            cp_rank = self.cp_group.rank_in_group_tensor.to(torch.int64)
        tp_rank = None
        if self.sequence_parallel:
            tp_rank = self.tp_coord.rank_in_group_tensor.to(torch.int64)
        cp_rows, rows, _ = _local_rows(
            padded_len, device, self.cp_size, cp_rank, self.tp_size, tp_rank
        )
        return cp_rows, rows

    def _prologue(
        self,
        hidden_states,
        audio_hidden_states,
        encoder_hidden_states,
        timestep,
        timestep_indices,
        token_tags,
        position_ids,
        video_indices,
        audio_indices,
        packed_sources,
    ):
        """Everything before the block stack: the rows this rank keeps, RoPE, the text refiner,
        the patch projections and ``temb``."""
        seq_len = position_ids.shape[0]
        num_pad, _ = self._static_geometry(seq_len)
        if num_pad:
            position_ids = F.pad(position_ids, (0, 0, 0, num_pad))
        # RoPE covers the CP slice attention runs on; the blocks carry `rows`, 1/TP of it under SP.
        cp_rows, rows = self._rank_rows(position_ids.shape[0], position_ids.device)
        kv_valid = None
        if num_pad:
            kv_valid = (cp_rows < seq_len).to(encoder_hidden_states.dtype)[None]
        real_rows = rows.clamp(max=seq_len - 1)

        rotary_emb = self.rope(position_ids.index_select(0, cp_rows))

        text_embeds = self.context_embedder(
            encoder_hidden_states.to(self.context_embedder.bias.dtype)
        )
        text_embeds = self.token_refiner(text_embeds)
        sources = packed_sources.index_select(0, real_rows)
        hidden_states = self._embed_rows(sources, text_embeds, hidden_states, audio_hidden_states)
        if num_pad:
            hidden_states = hidden_states * (rows < seq_len).to(hidden_states.dtype)[None, :, None]

        temb = self._time_embedding(timestep)

        timestep_indices = timestep_indices.index_select(0, real_rows)
        adaln_indices = timestep_indices * MINIMAX_H3_MODALITY_NUM + token_tags.index_select(
            0, real_rows
        )
        return hidden_states, temb, adaln_indices, timestep_indices, rotary_emb, kv_valid

    def _epilogue(
        self, hidden_states, temb, timestep_indices, video_indices, audio_indices, sp_lengths=None
    ):
        """``norm_out``, the output heads and the gathers back to the full sequence."""
        # norm_out and the heads are per row too, so the ranks gather the two heads' outputs
        # rather than the hidden states, which are 42x wider.
        hidden_states = self.norm_out(hidden_states, temb, timestep_indices).to(
            self.proj_out.weight.dtype
        )
        output = torch.cat(
            [self.proj_out(hidden_states), self.audio_proj_out(hidden_states)], dim=-1
        )
        if self.sequence_parallel:
            output = sp_entry(output, self.tp_coord.device_group, self.tp_size, True, sp_lengths[0])
        if self.cp_size > 1:
            output = self.cp_group.all_gather(output.contiguous(), dim=1)
        video_output, audio_output = output.split(
            [self.proj_out.out_features, self.audio_proj_out.out_features], dim=-1
        )
        return video_output.index_select(1, video_indices), audio_output.index_select(
            1, audio_indices
        )

    @staticmethod
    def _finish(outputs, return_dict: bool):
        video_output, audio_output = outputs
        if not return_dict:
            return (video_output, audio_output)
        return {"sample": video_output, "audio_sample": audio_output}

    def _compile_stages(self, *args, options=None, **kwargs) -> None:
        """``compile_per_block``: the prologue, each block and the epilogue as their own graphs.

        The blocks are structurally identical and their weights are graph inputs, so all 50
        compile to one NEFF. Each block launch returns a one-element probe the host reads back,
        a few launches behind: the Lite runtime retires an execution only when one of its outputs
        is read to the host, and a chain of launches whose outputs stay in HBM otherwise fills
        its queue (``Execution Queue Full``)."""
        import torch._dynamo.config as dynamo_config

        options = options or {}
        model_name = options.get("model_name", "minimax_h3_transformer")
        # One trace per block module; the default cache limit per code object is 8.
        dynamo_config.recompile_limit = max(
            dynamo_config.recompile_limit, 4 * len(self.transformer_blocks)
        )

        def named(fn, suffix):
            return torch.compile(
                fn, *args, options={**options, "model_name": f"{model_name}_{suffix}"}, **kwargs
            )

        self._stages = {
            "prologue": named(self._prologue, "prologue"),
            "blocks": [named(_Probed(block), "block") for block in self.transformer_blocks],
            "epilogue": named(self._epilogue, "epilogue"),
        }

    def _forward_staged(
        self,
        hidden_states,
        audio_hidden_states,
        encoder_hidden_states,
        timestep,
        timestep_indices,
        token_tags,
        position_ids,
        video_indices,
        audio_indices,
        packed_sources,
        block_modulations,
        num_pad,
        sp_lengths,
        return_dict,
    ):
        stages = self._stages
        hidden_states, temb, adaln_indices, timestep_indices, rotary_emb, kv_valid = stages[
            "prologue"
        ](
            hidden_states,
            audio_hidden_states,
            encoder_hidden_states,
            timestep,
            timestep_indices,
            token_tags,
            position_ids,
            video_indices,
            audio_indices,
            packed_sources,
        )
        pending = []
        for run, modulation in zip(stages["blocks"], block_modulations, strict=True):
            hidden_states, probe = run(
                hidden_states,
                temb,
                adaln_indices,
                rotary_emb,
                kv_valid,
                num_pad,
                sp_lengths,
                modulation,
            )
            pending.append(probe)
            while len(pending) > _MAX_BLOCKS_IN_FLIGHT:
                pending.pop(0).cpu()
        for probe in pending:
            probe.cpu()
        return self._finish(
            stages["epilogue"](
                hidden_states, temb, timestep_indices, video_indices, audio_indices, sp_lengths
            ),
            return_dict,
        )

    def _embed_rows(self, sources, text_embeds, video, audio) -> torch.Tensor:
        """``cat([text_embeds, proj_in(video), audio_proj_in(audio)], dim=1)[:, sources]``,
        with each projection run on the gathered rows only."""
        num_text, num_video = text_embeds.shape[1], video.shape[1]
        dtype = text_embeds.dtype
        text = text_embeds.index_select(1, sources.clamp(max=num_text - 1))
        video_rows = (sources - num_text).clamp(0, num_video - 1)
        video = self.proj_in(video.index_select(1, video_rows).to(self.proj_in.weight.dtype))
        audio_rows = (sources - num_text - num_video).clamp(0, audio.shape[1] - 1)
        audio = self.audio_proj_in(
            audio.index_select(1, audio_rows).to(self.audio_proj_in.weight.dtype)
        )
        return torch.where(
            (sources < num_text)[:, None],
            text,
            torch.where(
                (sources < num_text + num_video)[:, None], video.to(dtype), audio.to(dtype)
            ),
        )

    def _time_embedding(
        self, timestep: torch.Tensor, embedder: nn.Module | None = None
    ) -> torch.Tensor:
        """``temb`` for the AdaLN projections: the timestep MLP, or a pruned checkpoint's
        interpolated table. ``embedder`` replaces ``time_embedder`` (``adaln_on_host``'s host
        copy)."""
        embedder = self.time_embedder if embedder is None else embedder
        if self.config.pruned:
            return embedder(timestep)
        temb = self.time_proj(timestep)
        return embedder(temb.to(embedder.linear_1.weight.dtype))

    def block_modulations(self, timestep: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Every block's gathered AdaLN projection for ``timestep``, one ``(T, 6 * MOD * dim)``
        tensor per block, with one gather (over TP, then CP) for all of them.

        With ``adaln_on_host`` it runs on the host instead (see ``host_block_modulations``) and
        returns host tensors; the caller moves them to the device."""
        if self.config.adaln_on_host:
            return self.host_block_modulations(timestep)
        temb = self._time_embedding(timestep)
        adalns = [block.adaln_proj for block in self.transformer_blocks]
        local = torch.cat([adaln.local(temb) for adaln in adalns], dim=-1)
        if adalns[0].num_shards > 1:
            gathered = adalns[0].gather(local, dim=0)
            return _regroup_block_columns(gathered, adalns[0].num_shards, len(adalns))
        per_block = local.reshape(local.shape[0], len(adalns), -1)
        # Own buffers, not views of one.
        return tuple(per_block[:, index].contiguous() for index in range(len(adalns)))

    @torch.no_grad()
    def host_block_modulations(self, timestep: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """``block_modulations`` on the host, from the AdaLN weights ``adaln_on_host`` keeps there.

        Each rank computes its column shard of every block, in the device graph's precision
        (the activation in ``temb``'s, the projection in BF16), and the shards are all-gathered
        over the world's gloo group. Returns host tensors in the device graph's layout."""
        timestep = timestep.cpu()
        # ``to`` takes the host copy on a device; on CPU (no move) the module is already there.
        embedder = getattr(self, "_host_time_embedder", self.time_embedder)
        temb = self._time_embedding(timestep, embedder)
        adalns = [block.adaln_proj for block in self.transformer_blocks]
        local = torch.cat([adaln.local(temb) for adaln in adalns], dim=-1)
        if adalns[0].num_shards > 1:
            # The device graph's shard order (over TP, then CP), on each group's gloo group.
            for coord in (adalns[0].tp_coord, adalns[0].cp_coord):
                if coord.world_size > 1:
                    parts = [torch.empty_like(local) for _ in range(coord.world_size)]
                    dist.all_gather(parts, local, group=coord.cpu_group)
                    local = torch.cat(parts)
            return _regroup_block_columns(local, adalns[0].num_shards, len(adalns))
        per_block = local.reshape(local.shape[0], len(adalns), -1)
        return tuple(per_block[:, index].contiguous() for index in range(len(adalns)))

    def to(self, *args, **kwargs):
        """``nn.Module.to``, except that ``adaln_on_host`` leaves the AdaLN projections (and a
        copy of the timestep embedder they read) on the host."""
        device = torch._C._nn._parse_to(*args, **kwargs)[0]
        if not self.config.adaln_on_host or device is None or device.type == "cpu":
            return super().to(*args, **kwargs)
        if "_host_time_embedder" not in self.__dict__:
            # Not a submodule: it must not follow the module to the device.
            object.__setattr__(self, "_host_time_embedder", copy.deepcopy(self.time_embedder))
        adalns = [block.adaln_proj for block in self.transformer_blocks]
        for block in self.transformer_blocks:
            del block._modules["adaln_proj"]
        try:
            super().to(*args, **kwargs)
        finally:
            for block, adaln in zip(self.transformer_blocks, adalns, strict=True):
                block._modules["adaln_proj"] = adaln
        return self

    def compile(self, *args, **kwargs):
        """``nn.Module.compile``, plus ``block_modulations`` as its own graph, named
        ``<model_name>_adaln``; callers run it, then pass its outputs to ``forward``.

        ``compile_per_block`` compiles a prologue, the transformer blocks (one graph, shared by
        all 50) and an epilogue instead of the whole model; ``adaln_on_host`` does not compile
        ``block_modulations``, which then runs on the host. With Spectrum enabled the whole
        model compiles as the graphs of ``_compile_spectrum``."""
        kwargs = dict(kwargs)
        options = kwargs.pop("options", None) or {}
        model_name = options.get("model_name", "minimax_h3_transformer")
        if self.config.compile_per_block:
            self._compile_stages(*args, options=options, **kwargs)
        elif getattr(self, "_spectrum_enabled", False):
            self._compile_spectrum(*args, options=options, **kwargs)
        else:
            super().compile(*args, options=options, **kwargs)
        if self.config.adaln_on_host:
            return
        # From the class's method, so compiling twice does not wrap the compiled graph again.
        self.block_modulations = torch.compile(
            type(self).block_modulations.__get__(self),
            *args,
            options={**options, "model_name": f"{model_name}_adaln"},
            **kwargs,
        )

    # ------------------------------------------------------------------
    # Spectrum (``cache_backend: spectrum``). Its hook replaces ``forward`` and decides on the
    # host, step by step, whether the blocks run or their output is forecast. Each kind of step
    # is one graph, so a step launches as many graphs as it does without Spectrum. (With
    # ``spectrum_split_epilogue`` a step that runs the blocks launches one more.) The adapter is
    # in ``minimax_h3/spectrum.py``.
    # ------------------------------------------------------------------

    def _compile_spectrum(self, *args, options=None, **kwargs) -> None:
        """What ``compile`` compiles in place of the whole model when Spectrum is enabled:

        - ``<model_name>_spectrum``: ``forward`` with the last block's output on this rank's
          rows as a third output, for a step that runs the blocks;
        - ``<model_name>_spectrum_skip``: the forecast of that output and the epilogue on it,
          for a step that skips them;
        - ``<model_name>_spectrum_forecast``: the forecast alone. Only debug mode launches it,
          to compare a forecast with the real output.

        With ``spectrum_split_epilogue`` (see ``NeuronSpectrumBackend``) the first is two graphs:
        ``<model_name>_spectrum_blocks`` stops at the last block's output, and
        ``<model_name>_spectrum_epilogue`` is the epilogue on it.

        The module itself is not compiled: its ``forward`` is the hook's, which runs on the
        host."""
        options = options or {}
        model_name = options.get("model_name", "minimax_h3_transformer")
        if getattr(self, "_spectrum_split_epilogue", False):
            full = (
                ("_spectrum_blocks", "spectrum_blocks"),
                ("_spectrum_epilogue", "spectrum_epilogue"),
            )
        else:
            full = (("_spectrum_full", "spectrum"),)
        graphs = (
            *full,
            ("_spectrum_skip", "spectrum_skip"),
            ("_spectrum_forecast", "spectrum_forecast"),
        )
        for method, suffix in graphs:
            setattr(
                self,
                f"_compiled{method}",
                torch.compile(
                    # From the class's method, so compiling twice does not wrap a compiled graph.
                    getattr(type(self), method).__get__(self),
                    *args,
                    options={**options, "model_name": f"{model_name}_{suffix}"},
                    **kwargs,
                ),
            )

    def _spectrum_full(
        self,
        hidden_states: torch.Tensor,
        audio_hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        timestep_indices: torch.Tensor,
        token_tags: torch.Tensor,
        position_ids: torch.Tensor,
        video_indices: torch.Tensor,
        audio_indices: torch.Tensor,
        packed_sources: torch.Tensor,
        block_modulations: tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """A step that runs the blocks: ``forward``'s ``(video_output, audio_output)`` and, third,
        the last block's output on this rank's rows, which Spectrum stores and forecasts."""
        # The class's forward, because the hook has replaced the instance's.
        return MiniMaxH3Transformer3DModel.forward(
            self,
            hidden_states,
            audio_hidden_states,
            encoder_hidden_states,
            timestep,
            timestep_indices,
            token_tags,
            position_ids,
            video_indices,
            audio_indices,
            packed_sources,
            block_modulations,
            _return_block_output=True,
        )

    def _spectrum_blocks(self, *inputs) -> torch.Tensor:
        """``_spectrum_full`` up to the last block, on the same inputs, for
        ``spectrum_split_epilogue``: the last block's output on this rank's rows."""
        return MiniMaxH3Transformer3DModel.forward(self, *inputs, _blocks_only=True)

    def _spectrum_epilogue(
        self,
        block_output: torch.Tensor,
        timestep: torch.Tensor,
        timestep_indices: torch.Tensor,
        video_indices: torch.Tensor,
        audio_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``forward``'s epilogue on the last block's output, the second graph of a step that
        ``_spectrum_blocks`` began: ``(video_output, audio_output)``. It computes ``temb`` and
        this rank's rows again, as ``_spectrum_skip`` does."""
        real_rows, sp_lengths = self._spectrum_rows(
            timestep_indices.shape[0], timestep_indices.device
        )
        return self._epilogue(
            block_output,
            self._time_embedding(timestep),
            timestep_indices.index_select(0, real_rows),
            video_indices,
            audio_indices,
            sp_lengths,
        )

    def _spectrum_rows(
        self, seq_len: int, device: torch.device
    ) -> tuple[torch.Tensor, tuple[int, int] | None]:
        """This rank's rows of a packed sequence of ``seq_len`` rows, as ``_prologue`` selects
        them: each row's index in the sequence (a pad row repeats the last one) and, under SP,
        the CP slice's ``(real, padded)`` length."""
        num_pad, sp_lengths = self._static_geometry(seq_len)
        _, rows = self._rank_rows(seq_len + num_pad, device)
        return rows.clamp(max=seq_len - 1), sp_lengths

    @staticmethod
    def _spectrum_weighted_rows(
        weights: torch.Tensor, row_tags: torch.Tensor, history: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        """``sum_k w[k] * history[k]`` with the weights of each row's kind, accumulated in FP32
        and cast back once. ``weights`` is ``[2, len(history)]`` FP32: row 1 weights the audio
        rows (``row_tags`` says which they are) and row 0 every other row."""
        audio = (row_tags == MINIMAX_H3_AUDIO_TAG)[None, :, None]
        row_weights = torch.where(audio, weights[1], weights[0])
        acc = history[0].float() * row_weights[..., 0:1]
        for k in range(1, len(history)):
            acc = acc + history[k].float() * row_weights[..., k : k + 1]
        return acc.to(history[0].dtype)

    def _spectrum_forecast(
        self, weights: torch.Tensor, token_tags: torch.Tensor, *history: torch.Tensor
    ) -> torch.Tensor:
        """Spectrum's forecast of the last block's output on this rank's rows: a weighted sum of
        the stored outputs ``history``.

        The audio rows have weights of their own because MiniMax-H3 holds them at the newest
        stored output and forecasts only the video rows (see the adapter).
        """
        real_rows, _ = self._spectrum_rows(token_tags.shape[0], token_tags.device)
        return self._spectrum_weighted_rows(weights, token_tags.index_select(0, real_rows), history)

    def _spectrum_skip(
        self,
        weights: torch.Tensor,
        token_tags: torch.Tensor,
        timestep: torch.Tensor,
        timestep_indices: torch.Tensor,
        video_indices: torch.Tensor,
        audio_indices: torch.Tensor,
        *history: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """A step that skips the blocks: the forecast of the last block's output
        (``_spectrum_forecast``) and ``forward``'s epilogue on it, ``(video_output,
        audio_output)``."""
        real_rows, sp_lengths = self._spectrum_rows(token_tags.shape[0], token_tags.device)
        feature = self._spectrum_weighted_rows(
            weights, token_tags.index_select(0, real_rows), history
        )
        return self._epilogue(
            feature,
            self._time_embedding(timestep),
            timestep_indices.index_select(0, real_rows),
            video_indices,
            audio_indices,
            sp_lengths,
        )

    def load_weights(
        self,
        model_name_or_path: str,
        device: torch.device = torch.device("cpu"),
        cache_dir: str | None = None,
    ) -> None:
        """Rank-sharded load. Parameters named as in the checkpoint need no mapping."""
        tp_rank = get_tensor_model_parallel_rank()
        tp_size = get_tensor_model_parallel_world_size()

        mappings = checkpoint_mappings(self.config)

        # An FP8 weight's column scales quantize from the same checkpoint weight.
        for name, _ in self.named_parameters():
            if name.endswith("scale"):
                weight = name.removesuffix("scale") + "weight"
                mappings[name] = mappings.get(weight, weight)

        # Promote before the loaders capture each parameter's dtype; the computed
        # rope.inv_freq buffer would otherwise stay at the model's bf16.
        for name, tensor in [*self.named_parameters(), *self.named_buffers()]:
            # Pruned: the AdaLN path runs in FP32 (see MiniMaxH3AdaLayerNormModulation.local).
            pruned_fp32 = self.config.pruned and (
                ".adaln_proj." in name or name.startswith(("norm_out.linear", "norm_out.folded"))
            )
            if pruned_fp32 or _FP32_MODULES.intersection(name.split(".")):
                tensor.data = tensor.data.float()

        logged_casts: set = set()
        for name, param in self.named_parameters():
            set_weight_loader(
                param,
                cast_weight_loader(get_weight_loader(param), param.dtype, name, logged_casts),
            )

        checkpoint = SafetensorsCheckpoint(model_name_or_path, cache_dir)
        load_result = checkpoint.load_sharded_pipelined(tp_rank, tp_size, self, mappings, device)
        state_dict = load_result.state_dict
        self.load_state_dict(state_dict, strict=False, assign=True)
        if self.config.pruned and not bool(self.time_embedder.table.abs().sum() > 0):
            # A table left at zeros runs without error and denoises to noise.
            raise RuntimeError("The pruned checkpoint's time_embedder.table was not loaded")

        for block in self.transformer_blocks:
            block.attn.update_ring_bound()
        exact = [i for i, b in enumerate(self.transformer_blocks) if not b.attn.ring_bound_holds]
        if self.cp_size > 1 and exact:
            logger.info("Blocks %s attend over gathered K/V: the ring bound does not hold.", exact)


# Register the Spectrum adapter on import. spectrum does not import this module at all: it reaches
# the DiT through the instance it is handed.
try:
    from vllm_omni_neuron.diffusion.models.minimax_h3.spectrum import (
        register as _register_spectrum,
    )

    _register_spectrum()
except Exception as exc:  # pragma: no cover - Spectrum is optional
    logger.warning("Spectrum adapter for MiniMax-H3 not registered: %s", exc)
