# SPDX-License-Identifier: Apache-2.0
"""Neuron HunyuanVideo-1.5 DiT: attention, blocks, model, and weight loading."""

from __future__ import annotations

import contextlib
import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar, NamedTuple

import nki as _nki
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

# Pure-math submodules come from diffusers rather than vLLM-Omni: vLLM-Omni's RoPE returns half-dim
# cos/sin (for a RotaryEmbedding that doubles internally), which this module's apply_rotary_emb does not
# expect.
from diffusers.models.transformers.transformer_hunyuan_video15 import (
    HunyuanVideo15ByT5TextProjection,
    HunyuanVideo15PatchEmbed,
    HunyuanVideo15RotaryPosEmbed,
    HunyuanVideo15TimeEmbedding,
    HunyuanVideo15TokenRefiner,
)
from nkilib.core.attention.attention_cte import attention_cte
from nkilib.core.output_projection.output_projection_cte.output_projection_cte import (
    output_projection_cte,
)

# QKNormConfig is built inside the traced kernel below: a config object cannot be passed through the
# torch -> NKI kernel call (Dynamo cannot proxy it).
from nkilib.core.qkv.qkv import qkv
from nkilib.core.utils.common_types import (
    NormType,
    QKNormConfig,
    QKVOutputLayout,
)
from nkilib.experimental.attention.ring_attention_fwd import ring_attention_spmd_fwd
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.distributed.parallel_state import get_tp_group
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    fused_qkv_weight_loader,
    get_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
)
from vllm_omni.diffusion.distributed.parallel_state import (
    # Upstream's "sequence-parallel" group is the context-parallel group; named CP here.
    get_sp_group as get_cp_group,
)

from vllm_omni_neuron.diffusion.device import can_run_kernel
from vllm_omni_neuron.diffusion.distributed.parallel_state import (
    get_cp_replica_groups,
    get_tp_replica_groups,
    register_replica_groups,
)
from vllm_omni_neuron.diffusion.models.hunyuan_video_1_5.compile_utils import (
    await_on_host,
    compile_graph,
    compile_options,
    raise_recompile_limit,
)

# Vendored in-tree rather than taken from the base image's nkilib attention_const_max, which has no
# zero_keys argument: this model removes the padding keys from the softmax in-kernel. The name differs
# from the attention_const_max.py beside it, a larger variant used by the shared CP attention and FLUX;
# the nki_ prefix is avoided because .gitignore treats nki_* as compiler scratch.
from vllm_omni_neuron.kernels.hunyuan_video_1_5.nkilib.experimental.attention.attention_const_max_hunyuan import (
    attention_const_max,
)
from vllm_omni_neuron.kernels.hunyuan_video_1_5.nkilib.experimental.attention.ring_attention_const_max_fwd_hunyuan import (
    ring_attention_const_max_fwd,
)
from vllm_omni_neuron.kernels.hunyuan_video_1_5.nkilib.experimental.hunyuan_1_5.hunyuan_1_5_dit_post_attn import (
    hunyuan_1_5_dit_post_attn,
)
from vllm_omni_neuron.kernels.kernel_choice import device_reason, record_kernel_choice
from vllm_omni_neuron.lite_compat import is_lite_runtime, wrap_nki_kernel

logger = logging.getLogger(__name__)

# Logical-NeuronCore degree the kernels below accept. wrap_nki_kernel reads NEURON_LOGICAL_NC_CONFIG (unset
# means 2) when it builds a launcher and raises on any other value.
_LNC = 2


def _launcher(kernel):
    """``kernel``'s Lite launcher at ``_LNC``, built at import (no compiled region calls
    wrap_nki_kernel). At another LNC the model cannot run, but the module must still import: the
    pipeline registry imports every model package, so a server at LNC 1 (another model) loads it.
    The launcher then raises when called."""
    try:
        return wrap_nki_kernel(kernel, supported_lnc=(_LNC,))
    except ValueError as error:
        reason = str(error)

        def unsupported(*args, **kwargs):
            raise ValueError(f"HunyuanVideo-1.5 runs at LNC {_LNC}: {reason}")

        return unsupported


# ---------------------------------------------------------------------------
# Encoder-token assembly
# ---------------------------------------------------------------------------
def assemble_encoder_tokens(
    byt5_tokens: torch.Tensor,
    mllm_tokens: torch.Tensor,
    perm: torch.Tensor,
    out_mask: torch.Tensor,
) -> torch.Tensor:
    """Reorder the two encoder streams into one valid-first sequence.

    Args:
        byt5_tokens: ByT5 stream, ``[B, L_byt5, D]``.
        mllm_tokens: MLLM stream, ``[B, L_mllm, D]``.
        perm: gather permutation over the concatenated streams, ``[B, L_total]``.
        out_mask: validity mask, ``[B, L_total]``; slots that are ``False`` come back zeroed.

    Returns:
        Gathered tokens, ``[B, L_total, D]``.
    """
    concat = torch.cat([byt5_tokens, mllm_tokens], dim=1)
    index = perm.to(concat.device).unsqueeze(-1).expand(-1, -1, concat.shape[-1])
    gathered = torch.gather(concat, 1, index)
    return gathered * out_mask.to(gathered.device).unsqueeze(-1).to(gathered.dtype)


class EncoderTokenAssembler(nn.Module):
    """Module form of :func:`assemble_encoder_tokens` that first adds the MLLM type embedding."""

    # A submodule so the gather compiles as a graph: its own off Lite (see COMPILE_SUBMODULES), the
    # prologue's under Lite (see PROLOGUE_SUBMODULES). The type-embedding add is done here so it runs
    # in that graph rather than as an eager op between graphs.

    def forward(self, byt5_tokens, mllm_tokens, perm, out_mask, mllm_type_row):
        """Assemble the two conditioning streams into one sequence."""
        return assemble_encoder_tokens(byt5_tokens, mllm_tokens + mllm_type_row, perm, out_mask)


class AdalnProjector(nn.Module):
    """One block's ``(video, text)`` AdaLN projections of a batch of timestep embeddings, in fp32.

    Holds no parameters: the weights are inputs, so one compiled graph serves every block.
    """

    def forward(self, temb, w_video, b_video, w_text, b_text):
        # fp32 throughout, so the modulations are rounded once to the activation dtype where they are
        # used rather than at the projection.
        x = F.silu(temb.float())
        return (
            F.linear(x, w_video.float(), b_video.float()),
            F.linear(x, w_text.float(), b_text.float()),
        )


class OutputHead(nn.Module):
    """``norm_out`` + ``proj_out`` + the CP all-gather + unpatchify, as one compiled graph.

    Borrows the owning model's modules.
    """

    def __init__(self, model: nn.Module):
        super().__init__()
        object.__setattr__(self, "model", model)

    def forward(
        self, video, temb, video_len_full: int, batch: int, patch_grid: tuple[int, int, int]
    ):
        """Return the predicted noise ``[B, C, T, H, W]`` from the last block's CP-sharded video stream."""
        m = self.model
        # norm_out and proj_out are per-token, so they run on the local shard before the gather: each rank
        # computes 1/cp_size of the head, and the gather moves out_channels-wide rows instead of
        # inner_dim-wide ones. Every rank's shard is padded to the same length (_shard_for_cp), so the
        # pad rows are the gathered stream's tail, dropped after the gather.
        video = m.proj_out(m.norm_out(video, temb))
        if m.cp_size > 1:
            video = cp_all_gather(video, dim=1, group=m.cp_group)[:, :video_len_full]
        return m._unpatchify(video, batch, patch_grid)


# ---------------------------------------------------------------------------
# Collectives
#
# The parallel-state accessors are read at construction, never from a traced forward; every forward reads
# cached attributes instead.
# ---------------------------------------------------------------------------
def _all_reduce(x: torch.Tensor, group) -> torch.Tensor:
    """Sum ``x`` across ``group`` in place and return it."""
    dist.all_reduce(x, group=group)
    return x


# ---------------------------------------------------------------------------
# Context parallelism
# ---------------------------------------------------------------------------
def cp_all_gather(x: torch.Tensor, dim: int, group):
    """All-gather ``x`` along ``dim`` across ``group``; callers invoke it only when CP is active."""
    return group.all_gather(x.contiguous(), dim=dim)


#: Smallest per-rank video CP shard served. Much shorter shards leave the online-softmax ring block mostly
#: zero keys (its 256-row alignment plus the text padding), and removing that much mass from the
#: log-sum-exp loses accuracy.
_MIN_CP_SHARD_TOKENS = 128


def cp_shard_bounds(seq_len: int, size: int, rank: int) -> tuple[int, int, int]:
    """Return ``(start, end, chunk)`` for one rank's slice of ``seq_len``.

    Chunking is ceil-divided, so every rank gets ``chunk`` slots; trailing ranks' slices can be short or
    empty.
    """
    chunk = (seq_len + size - 1) // size
    start = rank * chunk
    end = min(start + chunk, seq_len)
    return start, max(end, start), chunk


def _cp_group_info() -> tuple[int, int, object | None]:
    """Return the CP ``(world_size, rank, group)``; ``group`` is None when CP is inactive (size 1)."""
    cp = get_cp_group()
    return cp.world_size, cp.rank_in_group, (cp if cp.world_size > 1 else None)


# Largest supported per-rank fused QKV width. tp=4 gives 3 * 4 * 128 = 1536; tp<4 exceeds it, which the
# attention asserts at construction rather than falling back to torch.
_NKI_QKV_MAX_FUSED_WIDTH = 2048

# Minimum rows to hand the fused QKV kernel: at S <= 96 and B*S <= 128 nkilib's qkv() dispatches to qkv_tkg,
# which does not apply QK-RMSNorm. The CP-sharded text stream under ring attention (text_len / cp rows) is that
# short. Padding up to it is exact, since every op in the kernel is per-token and the pad rows are sliced off.
_NKI_QKV_MIN_ROWS = 128


_KERNEL_REQUIRED_HINT = (
    "This model requires its NKI kernels and has no torch fallback. Run on a Neuron device with NKI "
    "kernels enabled and a supported configuration (tp=4, as in the shipped stage configs, and "
    "head_dim=128)."
)


# Block graph variants one process may compile: two softmax variants (const-max, online) x five text
# lengths (the pipeline's four encoder buckets and the full width) x eight geometries. The CP rank is
# fixed per process, so it adds none. The limit is process-wide, so it also covers the prologue graph,
# whose text shape is the MLLM crop bucket and the encoder bucket.
_BLOCK_GRAPH_VARIANTS_BUDGET = 2 * 5 * 8


def _check_kernel_eligible(name: str, x: torch.Tensor) -> bool:
    """Return whether kernel ``name`` can run on ``x``, recording it as the kernel choice."""
    if can_run_kernel(x):
        return record_kernel_choice(name, True, "eligible")
    return record_kernel_choice(name, False, device_reason(x))


@_nki.jit
def _hy_attn_cte_stats_jit(q, k, v, scale):
    return attention_cte(
        q,
        k,
        v,
        scale=scale,
        causal_mask=False,
        tp_q=True,
        tp_k=True,
        tp_out=False,
        cache_softmax=True,
    )


# Each kernel's Lite launcher is built at import, so no compiled region calls wrap_nki_kernel.
_launch_attn_cte_stats = _launcher(_hy_attn_cte_stats_jit)


def _attn_cte_stats(q, k, v, scale):
    """Online-softmax attention over unscaled, untransposed ``[B*H, S, D]`` q/k/v.

    Returns:
        ``(out, neg_max, sum_recip)``; the statistics are tiled ``[B*H, 128, ceil(S/128)]`` (query =
        tile * 128 + partition).
    """
    return _launch_attn_cte_stats(q, k, v, scale)


# softmax_max is a plain float: every const-max block passes the same constant, so it adds no recompiles.
@_nki.jit
def _hy_const_max_jit(q, k, v, softmax_max, softmax_scale, zero_keys):
    return attention_const_max(q, k, v, softmax_max, softmax_scale, zero_keys)


_launch_const_max = _launcher(_hy_const_max_jit)


def _nki_attention_const_max(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softmax_max: float,
    softmax_scale: float,
    zero_keys: torch.Tensor,
) -> torch.Tensor:
    """Maskless attention using a constant in place of each row's softmax max.

    Args:
        q, k, v: ``[N, d, Sq]``, ``[N, d, Sk]`` and ``[N, Sk, d]``.
        softmax_max: the constant max.
        softmax_scale: scale applied to the scores.
        zero_keys: ``[128, 1]`` fp32, every row the count of all-zero padding keys, which are removed
            from the softmax.

    Returns:
        Attention output, ``[N, Sq, d]``.
    """
    return _launch_const_max(q, k, v, softmax_max, softmax_scale, zero_keys)


@_nki.jit
def _hy_out_proj_jit(x, weight):
    return output_projection_cte(x, weight, bias=None)


_launch_out_proj = _launcher(_hy_out_proj_jit)


def _nki_output_projection(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Row-parallel output projection that fuses the head-flatten, ``[B, N, D, S]`` -> ``[B, S, H]``.

    No bias is applied: the caller adds the full bias after the all-reduce, matching
    :class:`RowLinear`.
    """
    return _launch_out_proj(x, weight)


_launch_post_attention = _launcher(hunyuan_1_5_dit_post_attn)


# ---------------------------------------------------------------------------
# Ring attention
# ---------------------------------------------------------------------------
def _lse_to_seq(lse: torch.Tensor, seqlen: int) -> torch.Tensor:
    """Reshape the ring kernel's tiled log-sum-exp into per-query order, ``[b, h, seqlen, 1]``."""
    b, h, part, grps = lse.shape
    return lse.permute(0, 1, 3, 2).reshape(b, h, part * grps, 1)[:, :, :seqlen]


def _divide_out_zero_keys(out, lse, seqlen: int, num_zero_keys: int | torch.Tensor):
    """Remove zero keys (zero K and V) from a ring-attention output's softmax denominator.

    Args:
        out: attention output from the kernel, its first ``seqlen`` query rows.
        lse: the kernel's tiled log-sum-exp.
        seqlen: query rows in ``out``, the leading rows of the kernel's query axis.
        num_zero_keys: zero keys across the whole ring, an int or a ``[B]`` tensor; an int of 0
            returns ``out`` unchanged.

    Returns:
        ``out`` as if the zero keys were absent.
    """
    if isinstance(num_zero_keys, int) and num_zero_keys <= 0:
        return out
    if isinstance(num_zero_keys, torch.Tensor):
        num_zero_keys = num_zero_keys.to(torch.float32).view(-1, 1, 1, 1)
    lse_seq = _lse_to_seq(lse, seqlen).to(torch.float32)
    # The kernel is maskless, so each zero key adds e^0 = 1 to the denominator exp(lse) and nothing
    # to the numerator. The real-key share is 1 - num_zero_keys * exp(-lse), in [0, 1]; the clamp
    # bounds the rescale for rows whose real keys carry almost no mass.
    denom = (1.0 - num_zero_keys * torch.exp(-lse_seq)).clamp_min(1e-2)
    return (out.to(torch.float32) / denom).to(out.dtype)


_launch_online_ring = _launcher(ring_attention_spmd_fwd)
_launch_ring_const_max = _launcher(ring_attention_const_max_fwd)


def _online_ring_attend(q, k, v, replica_groups, num_workers, scale):
    """Run nkilib's online-softmax ring attention over the local shard.

    Args:
        q, k, v: local query/key/value shards, 256-aligned on the sequence dim.
        replica_groups: global-rank partition the ring traverses.
        num_workers: ranks in the ring.
        scale: softmax scale.

    Returns:
        ``(out, lse)`` for the local shard.
    """
    # training=True also returns each row's log-sum-exp. The kernel is maskless, so it counts the zero
    # (padding) keys in the softmax denominator; _divide_out_zero_keys needs that denominator to remove
    # them.
    return _launch_online_ring(
        q=q,
        k=k,
        v=v,
        replica_groups=replica_groups,
        num_workers=num_workers,
        softmax_scale=scale,
        use_causal_mask=False,
        striped_input=False,
        training=True,
        tp_q=True,
        tp_k=True,
    )


#: Whether _end_ring_graph breaks the graph; apply_compiler clears it under Lite.
_END_GRAPH_AFTER_RING = True


def _end_ring_graph() -> None:
    """Off Lite, end the compiled graph after a ring attention kernel.

    The post-attention path, with its TP all-reduces, then compiles into the next graph.
    """
    # Off Lite (torch-neuronx at -O1) the ring's permutes otherwise land in a NEFF function of their own,
    # and on trn2's 16-chip, one-rank-per-chip hybrid rings the runtime needs a collective before the
    # permutes in the same NEFF function. The break keeps the probe all-gather in front of them.
    # Lite does not need it: its explicit compiler_args replace NEURON_CC_FLAGS, so it compiles at -O2, with
    # the kernel and the probe all-gather in one NEFF function. Without the break a const-max ring block is
    # one Lite graph.
    if _END_GRAPH_AFTER_RING:
        _allowed_graph_break()


def _start_ring_graph() -> None:
    """Start a new compiled graph for the online ring's probe all-gather and kernel."""
    # The break keeps the block's projections and their head-major re-layout (RoPE, the V concat) out
    # of the ring kernel's graph, so neuronx-cc does not lower that re-layout into 2-byte DMA runs. It
    # is unconditional, at every CP degree. The const-max ring needs none: it reads the projection in
    # place and applies RoPE itself.
    _allowed_graph_break()


def _allowed_graph_break() -> None:
    """Break the graph, one of a ring block's deliberate breaks (see ``apply_compiler``)."""
    with torch._dynamo.error_on_graph_break(False):
        _break_graph()


@torch._dynamo.disable
def _break_graph() -> None:
    """Do nothing; a call to a Dynamo-disabled function is a graph break."""


@_nki.jit
def _qkv_norm_qk_jit(x, fused_w, fused_b, gamma, bias, q_gamma, k_gamma, num_heads, head_dim, eps):
    # The config carries only the norm types and eps; the gammas go in as qkv()'s flat
    # qk_norm_pre_rope_{q,k}_gamma parameters, which qkv() writes onto the config, replacing any gammas
    # set on the config itself.
    cfg = QKNormConfig(eps=eps)
    cfg.q_norm = NormType.RMS_NORM
    cfg.k_norm = NormType.RMS_NORM
    return qkv(
        x,
        fused_w,
        output_layout=QKVOutputLayout.BSD,
        bias=fused_b,
        fused_norm_type=NormType.LAYER_NORM,
        gamma_norm_weights=gamma,
        layer_norm_bias=bias,
        norm_eps=eps,
        qk_norm_pre_rope=cfg,
        qk_norm_pre_rope_q_gamma=q_gamma,
        qk_norm_pre_rope_k_gamma=k_gamma,
        num_q_heads=num_heads,
        num_kv_heads=num_heads,
        d_head=head_dim,
        load_input_with_DMA_transpose=True,
        use_auto_allocation=True,
    )


_launch_qkv_norm = _launcher(_qkv_norm_qk_jit)


def _nki_fused_qkv_norm(
    x: torch.Tensor,
    fused_w: torch.Tensor,
    fused_b: torch.Tensor,
    gamma: torch.Tensor,
    bias: torch.Tensor,
    num_heads: int,
    head_dim: int,
    eps: float,
    q_gamma: torch.Tensor,
    k_gamma: torch.Tensor,
) -> torch.Tensor:
    """Fused LayerNorm + AdaLN modulation + QKV projection + QK-RMSNorm in one call.

    Args:
        x: input activations.
        fused_w, fused_b: concatenated QKV weight and bias.
        gamma, bias: AdaLN modulation, ``1 + scale`` and ``shift``, as ``[1, H]``.
        num_heads, head_dim: per-rank head geometry.
        eps: norm epsilon.
        q_gamma, k_gamma: QK-RMSNorm gammas.

    Returns:
        Fused QKV output, ``[*x.shape[:-1], fused_w.shape[-1]]``.
    """
    # gamma = 1 + scale and bias = shift reproduce AdaLayerNormZero exactly, since its inner LayerNorm is
    # affine-free. The [1, H] modulation shapes require one modulation for the whole batch.
    # RoPE is applied afterwards in fp32 (in torch, or inside the const-max ring kernel): the kernel's fused
    # RoPE expects the half-split channel layout and rotates in bf16, which is not accurate enough.
    return _launch_qkv_norm(
        x,
        fused_w,
        fused_b,
        gamma,
        bias,
        q_gamma,
        k_gamma,
        num_heads,
        head_dim,
        eps,
    )


# The constant every screened-in block hands the const-max kernel. Softmax is shift-invariant, so it only
# moves the safe window: larger admits hotter blocks but pushes rows with low scores towards denominator
# underflow.
_CONST_MAX_FIXED_VALUE = 15.0

# Largest worst-case score a block may have and still use the const-max kernel: exp() overflows above
# ~88.7 in fp32 and bf16, and the softmax sum needs headroom for ln(key count) + ln(max|v|) on top of its
# largest term. The 18 reserved here leave room for ln(key count) of about 11.6 at the largest supported
# geometry (720p, 121 frames) plus ln(max|v|).
_CONST_MAX_SCORE_LIMIT = _CONST_MAX_FIXED_VALUE + 88.0 - 18.0


def const_max_is_safe(gamma_q: torch.Tensor, gamma_k: torch.Tensor, head_dim: int) -> bool:
    """Return whether ``_CONST_MAX_FIXED_VALUE`` can stand in for every row's softmax max in this block.

    Args:
        gamma_q, gamma_k: QK-norm gammas, already the worst case over both streams, since a query
            attends video and text keys jointly.
        head_dim: attention head dimension.

    Returns:
        True when no score can overflow ``exp(s - _CONST_MAX_FIXED_VALUE)``.
    """
    # Overflow only. After QK-RMSNorm each q, k is gamma * x with |x|^2 <= d, and the interleaved RoPE
    # rotates the dimension pairs (2i, 2i+1) together, so each pair's norm is at most its larger gamma times
    # |x_pair|. Cauchy-Schwarz per pair then bounds every scaled score by
    # sqrt(d) * max_pairs(gamma_q_pair * gamma_k_pair) for any input. Underflow needs every score of a row far
    # below const_max, so it is not screened.
    pair_gamma_q = gamma_q.detach().float().abs().flatten().view(-1, 2).max(dim=1).values
    pair_gamma_k = gamma_k.detach().float().abs().flatten().view(-1, 2).max(dim=1).values
    score_bound = math.sqrt(head_dim) * (pair_gamma_q * pair_gamma_k).max().item()
    return score_bound <= _CONST_MAX_SCORE_LIMIT


# ---------------------------------------------------------------------------
# Tensor-parallel building blocks
#
# All weights are stored transposed relative to the checkpoint, so forward is a plain matmul.
# ---------------------------------------------------------------------------
class QKNormGamma(nn.Module):
    """Load target for one QK-norm gamma (``norm_q.weight`` etc.), over the head dimension, replicated
    across TP ranks.

    Has no ``forward``: the fused QKV kernel applies the norm, taking this gamma as a parameter.
    """

    def __init__(self, head_dim: int):
        """Create the gamma over ``head_dim``."""
        super().__init__()
        self.weight = nn.Parameter(torch.ones(head_dim))


class ColumnLinear(nn.Module):
    """Linear layer whose output dimension is sharded across TP ranks.

    Weight is stored as ``[in_features, out_per_rank]``; each rank produces its own slice of the output.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        """Create the layer, requiring ``out_features`` to divide evenly across TP ranks."""
        super().__init__()
        self.tp_size = get_tensor_model_parallel_world_size()
        assert out_features % self.tp_size == 0, (
            f"out_features {out_features} not divisible by tp_size {self.tp_size}"
        )
        self.out_per_rank = out_features // self.tp_size
        self.weight = nn.Parameter(torch.empty(in_features, self.out_per_rank))
        self.bias = nn.Parameter(torch.empty(self.out_per_rank)) if bias else None
        # Shard kind is encoded by the class (the loader attached here), so the framework needs no name table.
        set_weight_loader(
            self.weight,
            sharding_weight_loader(
                shard_dim=1,
                shard_size=self.out_per_rank,
                num_shards=self.tp_size,
                is_storage_transposed=True,
            ),
        )
        if self.bias is not None:
            set_weight_loader(
                self.bias,
                sharding_weight_loader(
                    shard_dim=0, shard_size=self.out_per_rank, num_shards=self.tp_size
                ),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project ``x``, returning this rank's slice of the output."""
        y = torch.matmul(x, self.weight)
        if self.bias is not None:
            y = y + self.bias
        return y


class RowLinear(nn.Module):
    """Linear layer whose input dimension is sharded across TP ranks, summing partial results.

    Weight is stored as ``[in_per_rank, out_features]``. The bias is the full, unscaled checkpoint bias,
    added after the all-reduce, so it must not be loaded with ``tp_loaders.row_bias_loader``, which
    pre-scales the bias by ``1 / tp_size``.

    At TP 4 the post-attention kernel takes this layer's weight and bias instead and adds
    ``bias / tp_size`` on every rank before its own reduction.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        """Create the layer, requiring ``in_features`` to divide evenly across TP ranks."""
        super().__init__()
        self.tp_size = get_tensor_model_parallel_world_size()
        self.tp_group = get_tp_group().device_group
        assert in_features % self.tp_size == 0, (
            f"in_features {in_features} not divisible by tp_size {self.tp_size}"
        )
        self.in_per_rank = in_features // self.tp_size
        self.weight = nn.Parameter(torch.empty(self.in_per_rank, out_features))
        self.bias = nn.Parameter(torch.empty(out_features)) if bias else None
        # The row bias is replicated (added on every rank after the all-reduce), so it uses an identity loader.
        set_weight_loader(
            self.weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.in_per_rank,
                num_shards=self.tp_size,
                is_storage_transposed=True,
            ),
        )
        if self.bias is not None:
            set_weight_loader(self.bias, SafetensorsWeightLoader())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project ``x``, sum the partial results across TP ranks, then add the bias."""
        return self.reduce_and_bias(torch.matmul(x, self.weight))

    def reduce_and_bias(self, y: torch.Tensor) -> torch.Tensor:
        """All-reduce partial matmul results across TP ranks, then add the full bias."""
        # Added after the reduce, so the full bias applies once.
        if self.tp_size > 1:
            y = _all_reduce(y, self.tp_group)
        if self.bias is not None:
            y = y + self.bias
        return y


class NeuronFeedForward(nn.Module):
    """Feed-forward network, attribute-named to match diffusers' ``net.0.proj`` / ``net.2`` keys.

    Column-parallel up-projection paired with a row-parallel down-projection, so one all-reduce covers
    both. This is not the TokenRefiner's feed-forward, which uses a different activation.
    """

    def __init__(self, dim: int, mult: float = 4.0, dim_out: int | None = None):
        """Build the network with inner size ``dim * mult``, output ``dim_out`` or ``dim``."""
        super().__init__()
        inner = int(dim * mult)
        self.net_0_proj = ColumnLinear(dim, inner, bias=True)
        self.net_2 = RowLinear(inner, dim_out or dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the network to already-normalised input."""
        # tanh approximation, matching diffusers' "gelu-approximate" activation for these blocks, evaluated
        # on an fp32 input for accuracy and cast back to the activation dtype.
        return self.net_2(F.gelu(self.net_0_proj(x).float(), approximate="tanh").to(x.dtype))


def _joint_buffer(video, text, length: int, text_start: int, text_count: int) -> torch.Tensor:
    """Return ``video`` followed by ``text_count`` rows of ``text`` from ``text_start``, zero-padded to
    ``length`` rows, ``[B, H, length, D]``."""
    b, h, video_len, d = video.shape
    buf = video.new_zeros(b, h, length, d)
    buf[:, :, :video_len, :] = video
    if text_count > 0:
        buf[:, :, video_len : video_len + text_count, :] = text[
            :, :, text_start : text_start + text_count, :
        ]
    return buf


class _RingAttention:
    """Attention strategy under CP: K/V stay local and the kernel rings them between ranks.

    Const-max softmax when the block calibrated a constant, online softmax otherwise. Stateless: the
    owning attention module is passed in as ``attn``.
    """

    __slots__ = ()

    def attend(
        self,
        attn,
        q,
        k,
        v,
        text_q,
        text_k,
        text_v,
        video_len,
        num_text_padding_tokens=0,
        const_max_ring_inputs=None,
    ):
        """Run joint attention over the local shard.

        Args:
            attn: the owning :class:`NeuronDualStreamAttention`.
            q, k, v: video-stream projections for this rank.
            text_q, text_k, text_v: text-stream projections.
            video_len: video sequence length.
            num_text_padding_tokens: padding slots of the text bucket across the whole text stream,
                ``[B]`` or 0; their keys and values are already zero.
            const_max_ring_inputs: ``(qkv, rotary_emb, v_pad)``, what the const-max ring reads
                instead of q, k and v: the video stream's ``[B, S, 3*H*D]`` projection, its ``(cos,
                sin)`` or None, and v's trailing rows with this rank's pad rows zeroed, or None.

        Returns:
            The unprojected joint output, ``[B, H, S, D]``: this rank's video tokens, then its text
            tokens.
        """
        if not _check_kernel_eligible("hunyuan_ring_attention", q):
            raise RuntimeError(
                f"ring attention kernel cannot run: can_run_kernel is false (NKI kernels disabled, CPU "
                f"mode, or a CPU tensor). {_KERNEL_REQUIRED_HINT}"
            )
        b, h, _, d = q.shape
        text_len = text_q.shape[2]
        seq_len = video_len + text_len
        # Zero keys across the ring, removed from the softmax denominator by the const-max kernel or by
        # _divide_out_zero_keys: the video pad rows, the text padding tokens, the de-duplicated text copies
        # (below), and the online ring's alignment padding. Every masking step branches only on values equal
        # across ranks, so every rank issues the same collective sequence, which NRT matches by position.
        num_zero_keys = attn._video_pad_total + num_text_padding_tokens

        # De-duplicate replicated text keys: unsharded text would appear cp_size times around the ring and
        # over-weight conditioning, so each rank keeps a disjoint strided slice and zeroes the rest.
        if attn._ring_text_replicated and text_len:
            num_zero_keys += text_len * (attn.cp_size - 1)
            slot = torch.arange(text_len, device=text_k.device)
            own_slots = ((slot % attn.cp_size) == attn.cp_rank)[None, None, :, None]
            text_k = torch.where(own_slots, text_k, torch.zeros_like(text_k))
            text_v = torch.where(own_slots, text_v, torch.zeros_like(text_v))

        # Both kernels are preceded by a tiny all-gather on the CP group: on trn2's hybrid ring (CP
        # groups of one rank on each of 16 chips) the runtime needs a collective (all-gather or all-reduce)
        # to run on the group before the kernel's permutes in the NEFF. Multiplying by zero keeps it in the
        # graph without affecting the result.
        #
        # The graph breaks and the code before them stay in this frame, since moving either into a helper
        # changes the block's graphs: off Lite (no nested graph breaks) every frame enclosing a break is
        # split into graphs of its own, and under Lite the values live across a break become graph outputs.
        if attn._const_max is not None:
            out = self._attend_const_max(
                attn, q, text_q, text_k, text_v, num_zero_keys, const_max_ring_inputs
            )
            _end_ring_graph()
            return out

        # nkilib's online ring takes head-major shards aligned to 256 rows; the const-max ring takes any
        # length. With training=True (for the LSE), ring_attention_spmd_fwd requires a whole last query
        # group, and with an odd batch x heads count and >= 1024 rows LNC2 splits the sequence in two, so
        # the length must be a multiple of 256.
        aligned_len = seq_len + (-seq_len) % 256
        num_zero_keys = num_zero_keys + (aligned_len - seq_len) * attn.cp_size
        alignment_padding = (
            [q.new_zeros(b, h, aligned_len - seq_len, d)] if aligned_len > seq_len else []
        )
        q_joint, k_joint, v_joint = (
            torch.cat([video, text, *alignment_padding], dim=2)
            for video, text in ((q, text_q), (k, text_k), (v, text_v))
        )
        _start_ring_graph()
        out, lse = self._attend_online(attn, q_joint, k_joint, v_joint)
        _end_ring_graph()
        return _divide_out_zero_keys(out[:, :, :seq_len], lse, seq_len, num_zero_keys)

    def _attend_const_max(
        self, attn, q, text_q, text_k, text_v, num_zero_keys, const_max_ring_inputs
    ):
        """Run the const-max ring kernel; returns the joint output, ``[B, H, S, D]``."""
        # The kernel reads Q, K and V in place from the raw projection (token-major; it de-interleaves the
        # heads and applies RoPE itself), then the text rows from small token-major tails. q, k and v go
        # unused and drop out of the graph, so no op re-lays-out the projection in the ring kernel's
        # NEFF (see _start_ring_graph).
        _, num_heads, _, head_dim = q.shape
        qkv, rotary_emb, v_pad = const_max_ring_inputs
        q_tail, k_tail, v_tail = (t.transpose(1, 2) for t in (text_q, text_k, text_v))
        if v_pad is not None:
            v_tail = torch.cat([v_pad.transpose(1, 2), v_tail], dim=1)
        probe = cp_all_gather(q_tail[:, :1, :1, :1].contiguous(), dim=1, group=attn.cp_group)
        cos, sin = rotary_emb if rotary_emb is not None else (None, None)
        proj = qkv.unflatten(-1, (-1, head_dim))  # heads [q | k | v], num_heads each
        # The kernel has no mask, so it removes the zero keys itself: each scores 0 and adds exp(0 -
        # softmax_max) to every row's sum. It takes one count for every head and batch row, but
        # num_text_padding_tokens is per batch row ([B]); batch is 1 because each CFG branch is a separate
        # DiT call.
        assert not isinstance(num_zero_keys, torch.Tensor) or num_zero_keys.numel() == 1, (
            "the const-max ring kernel takes one zero-key count, so it needs batch 1"
        )
        zero_keys = torch.zeros(128, 1, dtype=torch.float32, device=q.device) + num_zero_keys
        return _launch_ring_const_max(
            q=proj,
            k=proj,
            v=proj,
            k_head_offset=num_heads,
            v_head_offset=2 * num_heads,
            q_tail=q_tail + probe.sum() * 0.0,
            k_tail=k_tail,
            v_tail=v_tail,
            num_heads=num_heads,
            rope_cos=cos,
            rope_sin=sin,
            softmax_max=attn._const_max,
            replica_groups=attn.cp_replica_groups,
            softmax_scale=attn.scale,
            zero_keys=zero_keys,
        )

    def _attend_online(self, attn, q, k, v):
        """Run nkilib's online-softmax ring over the aligned joint shards; returns ``(out, lse)``."""
        probe = cp_all_gather(q[:, :, :1, :1].contiguous(), dim=2, group=attn.cp_group)
        q = q + probe.sum() * 0.0
        return _online_ring_attend(q, k, v, attn.cp_replica_groups, attn.cp_size, attn.scale)


class _KvGatherAttention:
    """Attention strategy that all-gathers K/V across CP ranks (``enable_ring_attention: false``), and the
    only one without CP: joint attention over the ``[video; text]`` sequence.

    Same contract as :class:`_RingAttention`, with the owning module passed in as ``attn``. These two
    classes cover only the ring on/off choice; the softmax variant is chosen per block by
    ``calibrate_const_max``.
    """

    __slots__ = ()

    def assemble_joint_qkv(self, attn, q, k, v, text_q, text_k, text_v):
        """Build one ``[video; text]`` sequence per stream for maskless joint attention.

        Args:
            attn: the owning :class:`NeuronDualStreamAttention`.
            q, k, v: video-stream projections for this rank.
            text_q, text_k, text_v: text-stream projections.

        Returns:
            ``(q, k, v, q_unpadded_len, num_padding_keys)``. K is returned as ``[B, H, D, s_kv]``,
            the layout the const-max kernel wants; V stays ``[B, H, s_kv, D]``. ``q_unpadded_len``
            is the length to strip back to after attention; ``num_padding_keys`` counts the all-zero
            keys that are not real video or text tokens (alignment padding and the video pad rows).
        """
        q_unpadded_len = q.shape[2] + text_q.shape[2]
        if attn.cp_size == 1:
            q = torch.cat([q, text_q], dim=2)
            k = torch.cat([k, text_k], dim=2).transpose(-1, -2).contiguous()
            v = torch.cat([v, text_v], dim=2)
            return q, k, v, q_unpadded_len, 0
        # Q keeps the full text, so every rank produces the same text output and no gather is needed.
        q_len = q_unpadded_len + (-q_unpadded_len) % 128
        q = _joint_buffer(q, text_q, q_len, 0, text_q.shape[2])
        k, v, num_padding_keys = self._pad_and_gather_kv(attn, k, v, text_k, text_v)
        return q, k, v, q_unpadded_len, num_padding_keys

    def _pad_and_gather_kv(self, attn, k, v, text_k, text_v):
        """All-gather each rank's video keys and values with its own chunk of the replicated text.

        Returns:
            ``(k, v, num_padding_keys)``: K as ``[B, H, D, s_kv]``, V as ``[B, H, s_kv, D]``, and the
            count of gathered keys that are all-zero padding rather than real video or text tokens.
        """
        # - Each rank contributes only its own disjoint text chunk to K/V, because text is replicated and
        #   contributing all of it would stack each key cp_size times and over-weight conditioning.
        # - Per-rank key buffers align to 128 // cp_size, which still leaves the gathered length
        #   128-divisible as the kernels require, while cutting zero-key padding by cp_size.
        b, h, video_len, d = k.shape
        text_len = text_k.shape[2]
        kv_align = 128 // attn.cp_size if 128 % attn.cp_size == 0 else 128
        text_start, text_end, text_chunk = cp_shard_bounds(text_len, attn.cp_size, attn.cp_rank)
        kv_len = video_len + text_chunk
        kv_len = kv_len + (-kv_len) % kv_align
        k_local = _joint_buffer(k, text_k, kv_len, text_start, text_end - text_start)
        v_local = _joint_buffer(v, text_v, kv_len, text_start, text_end - text_start)

        flat_len = b * h * kv_len * d
        k_gathered = cp_all_gather(k_local.reshape(flat_len), dim=0, group=attn.cp_group)
        v_gathered = cp_all_gather(v_local.reshape(flat_len), dim=0, group=attn.cp_group)
        kv_len_full = kv_len * attn.cp_size
        k = (
            k_gathered.reshape(attn.cp_size, b, h, kv_len, d)
            .permute(1, 2, 4, 0, 3)
            .reshape(b, h, d, kv_len_full)
        )
        v = (
            v_gathered.reshape(attn.cp_size, b, h, kv_len, d)
            .permute(1, 2, 0, 3, 4)
            .reshape(b, h, kv_len_full, d)
        )
        real_video = video_len * attn.cp_size - attn._video_pad_total
        return k, v, kv_len_full - real_video - text_len

    def attend(
        self,
        attn,
        q,
        k,
        v,
        text_q,
        text_k,
        text_v,
        video_len,
        num_text_padding_tokens=0,
        const_max_ring_inputs=None,
    ):
        """Run joint attention for one block.

        Args:
            attn: the owning :class:`NeuronDualStreamAttention`.
            q, k, v: video-stream projections for this rank.
            text_q, text_k, text_v: text-stream projections (the whole, replicated text stream under
                CP).
            video_len: unused (see :meth:`_RingAttention.attend`).
            num_text_padding_tokens: padding slots of the text bucket, ``[B]`` or 0; their keys and
                values are already zero.
            const_max_ring_inputs: unused (see :meth:`_RingAttention.attend`).

        Returns:
            The unprojected joint output, ``[B, H, S, D]``: the video tokens, then the text tokens.
        """
        if not _check_kernel_eligible("hunyuan_attention", q):
            raise RuntimeError(
                f"joint attention kernel cannot run: can_run_kernel is false (NKI kernels disabled, CPU "
                f"mode, or a CPU tensor). {_KERNEL_REQUIRED_HINT}"
            )
        q, k, v, q_unpadded_len, num_padding_keys = self.assemble_joint_qkv(
            attn, q, k, v, text_q, text_k, text_v
        )
        out = self.joint_attention(attn, q, k, v, num_padding_keys + num_text_padding_tokens)
        return out[:, :, :q_unpadded_len]

    def joint_attention(self, attn, q, k, v, num_zero_keys=0):
        """Attend over the joint sequence, dispatching to whichever kernel the block calibrated.

        Args:
            attn: the owning :class:`NeuronDualStreamAttention`.
            q: queries, ``[B, H, S, D]``.
            k: keys, ``[B, H, D, s_kv]``.
            v: values, ``[B, H, s_kv, D]``.
            num_zero_keys: all-zero (padding) keys in ``k`` / ``v``, an int or a ``[B]`` tensor;
                they are removed from the softmax, as if absent. Batch 1 only when it is a tensor.

        Returns:
            Attention output, ``[B, H, S, D]``.
        """
        b, h, s, d = q.shape
        s_kv = k.shape[-1]
        # The const-max kernel's shape requirements are checked here so unsupported shapes fall through to
        # the online-softmax kernel instead of failing the kernel's asserts.
        if isinstance(num_zero_keys, torch.Tensor):
            # One count per batch row, but both paths below apply one count to every row, so batch must
            # be 1.
            assert num_zero_keys.numel() == 1, (
                "joint attention takes one zero-key count, so it needs batch 1"
            )
            num_zero_keys = num_zero_keys.to(torch.float32).reshape(1)
        if attn._const_max is not None and d == 128 and s_kv % 128 == 0:
            return self._attend_const_max(attn, q, k, v, b, h, s, d, s_kv, num_zero_keys)
        return self._attend_cte(attn, q, k, v, b, h, s, d, s_kv, num_zero_keys)

    def _attend_const_max(self, attn, q, k, v, b, h, s, d, s_kv, num_zero_keys):
        """Attend using the constant-max kernel; ``q`` must not be pre-scaled.

        Returns:
            Attention output, ``[B, H, S, D]``.
        """
        # Q goes over whole: the kernel tiles the query axis itself and bounds Sq only by Sq >= 1, so an
        # outer tiling loop would add a NEFF per tile shape and shrink the Sq the kernel shards over.
        # *_heads: batch and heads merged into one leading axis, one matrix per head, as the kernel
        # takes them.
        q_heads = q.reshape(b * h, s, d).transpose(1, 2).contiguous()
        k_heads = k.reshape(b * h, d, s_kv)
        v_heads = v.reshape(b * h, s_kv, d).contiguous()
        zero_keys = (
            torch.zeros(128, 1, dtype=torch.float32, device=q.device) + num_zero_keys
        ).contiguous()
        out = _nki_attention_const_max(
            q_heads, k_heads, v_heads, attn._const_max, attn.scale, zero_keys
        )
        return out.reshape(b, h, s, d)

    def _attend_cte(self, attn, q, k, v, b, h, s, d, s_kv, num_zero_keys):
        """Attend using the online-softmax kernel, for blocks where a constant max is not safe.

        Returns:
            Attention output, ``[B, H, S, D]``.
        """
        k_heads = k.reshape(b * h, d, s_kv).transpose(1, 2).contiguous()
        q_heads = q.reshape(b * h, s, d)
        # The statistics outputs need a 128-multiple query length, which only the unsharded assembly can
        # miss. Query rows are independent, so zero rows pad exactly and are sliced off.
        s_padded = s + (-s) % 128
        if s_padded != s:
            q_padded = q_heads.new_zeros(b * h, s_padded, d)
            q_padded[:, :s] = q_heads
            q_heads = q_padded
        out, neg_max, sum_recip = _attn_cte_stats(
            q_heads, k_heads, v.reshape(b * h, s_kv, d), attn.scale
        )
        out = out[:, :s]
        # Statistics are tiled [B*H, 128, ceil(S/128)] with query = tile * 128 + partition. Each zero key
        # scores 0, so it adds exp(0 - row max) to the row's denominator and nothing to the numerator.
        neg_max = neg_max.permute(0, 2, 1).reshape(b * h, -1)[:, :s, None].to(torch.float32)
        sum_recip = sum_recip.permute(0, 2, 1).reshape(b * h, -1)[:, :s, None].to(torch.float32)
        zero_share = (num_zero_keys * torch.exp(neg_max) * sum_recip).clamp_max(0.99)
        out = (out.to(torch.float32) / (1.0 - zero_share)).to(q.dtype)
        return out.reshape(b, h, s, d)


class NeuronDualStreamAttention(nn.Module):
    """Joint attention over the concatenated video and text streams, sharded by head.

    Each stream has its own projections and QK-norm. RoPE is applied to the video stream only, before
    concatenation.
    """

    def __init__(
        self,
        dim: int,
        heads: int,
        head_dim: int,
        eps: float = 1e-6,
        enable_ring_attention: bool = True,
    ):
        """``enable_ring_attention``: ring attention whenever CP is active; ``False`` selects K/V
        all-gather."""
        super().__init__()
        self.tp_size = get_tensor_model_parallel_world_size()
        assert heads % self.tp_size == 0, f"heads {heads} not divisible by tp {self.tp_size}"
        self.heads_per_rank = heads // self.tp_size
        self.head_dim = head_dim
        self.eps = eps
        self.scale = 1.0 / math.sqrt(head_dim)
        inner = heads * head_dim

        # _ring_text_replicated has no default: the transformer publishes it per forward, and a default would
        # mask a failure to publish. _video_pad_total is published the same way; its default serves a
        # module driven on its own.
        self._video_pad_total = 0
        self.cp_size, self.cp_rank, self.cp_group = _cp_group_info()
        self.cp_replica_groups = None
        if self.cp_size > 1:
            self.cp_replica_groups = get_cp_replica_groups(self.tp_size, self.cp_size)

        # One projection per stream, holding q/k/v concatenated.
        self.fused_qkv_img = ColumnLinear(dim, 3 * inner, bias=True)
        self.norm_q = QKNormGamma(head_dim)
        self.norm_k = QKNormGamma(head_dim)
        self.to_out_0 = RowLinear(inner, dim, bias=True)

        self.fused_qkv_txt = ColumnLinear(dim, 3 * inner, bias=True)
        self.norm_added_q = QKNormGamma(head_dim)
        self.norm_added_k = QKNormGamma(head_dim)
        self.to_add_out = RowLinear(inner, dim, bias=True)

        # Replace ColumnLinear's generic loader with one that builds q|k|v from the checkpoint's three
        # separate tensors.
        inner_per_rank = self.heads_per_rank * self.head_dim
        for proj in (self.fused_qkv_img, self.fused_qkv_txt):
            set_weight_loader(
                proj.weight,
                fused_qkv_weight_loader(
                    q_size=inner_per_rank,
                    kv_size=inner_per_rank,
                    shard_dim=1,
                    num_shards=self.tp_size,
                    is_storage_transposed=True,
                ),
            )
            set_weight_loader(proj.bias, _fused_qkv_bias_loader(inner_per_rank, self.tp_size))

        # The supported width is stricter than the kernel's own limit (qkv_cte allows I <= 4096).
        assert 3 * self.heads_per_rank * self.head_dim <= _NKI_QKV_MAX_FUSED_WIDTH, (
            f"fused QKV+norm kernel refused: per-rank fused width "
            f"3*{self.heads_per_rank}*{self.head_dim} = {3 * self.heads_per_rank * self.head_dim} "
            f"exceeds the supported limit {_NKI_QKV_MAX_FUSED_WIDTH} "
            f"(tp_size={self.tp_size}; tp=4 gives 1536). {_KERNEL_REQUIRED_HINT}"
        )

        # The transport depends on topology and enable_ring_attention; the softmax variant depends on the
        # weights and is set by calibrate_const_max.
        self._use_ring = enable_ring_attention and self.cp_size > 1
        self._attn_strategy = _RingAttention() if self._use_ring else _KvGatherAttention()
        # None (online softmax) until calibrate_const_max's safety check passes, so an uncalibrated block
        # cannot reach the const-max kernel. Both transports read it.
        self._const_max = None

    def _split_heads(self, t: torch.Tensor) -> torch.Tensor:
        """Reshape ``[B, S, H*D]`` to ``[B, H, S, D]`` using this rank's head count."""
        b, s, _ = t.shape
        return t.view(b, s, self.heads_per_rank, self.head_dim).transpose(1, 2)

    def _qk_norms(self, stream: str):
        """Return the ``(q_norm, k_norm)`` modules for the ``'video'`` or ``'text'`` stream."""
        if stream == "video":
            return self.norm_q, self.norm_k
        return self.norm_added_q, self.norm_added_k

    def _project_qkv(self, x: torch.Tensor, stream: str, norm_parts: tuple):
        """Project one stream to its fused QKV, with the AdaLN modulation and QK-norm applied.

        Args:
            x: stream activations.
            stream: ``'video'`` or ``'text'``, selecting which stream's weights to use.
            norm_parts: the AdaLN modulation ``(1 + scale, shift)``.

        Returns:
            The fused ``[..., 3 * heads_per_rank * head_dim]`` projection; :meth:`_split_qkv` splits it.

        Raises:
            RuntimeError: if the fused kernel cannot run for this stream.
        """
        # Raises rather than falling back to torch: the kernel is the only code that applies QK-norm
        # (QKNormGamma is checkpoint storage with no forward), so a fallback would silently return
        # unnormalised Q/K.
        if not _check_kernel_eligible("hunyuan_qkv", x):
            raise RuntimeError(
                f"fused QKV+norm kernel cannot run for the {stream!r} stream: can_run_kernel is false "
                f"(NKI kernels disabled, CPU mode, or a CPU tensor). {_KERNEL_REQUIRED_HINT}"
            )
        proj = self.fused_qkv_img if stream == "video" else self.fused_qkv_txt
        w = proj.weight
        b = proj.bias.unsqueeze(0)
        # The kernel wants per-channel [1, H] modulation. AdaLN is batch-uniform (one timestep per call),
        # so every row is equal and slicing to the first sample is exact.
        gamma, bias = norm_parts
        if gamma.shape[0] > 1:
            gamma, bias = gamma[0:1], bias[0:1]
        qn, kn = self._qk_norms(stream)
        # See _NKI_QKV_MIN_ROWS.
        rows = x.shape[-2]
        pad_rows = max(_NKI_QKV_MIN_ROWS - rows, 0)
        if pad_rows:
            x = F.pad(x, (0, 0, 0, pad_rows))
        out = _nki_fused_qkv_norm(
            x.contiguous(),
            w,
            b,
            gamma.contiguous(),
            bias.contiguous(),
            self.heads_per_rank,
            self.head_dim,
            self.eps,
            qn.weight.detach().unsqueeze(0).contiguous(),
            kn.weight.detach().unsqueeze(0).contiguous(),
        )
        if pad_rows:
            out = out[..., :rows, :]
        return out

    def _split_qkv(self, t: torch.Tensor):
        """Split a ``[..., 3*out]`` projection output into its ``(q, k, v)`` thirds."""
        o = t.shape[-1] // 3
        return t[..., :o], t[..., o : 2 * o], t[..., 2 * o :]

    def calibrate_const_max(self) -> None:
        """Choose this block's softmax variant: const-max when its safety check passes, online otherwise.

        Must run outside the compiled region, since it reduces over the weights and writes attributes.
        """

        # The bound must cover both streams, because a query attends video and text keys jointly. Taking
        # the elementwise max of the two streams' gammas does that; the video stream's alone would
        # under-bound the text scores.
        # On the host: after a device-targeted load the gammas are device-resident. On the device these
        # reductions would be eager ops (under Lite, its per-op CPU fallback), and the check's .item()
        # reads them back anyway. Load time only: four [head_dim] copies per block.
        def gamma(norm):
            return norm.weight.detach().cpu().float().abs()

        gamma_q = torch.maximum(gamma(self.norm_q), gamma(self.norm_added_q))
        gamma_k = torch.maximum(gamma(self.norm_k), gamma(self.norm_added_k))
        safe = const_max_is_safe(gamma_q, gamma_k, self.head_dim)

        self._const_max = _CONST_MAX_FIXED_VALUE if safe else None

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
        *,
        video_modulation: tuple,
        text_modulation: tuple,
        encoder_keep: torch.Tensor | None = None,
        video_keep: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run joint attention over both streams.

        Args:
            hidden_states: video stream, ``[B, S_video, D]``.
            encoder_hidden_states: text stream, ``[B, S_text, D]``.
            rotary_emb: ``(cos, sin)`` tables applied to the video stream only.
            video_modulation: ``(1 + scale, shift)`` AdaLN modulation for the video stream.
            text_modulation: the same for the text stream.
            encoder_keep: validity of every slot of the full (unsharded) text stream, ``[B, L_text]``;
                masked slots' keys and values are zeroed. None keeps all.
            video_keep: 1 for this rank's real video rows and 0 for its pad rows, ``[1, S_video, 1]``; pad
                rows' values are zeroed (their keys already are). None keeps all.

        Returns:
            The unprojected joint attention output, ``[B, H, S, D]``: the ``S_video`` video tokens, then
            the ``S_text`` text tokens. The block's post-attention paths apply the output projections.
        """
        video_len = hidden_states.shape[1]

        qkv = self._project_qkv(hidden_states, "video", video_modulation)
        q_flat, k_flat, v_flat = self._split_qkv(qkv)
        q = self._split_heads(q_flat)
        k = self._split_heads(k_flat)
        v = self._split_heads(v_flat)

        if rotary_emb is not None:
            cos, sin = rotary_emb
            q = apply_rotary_emb(q, cos, sin)
            k = apply_rotary_emb(k, cos, sin)

        text_q_flat, text_k_flat, text_v_flat = self._split_qkv(
            self._project_qkv(encoder_hidden_states, "text", text_modulation)
        )
        text_q = self._split_heads(text_q_flat)
        text_k = self._split_heads(text_k_flat)
        text_v = self._split_heads(text_v_flat)

        # The kernels are maskless, so padding is excluded by zeroing it: a zero key scores 0 and a zero
        # value adds nothing to the output; only its denominator mass remains, which the attention removes.
        # Pad video rows already have zero keys (RoPE with zero cos/sin). The keep masks are data, not
        # per-rank Python values, so no rank branches on where its pad rows are, and a new prompt's text
        # mask does not recompile.
        v_pad = None
        if video_keep is not None and self._video_pad_total:
            # Only the trailing rows can be pad rows (at most the pad across the ring, the same on every
            # rank), so only they are scaled; the const-max ring reads them as v_pad beside the unscaled
            # projection, rather than scaling all of V.
            tail = min(self._video_pad_total, video_len)
            head = video_len - tail
            v_pad = v[:, :, head:] * video_keep[:, head:].to(v.dtype).view(1, 1, tail, 1)
            v = torch.cat([v[:, :, :head], v_pad], dim=2)
        num_text_padding_tokens = 0
        if encoder_keep is not None:
            num_text_padding_tokens = encoder_keep.shape[1] - encoder_keep.sum(dim=1)
            keep = encoder_keep
            if keep.shape[1] != text_k.shape[2]:  # the text stream is CP-sharded (ring attention)
                t_start, t_end, _ = cp_shard_bounds(keep.shape[1], self.cp_size, self.cp_rank)
                keep = keep[:, t_start:t_end]
            keep = keep.to(text_k.dtype)[:, None, :, None]
            text_k = text_k * keep
            text_v = text_v * keep

        const_max_ring_inputs = (qkv, rotary_emb, v_pad)
        return self._attn_strategy.attend(
            self,
            q,
            k,
            v,
            text_q,
            text_k,
            text_v,
            video_len,
            num_text_padding_tokens,
            const_max_ring_inputs,
        )

    def _out_proj_4d(self, attn4: torch.Tensor, proj):
        """Project the 4-D attention output with the fused kernel, then reduce and add the bias.

        Args:
            attn4: attention output, ``[B, N, S, D]``.
            proj: the :class:`RowLinear` supplying the weight, bias and TP group.

        Returns:
            Projected output, ``[B, S, H]``.
        """
        # The kernel takes head_dim before sequence, so one transpose supplies its layout.
        y = _nki_output_projection(attn4.transpose(-1, -2).contiguous(), proj.weight)
        return proj.reduce_and_bias(y)


def apply_rotary_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply interleaved rotary embedding to ``[B, H, S, D]``.

    Args:
        x: input activations.
        cos, sin: full-dimension RoPE tables, ``[S, D]``.

    Returns:
        Rotated activations in ``x``'s dtype; computed in fp32.
    """
    dtype = x.dtype
    xf = x.float()
    c = cos.to(xf.device).float().unsqueeze(0).unsqueeze(0)
    s = sin.to(xf.device).float().unsqueeze(0).unsqueeze(0)
    x0, x1 = xf.unflatten(-1, (-1, 2)).unbind(-1)  # even/odd lanes
    rotated = torch.stack([-x1, x0], dim=-1).flatten(-2)
    return (xf * c + rotated * s).to(dtype)


class LaggedAwait:
    """Backpressure for per-block graphs: each call awaits the tensor passed on the previous call."""

    # Under Lite the block loop issues more launches per step than the 8-deep launch queue holds (see
    # await_on_host). Lag 1 keeps one block queued behind the running one, so the device does not idle
    # while the host launches the next block, as it would if each call awaited the current block (lag 0).

    def __init__(self):
        self._pending: torch.Tensor | None = None

    def __call__(self, tensor: torch.Tensor) -> None:
        if self._pending is not None:
            await_on_host(self._pending)
        self._pending = tensor


#: The one TP degree the block runs the post-attention kernel at, the degree HunyuanVideo-1.5 ships and the
#: kernel is validated at. Below it the kernel's resident weights exceed SBUF, which its own fit check refuses
#: (and :class:`NeuronDualStreamAttention`'s fused-QKV width check rejects TP < 4 first); at any other degree
#: the block runs :class:`_UnfusedPostAttention`.
_POST_ATTENTION_KERNEL_TP = 4


class _UnfusedPostAttention(nn.Module):
    """One stream's post-attention path without the post-attention kernel, used at any TP but 4: the output
    projection, gated residual, ``norm2`` + AdaLN and :class:`NeuronFeedForward`, with the same contract as
    :class:`_FusedPostAttention`.
    """

    def __init__(
        self,
        attn: NeuronDualStreamAttention,
        projection: RowLinear,
        feed_forward: NeuronFeedForward,
        norm: nn.LayerNorm,
    ):
        """Bind one stream's modules.

        Args:
            attn: the block's :class:`NeuronDualStreamAttention`, whose strategy selects the projection.
            projection: the stream's attention output projection.
            feed_forward: the stream's feed-forward network.
            norm: the stream's affine-free ``norm2``.
        """
        super().__init__()
        # Not registered as children, which would put every borrowed weight in state_dict() twice.
        object.__setattr__(self, "attn", attn)
        object.__setattr__(self, "projection", projection)
        object.__setattr__(self, "feed_forward", feed_forward)
        object.__setattr__(self, "norm", norm)
        self._fallback_reason = (
            f"tp_size={projection.tp_size} != {_POST_ATTENTION_KERNEL_TP} "
            "(the kernel runs at that TP degree only)"
        )

    def prepare(self) -> None:
        """No derived operands: this path reads the loaded weights directly."""

    def forward(
        self,
        attention: torch.Tensor,
        hidden_states: torch.Tensor,
        modulation_parts: Sequence[torch.Tensor],
    ) -> torch.Tensor:
        """Run the post-attention path for this stream; arguments as in
        :meth:`_FusedPostAttention.forward`."""
        record_kernel_choice("hunyuan_post_attention", False, self._fallback_reason, by_design=True)
        # The parts may be fp32 (from the AdaLN bank); this path takes them in the activation dtype.
        activation_dtype = hidden_states.dtype
        gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            part.to(activation_dtype) for part in modulation_parts[2:]
        )
        # The same output projection the attention strategy applied before the post-attention kernel.
        if self.attn._use_ring:
            # Ring attention: RowLinear on the head-flattened output.
            attn_out = self.projection(attention.transpose(1, 2).flatten(2))
        else:
            # K/V all-gather: projected from the 4-D output; the output-projection kernel fuses the
            # head-flatten.
            attn_out = self.attn._out_proj_4d(attention, self.projection)

        hidden_states = hidden_states + attn_out * gate_msa.unsqueeze(1)
        ff_in = self.norm(hidden_states) * (1 + scale_mlp[:, None]) + shift_mlp[:, None]
        return hidden_states + gate_mlp.unsqueeze(1) * self.feed_forward(ff_in)


# An nn.Module so that ``.to()`` reaches the buffers ``prepare`` registers.
class _FusedPostAttention(nn.Module):
    """One stream's post-attention path on the fused NKI kernel, both TP all-reduces included::

        x = x + gate_msa * projection(attention)
        x = x + gate_mlp * feed_forward(norm2(x) * (1 + scale_mlp) + shift_mlp)

    ``norm2`` is an affine-free LayerNorm. The projection and feed-forward weights stay owned by the block,
    so this module adds no state-dict keys. Call :meth:`prepare` after loading the weights and before the
    first ``forward``.
    """

    def __init__(
        self,
        projection: RowLinear,
        feed_forward: NeuronFeedForward,
        tp_replica_groups: tuple[tuple[int, ...], ...],
        norm_eps: float,
    ):
        """Bind one stream's modules.

        Args:
            projection: the stream's attention output projection.
            feed_forward: the stream's feed-forward network.
            tp_replica_groups: every TP group in the world, for the kernel's own all-reduces.
            norm_eps: epsilon of ``norm2``.

        Raises:
            RuntimeError: this rank's TP group is not one of ``tp_replica_groups``.
        """
        super().__init__()
        live_group = sorted(get_tp_group().ranks)
        if live_group not in [sorted(group) for group in tp_replica_groups]:
            raise RuntimeError(
                f"this rank's TP group {live_group} is not among the TP groups {tp_replica_groups}: the "
                "post-attention kernel's all-reduces would span the wrong ranks"
            )
        # Not registered as children, which would put every borrowed weight in state_dict() twice.
        object.__setattr__(self, "projection", projection)
        object.__setattr__(self, "feed_forward", feed_forward)
        self._tp_replica_groups = tp_replica_groups
        self._norm_eps = norm_eps

    @staticmethod
    def _channel_column(vector: torch.Tensor) -> torch.Tensor:
        """Return a per-channel vector in the kernel's column layout, in its own dtype.

        Args:
            vector: ``[X]`` or ``[1, X]``, ``X`` a multiple of 128.

        Returns:
            ``[128, X / 128]``, contiguous; element ``[p, j]`` is channel ``j * 128 + p``.
        """
        return vector.reshape(-1).view(-1, 128).t().contiguous()

    @staticmethod
    def _bias_row_per_rank(row_parallel: RowLinear) -> torch.Tensor:
        """Return a row-parallel layer's bias as the kernel's ``[1, N]`` row, divided by TP size.

        Args:
            row_parallel: the layer owning the bias.

        Returns:
            ``[1, N]`` in the bias's dtype, on the host.
        """
        # Divided because the kernel adds it on every rank before its reduction sums the ranks. Exact for a
        # power-of-two TP size.
        return (row_parallel.bias.detach().cpu() / row_parallel.tp_size).unsqueeze(0)

    def prepare(self) -> None:
        """Derive the kernel's bias operands from the loaded weights."""
        # Derived on the host and then copied, so that no eager op runs on the Neuron device (Lite has no
        # eager device compute). Non-persistent: derived from the weights, so not checkpoint state.
        device = self.projection.bias.device
        fc1_bias = self.feed_forward.net_0_proj.bias.detach().cpu()
        self.register_buffer(
            "_fc1_bias_column", self._channel_column(fc1_bias).float().to(device), persistent=False
        )
        self.register_buffer(
            "_projection_bias_row",
            self._bias_row_per_rank(self.projection).to(device),
            persistent=False,
        )
        self.register_buffer(
            "_fc2_bias_row",
            self._bias_row_per_rank(self.feed_forward.net_2).to(device),
            persistent=False,
        )

    def forward(
        self,
        attention: torch.Tensor,
        hidden_states: torch.Tensor,
        modulation_parts: Sequence[torch.Tensor],
    ) -> torch.Tensor:
        """Run the post-attention path for this stream.

        Args:
            attention: this stream's unprojected attention output, ``[1, H, S, D]``.
            hidden_states: this stream's block input, ``[1, S, N]``.
            modulation_parts: this stream's six AdaLN parts in ``chunk(6)`` order, each ``[1, N]``, unrounded
                (fp32 from the bank); parts 2 to 5 (gate_msa, shift_mlp, scale_mlp, gate_mlp) are used.

        Returns:
            The stream's block output, ``[1, S, N]``.

        Raises:
            RuntimeError: if the kernel cannot run (NKI kernels disabled, CPU mode, or a CPU tensor).
        """
        if not _check_kernel_eligible("hunyuan_post_attention", attention):
            raise RuntimeError(
                f"post-attention kernel cannot run: can_run_kernel is false (NKI kernels disabled, CPU "
                f"mode, or a CPU tensor). {_KERNEL_REQUIRED_HINT}"
            )
        batch, heads, tokens, head_dim = attention.shape
        assert batch == 1, f"the post-attention kernel takes batch size 1 only; got {batch}"
        gate_msa, shift_mlp, scale_mlp, gate_mlp = modulation_parts[2:]
        # The kernel takes the gates in the activation dtype and shift/scale in fp32.
        activation_dtype = hidden_states.dtype
        out = _launch_post_attention(
            # The kernel takes [heads * head_dim, S].
            attention.transpose(-1, -2).contiguous().reshape(heads * head_dim, tokens),
            self.projection.weight,
            self._projection_bias_row,
            gate_msa.to(activation_dtype),
            hidden_states.squeeze(0),
            self.feed_forward.net_0_proj.weight,
            self.feed_forward.net_2.weight,
            self._channel_column(shift_mlp.float()),
            self._channel_column(scale_mlp.float()),  # raw: the kernel adds the 1
            gate_mlp.to(activation_dtype),
            # fp32 even if a later module-wide .to(dtype) cast the buffer; a no-op otherwise.
            self._fc1_bias_column.float(),
            self._fc2_bias_row,
            self._tp_replica_groups,
            self._norm_eps,
        )
        return out.unsqueeze(0)


class NeuronDualStreamBlock(nn.Module):
    """One dual-stream transformer block: joint attention, then each stream's post-attention path."""

    def __init__(
        self,
        heads: int,
        head_dim: int,
        mlp_ratio: float = 4.0,
        eps: float = 1e-6,
        enable_ring_attention: bool = True,
    ):
        """Build the block.

        Args:
            heads: total attention heads.
            head_dim: per-head dimension.
            mlp_ratio: feed-forward expansion factor.
            eps: epsilon of the fused norm1 LayerNorm, the QK-RMSNorms and norm2.
            enable_ring_attention: ring attention whenever CP is active; ``False`` selects K/V all-gather.
        """
        super().__init__()
        dim = heads * head_dim
        from diffusers.models.normalization import AdaLayerNormZero

        self.norm1 = AdaLayerNormZero(dim, norm_type="layer_norm")
        self.norm1_context = AdaLayerNormZero(dim, norm_type="layer_norm")
        self.attn = NeuronDualStreamAttention(
            dim, heads, head_dim, eps, enable_ring_attention=enable_ring_attention
        )
        self.ff = NeuronFeedForward(dim, mult=mlp_ratio)
        self.ff_context = NeuronFeedForward(dim, mult=mlp_ratio)
        if self.attn.tp_size == _POST_ATTENTION_KERNEL_TP:
            # norm2 runs inside the kernel.
            tp_replica_groups = get_tp_replica_groups(self.attn.tp_size, self.attn.cp_size)
            self.post_attention_video = _FusedPostAttention(
                self.attn.to_out_0, self.ff, tp_replica_groups, eps
            )
            self.post_attention_text = _FusedPostAttention(
                self.attn.to_add_out, self.ff_context, tp_replica_groups, eps
            )
        else:
            # Not the kernel's TP degree: norm2 and the feed-forward run outside a fused kernel.
            self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
            self.norm2_context = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
            self.post_attention_video = _UnfusedPostAttention(
                self.attn, self.attn.to_out_0, self.ff, self.norm2
            )
            self.post_attention_text = _UnfusedPostAttention(
                self.attn, self.attn.to_add_out, self.ff_context, self.norm2_context
            )

    def prepare_post_attention(self) -> None:
        """Derive both post-attention paths' operands from the loaded weights, before ``forward``."""
        self.post_attention_video.prepare()
        self.post_attention_text.prepare()

    def modulated_input(self, hidden_states: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        """Return this block's video stream normed and AdaLN-modulated, ``[B, S_video, D]``, for TeaCache.

        ``forward`` never materialises this tensor: the fused QKV kernel applies the modulation.
        """
        parts = self.norm1.linear(self.norm1.silu(temb)).chunk(6, dim=1)
        # chunk(6) order is (shift_msa, scale_msa, gate_msa, shift_mlp, ...): parts[0]=shift, parts[1]=scale.
        return self.norm1.norm(hidden_states) * (1 + parts[1][:, None]) + parts[0][:, None]

    def adaln_modulations(self, temb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return this block's ``(video, text)`` AdaLN projections of ``temb``, each ``[N, 6 * D]``.

        The inline (per-step) form; the bank's :class:`AdalnProjector` computes the same in fp32.
        """
        return (
            self.norm1.linear(self.norm1.silu(temb)),
            self.norm1_context.linear(self.norm1_context.silu(temb)),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb: torch.Tensor | None,
        rotary_emb=None,
        modulations: tuple | None = None,
        encoder_keep: torch.Tensor | None = None,
        video_keep: torch.Tensor | None = None,
    ):
        """Run one block over both streams.

        Args:
            hidden_states: video stream, ``[B, S_video, D]``.
            encoder_hidden_states: text stream, ``[B, S_text, D]``.
            temb: timestep embedding driving both AdaLN modulations; unused when ``modulations`` is given.
            rotary_emb: ``(cos, sin)`` tables applied to the video stream.
            modulations: ``(video_table, text_table, row)`` from the AdaLN bank: this block's precomputed
                :meth:`adaln_modulations` for a schedule and the current timestep's row.
            encoder_keep, video_keep: text-slot validity and this rank's video-row validity; see
                :meth:`NeuronDualStreamAttention.forward`.

        Returns:
            The updated ``(video, text)`` streams.
        """
        if modulations is None:
            modulations = self.adaln_modulations(temb)
        else:
            video_table, text_table, row = modulations
            modulations = (video_table.index_select(0, row), text_table.index_select(0, row))
        # AdaLN is split into its shift/scale/gate parts, so the attention can hand the modulation to the
        # fused QKV kernel as a gamma/bias pair. Each consumer rounds the parts it takes to the dtype it
        # takes them in.
        activation_dtype = hidden_states.dtype
        video_parts = modulations[0].chunk(6, dim=1)
        text_parts = modulations[1].chunk(6, dim=1)

        # Unnormalised states: the fused QKV kernel applies the norm.
        attention = self.attn(
            hidden_states,
            encoder_hidden_states,
            rotary_emb,
            video_modulation=(
                1 + video_parts[1].to(activation_dtype),
                video_parts[0].to(activation_dtype),
            ),
            text_modulation=(
                1 + text_parts[1].to(activation_dtype),
                text_parts[0].to(activation_dtype),
            ),
            encoder_keep=encoder_keep,
            video_keep=video_keep,
        )

        video_len = hidden_states.shape[1]
        return (
            self.post_attention_video(attention[:, :, :video_len], hidden_states, video_parts),
            self.post_attention_text(
                attention[:, :, video_len:], encoder_hidden_states, text_parts
            ),
        )


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HunyuanTransformerConfig:
    """The DiT architecture as published in the checkpoint's ``transformer/config.json``.

    Holds the constructor's resolved values: a key absent from that config takes the constructor's
    default, and ``num_layers`` may be reduced.
    """

    in_channels: int
    out_channels: int
    num_attention_heads: int
    attention_head_dim: int
    num_layers: int
    num_refiner_layers: int
    mlp_ratio: float
    patch_size: int
    patch_size_t: int
    text_embed_dim: int
    text_embed_2_dim: int
    image_embed_dim: int
    rope_theta: float
    rope_axes_dim: tuple[int, ...]
    use_meanflow: bool
    eps: float = 1e-6


def require_lite_safe_hooks(module: nn.Module) -> None:
    """Refuse, for the Lite runtime, a forward hook on ``module`` whose device math would run eagerly.

    A cache hook decides in host-side Python between the DiT's compiled phases. Under Lite any eager
    device math it does would run silently through the per-op CPU fallback, so a hook has to declare
    a Lite-safe implementation with a class attribute ``lite_safe = True``. vLLM-Omni's TeaCache hook
    is first swapped for the plugin's compiled version, which declares it.

    Raises:
        NotImplementedError: a registered hook does not declare ``lite_safe``.
    """
    hooks = getattr(getattr(module, "_hook_registry", None), "_hooks", None) or {}
    if not hooks:
        return
    from vllm_omni_neuron.diffusion.models.hunyuan_video_1_5.teacache import make_teacache_lite_safe

    make_teacache_lite_safe(module)
    unsafe = sorted(name for name, hook in hooks.items() if not getattr(hook, "lite_safe", False))
    if unsafe:
        raise NotImplementedError(
            f"forward hooks {unsafe} have no Lite-safe implementation; a hook that has one declares "
            "it with lite_safe = True"
        )


class PreparedInputs(NamedTuple):
    """Everything ``forward``'s prologue produces that the block loop and epilogue need."""

    hidden: torch.Tensor
    encoder: torch.Tensor
    temb: torch.Tensor
    rotary_emb: tuple[torch.Tensor, torch.Tensor]
    #: Per-block AdaLN-bank entries ``(video_table, text_table, row)``, or None to project the modulations
    #: inside each block. Set by ``_prologue`` after ``_prepare_inputs`` (see ``_banked_modulations``).
    modulations: list | None
    #: Validity of every slot of the full text stream, ``[B, L_text]``.
    encoder_keep: torch.Tensor
    #: 1 for this rank's real video rows, 0 for its pad rows, ``[1, S_video, 1]``; None without CP.
    video_keep: torch.Tensor | None
    video_len_full: int
    batch: int
    #: Patch-grid extents ``(frames, height, width)``: the latent dimensions divided by the patch sizes.
    patch_grid: tuple[int, int, int]


class HunyuanVideo15Transformer3DModel(nn.Module):
    """Static-shape HunyuanVideo-1.5 DiT for Neuron.

    Named to match the TeaCache extractor's key; this is our own Neuron class, distinct from the
    identically-named upstream diffusers transformer.

    Constructor keywords other than ``eps`` and ``enable_ring_attention`` are keys of the checkpoint's
    ``transformer/config.json``, so that config can be passed as keyword arguments once filtered to them;
    ``num_layers`` may be reduced for a truncated model. The resolved values are on ``self.config``.
    """

    def __init__(
        self,
        in_channels: int = 65,
        out_channels: int = 32,
        num_attention_heads: int = 16,
        attention_head_dim: int = 128,
        num_layers: int = 54,
        num_refiner_layers: int = 2,
        mlp_ratio: float = 4.0,
        patch_size: int = 1,
        patch_size_t: int = 1,
        text_embed_dim: int = 3584,
        text_embed_2_dim: int = 1472,
        image_embed_dim: int = 1152,
        rope_theta: float = 256.0,
        rope_axes_dim: tuple[int, ...] = (16, 56, 56),
        use_meanflow: bool = False,
        eps: float = 1e-6,
        enable_ring_attention: bool = True,
    ):
        """Build the DiT.

        Args:
            in_channels, out_channels: latent channel counts.
            num_attention_heads, attention_head_dim: attention geometry.
            num_layers: dual-stream blocks to build.
            num_refiner_layers: layers in the text token refiner.
            mlp_ratio: feed-forward expansion factor.
            patch_size, patch_size_t: spatial and temporal patch sizes.
            text_embed_dim, text_embed_2_dim, image_embed_dim: conditioning input dimensions.
            rope_theta, rope_axes_dim: RoPE parameters.
            use_meanflow: enable the meanflow time embedding.
            eps: norm epsilon.
            enable_ring_attention: ring attention whenever CP is active; ``False`` selects K/V all-gather.
        """
        super().__init__()
        self.cp_size, self.cp_rank, self.cp_group = _cp_group_info()
        self._register_collective_groups()
        self._use_ring = enable_ring_attention and self.cp_size > 1

        self.config = HunyuanTransformerConfig(
            in_channels=in_channels,
            out_channels=out_channels,
            num_attention_heads=num_attention_heads,
            attention_head_dim=attention_head_dim,
            num_layers=num_layers,
            num_refiner_layers=num_refiner_layers,
            mlp_ratio=mlp_ratio,
            patch_size=patch_size,
            patch_size_t=patch_size_t,
            text_embed_dim=text_embed_dim,
            text_embed_2_dim=text_embed_2_dim,
            image_embed_dim=image_embed_dim,
            rope_theta=rope_theta,
            rope_axes_dim=rope_axes_dim,
            use_meanflow=use_meanflow,
            eps=eps,
        )
        c = self.config

        inner_dim = c.num_attention_heads * c.attention_head_dim
        self.in_channels = c.in_channels
        self.out_channels = c.out_channels or c.in_channels
        self.patch_size = c.patch_size
        self.patch_size_t = c.patch_size_t

        # --- reused upstream pure-math modules (identical key names) ---
        self.x_embedder = HunyuanVideo15PatchEmbed(
            (c.patch_size_t, c.patch_size, c.patch_size), c.in_channels, inner_dim
        )
        self.context_embedder = HunyuanVideo15TokenRefiner(
            c.text_embed_dim,
            c.num_attention_heads,
            c.attention_head_dim,
            num_layers=c.num_refiner_layers,
        )
        self.context_embedder_2 = HunyuanVideo15ByT5TextProjection(
            c.text_embed_2_dim, 2048, inner_dim
        )
        self.time_embed = HunyuanVideo15TimeEmbedding(inner_dim, use_meanflow=c.use_meanflow)
        # Three rows for checkpoint compatibility; only the MLLM and ByT5 rows are used, the image
        # conditioning stream being absent from this text-to-video build.
        self.cond_type_embed = nn.Embedding(3, inner_dim)
        self.encoder_assembler = EncoderTokenAssembler()
        self.rope = HunyuanVideo15RotaryPosEmbed(
            c.patch_size, c.patch_size_t, list(c.rope_axes_dim), c.rope_theta
        )

        # --- our TP dual-stream blocks ---
        self.transformer_blocks = nn.ModuleList(
            [
                NeuronDualStreamBlock(
                    c.num_attention_heads,
                    c.attention_head_dim,
                    mlp_ratio=c.mlp_ratio,
                    eps=c.eps,
                    enable_ring_attention=enable_ring_attention,
                )
                for _ in range(c.num_layers)
            ]
        )

        if self.cp_size > 1 and self.cp_rank == 0 and get_tensor_model_parallel_rank() == 0:
            logger.info(
                "attention path: ring=%s cp=%d tp=%d",
                self._use_ring,
                self.cp_size,
                get_tensor_model_parallel_world_size(),
            )

        # --- output ---
        from diffusers.models.normalization import AdaLayerNormContinuous

        self.norm_out = AdaLayerNormContinuous(
            inner_dim, inner_dim, elementwise_affine=False, eps=c.eps
        )
        self.proj_out = nn.Linear(
            inner_dim, c.patch_size_t * c.patch_size * c.patch_size * self.out_channels
        )
        self.output_head = OutputHead(self)
        self.adaln_projector = AdalnProjector()
        # Timestep-keyed AdaLN bank (see prepare_adaln_bank): {"temb", "tables", "rows"} or None. The
        # modulations depend on the timestep alone, so a request's whole schedule is projected once up front.
        self._adaln_bank = None
        self._adaln_linears = [
            (b.norm1.linear, b.norm1_context.linear) for b in self.transformer_blocks
        ]

    @property
    def dtype(self) -> torch.dtype:
        """The DiT's parameter dtype."""
        return self.proj_out.weight.dtype

    @property
    def device(self) -> torch.device:
        """The device the DiT's parameters live on."""
        return self.proj_out.weight.device

    def _register_collective_groups(self) -> None:
        """Register the TP/CP replica-group partitions so the SPMD compiler can legalise collectives.

        Requires the initialised parallel state (like every accessor here) and ``self.cp_size``.
        """
        tp_size = get_tensor_model_parallel_world_size()
        register_replica_groups(tp_size=tp_size, cp_size=self.cp_size)
        logger.info(
            "Registered Neuron replica groups for collectives: tp=%d cp=%d", tp_size, self.cp_size
        )

    @staticmethod
    def _rope_tables_from_module(
        rope, in_channels, num_frames, height, width, device=None, dtype=None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run a prebuilt RoPE module on a zero probe of the given latent geometry; return ``(cos, sin)``.

        Built on one intra-op thread. The first multi-threaded MKL VML call in a process (e.g.
        torch's fp32 cos/sin on CPU) can run some threads' chunks with MKL's low-accuracy (EP) kernels,
        about 1.5e-4 off, so the tables, and the model inputs, would differ from run to run.
        """
        probe = torch.zeros(
            1, in_channels, num_frames, height, width, device=device or "cpu", dtype=torch.float32
        )
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            with torch.no_grad():
                cos, sin = rope(probe)
        finally:
            torch.set_num_threads(threads)
        if dtype is not None:
            cos, sin = cos.to(dtype), sin.to(dtype)
        return cos, sin

    @classmethod
    def rope_tables(
        cls,
        *,
        in_channels: int,
        patch_size: int,
        patch_size_t: int,
        rope_axes_dim,
        rope_theta: float,
        num_frames: int,
        height: int,
        width: int,
        device=None,
        dtype=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build ``(cos, sin)`` RoPE tables from config alone, without constructing the model.

        Needs no parallel group or Neuron device (e.g. for test input preparation); the tables equal
        those the model builds. Arguments mirror the model config and the latent geometry.
        """
        rope = HunyuanVideo15RotaryPosEmbed(
            patch_size, patch_size_t, list(rope_axes_dim), rope_theta
        )
        return cls._rope_tables_from_module(
            rope, in_channels, num_frames, height, width, device=device, dtype=dtype
        )

    def compute_rotary_emb(
        self, num_frames: int, height: int, width: int, device=None, dtype=None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build the RoPE tables for one latent geometry.

        Args:
            num_frames, height, width: latent dimensions.
            device: where to build the tables; defaults to CPU.
            dtype: cast the tables to this dtype when given.

        Returns:
            ``(cos, sin)`` tables. Not cached -- callers that need them per step should cache.
        """
        return self._rope_tables_from_module(
            self.rope, self.in_channels, num_frames, height, width, device=device, dtype=dtype
        )

    #: Set by apply_compiler: under Lite, forward bounds the launch queue of its per-block graphs.
    _await_per_block: bool = False

    #: Submodules compiled individually alongside the transformer blocks; every name must resolve.
    COMPILE_SUBMODULES: ClassVar[tuple[str, ...]] = (
        "context_embedder",
        "context_embedder_2",
        "encoder_assembler",
        "time_embed",
        "x_embedder",
        # norm_out and proj_out run inside output_head's graph.
        "output_head",
        "adaln_projector",
    )

    #: The ``COMPILE_SUBMODULES`` that ``_prepare_inputs`` calls. Under Lite that method is a compiled graph
    #: which traces them inline, so they stay unwrapped (see apply_compiler).
    PROLOGUE_SUBMODULES: ClassVar[frozenset[str]] = frozenset(
        {"context_embedder", "context_embedder_2", "encoder_assembler", "time_embed", "x_embedder"}
    )

    #: Under Lite, the AdaLN bank's ``time_embed`` graph (see apply_compiler); None elsewhere.
    _time_embed_graph = None

    def apply_compiler(self) -> None:
        """Compile the DiT in place, per block and submodule.

        Raises:
            NotImplementedError: under Lite, a forward hook without a Lite-safe implementation is
                registered.
            RuntimeError: a name in ``COMPILE_SUBMODULES`` does not resolve.
        """
        global _END_GRAPH_AFTER_RING
        lite = is_lite_runtime()
        if lite:
            require_lite_safe_hooks(self)
        # Under Lite, per-block graphs need a completion point per block (see await_on_host).
        self._await_per_block = lite
        if lite:
            # The prologue, whose device work would otherwise run eagerly; the epilogue is output_head's graph.
            self._prepare_inputs = compile_graph(self._prepare_inputs, "hunyuan_prepare_inputs")
            logger.info(
                "Lite runtime: compiled the DiT in phases (per block + prologue + epilogue)"
            )

        # Under Lite the ring kernel stays in its block's graph (see _end_ring_graph). Process-wide; the
        # Dynamo settings for the ring blocks are scoped to the block loop (see
        # _ring_block_dynamo_settings).
        if lite and self._use_ring:
            _END_GRAPH_AFTER_RING = False
        # The blocks share one code object, so all their graph variants share Dynamo's per-code-object cache.
        raise_recompile_limit(_BLOCK_GRAPH_VARIANTS_BUDGET, "the DiT blocks")
        # One options object for every graph below, so identical blocks share one cached graph.
        options = compile_options("hunyuan_transformer")
        for i, block in enumerate(self.transformer_blocks):
            if self._use_ring:
                # A ring block compiles without fullgraph for its deliberate breaks (_start_ring_graph,
                # and _end_ring_graph off Lite), which allow themselves a break. Any other break raises at
                # compile time instead of splitting the block: under Lite the code between the graphs
                # would run eagerly, through the per-op CPU fallback, without an error.
                block.forward = torch._dynamo.error_on_graph_break(True)(block.forward)
            self.transformer_blocks[i] = compile_graph(
                block, "hunyuan_transformer", fullgraph=not self._use_ring, options=options
            )
        absent, num_compiled = [], 0
        for name in self.COMPILE_SUBMODULES:
            submodule = getattr(self, name, None)
            if submodule is None:
                absent.append(name)
                continue
            if lite and name in self.PROLOGUE_SUBMODULES:
                # Dynamo's caching precompile serializes the prologue's guards, which reach every module
                # it calls; a compiled-module wrapper there would carry its compile state, which does
                # not serialize. So the module stays as is and the prologue graph traces it.
                if name == "time_embed":
                    # prepare_adaln_bank also calls it outside the prologue, through its own graph: a
                    # plain callable attribute, which the precompile guards leave out.
                    self._time_embed_graph = compile_graph(
                        submodule.__call__, "hunyuan_transformer", options=options
                    )
                    num_compiled += 1
                continue
            setattr(self, name, compile_graph(submodule, "hunyuan_transformer", options=options))
            num_compiled += 1

        if absent:
            raise RuntimeError(
                f"COMPILE_SUBMODULES names {len(absent)} attribute(s) this DiT does not have: "
                f"{', '.join(absent)}. Every listed submodule is called by _prepare_inputs, _finalize or "
                f"prepare_adaln_bank, so an unresolved name means that submodule is either left uncompiled "
                f"under another name or missing. Update COMPILE_SUBMODULES to match the model."
            )

        logger.info(
            "compiled %d DiT blocks + %d submodules",
            len(self.transformer_blocks),
            num_compiled,
        )

    def load_weights(
        self,
        transformer_dir: str,
        *,
        tp_rank: int | None = None,
        tp_size: int | None = None,
        device: "torch.device | None" = None,
        strict: bool = True,
    ) -> None:
        """Load this rank's TP shard of the DiT, calibrate its attention and prepare its post-attention paths.

        Each tensor is cast to its parameter's dtype, so build the model in the target dtype.

        Args:
            transformer_dir: directory holding the diffusers-layout safetensors.
            tp_rank, tp_size: TP position; read from the parallel state when omitted.
            device: device to place loaded tensors on as they are read; defaults to CPU.
            strict: raise when a parameter is absent from the checkpoint.
        """
        if tp_rank is None:
            tp_rank = get_tensor_model_parallel_rank()
        if tp_size is None:
            tp_size = get_tensor_model_parallel_world_size()

        load_transformer_weights(
            self,
            transformer_dir,
            tp_rank=tp_rank,
            tp_size=tp_size,
            device=device,
            strict=strict,
        )
        # The bank holds projections of the previous weights.
        self._adaln_bank = None
        self.calibrate_const_max()
        for block in self.transformer_blocks:
            block.prepare_post_attention()

    #: Minimum rows of an AdaLN bank table. Tables are padded to a power of two at least this large, so the
    #: block graphs (which take whole tables) see one shape for any schedule up to this many steps.
    ADALN_BANK_MIN_ROWS: ClassVar[int] = 64

    @staticmethod
    def _bank_key(value: float) -> float:
        return round(float(value), 4)

    def prepare_adaln_bank(self, timesteps) -> None:
        """Project every block's AdaLN modulations for each timestep in ``timesteps`` (host floats).

        The result is one ``[rows, 6 * D]`` table per block and stream, with one row per timestep. A
        schedule whose timesteps are all banked already is a no-op; any other replaces the bank.
        """
        keys = list(dict.fromkeys(self._bank_key(t) for t in timesteps))
        if self._adaln_bank is not None and all(k in self._adaln_bank["rows"] for k in keys):
            return
        rows = max(self.ADALN_BANK_MIN_ROWS, 1 << (len(keys) - 1).bit_length())
        dtype, device = self.proj_out.weight.dtype, self.proj_out.weight.device
        # Built on the host and copied: under Lite an eager device construction runs through the per-op
        # CPU fallback.
        values = torch.tensor(keys + [keys[-1]] * (rows - len(keys)), dtype=dtype).to(device)
        temb_table = (self._time_embed_graph or self.time_embed)(values)
        # One graph per block: under Lite they are awaited as they are issued, as the block loop is (see
        # LaggedAwait), so the launches stay within the launch queue's depth.
        backpressure = LaggedAwait() if self._await_per_block else None
        tables = []
        for video_linear, text_linear in self._adaln_linears:
            tables.append(
                self.adaln_projector(
                    temb_table,
                    video_linear.weight,
                    video_linear.bias,
                    text_linear.weight,
                    text_linear.bias,
                )
            )
            if backpressure is not None:
                backpressure(tables[-1][1])
        # A new table set supersedes older ones; keys of the previous schedule are dropped with it. temb is
        # kept as the whole table with a row index per key, and the compiled prologue picks the row: copying
        # a row out here would be an eager device-to-device copy from a nonzero-offset view, which Lite
        # does not support.
        row_index = {k: torch.tensor([j], dtype=torch.int64).to(device) for j, k in enumerate(keys)}
        self._adaln_bank = {"temb": temb_table, "tables": tables, "rows": row_index}

    def _banked_modulations(self, timestep_key):
        """Return ``(temb_table, row, per-block (video_table, text_table))`` for ``timestep_key``, banking it
        first if needed; None without a key."""
        if timestep_key is None:
            return None
        key = self._bank_key(timestep_key)
        if self._adaln_bank is None or key not in self._adaln_bank["rows"]:
            # Rebuild with every banked key kept, so one unbanked timestep costs one rebuild, not one per step.
            banked = [] if self._adaln_bank is None else list(self._adaln_bank["rows"])
            self.prepare_adaln_bank([*banked, key])
        bank = self._adaln_bank
        return bank["temb"], bank["rows"][key], bank["tables"]

    def _shard_for_cp(self, latents, rotary_emb, encoder_tokens):
        """Embed this rank's CP shard of the video tokens, zero-padded to equal length, and shard the text
        stream when :meth:`_maybe_shard_text` does.

        Returns ``(hidden_states, rotary_emb, encoder_tokens, video_keep)``; ``video_keep`` is 1 for this
        rank's real video rows and 0 for its pad rows, ``[1, chunk, 1]``.
        """
        if self.patch_size == 1 and self.patch_size_t == 1:
            # A unit patch embedding is a per-token linear map, so each rank embeds only its own tokens
            # rather than embedding the whole video and slicing the result.
            tokens = latents.flatten(2).transpose(1, 2)
            start, end, chunk = cp_shard_bounds(tokens.shape[1], self.cp_size, self.cp_rank)
            proj = self.x_embedder.proj
            hidden_states = F.linear(tokens[:, start:end], proj.weight.flatten(1), proj.bias)
        else:
            hidden_states = self.x_embedder(latents)
            start, end, chunk = cp_shard_bounds(hidden_states.shape[1], self.cp_size, self.cp_rank)
            hidden_states = hidden_states[:, start:end]
        cos, sin = rotary_emb
        cos, sin = cos[start:end], sin[start:end]
        pad = chunk - (end - start)
        if pad > 0:
            hidden_states = F.pad(hidden_states, (0, 0, 0, pad))
            # Zero cos/sin make RoPE zero the pad rows' q and k; the attention zeroes their v.
            cos = F.pad(cos, (0, 0, 0, pad))
            sin = F.pad(sin, (0, 0, 0, pad))
        video_keep = (
            (torch.arange(start, start + chunk, device=hidden_states.device) < end)
            .to(hidden_states.dtype)
            .view(1, chunk, 1)
        )
        encoder_tokens = self._maybe_shard_text(encoder_tokens)
        return hidden_states, (cos, sin), encoder_tokens, video_keep

    def text_tokens_per_rank(self, text_len_full: int) -> int:
        """Text-stream length each rank's blocks see for an assembled text stream of ``text_len_full``."""
        if self._use_ring and text_len_full % self.cp_size == 0:
            return text_len_full // self.cp_size
        return text_len_full

    def _maybe_shard_text(self, encoder_tokens):
        """Shard the text stream when ring attention is active and the length divides evenly, so the ring
        visits each text key once; otherwise it stays replicated and the attention de-duplicates it."""
        text_len_full = encoder_tokens.shape[1]
        if self.text_tokens_per_rank(text_len_full) == text_len_full:
            return encoder_tokens
        t_start, t_end, _ = cp_shard_bounds(text_len_full, self.cp_size, self.cp_rank)
        return encoder_tokens[:, t_start:t_end]

    def _publish_cp_layout(self, video_len_full: int, text_len_full: int) -> None:
        """Publish this geometry's CP layout to every attention: whether the text stream stays replicated
        (``_ring_text_replicated``, read by ring attention only) and the pad video rows across the CP group
        (``_video_pad_total``, read by both ring and K/V all-gather attention).

        Host-side, before the prologue graph: both are Python values the block graphs specialise on.
        """
        cp_size = self.cp_size
        if cp_size > 1 and cp_shard_bounds(video_len_full, cp_size, 0)[2] < _MIN_CP_SHARD_TOKENS:
            raise ValueError(
                f"{video_len_full} video tokens over cp={cp_size} gives fewer than {_MIN_CP_SHARD_TOKENS} "
                f"per rank, below the supported minimum. Use more frames or a higher resolution."
            )
        text_replicated = bool(
            cp_size > 1 and self.text_tokens_per_rank(text_len_full) == text_len_full
        )
        # Pad video rows across the CP group, the same on every rank.
        video_pad_total = (
            cp_shard_bounds(video_len_full, cp_size, 0)[2] * cp_size - video_len_full
            if cp_size > 1
            else 0
        )
        attns = self._dual_stream_attentions()
        if cp_size > 1 and not attns:
            raise RuntimeError(
                "no NeuronDualStreamAttention modules found, so the CP layout (text replication and video "
                "pad rows) cannot be published"
            )
        for attn in attns:
            attn._ring_text_replicated = text_replicated
            attn._video_pad_total = video_pad_total

    def _sequence_lengths(self, hidden_states: torch.Tensor, encoder_perm: torch.Tensor):
        """``(video_len_full, text_len_full)`` of a forward's inputs, from their (host-side) shapes."""
        _, _, num_frames, height, width = hidden_states.shape
        p_t, p = self.patch_size_t, self.patch_size
        return (num_frames // p_t) * (height // p) * (width // p), encoder_perm.shape[1]

    def _embed_conditioning(
        self,
        timestep,
        encoder_hidden_states,
        encoder_attention_mask,
        encoder_hidden_states_2,
        encoder_perm,
        encoder_out_mask,
    ):
        """Project both conditioning streams, tag each with its type embedding, and assemble them into one.

        Returns:
            The assembled encoder sequence, ``[B, L_total, D]``.
        """
        mllm = self.context_embedder(encoder_hidden_states, timestep, encoder_attention_mask)
        byt5 = self._byt5_tokens(encoder_hidden_states_2)
        return self.encoder_assembler(
            byt5, mllm, encoder_perm, encoder_out_mask, self.cond_type_embed.weight[0]
        )

    def _byt5_tokens(self, encoder_hidden_states_2):
        """The ByT5 stream after its projection and type embedding."""
        # Timestep-independent but recomputed every step: under Lite it is part of the compiled prologue
        # graph, which recomputes it on device.
        return self.context_embedder_2(encoder_hidden_states_2) + self.cond_type_embed.weight[1]

    def _unpatchify(self, hidden_states, batch: int, patch_grid: tuple[int, int, int]):
        """Fold the patch dimensions back into a contiguous ``[B, C, T, H, W]`` latent.

        Args:
            hidden_states: block output, ``[B, prod(patch_grid), C*p_t*p_h*p_w]``.
            batch: batch size.
            patch_grid: patch-grid extents ``(frames, height, width)``, the latent dimensions divided by
                the patch sizes.

        Returns:
            The video latent, contiguous in ``[B, C, T, H, W]``.
        """
        p_t, p_h, p_w = self.patch_size_t, self.patch_size, self.patch_size
        x = hidden_states.reshape(batch, *patch_grid, -1, p_t, p_h, p_w)
        x = x.permute(0, 4, 1, 5, 2, 6, 3, 7)
        # The permute only re-labels axes (the block output is tokens-major, channels innermost), so
        # without this copy the graph returns a [B,T,H,W,C] buffer wearing [B,C,T,H,W] strides; the
        # in-graph copy hands every consumer a contiguous latent.
        return x.flatten(6, 7).flatten(4, 5).flatten(2, 3).contiguous()

    def _prepare_inputs(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_attention_mask: torch.Tensor,
        encoder_hidden_states_2: torch.Tensor,
        encoder_perm: torch.Tensor,
        encoder_out_mask: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor],
        temb_table: torch.Tensor | None = None,
        temb_row: torch.Tensor | None = None,
    ) -> PreparedInputs:
        """Embed and CP-shard both streams: the device part of :meth:`_prologue`.

        Args:
            hidden_states: noisy latents, ``[B, C, T, H, W]``.
            timestep: diffusion timestep.
            encoder_hidden_states: MLLM conditioning.
            encoder_attention_mask: validity mask for the MLLM stream.
            encoder_hidden_states_2: ByT5 conditioning.
            encoder_perm, encoder_out_mask: permutation and mask that assemble the two streams.
            rotary_emb: ``(cos, sin)`` tables for this geometry.
            temb_table, temb_row: the AdaLN bank's ``temb`` table and this timestep's row (see
                :meth:`_banked_modulations`); None embeds ``timestep``.

        Returns:
            The embedded, possibly sharded streams and the shape metadata ``_finalize`` needs;
            ``modulations`` is None (``_prologue`` fills it from the bank).
        """
        batch, _, num_frames, height, width = hidden_states.shape
        p_t, p_h, p_w = self.patch_size_t, self.patch_size, self.patch_size
        patch_grid = (num_frames // p_t, height // p_h, width // p_w)

        if temb_table is None:
            # The scheduler may pass an fp32 timestep, and the embedder casts its projection to match,
            # giving the matmul mixed dtypes.
            temb = self.time_embed(timestep.to(self.proj_out.weight.dtype))
        else:
            temb = temb_table.index_select(0, temb_row)
        video_len_full = math.prod(patch_grid)

        encoder_tokens = self._embed_conditioning(
            timestep,
            encoder_hidden_states,
            encoder_attention_mask,
            encoder_hidden_states_2,
            encoder_perm,
            encoder_out_mask,
        )

        # The model shards itself, so it defines no _sp_plan; the engine's "SP hooks not applied" warning
        # is expected.
        video_keep = None
        if self.cp_size > 1:
            hidden_states, rotary_emb, encoder_tokens, video_keep = self._shard_for_cp(
                hidden_states, rotary_emb, encoder_tokens
            )
        else:
            hidden_states = self.x_embedder(hidden_states)

        return PreparedInputs(
            hidden=hidden_states,
            encoder=encoder_tokens,
            temb=temb,
            rotary_emb=rotary_emb,
            modulations=None,
            encoder_keep=encoder_out_mask,
            video_keep=video_keep,
            video_len_full=video_len_full,
            batch=batch,
            patch_grid=patch_grid,
        )

    def _finalize(self, video: torch.Tensor, prep: PreparedInputs) -> torch.Tensor:
        """Project the video stream, gather it across CP, and unpatchify into ``[B, C, T, H, W]``.

        Everything ``forward`` does after the block loop; callers wrap the bare tensor in their output.

        Args:
            video: the video stream leaving the last block, still CP-sharded.
            prep: what ``_prologue`` returned for this step.

        Returns:
            The predicted noise.
        """
        return self.output_head(video, prep.temb, prep.video_len_full, prep.batch, prep.patch_grid)

    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_attention_mask: torch.Tensor,
        encoder_hidden_states_2: torch.Tensor,
        encoder_perm: torch.Tensor,
        encoder_out_mask: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor],
        return_dict: bool = True,
        timestep_key: float | None = None,
    ):
        """Denoise one step.

        Args:
            hidden_states: noisy latents, ``[B, C, T, H, W]``.
            timestep: diffusion timestep.
            encoder_hidden_states: MLLM conditioning.
            encoder_attention_mask: validity mask for the MLLM stream.
            encoder_hidden_states_2: ByT5 conditioning.
            encoder_perm, encoder_out_mask: permutation and mask that assemble the two streams.
            rotary_emb: ``(cos, sin)`` tables for this geometry.
            return_dict: accepted for diffusers compatibility; the output is always a tuple.
            timestep_key: host copy of ``timestep``'s value, which it must equal. When given, the AdaLN
                modulations come from the bank (see :meth:`prepare_adaln_bank`), computed from this key.

        Returns:
            A 1-tuple holding the predicted noise, ``[B, C, T, H, W]``.
        """
        # The prologue, block loop and epilogue are methods so TeaCache's extractor runs this exact code
        # instead of a copy of it.
        prep = self._prologue(
            hidden_states,
            timestep,
            encoder_hidden_states,
            encoder_attention_mask,
            encoder_hidden_states_2,
            encoder_perm,
            encoder_out_mask,
            rotary_emb,
            timestep_key,
        )
        hidden_states, _ = self._run_blocks(prep, prep.hidden, prep.encoder)
        return (self._finalize(hidden_states, prep),)

    def _prologue(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_attention_mask: torch.Tensor,
        encoder_hidden_states_2: torch.Tensor,
        encoder_perm: torch.Tensor,
        encoder_out_mask: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor],
        timestep_key: float | None = None,
    ) -> PreparedInputs:
        """Everything ``forward`` does before the block loop. Arguments as :meth:`forward`.

        Returns:
            :meth:`_prepare_inputs`'s result, with the bank's per-block modulations when banked.
        """
        # Host-side, outside the compiled _prepare_inputs, so the key never enters a graph.
        banked = self._banked_modulations(timestep_key)
        temb_table, temb_row, tables = banked if banked is not None else (None, None, None)
        self._publish_cp_layout(*self._sequence_lengths(hidden_states, encoder_perm))
        prep = self._prepare_inputs(
            hidden_states,
            timestep,
            encoder_hidden_states,
            encoder_attention_mask,
            encoder_hidden_states_2,
            encoder_perm,
            encoder_out_mask,
            rotary_emb,
            temb_table,
            temb_row,
        )
        if tables is not None:
            prep = prep._replace(modulations=[(video, text, temb_row) for video, text in tables])
        return prep

    def _ring_block_dynamo_settings(self):
        """Return the context the block loop runs in: two Dynamo settings under Lite with ring, else empty."""
        # Scoped to the block loop so the rest of the process (other models' graphs too) keeps the defaults:
        # - nested_graph_breaks: the online block's _start_ring_graph break sits in a call nested below the
        #   block's forward, where Dynamo by default also splits each enclosing frame, giving five graphs for
        #   that block, each a separate Lite launch.
        #   With it the enclosing frames resume in place: one graph per const-max block, two for the online
        #   block.
        # - fail_on_recompile_limit_hit: the ring blocks are Hunyuan's only Lite graphs that graph-break,
        #   so past the recompile limit only they would run eagerly (a host round trip per op) behind just
        #   a warning; fail instead. The fullgraph prologue and epilogue already fail at the limit.
        if not (self._await_per_block and self._use_ring):
            return contextlib.nullcontext()
        return torch._dynamo.config.patch(
            nested_graph_breaks=True, fail_on_recompile_limit_hit=True
        )

    def _run_blocks(self, prep, hidden_states, encoder_tokens):
        """Run every block; returns the ``(video, text)`` streams."""
        # Under Lite, one compiled graph per block overflows the launch queue without backpressure
        # (see LaggedAwait).
        backpressure = LaggedAwait() if self._await_per_block else None
        # Banked modulations replace temb; without the bank each block projects its own from temb.
        banked = prep.modulations is not None
        temb = None if banked else prep.temb
        modulations = prep.modulations if banked else [None] * len(self.transformer_blocks)
        with self._ring_block_dynamo_settings():
            for block, block_modulations in zip(self.transformer_blocks, modulations):
                hidden_states, encoder_tokens = block(
                    hidden_states,
                    encoder_tokens,
                    temb,
                    prep.rotary_emb,
                    block_modulations,
                    encoder_keep=prep.encoder_keep,
                    video_keep=prep.video_keep,
                )
                if backpressure is not None:
                    backpressure(hidden_states)
        return hidden_states, encoder_tokens

    def calibrate_const_max(self) -> None:
        """Choose every attention block's softmax variant (const-max or online). Run before tracing."""
        attentions = self._dual_stream_attentions()
        for attention in attentions:
            attention.calibrate_const_max()
        online = [i for i, attention in enumerate(attentions) if attention._const_max is None]
        if not dist.is_initialized() or dist.get_rank() == 0:
            print(
                f"CONST_MAX_CALIBRATED blocks={len(attentions)} const_max={len(attentions) - len(online)} "
                f"online_softmax={online} const={_CONST_MAX_FIXED_VALUE}",
                flush=True,
            )

    def _dual_stream_attentions(self) -> list:
        """Return this DiT's attention modules, located by type and cached after the first call."""
        cached = getattr(self, "_dual_stream_attentions_cache", None)
        if cached is not None:
            return cached
        found = [m for m in self.modules() if isinstance(m, NeuronDualStreamAttention)]
        self._dual_stream_attentions_cache = (
            found  # a plain list, so it is not registered as a submodule
        )
        return found


# ---------------------------------------------------------------------------
# Weight loading
#
# Each layer attaches its own shard loader in its constructor; the functions below build the
# checkpoint-key mappings and the dtype-cast wrapper.
# ---------------------------------------------------------------------------
def _fused_qkv_bias_loader(shard_size: int, num_shards: int):
    """Loader for a 1-D fused QKV bias built from the checkpoint's three separate biases.

    Shards each of the q/k/v biases to the rank and concatenates them, matching the fused weight layout.

    Args:
        shard_size: per-rank size of each of the q, k, v segments.
        num_shards: TP world size.

    Returns:
        A ``SafetensorsWeightLoader`` producing the fused ``[3 * shard_size]`` bias for a rank.
    """

    # Not fused_qkv_weight_loader: it requires 2-D slices.
    def transform(slices, rank):
        assert len(slices) == 3, "fused QKV bias loader expects [q, k, v] slices"
        r = rank % num_shards
        return torch.cat([s[r * shard_size : (r + 1) * shard_size] for s in slices], dim=0)

    return SafetensorsWeightLoader(transform=transform)


def _cast_weight_loader(loader, dtype, name: str, logged_casts: set):
    """Wrap a loader so its output is cast to ``dtype``, logging each distinct cast once.

    Args:
        loader: the loader to wrap; its ``load`` produces this rank's (pre-cast) tensor.
        dtype: target dtype to cast the loaded tensor to.
        name: parameter name; numeric path segments collapse to ``*`` so all layers log once.
        logged_casts: cast keys already logged, shared across this checkpoint's parameters.

    Returns:
        A ``SafetensorsWeightLoader`` producing the loaded tensor cast to ``dtype``.
    """
    weight_type = ".".join("*" if part.isdigit() else part for part in name.split("."))

    def transform(slices, rank):
        tensor = loader.load(slices, rank)
        cast_key = (weight_type, tensor.dtype, dtype)
        if tensor.dtype != dtype and cast_key not in logged_casts:
            logged_casts.add(cast_key)
            logger.info(
                "Casting weight %s from checkpoint dtype %s to parameter dtype %s", *cast_key
            )
        return tensor.to(dtype)

    return SafetensorsWeightLoader(transform=transform)


def _checkpoint_key_mappings(num_layers: int) -> dict[str, "str | list[str]"]:
    """Build the ``{parameter_name -> checkpoint key(s)}`` map for the framework loader.

    Only parameters whose attribute name differs from the checkpoint key (dotted diffusers keys) or
    that fuse multiple checkpoint tensors need an entry; identity-named parameters are omitted.

    Args:
        num_layers: number of transformer blocks to map.

    Returns:
        The mappings dict consumed by ``load_sharded_pipelined``.
    """
    mappings: dict[str, str | list[str]] = {}
    for i in range(num_layers):
        p = f"transformer_blocks.{i}."
        mappings[p + "attn.fused_qkv_img.weight"] = [
            p + "attn.to_q.weight",
            p + "attn.to_k.weight",
            p + "attn.to_v.weight",
        ]
        mappings[p + "attn.fused_qkv_img.bias"] = [
            p + "attn.to_q.bias",
            p + "attn.to_k.bias",
            p + "attn.to_v.bias",
        ]
        mappings[p + "attn.fused_qkv_txt.weight"] = [
            p + "attn.add_q_proj.weight",
            p + "attn.add_k_proj.weight",
            p + "attn.add_v_proj.weight",
        ]
        mappings[p + "attn.fused_qkv_txt.bias"] = [
            p + "attn.add_q_proj.bias",
            p + "attn.add_k_proj.bias",
            p + "attn.add_v_proj.bias",
        ]
        mappings[p + "attn.to_out_0.weight"] = p + "attn.to_out.0.weight"
        mappings[p + "attn.to_out_0.bias"] = p + "attn.to_out.0.bias"
        # attn.to_add_out is identity-named (only the row shard differs) -> no mapping entry.
        mappings[p + "ff.net_0_proj.weight"] = p + "ff.net.0.proj.weight"
        mappings[p + "ff.net_0_proj.bias"] = p + "ff.net.0.proj.bias"
        mappings[p + "ff.net_2.weight"] = p + "ff.net.2.weight"
        mappings[p + "ff.net_2.bias"] = p + "ff.net.2.bias"
        mappings[p + "ff_context.net_0_proj.weight"] = p + "ff_context.net.0.proj.weight"
        mappings[p + "ff_context.net_0_proj.bias"] = p + "ff_context.net.0.proj.bias"
        mappings[p + "ff_context.net_2.weight"] = p + "ff_context.net.2.weight"
        mappings[p + "ff_context.net_2.bias"] = p + "ff_context.net.2.bias"
    return mappings


def load_transformer_weights(
    model: "torch.nn.Module",
    transformer_dir: str,
    *,
    tp_rank: int = 0,
    tp_size: int = 1,
    device: "torch.device | None" = None,
    strict: bool = True,
):
    """Load this rank's TP shard of a diffusers-layout DiT checkpoint into ``model``.

    Args:
        model: the DiT to populate.
        transformer_dir: directory holding the safetensors.
        tp_rank, tp_size: TP position and world size (the shard count).
        device: device to place loaded tensors on; defaults to CPU.
        strict: raise when a mapped checkpoint key is missing.

    Raises:
        RuntimeError: a parameter is still on the meta device after the load.
    """
    from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint

    mappings = _checkpoint_key_mappings(model.config.num_layers)
    device = device or torch.device("cpu")

    # Cast inside each parameter's loader: otherwise the framework re-casts and warns once per parameter.
    logged_casts: set = set()
    for name, p in model.named_parameters():
        set_weight_loader(p, _cast_weight_loader(get_weight_loader(p), p.dtype, name, logged_casts))

    checkpoint = SafetensorsCheckpoint(transformer_dir)
    result = checkpoint.load_sharded_pipelined(
        tp_rank,
        tp_size,
        model,
        mappings,
        device,
        strict=strict,
    )
    model.load_state_dict(result.state_dict, strict=False, assign=True)
    # On a meta-built model a parameter missing from the state dict stays on meta and fails later, in the
    # compiler or a device move, without its name; report it while it is still identifiable.
    unloaded = [name for name, p in model.named_parameters() if p.is_meta]
    if unloaded:
        raise RuntimeError(
            f"{len(unloaded)} DiT parameter(s) not loaded from {transformer_dir}, still on meta: "
            f"{unloaded[:5]}"
        )
    # T2V has no image-conditioning stream, and a truncated build drops blocks past num_layers; any other
    # leftover means the checkpoint and the key mappings disagree.
    num_layers = model.config.num_layers

    def _is_expected_unused(key: str) -> bool:
        parts = key.split(".")
        if parts[0] == "image_embedder":
            return True
        return (
            parts[0] == "transformer_blocks" and parts[1].isdigit() and int(parts[1]) >= num_layers
        )

    unexpected = [k for k in (result.unexpected_keys or ()) if not _is_expected_unused(k)]
    if unexpected and (not dist.is_initialized() or dist.get_rank() == 0):
        logger.warning(
            "DiT checkpoint has %d keys with no load target, e.g. %s",
            len(unexpected),
            unexpected[:5],
        )


# Register the TeaCache extractor on import. teacache imports this module only inside functions,
# so there is no import cycle.
try:
    from vllm_omni_neuron.diffusion.models.hunyuan_video_1_5.teacache import (
        register as _register_teacache,
    )

    _register_teacache()
except Exception as exc:  # pragma: no cover - TeaCache is optional
    # A missing TeaCache backend (ImportError) or a failed vllm_omni platform lookup (RuntimeError) must
    # not break importing the DiT.
    logger.warning("TeaCache extractor for HunyuanVideo-1.5 not registered: %s", exc)

# Register the Spectrum adapter on import, for the same reason and with the same care. spectrum does
# not import this module at all: it reaches the DiT through the instance it is handed.
try:
    from vllm_omni_neuron.diffusion.models.hunyuan_video_1_5.spectrum import (
        register as _register_spectrum,
    )

    _register_spectrum()
except Exception as exc:  # pragma: no cover - Spectrum is optional
    logger.warning("Spectrum adapter for HunyuanVideo-1.5 not registered: %s", exc)
