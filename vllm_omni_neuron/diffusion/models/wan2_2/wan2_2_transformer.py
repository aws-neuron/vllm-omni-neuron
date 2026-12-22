# SPDX-License-Identifier: Apache-2.0
"""
WanTransformer3DModel for Neuron — follows vLLM-Neuron LLaMA3 patterns.

Uses raw nn.Parameter with weight loaders (no CPL/RPL modules), matching
the structure of vllm_neuron/model/llama3/model.py.

Pure-math classes (RoPE, embeddings, etc.) are imported from vllm-omni.

Supported parallelism: TP, CP (context parallelism via vllm-omni sequence_parallel_size).
"""

import logging
import math
import os
import re
import tempfile
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import vllm_neuron.functional as NF
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.models.normalization import FP32LayerNorm
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.distributed.parallel_state import GroupCoordinator, get_tp_group
from vllm.distributed.utils import get_pp_indices
from vllm.model_executor.models.utils import PPMissingLayer
from vllm_neuron.parallel.neuron_parallel_state import shard_select
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import (
    fused_qkv_weight_loader,
    get_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
)
from vllm_omni.diffusion.distributed.parallel_state import (
    get_pipeline_parallel_rank,
    get_pipeline_parallel_world_size,
)

# Upstream calls the context-parallel group its "sequence-parallel" group; we
# alias it to get_cp_group.
from vllm_omni.diffusion.distributed.parallel_state import get_sp_group as get_cp_group
from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
    WanTimeTextImageEmbedding,
)

from vllm_omni_neuron.diffusion.attention.cp_attention import (
    cp_self_attention,
    nki_attend,
    o_proj,
)
from vllm_omni_neuron.diffusion.cache.spectrum.core import weighted_sum
from vllm_omni_neuron.diffusion.device import can_run_kernel, resolve_can_run_kernel
from vllm_omni_neuron.diffusion.distributed.parallel_state import register_replica_groups
from vllm_omni_neuron.diffusion.distributed.sequence_parallel import (
    sp_all_gather_seq,
    sp_entry,
    sp_exit,
    sp_padded_len,
)
from vllm_omni_neuron.diffusion.distributed.tp_loaders import (
    cast_weight_loader,
    col_bias_loader,
    col_weight_loader,
    deinterleaved_fused_qkv_bias_loader,
    deinterleaved_fused_qkv_weight_loader,
    fused_qkv_bias_loader,
    qk_norm_gamma_loader,
    row_bias_loader,
    row_weight_loader,
)
from vllm_omni_neuron.diffusion.layers.feed_forward import TPFeedForward
from vllm_omni_neuron.diffusion.layers.rope import (
    WanRotaryPosEmbed,
    apply_rotary_emb_wan,
)
from vllm_omni_neuron.diffusion.layers.rope_rotate_half import (
    apply_rotate_half_rope,
    rope_rotate_half_caches,
)
from vllm_omni_neuron.diffusion.quantization.adaln_kernels import adaln_modulate
from vllm_omni_neuron.diffusion.quantization.comfy_fp8_checkpoint import (
    FP8_TOP_LINEAR_MAP,
    SUPPORTED_NATIVE_FP8_MODULES,
    build_fp8_mappings,
    fp8_transformed_parameter_names,
    read_safetensors_header,
    validate_fp8_checkpoint,
)
from vllm_omni_neuron.diffusion.quantization.dequant_loaders import (
    dequant_fused_qkv_weight_loader,
    dequant_replicated_weight_loader,
    dequant_transposed_sharded_weight_loader,
)
from vllm_omni_neuron.kernels.kernel_choice import device_reason, record_kernel_choice
from vllm_omni_neuron.kernels.wan2_2 import qkv_shim as _qkv_shim
from vllm_omni_neuron.lite_compat import wrap_nki_kernel

logger = logging.getLogger(__name__)

# The BF16 QKV shim at the configured LNC (1 or 2). The kernel splits the tokens over its SPMD
# grid, so one program at LNC 1 runs it over all of the tokens. Wrapped once, at import (see the
# launcher note in cp_attention.py). The vendored folder imports only the kernel stack, so the
# launcher lives here and not in the shim.
_bf16_qkv_launch = wrap_nki_kernel(_qkv_shim.torch_compatible_bf16_qkv, supported_lnc=(1, 2))


def _load_adaln_kernel():
    """Wan2.2's vendored ``adaln_quant`` module, for ``adaln_modulate``.

    The bridge calls this on its kernel path only, so the import stays lazy.
    """
    from vllm_omni_neuron.kernels.wan2_2.nkilib.experimental.norm import adaln_quant

    return adaln_quant


def _load_ring_kernel():
    """Wan2.2's vendored ``ring_attention_const_max_fwd`` module, for ``cp_self_attention``.

    The bridge calls this on its ring path only, so the import stays lazy.
    """
    from vllm_omni_neuron.kernels.wan2_2.nkilib.experimental.attention import (
        ring_attention_const_max_fwd,
    )

    return ring_attention_const_max_fwd


def _load_qkv_kernel():
    """Wan2.2's vendored ``qkv_shim`` module, for ``row_mx_qkv_proj``."""
    from vllm_omni_neuron.kernels.wan2_2 import qkv_shim

    return qkv_shim


# ===================================================================
# Config
# ===================================================================

DEFAULT_FP8_MODULES_TO_NOT_CONVERT = frozenset()


def _normalize_modules_to_not_convert(
    quantization: str,
    modules_to_not_convert: list[str] | tuple[str, ...] | None,
) -> frozenset[str]:
    if quantization != "fp8_row_mx":
        if modules_to_not_convert is not None:
            raise ValueError("modules_to_not_convert is only valid with quantization='fp8_row_mx'")
        return frozenset()

    modules = (
        DEFAULT_FP8_MODULES_TO_NOT_CONVERT
        if modules_to_not_convert is None
        else frozenset(modules_to_not_convert)
    )
    unsupported = modules - SUPPORTED_NATIVE_FP8_MODULES
    if unsupported:
        raise ValueError(
            f"unsupported modules_to_not_convert entries: {sorted(unsupported)}; "
            f"expected a subset of {sorted(SUPPORTED_NATIVE_FP8_MODULES)}"
        )
    return frozenset(modules)


def _select_native_fp8_modules(
    quantization: str,
    modules_to_not_convert: frozenset[str],
) -> frozenset[str]:
    if quantization != "fp8_row_mx":
        return frozenset()
    return SUPPORTED_NATIVE_FP8_MODULES - modules_to_not_convert


def _validate_native_fp8_platform(native_fp8_modules: frozenset[str]) -> None:
    """Reject native ROW_MX modules before constructing them on unsupported hardware."""
    if not native_fp8_modules:
        return

    from vllm_omni_neuron.lite_compat import get_platform_target, is_trn3_platform

    try:
        target = get_platform_target()
    except RuntimeError as exc:
        raise RuntimeError(
            "native ROW_MX kernels require a detectable Trn3 platform; "
            "use modules_to_not_convert=['attn1', 'attn2', 'ffn'] for CPU dequantization"
        ) from exc
    if not is_trn3_platform(target):
        raise ValueError(
            f"native ROW_MX kernels require Trn3, got platform target {target!r}; "
            "use modules_to_not_convert=['attn1', 'attn2', 'ffn'] for CPU dequantization"
        )


_BLOCK_KEY_PREFIX = re.compile(r"^blocks\.(\d+)\.")


def _shift_block_checkpoint_keys(
    mappings: dict[str, str | list[str]], param_names: list[str], start_layer: int
) -> dict[str, str | list[str]]:
    """Point stage-local ``blocks.{j}`` parameters at the global ``blocks.{start_layer + j}`` keys.

    A pipeline-parallel stage numbers its blocks from 0; the checkpoint numbers them globally.
    """
    if start_layer == 0:
        return mappings

    def shift(key: str) -> str:
        return _BLOCK_KEY_PREFIX.sub(lambda m: f"blocks.{int(m[1]) + start_layer}.", key)

    shifted: dict[str, str | list[str]] = {}
    for name in param_names:
        sources = mappings.get(name, name)
        shifted[name] = [shift(k) for k in sources] if isinstance(sources, list) else shift(sources)
    return shifted


def _shard_rope_freqs(freqs: torch.Tensor, lane: int, group: GroupCoordinator) -> torch.Tensor:
    """shard_select a [1, S, 1, D] RoPE table on S, gathering whole rows.

    Wan's tables hold each angle on two adjacent lanes, and the consumers read one lane of each
    pair (cos lanes 0::2, sin lanes 1::2). Sharding the full table lets the compiler fold that
    stride into shard_select's gather, which then moves one 4-byte value per descriptor (about
    2.5 ms per 480p four-layer graph). Sharding the distinct angles and duplicating them back
    gathers contiguous rows and gives the same tensor.
    """
    return shard_select(freqs[..., lane::2], 1, group).repeat_interleave(2, dim=-1)


@dataclass
class WanConfig:
    """Configuration for WanTransformer3DModel.

    ``quantization`` controls checkpoint loading and the DiT matmul implementation.
    ``None`` (the default) and ``"bf16"`` load BF16 weights. ``"fp8_row_mx"`` loads
    the ComfyUI FP8 checkpoint; ``modules_to_not_convert`` selects which projection
    groups are CPU-dequantized rather than executed through native ROW_MX kernels.

    CP self-attention runs the ring-attention NKI kernel (see :func:`cp_self_attention`),
    which keeps K/V local and rotates it around the CP group. Where the kernel cannot run at
    all (CPU mode, fake-tensor tracing, NKI kernels disabled) it falls back to all-gather +
    flash — a capability check, not a setting.
    """

    patch_size: tuple = (1, 2, 2)
    num_attention_heads: int = 40
    attention_head_dim: int = 128
    in_channels: int = 16
    out_channels: int = 16
    text_dim: int = 4096
    freq_dim: int = 256
    ffn_dim: int = 13824
    num_layers: int = 40
    cross_attn_norm: bool = True
    eps: float = 1e-6
    image_dim: int | None = None
    added_kv_proj_dim: int | None = None
    rope_max_seq_len: int = 1024
    pos_embed_seq_len: int | None = None
    quantization: str | None = None
    modules_to_not_convert: list[str] | None = None
    tp_sequence_parallel: bool = False


# ===================================================================
# Model classes
# ===================================================================


def _can_use_wan_bf16_fused_qkv(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    q_gamma: torch.Tensor,
    k_gamma: torch.Tensor,
    rotary_emb,
    *,
    num_heads: int,
    head_dim: int,
) -> bool:
    """Capability gate for the BF16 fused QKV CTE kernel (projection + Q/K RMSNorm + RoPE).

    The kernel keeps one batch's per-token Q/K sum(x**2) in SBUF, so it takes batch one; Wan2.2
    CFGP2 presents batch one to each CFG replica.
    """
    if not can_run_kernel(hidden):
        return record_kernel_choice("wan_bf16_qkv", False, device_reason(hidden))
    if rotary_emb is None:
        return record_kernel_choice("wan_bf16_qkv", False, "no rotary embedding")
    if hidden.dtype != torch.bfloat16 or hidden.dim() != 3 or weight.dim() != 2 or bias.dim() != 1:
        return record_kernel_choice("wan_bf16_qkv", False, "unexpected operand dtype or rank")

    batch, sequence, hidden_size = hidden.shape
    qkv_size = weight.shape[1]
    eligible = (
        batch == 1
        and sequence > 0
        and hidden_size == weight.shape[0]
        and hidden_size % 128 == 0
        and qkv_size <= 4096
        and qkv_size == 3 * num_heads * head_dim
        and head_dim == 128
        and bias.shape[0] == qkv_size
        and tuple(q_gamma.shape) == (1, num_heads * head_dim)
        and tuple(k_gamma.shape) == (1, num_heads * head_dim)
    )
    if not eligible:
        return record_kernel_choice("wan_bf16_qkv", False, "shape outside the kernel limits")

    freqs_cos, freqs_sin = rotary_emb
    if not (
        freqs_cos.shape == freqs_sin.shape
        and freqs_cos.shape[0] == batch
        and freqs_cos.shape[1] == sequence
        and freqs_cos.shape[-1] == head_dim
    ):
        return record_kernel_choice("wan_bf16_qkv", False, "rotary table does not match the tokens")
    return record_kernel_choice("wan_bf16_qkv", True, "eligible")


def _wan_bf16_fused_qkv(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    q_gamma: torch.Tensor,
    k_gamma: torch.Tensor,
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
    *,
    num_heads: int,
    head_dim: int,
    norm_eps: float,
    replica_groups,
) -> torch.Tensor:
    """Run the BF16 QKV projection, across-heads Q/K RMSNorm (TP all-reduce) and RoPE in one kernel.

    ``cos_cache`` / ``sin_cache`` are the rotate-half ``[B, S, head_dim]`` tables. The kernel runs
    at LNC 1 or LNC 2.
    """
    from vllm_omni_neuron.kernels.wan2_2.nkilib.core.utils.common_types import (
        NormType,
        QKVOutputLayout,
    )

    return _bf16_qkv_launch(
        hidden=hidden,
        qkv_weights=weight,
        bias=bias,
        d_head=head_dim,
        num_q_heads=num_heads,
        num_kv_heads=num_heads,
        output_layout=QKVOutputLayout.BSD,
        fused_rope=True,
        cos_cache=cos_cache,
        sin_cache=sin_cache,
        qk_norm_pre_rope_q_norm=NormType.RMS_NORM_ACROSS_HEADS,
        qk_norm_pre_rope_k_norm=NormType.RMS_NORM_ACROSS_HEADS,
        qk_norm_pre_rope_eps=norm_eps,
        qk_norm_pre_rope_q_gamma=q_gamma,
        qk_norm_pre_rope_k_gamma=k_gamma,
        replica_groups=replica_groups,
    )


def _install_qk_norm_gamma_loader(
    module: nn.Module, *, deinterleave: bool, num_shards: int | None = None
) -> None:
    """Reshape ``norm_q``/``norm_k`` gamma to the kernel's ``[1, dim]`` row and load it that way.

    The fused kernel takes the qk-norm gamma as a ``[1, dim]`` row: de-interleaved per head on the
    fused rotate-half RoPE path (``deinterleave=True``, self-attention), plain row-reshaped
    otherwise (``deinterleave=False``, cross-attention has no RoPE). Both transforms are constant in
    the loaded weight, so do them once at checkpoint load via a weight loader (replacing
    ``DistributedRMSNorm``'s plain sharding loader) rather than every forward.

    ``num_shards`` matches the projection sharding: ``module.tp_size`` (default) shards the gamma
    across the TP head split; ``1`` loads the full-width gamma on every rank (replicated
    cross-attention, whose across-heads RMS norm is computed locally over all heads).
    """
    shards = module.tp_size if num_shards is None else num_shards
    for norm in (module.norm_q, module.norm_k):
        hidden_size = norm.weight.shape[0]
        norm.weight = nn.Parameter(torch.ones(1, hidden_size), requires_grad=False)
        set_weight_loader(
            norm.weight,
            qk_norm_gamma_loader(hidden_size, shards, module.head_dim, deinterleave),
        )


class DistributedRMSNorm(nn.Module):
    """RMSNorm with global RMS across TP ranks via all-reduce.

    Uses the TP-only process group so that only ranks sharing the same
    sequence tokens participate in the reduction (correct with CP).
    """

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))
        tp_size = get_tensor_model_parallel_world_size()
        self.tp_size = tp_size
        self.tp_group = get_tp_group().device_group
        if tp_size > 1:
            set_weight_loader(
                self.weight,
                sharding_weight_loader(
                    shard_dim=0,
                    shard_size=hidden_size,
                    num_shards=tp_size,
                ),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x_float = x.float()
        local_sum_sq = (x_float**2).sum(dim=-1, keepdim=True)

        if self.tp_size > 1:
            global_sum_sq = local_sum_sq.clone()
            dist.all_reduce(global_sum_sq, group=self.tp_group)
            global_count = x.shape[-1] * self.tp_size
        else:
            global_sum_sq = local_sum_sq
            global_count = x.shape[-1]

        rms = torch.sqrt(global_sum_sq / global_count + self.eps)
        return ((x_float / rms) * self.weight.float()).to(input_dtype)


class WanSelfAttention(nn.Module):
    """Self-attention with fused QKV projection (LLaMA pattern).

    ``project_qkv`` runs the QKV projection (NF.qkv_proj when the per-rank QKV width fits its SBUF
    budget, torch.matmul otherwise), the Q/K DistributedRMSNorm and Wan RoPE;
    :class:`WanSelfAttentionBF16Fused` replaces it with one fused kernel. Attention and the output
    projection use direct NKI-Lib kernels.

    CP self-attention always runs the ring-attention NKI kernel (see
    :func:`cp_self_attention`); there is no knob to select a different path.
    """

    _uses_native_qkv_projection = False

    def __init__(
        self,
        dim: int,
        num_heads: int,
        head_dim: int,
        eps: float = 1e-5,
        tp_sequence_parallel: bool = False,
    ):
        super().__init__()
        self.head_dim = head_dim

        tp_size = get_tensor_model_parallel_world_size()
        self.tp_size = tp_size
        self.tp_group = get_tp_group().device_group
        self.sp_enabled = tp_sequence_parallel
        self.sp_real_len: int | None = None
        self.sp_padded_len: int | None = None
        self.num_heads = num_heads // tp_size
        tp_inner_dim = self.num_heads * head_dim

        # CP group
        cp_group = get_cp_group()
        self.cp_size = cp_group.world_size
        self.cp_group = cp_group if self.cp_size > 1 else None

        # Default (ring) path: ring attention needs the GLOBAL ranks of every CP ring
        # (each SPMD rank resolves its own ring internally). get_cp_replica_groups derives
        # them from the same partition source register_replica_groups uses, so the kernel's
        # groups and the registered mesh partition stay consistent.
        self.cp_replica_groups = None
        if self.cp_size > 1:
            from vllm_omni_neuron.diffusion.distributed.parallel_state import get_cp_replica_groups

            self.cp_replica_groups = get_cp_replica_groups(tp_size, self.cp_size)

        # Per-rank sizes (MHA: q == k == v)
        q_size = tp_inner_dim
        kv_size = tp_inner_dim
        qkv_size = q_size + 2 * kv_size
        self.qkv_split = [q_size, q_size + kv_size]

        # In WanSelfAttention.__init__, after qkv_size is computed:
        # NF.qkv_proj NKI kernel exceeds SBUF budget when qkv output dim > 2048
        self._use_nf_qkv_proj = qkv_size <= 2048
        if (
            not self._use_nf_qkv_proj
            and not self._uses_native_qkv_projection
            and get_tensor_model_parallel_rank() == 0
        ):
            logger.warning(
                "NKI QKV kernel disabled: qkv_size=%d exceeds SBUF budget limit of 2048. "
                "Falling back to torch.matmul",
                qkv_size,
            )

        # Fused QKV: [dim, qkv_size_per_rank]
        self.qkv_proj_weight = nn.Parameter(torch.empty(dim, qkv_size))
        set_weight_loader(
            self.qkv_proj_weight,
            fused_qkv_weight_loader(
                q_size=q_size,
                kv_size=kv_size,
                shard_dim=1,
                num_shards=tp_size,
                is_storage_transposed=True,
            ),
        )
        self.qkv_proj_bias = nn.Parameter(torch.empty(qkv_size))
        set_weight_loader(
            self.qkv_proj_bias,
            fused_qkv_bias_loader(q_size=q_size, kv_size=kv_size),
        )

        self.norm_q = DistributedRMSNorm(tp_inner_dim, eps=eps)
        self.norm_k = DistributedRMSNorm(tp_inner_dim, eps=eps)

        # Output projection: [tp_inner_dim, dim]
        self.o_proj_weight = nn.Parameter(torch.empty(tp_inner_dim, dim))
        set_weight_loader(self.o_proj_weight, row_weight_loader(tp_inner_dim, tp_size))
        self.o_proj_bias = nn.Parameter(torch.empty(dim))
        if tp_size > 1:
            set_weight_loader(self.o_proj_bias, row_bias_loader(tp_size, dim))

        self.scale = 1.0 / (head_dim**0.5)
        self._can_run_kernel = resolve_can_run_kernel()

    def project_qkv(self, hidden_states: torch.Tensor, rotary_emb=None):
        """Project Q/K/V and apply the Q/K norm and Wan RoPE; returns token-major [B, S, N, D]."""
        if self._use_nf_qkv_proj:
            qkv = NF.qkv_proj(
                hidden_states,
                self.qkv_proj_weight,
                bias=self.qkv_proj_bias.unsqueeze(0),
            )
        else:
            qkv = torch.matmul(hidden_states, self.qkv_proj_weight) + self.qkv_proj_bias
        q, k, v = torch.tensor_split(qkv, self.qkv_split, dim=-1)

        query = self.norm_q(q).unflatten(2, (self.num_heads, self.head_dim))
        key = self.norm_k(k).unflatten(2, (self.num_heads, self.head_dim))
        value = v.unflatten(2, (self.num_heads, self.head_dim))

        if rotary_emb is not None:
            freqs_cos, freqs_sin = rotary_emb
            query = apply_rotary_emb_wan(query, freqs_cos, freqs_sin)
            key = apply_rotary_emb_wan(key, freqs_cos, freqs_sin)
        return query, key, value

    def forward(self, hidden_states: torch.Tensor, rotary_emb=None) -> torch.Tensor:
        hidden_states = sp_entry(
            hidden_states, self.tp_group, self.tp_size, self.sp_enabled, self.sp_real_len
        )
        query, key, value = self.project_qkv(hidden_states, rotary_emb)

        # q/k/v are already token-major [B, S, N, D] out of the projection + norm + unflatten
        # + RoPE, which is exactly what cp_self_attention's ring path wants — no transpose.
        # Shared CP attention core (ring / all-gather + flash). See cp_self_attention.
        hidden_states = cp_self_attention(
            query,
            key,
            value,
            self.scale,
            self.cp_size,
            self.cp_group,
            self.cp_replica_groups,
            # One joint K|V collective permute per ring step instead of separate K and V permutes:
            # half the permutes, so at most two in flight per core. Measured perf-neutral at 720p.
            fuse_kv_permute=True,
            load_kernel=_load_ring_kernel,
        )

        # cp_self_attention returns d-major [B, N, D, S] — already the o-proj layout.
        # Pad the seq dim to sp_padded_len here, on the narrow [B,N,D,S] attention, so the o-proj
        # emits sp_padded_len rows and the wider [B, S, H] sp_exit F.pad self-skips (its
        # ``output.shape[1] < padded_len`` guard is then false). The tail rows are query-only
        # (o-proj has no keys) and are discarded after the block's SP gather.
        if self.sp_enabled and self.sp_padded_len is not None:
            seq_pad = self.sp_padded_len - hidden_states.shape[-1]
            if seq_pad > 0:
                hidden_states = F.pad(hidden_states, (0, seq_pad))
        output = o_proj(
            hidden_states,
            self.o_proj_weight,
            self.o_proj_bias.unsqueeze(0),
        )
        return sp_exit(output, self.tp_group, self.tp_size, self.sp_enabled, self.sp_padded_len)


class WanSelfAttentionBF16Fused(WanSelfAttention):
    """BF16 self-attention with the QKV projection, Q/K RMSNorm and RoPE in one kernel.

    The QKV CTE kernel applies Wan's across-heads Q/K RMSNorm (with its TP all-reduce) and a
    rotate-half RoPE in the same call as the projection, like the Trn3 ROW_MX leaf. The Q/K
    weight and bias columns and the norm gammas are de-interleaved per head at load time so that
    rotate-half reproduces Wan's interleaved RoPE (Q and K get the same permutation, so Q.K^T is
    unchanged). When the capability gate rejects a runtime shape, the torch fallback keeps that
    de-interleaved convention.
    """

    _uses_native_qkv_projection = True

    def __init__(
        self,
        dim: int,
        num_heads: int,
        head_dim: int,
        eps: float = 1e-5,
        tp_sequence_parallel: bool = False,
    ):
        super().__init__(
            dim=dim,
            num_heads=num_heads,
            head_dim=head_dim,
            eps=eps,
            tp_sequence_parallel=tp_sequence_parallel,
        )
        from vllm_omni_neuron.diffusion.distributed.parallel_state import get_tp_replica_groups

        local_width = self.num_heads * self.head_dim
        set_weight_loader(
            self.qkv_proj_weight,
            deinterleaved_fused_qkv_weight_loader(
                local_width, local_width, self.tp_size, self.head_dim
            ),
        )
        set_weight_loader(
            self.qkv_proj_bias,
            deinterleaved_fused_qkv_bias_loader(local_width, local_width, head_dim=self.head_dim),
        )
        # The kernel takes each gamma as a [1, local_width] row, de-interleaved like Q/K.
        _install_qk_norm_gamma_loader(self, deinterleave=True)
        # TP replica groups for the kernel's in-kernel across-heads-norm all-reduce.
        self.qkv_tp_replica_groups = (
            get_tp_replica_groups(self.tp_size, self.cp_size) if self.tp_size > 1 else None
        )

    def project_qkv(self, hidden_states: torch.Tensor, rotary_emb=None):
        use_kernel = _can_use_wan_bf16_fused_qkv(
            hidden_states,
            self.qkv_proj_weight,
            self.qkv_proj_bias,
            self.norm_q.weight,
            self.norm_k.weight,
            rotary_emb,
            num_heads=self.num_heads,
            head_dim=self.head_dim,
        )
        cos_cache = sin_cache = None
        if rotary_emb is not None:
            cos_cache, sin_cache = rope_rotate_half_caches(rotary_emb, self.head_dim)

        if use_kernel:
            batch, sequence = hidden_states.shape[0], hidden_states.shape[1]
            qkv = _wan_bf16_fused_qkv(
                hidden_states,
                self.qkv_proj_weight,
                self.qkv_proj_bias.unsqueeze(0),
                self.norm_q.weight,
                self.norm_k.weight,
                cos_cache.reshape(batch, sequence, self.head_dim).contiguous(),
                sin_cache.reshape(batch, sequence, self.head_dim).contiguous(),
                num_heads=self.num_heads,
                head_dim=self.head_dim,
                norm_eps=self.norm_q.eps,
                replica_groups=self.qkv_tp_replica_groups,
            )
            q, k, v = torch.tensor_split(qkv, self.qkv_split, dim=-1)
            query = q.unflatten(2, (self.num_heads, self.head_dim))
            key = k.unflatten(2, (self.num_heads, self.head_dim))
        else:
            qkv = torch.matmul(hidden_states, self.qkv_proj_weight) + self.qkv_proj_bias
            q, k, v = torch.tensor_split(qkv, self.qkv_split, dim=-1)
            query = self.norm_q(q).unflatten(2, (self.num_heads, self.head_dim))
            key = self.norm_k(k).unflatten(2, (self.num_heads, self.head_dim))
            if rotary_emb is not None:
                query = apply_rotate_half_rope(query, cos_cache, sin_cache)
                key = apply_rotate_half_rope(key, cos_cache, sin_cache)

        value = v.unflatten(2, (self.num_heads, self.head_dim))
        return query, key, value


class WanCrossAttention(nn.Module):
    """Cross-attention (text + optional image) with raw nn.Parameter (LLaMA pattern)."""

    # Whether this layer holds every attention head on every rank instead of a TP slice.
    _replicates_heads = False

    def __init__(
        self,
        dim: int,
        num_heads: int,
        head_dim: int,
        eps: float = 1e-5,
        added_kv_proj_dim: int | None = None,
        tp_sequence_parallel: bool = False,
    ):
        super().__init__()
        self.head_dim = head_dim

        tp_size = get_tensor_model_parallel_world_size()
        self.tp_size = tp_size
        self.tp_group = get_tp_group().device_group
        self.sp_enabled = tp_sequence_parallel
        self.sp_real_len: int | None = None
        self.sp_padded_len: int | None = None
        self.allow_padded_sp_path = True
        self.num_heads = num_heads // tp_size
        tp_inner_dim = self.num_heads * head_dim

        # Q/K/V projections (separate — Q from hidden, K/V from encoder)
        self.q_proj_weight = nn.Parameter(torch.empty(dim, tp_inner_dim))
        set_weight_loader(self.q_proj_weight, col_weight_loader(tp_inner_dim, tp_size))
        self.q_proj_bias = nn.Parameter(torch.empty(tp_inner_dim))
        set_weight_loader(self.q_proj_bias, col_bias_loader(tp_inner_dim, tp_size))

        self.k_proj_weight = nn.Parameter(torch.empty(dim, tp_inner_dim))
        set_weight_loader(self.k_proj_weight, col_weight_loader(tp_inner_dim, tp_size))
        self.k_proj_bias = nn.Parameter(torch.empty(tp_inner_dim))
        set_weight_loader(self.k_proj_bias, col_bias_loader(tp_inner_dim, tp_size))

        self.v_proj_weight = nn.Parameter(torch.empty(dim, tp_inner_dim))
        set_weight_loader(self.v_proj_weight, col_weight_loader(tp_inner_dim, tp_size))
        self.v_proj_bias = nn.Parameter(torch.empty(tp_inner_dim))
        set_weight_loader(self.v_proj_bias, col_bias_loader(tp_inner_dim, tp_size))

        self.norm_q = DistributedRMSNorm(tp_inner_dim, eps=eps)
        self.norm_k = DistributedRMSNorm(tp_inner_dim, eps=eps)

        # Optional image K/V projections
        self.added_kv_proj_dim = added_kv_proj_dim
        if added_kv_proj_dim is not None:
            self.add_k_proj_weight = nn.Parameter(torch.empty(added_kv_proj_dim, tp_inner_dim))
            set_weight_loader(self.add_k_proj_weight, col_weight_loader(tp_inner_dim, tp_size))
            self.add_k_proj_bias = nn.Parameter(torch.empty(tp_inner_dim))
            set_weight_loader(self.add_k_proj_bias, col_bias_loader(tp_inner_dim, tp_size))

            self.add_v_proj_weight = nn.Parameter(torch.empty(added_kv_proj_dim, tp_inner_dim))
            set_weight_loader(self.add_v_proj_weight, col_weight_loader(tp_inner_dim, tp_size))
            self.add_v_proj_bias = nn.Parameter(torch.empty(tp_inner_dim))
            set_weight_loader(self.add_v_proj_bias, col_bias_loader(tp_inner_dim, tp_size))

            self.norm_added_k = DistributedRMSNorm(tp_inner_dim, eps=eps)

        # Output projection
        self.o_proj_weight = nn.Parameter(torch.empty(tp_inner_dim, dim))
        set_weight_loader(self.o_proj_weight, row_weight_loader(tp_inner_dim, tp_size))
        self.o_proj_bias = nn.Parameter(torch.empty(dim))
        if tp_size > 1:
            set_weight_loader(self.o_proj_bias, row_bias_loader(tp_size, dim))

        self.scale = 1.0 / (head_dim**0.5)
        self._can_run_kernel = resolve_can_run_kernel()

    def _use_padded_sp_path(self) -> bool:
        """Whether cross-attention can stay on the SP-padded sequence, skipping the slice/pad.

        Cross-attention's K/V come from the (never SP-padded) encoder context, so an SP pad row
        is only ever a *query* -- it produces a garbage output row that is reduce-scattered and
        finally discarded by ``[:, :S_cp, :]`` after the last block. It never becomes a key, so
        unlike self-attention it cannot dilute a live token's softmax denominator. The Q/o
        projections and the attention kernel already run on the arbitrary (often odd) real
        ``S_cp``, so the even ``sp_padded_len`` needs no extra alignment: staying padded simply
        drops the ``sp_entry`` slice and the ``sp_exit`` F.pad (the latter is already a no-op once
        the tensor is ``sp_padded_len`` long).
        """
        return (
            getattr(self, "allow_padded_sp_path", True)
            and self.sp_enabled
            and self.tp_size > 1
            and self.sp_padded_len is not None
        )

    @property
    def kv_cache_size(self) -> int:
        return 4 if self.added_kv_proj_dim is not None else 2

    def _project_query(self, hidden_states: torch.Tensor) -> torch.Tensor:
        query = self.norm_q(torch.matmul(hidden_states, self.q_proj_weight) + self.q_proj_bias)
        return query.unflatten(2, (self.num_heads, self.head_dim)).transpose(1, 2)

    def project_kv(self, encoder_hidden_states: torch.Tensor) -> tuple[torch.Tensor, ...]:
        encoder_hidden_states_img = None
        if self.added_kv_proj_dim is not None:
            image_context_length = encoder_hidden_states.shape[1] - 512
            encoder_hidden_states_img = encoder_hidden_states[:, :image_context_length]
            encoder_hidden_states = encoder_hidden_states[:, image_context_length:]

        key = self.norm_k(
            torch.matmul(encoder_hidden_states, self.k_proj_weight) + self.k_proj_bias
        )
        value = torch.matmul(encoder_hidden_states, self.v_proj_weight) + self.v_proj_bias
        key = key.unflatten(2, (self.num_heads, self.head_dim)).transpose(1, 2)
        value = value.unflatten(2, (self.num_heads, self.head_dim)).transpose(1, 2)

        if encoder_hidden_states_img is None:
            return key, value

        key_img = self.norm_added_k(
            torch.matmul(encoder_hidden_states_img, self.add_k_proj_weight) + self.add_k_proj_bias
        )
        value_img = (
            torch.matmul(encoder_hidden_states_img, self.add_v_proj_weight) + self.add_v_proj_bias
        )
        key_img = key_img.unflatten(2, (self.num_heads, self.head_dim)).transpose(1, 2)
        value_img = value_img.unflatten(2, (self.num_heads, self.head_dim)).transpose(1, 2)
        return key, value, key_img, value_img

    def _attend_with_kv(
        self, query: torch.Tensor, kv_cache: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        key, value = kv_cache[:2]
        hidden_states = nki_attend(query, key, value, self.scale)
        if len(kv_cache) == 4:
            key_img, value_img = kv_cache[2:]
            hidden_states = hidden_states + nki_attend(query, key_img, value_img, self.scale)
        return hidden_states

    def _project_output(self, hidden_states: torch.Tensor) -> torch.Tensor:
        output = o_proj(
            hidden_states,
            self.o_proj_weight,
            self.o_proj_bias.unsqueeze(0),
        )
        if self._replicates_heads:
            # Full-contraction o-proj over every head yields the complete local
            # [B, S_loc, H] shard -- there is no partial sum to reduce-scatter.
            return output
        return sp_exit(
            output,
            self.tp_group,
            self.tp_size,
            self.sp_enabled,
            self.sp_padded_len,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        cross_attention_kv_cache: tuple[torch.Tensor, ...],
    ) -> torch.Tensor:
        """Attend the local query shard against already-projected encoder K/V.

        This layer never projects K/V itself: cross-attention K/V depend only on the
        encoder context, which is fixed for a whole generation, so they are projected
        once by :meth:`project_kv` in the cache-generating transformer graph and passed
        in here on every later step. Callers that want the one-shot behaviour pass
        ``attn.project_kv(encoder_hidden_states)``.
        """
        if len(cross_attention_kv_cache) != self.kv_cache_size:
            raise ValueError(
                f"expected {self.kv_cache_size} cross-attention K/V tensors, "
                f"got {len(cross_attention_kv_cache)}"
            )
        if not self._replicates_heads:
            # On the padded fast path, pass real_len=None so sp_entry all-gathers without
            # slicing; the closing sp_exit then reduce-scatters without padding (the tensor
            # is already sp_padded_len long).
            hidden_states = sp_entry(
                hidden_states,
                self.tp_group,
                self.tp_size,
                self.sp_enabled,
                None if self._use_padded_sp_path() else self.sp_real_len,
            )
        query = self._project_query(hidden_states)
        return self._project_output(self._attend_with_kv(query, cross_attention_kv_cache))


class WanTransformerBlock(nn.Module):
    """Transformer block with self-attention, cross-attention, and FFN.

    The quantization mode and skip list independently select BF16 or native ROW_MX
    implementations for QKV and output projections, and for the FFN.
    """

    def __init__(
        self,
        dim: int,
        ffn_dim: int,
        num_heads: int,
        eps: float = 1e-6,
        added_kv_proj_dim: int | None = None,
        cross_attn_norm: bool = False,
        quantization: str | None = None,
        modules_to_not_convert: frozenset[str] = frozenset(),
        tp_sequence_parallel: bool = False,
    ):
        super().__init__()
        quantization_mode = (quantization or "bf16").lower()
        if quantization_mode == "bf16":
            self_attention_cls = WanSelfAttentionBF16Fused
            cross_attention_cls = WanCrossAttention
            feed_forward_cls = TPFeedForward
        elif quantization_mode == "fp8_row_mx":
            # Keep the dependency one-way: the FP8 leaves subclass the BF16 leaves,
            # so importing them is deferred until this module is fully initialized.
            from vllm_omni_neuron.diffusion.quantization.row_mx_modules import (
                WanCrossAttentionFP8,
                WanFeedForwardFP8,
                WanSelfAttentionFP8,
            )

            self_attention_cls = (
                WanSelfAttention if "attn1" in modules_to_not_convert else WanSelfAttentionFP8
            )
            cross_attention_cls = (
                WanCrossAttention if "attn2" in modules_to_not_convert else WanCrossAttentionFP8
            )
            feed_forward_cls = (
                TPFeedForward if "ffn" in modules_to_not_convert else WanFeedForwardFP8
            )
        else:
            raise ValueError(f"unsupported Wan quantization mode: {quantization_mode}")

        head_dim = dim // num_heads
        self.norm1 = FP32LayerNorm(dim, eps, elementwise_affine=False)
        self.attn1 = self_attention_cls(
            dim=dim,
            num_heads=num_heads,
            head_dim=head_dim,
            eps=eps,
            tp_sequence_parallel=tp_sequence_parallel,
        )
        self.attn2 = cross_attention_cls(
            dim=dim,
            num_heads=num_heads,
            head_dim=head_dim,
            eps=eps,
            added_kv_proj_dim=added_kv_proj_dim,
            tp_sequence_parallel=tp_sequence_parallel,
        )
        self.norm2 = (
            FP32LayerNorm(dim, eps, elementwise_affine=True) if cross_attn_norm else nn.Identity()
        )
        self.ffn = feed_forward_cls(
            dim=dim,
            inner_dim=ffn_dim,
            dim_out=dim,
            tp_sequence_parallel=tp_sequence_parallel,
        )
        self.norm3 = FP32LayerNorm(dim, eps, elementwise_affine=False)
        self.scale_shift_table = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)
        # Resolve the leaf quant modes once. Reading type(leaf) in forward makes Dynamo
        # guard on the class (CLASS_MATCH), which precompile cannot serialize.
        self._attn1_quant = self._leaf_quant(self.attn1)
        self._attn2_quant = self._leaf_quant(self.attn2)
        self._ffn_quant = self._leaf_quant(self.ffn)
        if get_tensor_model_parallel_rank() == 0:
            logger.info(
                "Fused AdaLN kernel configured (mode=%s): attn1 quant=%s, attn2 quant=%s, ffn quant=%s",
                quantization_mode,
                self._attn1_quant,
                self._attn2_quant,
                self._ffn_quant,
            )
        # Offset of this block's K/V inside the flat per-graph cache. Assigned by
        # WanTransformer3DModel.__init__, which owns the layout.
        self.cross_attention_kv_cache_index = 0

    def set_sp_lengths(self, real_len: int, padded_len: int) -> None:
        for mod in (self.attn1, self.attn2, self.ffn):
            mod.sp_real_len = real_len
            mod.sp_padded_len = padded_len

    @staticmethod
    def _leaf_quant(leaf: nn.Module) -> str:
        # FP8 leaves consume the packed H+4 activation, so the preceding AdaLN row-packs.
        return "row" if "FP8" in type(leaf).__name__ else "none"

    def forward(
        self,
        hidden_states,
        encoder_hidden_states,
        temb,
        rotary_emb,
        *,
        cross_attention_kv_cache,
    ):
        """Run one block, taking the **whole** flat K/V cache and slicing out its own.

        Every block must receive byte-identical arguments, because Cache-DiT replaces
        ``self.blocks`` with a single ``UnifiedBlocks`` wrapper that broadcasts one
        argument list to all of the real blocks (``cache_dit`` ``pattern_base``:
        ``block(hidden_states, encoder_hidden_states, *args, **kwargs)``). Handing each
        block a pre-sliced tuple would give every block the first block's K/V there --
        so the slicing has to happen inside the block, keyed off its own index.

        ``encoder_hidden_states`` is unused: cross-attention K/V are projected once per
        generation and arrive via ``cross_attention_kv_cache``. It stays in the signature,
        by name and position, because Cache-DiT detects its forward pattern from the
        parameter names and passes this argument positionally.
        """
        # cache_dit may pass non-contiguous slices; make all inputs contiguous
        hidden_states = hidden_states.contiguous()
        temb = temb.contiguous()
        shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = (
            self.scale_shift_table + temb.float()
        ).chunk(6, dim=1)

        # Fused AdaLN (norm1): LayerNorm(x) * (1 + scale) + shift, via the NKI kernel with an eager
        # fallback (see adaln_modulate). quant="row" fuses the FP8 activation quantization into the
        # same launch when attn1 is a native ROW_MX leaf, emitting the packed H+4 layout it consumes;
        # otherwise quant="none" returns the BF16 normalized tensor. norm1 has no preceding residual
        # add, so it takes the plain (single-output) form.
        norm_h = adaln_modulate(
            hidden_states,
            1 + scale_msa,
            shift_msa,
            eps=self.norm1.eps,
            norm_type="layer_norm",
            quant=self._attn1_quant,
            load_kernel=_load_adaln_kernel,
        )
        attn1_out = self.attn1(norm_h, rotary_emb)

        # norm2 with the attn1 gated residual add fused in: adaln computes hidden_states +
        # gate_msa * attn1_out (returned as the bf16 residual) and normalizes it. norm2 is affine
        # LayerNorm when cross_attn_norm is set, else norm-free (Identity has no weight/bias/eps).
        if isinstance(self.norm2, nn.Identity):
            norm2_type, norm2_w, norm2_b, norm2_eps = "none", None, None, self.norm1.eps
        else:
            norm2_type, norm2_w, norm2_b, norm2_eps = (
                "layer_norm",
                self.norm2.weight,
                self.norm2.bias,
                self.norm2.eps,
            )
        hidden_states, norm_h = adaln_modulate(
            attn1_out,
            norm2_w,
            norm2_b,
            eps=norm2_eps,
            norm_type=norm2_type,
            quant=self._attn2_quant,
            residual=hidden_states,
            gate=gate_msa,
            load_kernel=_load_adaln_kernel,
        )
        cache_start = self.cross_attention_kv_cache_index
        attn2_out = self.attn2(
            norm_h,
            cross_attention_kv_cache[cache_start : cache_start + self.attn2.kv_cache_size],
        )

        # Fused AdaLN (norm3), with the attn2 (un-gated) residual add fused in: the kernel computes
        # ``hidden_states + attn2_out`` (gate=None) and normalizes it, row-packing for an FP8 FFN.
        hidden_states, norm_h = adaln_modulate(
            attn2_out,
            1 + c_scale_msa,
            c_shift_msa,
            eps=self.norm3.eps,
            norm_type="layer_norm",
            quant=self._ffn_quant,
            residual=hidden_states,
            gate=None,
            load_kernel=_load_adaln_kernel,
        )
        # add3 (FFN gated residual) stays in framework: fusing it would cross the block boundary
        # into the next norm1 and break cache_dit's single-tensor block-output contract.
        hidden_states = (hidden_states.float() + self.ffn(norm_h).float() * c_gate_msa).type_as(
            hidden_states
        )
        return hidden_states


_WAN_FP32_PARAMETER_MODULES = frozenset(
    {"time_embedder", "scale_shift_table", "norm1", "norm2", "norm3"}
)


class WanTransformer3DModel(nn.Module):
    """Wan Transformer 3D model for Neuron. Uses raw nn.Parameter + vllm-omni pure-math classes.

    Supports context parallelism (CP) via vllm-omni's sequence_parallel_size:
    the patch sequence is split across CP ranks before the transformer blocks
    and gathered back after. Each self-attention layer AllGathers K/V internally
    so local Q attends to the full sequence.

    A pipeline-parallel stage builds its own blocks, the condition embedder and RoPE, which
    every stage's blocks read. The patch embedding exists only on the first stage, and the
    output norm, projection and ``scale_shift_table`` only on the last.
    """

    def __init__(
        self,
        patch_size=(1, 2, 2),
        num_attention_heads=40,
        attention_head_dim=128,
        in_channels=16,
        out_channels=16,
        text_dim=4096,
        freq_dim=256,
        ffn_dim=13824,
        num_layers=40,
        cross_attn_norm=True,
        eps=1e-6,
        image_dim=None,
        added_kv_proj_dim=None,
        rope_max_seq_len=1024,
        pos_embed_seq_len=None,
        quantization=None,
        modules_to_not_convert=None,
        tp_sequence_parallel=False,
    ):
        super().__init__()
        self._quantization_mode = (quantization or "bf16").lower()
        if self._quantization_mode not in ("bf16", "fp8_row_mx"):
            raise ValueError(
                f"quantization={quantization!r} is not supported; implemented modes are "
                "'bf16' (or None) and 'fp8_row_mx'."
            )
        self._modules_to_not_convert = _normalize_modules_to_not_convert(
            self._quantization_mode,
            modules_to_not_convert,
        )
        self._native_fp8_modules = _select_native_fp8_modules(
            self._quantization_mode,
            self._modules_to_not_convert,
        )
        _validate_native_fp8_platform(self._native_fp8_modules)

        self.config = WanConfig(
            patch_size=patch_size,
            num_attention_heads=num_attention_heads,
            attention_head_dim=attention_head_dim,
            in_channels=in_channels,
            out_channels=out_channels,
            text_dim=text_dim,
            freq_dim=freq_dim,
            ffn_dim=ffn_dim,
            num_layers=num_layers,
            cross_attn_norm=cross_attn_norm,
            eps=eps,
            image_dim=image_dim,
            added_kv_proj_dim=added_kv_proj_dim,
            rope_max_seq_len=rope_max_seq_len,
            pos_embed_seq_len=pos_embed_seq_len,
            quantization=quantization,
            modules_to_not_convert=(
                sorted(self._modules_to_not_convert)
                if self._quantization_mode == "fp8_row_mx"
                else None
            ),
            tp_sequence_parallel=tp_sequence_parallel,
        )

        inner_dim = num_attention_heads * attention_head_dim
        out_channels = out_channels or in_channels

        # >>> CP: Context parallelism via vllm-omni CP group <<<
        cp_group = get_cp_group()
        self.cp_size = cp_group.world_size
        self.cp_group = cp_group if self.cp_size > 1 else None

        self.tp_size = get_tensor_model_parallel_world_size()
        self.sp_enabled = bool(tp_sequence_parallel) and self.tp_size > 1
        self.tp_group = get_tp_group() if self.sp_enabled else None

        pp_size = get_pipeline_parallel_world_size()
        pp_rank = get_pipeline_parallel_rank()
        self.is_first_pp_stage = pp_rank == 0
        self.is_last_pp_stage = pp_rank == pp_size - 1
        self.start_layer, end_layer = get_pp_indices(num_layers, pp_rank, pp_size)
        self.num_local_layers = end_layer - self.start_layer

        # Make the TP/CP groups resolvable to their full replica-group partitions
        # so the torch-native Neuron backend can legalize collectives for SPMD
        # compilation (otherwise: "replica id #N not seen in replica groups").
        register_replica_groups(
            tp_size=get_tensor_model_parallel_world_size(),
            cp_size=self.cp_size,
        )

        self.rope = WanRotaryPosEmbed(attention_head_dim, patch_size, rope_max_seq_len)
        self.patch_embedding = (
            nn.Conv3d(in_channels, inner_dim, kernel_size=patch_size, stride=patch_size)
            if self.is_first_pp_stage
            else PPMissingLayer()
        )
        self.condition_embedder = WanTimeTextImageEmbedding(
            dim=inner_dim,
            time_freq_dim=freq_dim,
            time_proj_dim=inner_dim * 6,
            text_embed_dim=text_dim,
            image_embed_dim=image_dim,
            pos_embed_seq_len=pos_embed_seq_len,
        )

        self.blocks = nn.ModuleList(
            [
                WanTransformerBlock(
                    inner_dim,
                    ffn_dim,
                    num_attention_heads,
                    eps,
                    added_kv_proj_dim,
                    cross_attn_norm,
                    quantization=self._quantization_mode,
                    modules_to_not_convert=self._modules_to_not_convert,
                    tp_sequence_parallel=tp_sequence_parallel,
                )
                for _ in range(self.num_local_layers)
            ]
        )
        # Keep non-registering references to the real blocks for K/V prefill and
        # sequence-parallel metadata. Cache-DiT may temporarily replace ``self.blocks``.
        self._wan_blocks = tuple(self.blocks)
        # Lay out the flat cross-attention K/V cache and tell each block where its slice
        # starts. Assigned here, in one place, so the offsets tile the flat tuple exactly by
        # construction; a block that reads past its slice is caught by the length check in
        # WanCrossAttention.forward.
        cache_index = 0
        for block in self._wan_blocks:
            block.cross_attention_kv_cache_index = cache_index
            cache_index += block.attn2.kv_cache_size
        self.cross_attention_kv_cache_size = cache_index

        if self.is_last_pp_stage:
            self.norm_out = FP32LayerNorm(inner_dim, eps, elementwise_affine=False)
            self.proj_out = nn.Linear(inner_dim, out_channels * math.prod(patch_size))
            self.scale_shift_table = nn.Parameter(torch.randn(1, 2, inner_dim) / inner_dim**0.5)
        else:
            self.norm_out, self.proj_out = PPMissingLayer(), PPMissingLayer()
            self.register_parameter("scale_shift_table", None)
        self._pp_missing_parameters = frozenset(
            name
            for name, built in (
                ("patch_embedding.weight", self.is_first_pp_stage),
                ("patch_embedding.bias", self.is_first_pp_stage),
                ("proj_out.weight", self.is_last_pp_stage),
                ("proj_out.bias", self.is_last_pp_stage),
                ("scale_shift_table", self.is_last_pp_stage),
            )
            if not built
        )

    @property
    def dtype(self) -> torch.dtype:
        """Return the dtype of the text embedder, which every pipeline-parallel stage builds."""
        return self.condition_embedder.text_embedder.linear_1.weight.dtype

    @staticmethod
    def _concat_encoder_context(
        encoder_hidden_states: torch.Tensor,
        encoder_hidden_states_image: torch.Tensor | None,
    ) -> torch.Tensor:
        """Join the image and text context the way cross-attention expects to see it.

        Image context comes first; ``WanCrossAttention.project_kv`` splits the two back
        apart by taking the trailing 512 text rows, so the order here and the split
        there must stay in sync.
        """
        if encoder_hidden_states_image is None:
            return encoder_hidden_states
        return torch.concat([encoder_hidden_states_image, encoder_hidden_states], dim=1)

    def project_cross_attention_kv(self, encoder_context: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Project the embedded encoder context into every block's cross-attention K/V.

        Returns one flat tuple (``cross_attention_kv_cache_size`` tensors) because it is a
        graph boundary; each block slices its own K/V out by
        ``cross_attention_kv_cache_index``. Cross-attention K/V depend only on this context,
        so the first-step DiT graph projects them once and the steady-state graph reuses
        them for every later step.
        """
        if "attn2" in self._native_fp8_modules:
            from vllm_omni_neuron.diffusion.quantization.row_mx_kernels import (
                row_quantize_packed,
            )

            # K/V input is invariant across all blocks. Quantize it once per expert
            # invocation instead of twice in every cross-attention leaf.
            encoder_context = row_quantize_packed(encoder_context)

        kv_cache: list[torch.Tensor] = []
        for block in self._wan_blocks:
            kv_cache.extend(block.attn2.project_kv(encoder_context))
        return tuple(kv_cache)

    def _patch_embed_local_tokens(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Patch-embed only this CP rank's tokens: [B, C, F, H, W] -> [B, S / cp_size, inner_dim].

        The patch embedding is a Conv3d whose stride equals its kernel, so it is a linear map applied
        to each non-overlapping patch. shard_select takes its offset from a runtime rank tensor (so all
        ranks share one graph), which the compiler cannot fold into the producer: selecting after the
        embedding materializes the full-sequence [B, S, inner_dim] tensor and gathers from it (1.7 GB
        per core at 1080p, enough to overflow trn2 HBM). Selecting the patches first, at
        C * p_t * p_h * p_w values per token, keeps that tensor out of the graph.
        """
        p_t, p_h, p_w = self.config.patch_size
        batch_size, num_channels, num_frames, height, width = hidden_states.shape
        patches = hidden_states.reshape(
            batch_size, num_channels, num_frames // p_t, p_t, height // p_h, p_h, width // p_w, p_w
        )
        # Token order matches patch_embedding(x).flatten(2): (frame, row, column); the per-token
        # feature order matches the Conv3d weight: (channel, p_t, p_h, p_w).
        patches = patches.permute(0, 2, 4, 6, 1, 3, 5, 7).reshape(
            batch_size, -1, num_channels * p_t * p_h * p_w
        )
        patches = shard_select(patches, 1, self.cp_group)
        weight = self.patch_embedding.weight.reshape(self.patch_embedding.out_channels, -1)
        return F.linear(patches, weight, self.patch_embedding.bias)

    def forward_and_cache_cross_attention_kv(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.LongTensor,
        encoder_hidden_states: torch.Tensor,
        encoder_hidden_states_image: torch.Tensor | None = None,
        return_dict: bool = False,
        attention_kwargs: dict[str, Any] | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, ...]:
        """Run the first denoise step and return the K/V it generated.

        This is the cache-generating full DiT graph. Keeping K/V projection inside the
        same graph that consumes it preserves the first step's normal transformer
        numerics, while returning the projected tensors lets the steady-state DiT graph
        consume them on later steps.
        """
        return self.forward(
            hidden_states=hidden_states,
            timestep=timestep,
            encoder_hidden_states=encoder_hidden_states,
            encoder_hidden_states_image=encoder_hidden_states_image,
            return_dict=return_dict,
            attention_kwargs=attention_kwargs,
            cross_attention_kv_cache=None,
            _return_cross_attention_kv_cache=True,
            **kwargs,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.LongTensor,
        encoder_hidden_states: torch.Tensor,
        encoder_hidden_states_image: torch.Tensor | None = None,
        return_dict: bool = True,
        attention_kwargs: dict[str, Any] | None = None,
        cross_attention_kv_cache: tuple[torch.Tensor, ...] | None = None,
        _return_cross_attention_kv_cache: bool = False,
        pp_hidden_states: torch.Tensor | None = None,
        _return_block_output: bool = False,
        _blocks_only: bool = False,
        **kwargs,
    ) -> torch.Tensor | Transformer2DModelOutput:
        """Run this pipeline-parallel stage's blocks.

        Args:
            pp_hidden_states: Block input received from the previous PP stage; ``hidden_states``
                then supplies only the latent shape. A non-last stage returns its block output
                in place of the noise prediction.
            _return_block_output: Return a tuple with the last block's output, as this rank
                holds it, after the noise prediction: what Spectrum stores (see
                ``compile_spectrum``).
            _blocks_only: Stop after the last block and return its output in place of the noise
                prediction, as a non-last stage does.
        """
        if getattr(self, "_lite_cache_dit_enabled", False):
            return self._forward_lite_cache_dit(
                hidden_states,
                timestep,
                encoder_hidden_states,
                encoder_hidden_states_image,
                return_dict,
                cross_attention_kv_cache,
                _return_cross_attention_kv_cache,
            )

        p_t, p_h, p_w = self.config.patch_size
        batch_size, num_channels, num_frames, height, width = hidden_states.shape
        if timestep.shape[0] == 1 and batch_size > 1:
            timestep = timestep.repeat(batch_size)
        post_patch_num_frames = num_frames // p_t
        post_patch_height = height // p_h
        post_patch_width = width // p_w
        rotary_emb = self.rope(hidden_states)
        S = post_patch_num_frames * post_patch_height * post_patch_width
        if self.cp_size > 1 and S % self.cp_size != 0:
            raise ValueError(
                f"Sequence length {S} is not divisible by cp_size {self.cp_size}. "
                f"Choose a resolution/frame count that yields a divisible patch sequence length."
            )
        if pp_hidden_states is not None:
            hidden_states = pp_hidden_states
        elif self.cp_size > 1:
            # >>> CP: each rank embeds only its own share of the sequence <<<
            hidden_states = self._patch_embed_local_tokens(hidden_states)
        else:
            hidden_states = self.patch_embedding(hidden_states).flatten(2).transpose(1, 2)

        temb, timestep_proj, encoder_hidden_states, encoder_hidden_states_image = (
            self.condition_embedder(
                timestep,
                encoder_hidden_states,
                encoder_hidden_states_image,
            )
        )

        timestep_proj = timestep_proj.unflatten(1, (6, -1)).contiguous()

        encoder_context = self._concat_encoder_context(
            encoder_hidden_states, encoder_hidden_states_image
        )

        # >>> CP: hidden_states already holds this rank's tokens; shard rotary_emb to match <<<
        if self.cp_size > 1:
            # Shard rotary_emb to match local token positions
            # rotary_emb: (freqs_cos, freqs_sin) each [1, S, 1, D]
            freqs_cos, freqs_sin = rotary_emb
            freqs_cos = _shard_rope_freqs(freqs_cos, 0, self.cp_group)
            freqs_sin = _shard_rope_freqs(freqs_sin, 1, self.cp_group)
            rotary_emb = (freqs_cos, freqs_sin)

        if self.sp_enabled:
            S_cp = S // self.cp_size
            S_cp_padded = sp_padded_len(S_cp, self.tp_size)
            for block in self._wan_blocks:
                block.set_sp_lengths(S_cp, S_cp_padded)
            if pp_hidden_states is None:
                if S_cp_padded > S_cp:
                    hidden_states = F.pad(hidden_states, (0, 0, 0, S_cp_padded - S_cp))
                hidden_states = shard_select(hidden_states, 1, self.tp_group)

        # The cache-generating first-step graph enters with no K/V and returns the
        # projections it creates. The steady-state graph enters with that cache and
        # skips projection.
        if cross_attention_kv_cache is None:
            cross_attention_kv_cache = self.project_cross_attention_kv(encoder_context)
        elif len(cross_attention_kv_cache) != self.cross_attention_kv_cache_size:
            raise ValueError(
                f"expected {self.cross_attention_kv_cache_size} cross-attention K/V "
                f"tensors, got {len(cross_attention_kv_cache)}"
            )

        # Every block gets the same arguments, including the whole flat cache, and slices
        # out its own K/V. See WanTransformerBlock.forward for why the split cannot be
        # hoisted here: Cache-DiT collapses self.blocks into one wrapper that broadcasts a
        # single argument list to all of the real blocks.
        for block in self.blocks:
            hidden_states = block(
                hidden_states,
                encoder_context,
                timestep_proj,
                rotary_emb,
                cross_attention_kv_cache=cross_attention_kv_cache,
            )
        block_output = hidden_states

        if _blocks_only or not self.is_last_pp_stage:
            if _return_cross_attention_kv_cache:
                return (hidden_states, *cross_attention_kv_cache)
            return (hidden_states,)

        if self.sp_enabled:
            hidden_states = sp_all_gather_seq(
                hidden_states, self.tp_group.device_group, self.tp_size
            )
            hidden_states = hidden_states[:, :S_cp, :]

        # Output norm with scale/shift from temb
        shift, scale = (self.scale_shift_table + temb.unsqueeze(1)).chunk(2, dim=1)

        hidden_states = (self.norm_out(hidden_states.float()) * (1 + scale) + shift).type_as(
            hidden_states
        )
        hidden_states = self.proj_out(hidden_states)

        if self.cp_size > 1:
            hidden_states = self.cp_group.all_gather(hidden_states.contiguous(), dim=1)

        # Unpatchify
        hidden_states = hidden_states.reshape(
            batch_size,
            post_patch_num_frames,
            post_patch_height,
            post_patch_width,
            p_t,
            p_h,
            p_w,
            -1,
        )
        hidden_states = hidden_states.permute(0, 7, 1, 4, 2, 5, 3, 6)
        output = hidden_states.flatten(6, 7).flatten(4, 5).flatten(2, 3)

        outputs = (output, block_output) if _return_block_output else (output,)
        if _return_cross_attention_kv_cache:
            return (*outputs, *cross_attention_kv_cache)
        if _return_block_output or not return_dict:
            return outputs
        return Transformer2DModelOutput(sample=output)

    def configure_lite_cache_dit(self, cached_blocks, model_name: str) -> None:
        """Configure Cache-DiT state for explicit Lite fullgraph regions."""
        if not (self.is_first_pp_stage and self.is_last_pp_stage):
            raise NotImplementedError(
                "Cache-DiT does not support pipeline parallelism. "
                "Set pipeline_parallel_size to 1 or disable the cache backend."
            )
        self.blocks = cached_blocks.transformer_blocks
        self._wan_blocks = tuple(self.blocks)
        cache_index = 0
        for block in self._wan_blocks:
            block.cross_attention_kv_cache_index = cache_index
            cache_index += block.attn2.kv_cache_size
        self.cross_attention_kv_cache_size = cache_index
        manager = cached_blocks.context_manager
        manager.set_context(cached_blocks.cache_context)
        context = manager.get_context()
        config = context.cache_config
        fn_count = config.Fn_compute_blocks
        bn_count = config.Bn_compute_blocks
        middle_end = len(self.blocks) - bn_count if bn_count else len(self.blocks)

        self._cache_dit_fn_blocks = tuple(self.blocks[:fn_count])
        self._cache_dit_mn_blocks = tuple(self.blocks[fn_count:middle_end])
        self._cache_dit_bn_blocks = tuple(self.blocks[middle_end:])
        self._cache_dit_context_manager = manager
        self._cache_dit_context_name = cached_blocks.cache_context
        self._cache_dit_model_name = model_name
        self._cache_dit_buffer_prefix = cached_blocks.cache_prefix
        self._cache_dit_downsample_factor = context.extra_cache_config.downsample_factor
        for block in self.blocks:
            block.attn2.allow_padded_sp_path = False
        if context.extra_cache_config.important_condition_threshold > 0:
            raise ValueError("Lite Cache-DiT does not support important_condition_threshold")
        self._lite_cache_dit_enabled = True

    def compile_lite_cache_dit(self, *args, options=None, **kwargs) -> None:
        """Compile Cache-DiT phases as independent Lite fullgraphs."""
        base_options = dict(options or {})
        compile_kwargs = {
            **kwargs,
            "dynamic": False,
            "fullgraph": True,
        }
        helpers = {
            "probe": self._cache_dit_probe,
            "compute": self._cache_dit_compute,
            "reuse": self._cache_dit_reuse,
            "finalize": self._cache_dit_finalize,
            "diff": self._cache_dit_diff,
        }
        for phase, helper in helpers.items():
            phase_options = {
                **base_options,
                "model_name": f"wan_{self._cache_dit_model_name}_cache_dit_{phase}",
            }
            setattr(
                self,
                f"_compiled_cache_dit_{phase}",
                torch.compile(helper, *args, options=phase_options, **compile_kwargs),
            )

    def _cache_dit_probe(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.LongTensor,
        encoder_hidden_states: torch.Tensor,
        encoder_hidden_states_image: torch.Tensor | None,
        cross_attention_kv_cache: tuple[torch.Tensor, ...] | None,
    ):
        batch_size = hidden_states.shape[0]
        if timestep.shape[0] == 1 and batch_size > 1:
            timestep = timestep.repeat(batch_size)
        rotary_emb = self.rope(hidden_states)
        if self.cp_size > 1:
            hidden_states = self._patch_embed_local_tokens(hidden_states)
        else:
            hidden_states = self.patch_embedding(hidden_states).flatten(2).transpose(1, 2)
        temb, timestep_proj, encoder_hidden_states, encoder_hidden_states_image = (
            self.condition_embedder(
                timestep,
                encoder_hidden_states,
                encoder_hidden_states_image,
            )
        )
        timestep_proj = timestep_proj.unflatten(1, (6, -1)).contiguous()

        encoder_context = self._concat_encoder_context(
            encoder_hidden_states, encoder_hidden_states_image
        )

        if self.cp_size > 1:
            freqs_cos, freqs_sin = rotary_emb
            rotary_emb = (
                _shard_rope_freqs(freqs_cos, 0, self.cp_group),
                _shard_rope_freqs(freqs_sin, 1, self.cp_group),
            )

        sequence_length = hidden_states.shape[1]
        if self.sp_enabled:
            padded_length = sp_padded_len(sequence_length, self.tp_size)
            for block in self._wan_blocks:
                block.set_sp_lengths(sequence_length, padded_length)
            if padded_length > sequence_length:
                hidden_states = F.pad(
                    hidden_states,
                    (0, 0, 0, padded_length - sequence_length),
                )
            hidden_states = shard_select(hidden_states, 1, self.tp_group)

        if cross_attention_kv_cache is None:
            cross_attention_kv_cache = self.project_cross_attention_kv(encoder_context)
        elif len(cross_attention_kv_cache) != self.cross_attention_kv_cache_size:
            raise ValueError(
                f"expected {self.cross_attention_kv_cache_size} cross-attention K/V "
                f"tensors, got {len(cross_attention_kv_cache)}"
            )

        original_hidden_states = hidden_states
        for block in self._cache_dit_fn_blocks:
            hidden_states = block(
                hidden_states,
                encoder_context,
                timestep_proj,
                rotary_emb,
                cross_attention_kv_cache=cross_attention_kv_cache,
            )
        fn_residual = hidden_states - original_hidden_states
        return (
            hidden_states,
            encoder_context,
            timestep_proj,
            rotary_emb[0],
            rotary_emb[1],
            temb,
            fn_residual,
            cross_attention_kv_cache,
        )

    def _cache_dit_compute(
        self,
        hidden_states,
        encoder_hidden_states,
        timestep_proj,
        freqs_cos,
        freqs_sin,
        cross_attention_kv_cache,
    ):
        rotary_emb = (freqs_cos, freqs_sin)
        original_hidden_states = hidden_states
        for block in self._cache_dit_mn_blocks:
            hidden_states = block(
                hidden_states,
                encoder_hidden_states,
                timestep_proj,
                rotary_emb,
                cross_attention_kv_cache=cross_attention_kv_cache,
            )
        residual = hidden_states - original_hidden_states
        for block in self._cache_dit_bn_blocks:
            hidden_states = block(
                hidden_states,
                encoder_hidden_states,
                timestep_proj,
                rotary_emb,
                cross_attention_kv_cache=cross_attention_kv_cache,
            )
        return hidden_states, residual

    def _cache_dit_reuse(
        self,
        hidden_states,
        encoder_hidden_states,
        timestep_proj,
        freqs_cos,
        freqs_sin,
        residual,
        cross_attention_kv_cache,
    ):
        hidden_states = hidden_states + residual
        rotary_emb = (freqs_cos, freqs_sin)
        for block in self._cache_dit_bn_blocks:
            hidden_states = block(
                hidden_states,
                encoder_hidden_states,
                timestep_proj,
                rotary_emb,
                cross_attention_kv_cache=cross_attention_kv_cache,
            )
        return hidden_states

    def _cache_dit_finalize(
        self,
        hidden_states,
        temb,
        input_hidden_states,
    ):
        p_t, p_h, p_w = self.config.patch_size
        batch_size, _, num_frames, height, width = input_hidden_states.shape

        if self.sp_enabled:
            sequence_length = (
                (num_frames // p_t) * (height // p_h) * (width // p_w)
            ) // self.cp_size
            hidden_states = sp_all_gather_seq(
                hidden_states,
                self.tp_group.device_group,
                self.tp_size,
            )
            hidden_states = hidden_states[:, :sequence_length, :]

        shift, scale = (self.scale_shift_table + temb.unsqueeze(1)).chunk(2, dim=1)
        hidden_states = (self.norm_out(hidden_states.float()) * (1 + scale) + shift).type_as(
            hidden_states
        )
        hidden_states = self.proj_out(hidden_states)

        if self.cp_size > 1:
            hidden_states = self.cp_group.all_gather(
                hidden_states.contiguous(),
                dim=1,
            )

        hidden_states = hidden_states.reshape(
            batch_size,
            num_frames // p_t,
            height // p_h,
            width // p_w,
            p_t,
            p_h,
            p_w,
            -1,
        )
        hidden_states = hidden_states.permute(0, 7, 1, 4, 2, 5, 3, 6)
        return hidden_states.flatten(6, 7).flatten(4, 5).flatten(2, 3)

    def _cache_dit_diff(self, previous: torch.Tensor, current: torch.Tensor):
        factor = self._cache_dit_downsample_factor
        if factor > 1:
            current = current[..., ::factor].contiguous()
        totals = torch.stack(
            [
                (previous - current).abs().sum(),
                previous.abs().sum(),
            ]
        )
        if self.sp_enabled:
            dist.all_reduce(totals, op=dist.ReduceOp.SUM, group=self.tp_group.device_group)
        if self.cp_size > 1:
            dist.all_reduce(
                totals,
                op=dist.ReduceOp.SUM,
                group=self.cp_group.device_group,
            )
        return totals[0] / totals[1]

    def _cache_dit_can_reuse(self, fn_residual) -> bool:
        manager = self._cache_dit_context_manager
        context = manager.get_context()
        prefix = self._cache_dit_buffer_prefix
        previous_fn = manager.get_Fn_buffer(f"{prefix}_Fn_residual")
        if previous_fn is None:
            return False
        if manager.is_in_warmup():
            return False

        if manager.is_steps_computation_mask_enabled():
            if manager.is_in_full_compute_steps():
                return False
            if manager.get_steps_computation_policy() == "static":
                return True

        cached_steps = (
            manager.get_cfg_cached_steps()
            if manager.is_separate_cfg_step()
            else manager.get_cached_steps()
        )
        max_cached_steps = manager.get_max_cached_steps()
        if max_cached_steps >= 0 and len(cached_steps) >= max_cached_steps:
            return False

        continuous_cached_steps = (
            manager.get_cfg_continuous_cached_steps()
            if manager.is_separate_cfg_step()
            else manager.get_continuous_cached_steps()
        )
        max_continuous_cached_steps = manager.get_max_continuous_cached_steps()
        if (
            max_continuous_cached_steps >= 0
            and continuous_cached_steps >= max_continuous_cached_steps
        ):
            if manager.is_separate_cfg_step():
                context.cfg_continuous_cached_steps = 0
            else:
                context.continuous_cached_steps = 0
            return False

        accumulated_threshold = manager.max_accumulated_residual_diff_threshold()
        if accumulated_threshold is not None and accumulated_threshold > 0:
            accumulated_residual_diff = (
                manager.get_cfg_accumulated_residual_diff()
                if manager.is_separate_cfg_step()
                else manager.get_accumulated_residual_diff()
            )
            if accumulated_residual_diff >= accumulated_threshold:
                return False

        threshold = manager.get_residual_diff_threshold()
        if threshold <= 0:
            manager.add_residual_diff(-0.0)
            return False
        if threshold >= 1:
            manager.add_residual_diff(-1.0)
            return True

        diff = float(self._compiled_cache_dit_diff(previous_fn, fn_residual).item())
        manager.add_residual_diff(diff)
        return diff < threshold

    def _forward_lite_cache_dit(
        self,
        hidden_states,
        timestep,
        encoder_hidden_states,
        encoder_hidden_states_image,
        return_dict,
        cross_attention_kv_cache,
        return_cross_attention_kv_cache=False,
    ):
        manager = self._cache_dit_context_manager
        manager.set_context(self._cache_dit_context_name)
        (
            prepared_hidden_states,
            prepared_encoder_hidden_states,
            timestep_proj,
            freqs_cos,
            freqs_sin,
            temb,
            fn_residual,
            cross_attention_kv_cache,
        ) = self._compiled_cache_dit_probe(
            hidden_states,
            timestep,
            encoder_hidden_states,
            encoder_hidden_states_image,
            cross_attention_kv_cache,
        )

        manager.mark_step_begin()
        prefix = self._cache_dit_buffer_prefix
        residual = manager.get_Bn_buffer(f"{prefix}_Bn_residual")
        if residual is not None and self._cache_dit_can_reuse(fn_residual):
            prepared_hidden_states = self._compiled_cache_dit_reuse(
                prepared_hidden_states,
                prepared_encoder_hidden_states,
                timestep_proj,
                freqs_cos,
                freqs_sin,
                residual,
                cross_attention_kv_cache,
            )
            manager.add_cached_step()
        else:
            prepared_hidden_states, residual = self._compiled_cache_dit_compute(
                prepared_hidden_states,
                prepared_encoder_hidden_states,
                timestep_proj,
                freqs_cos,
                freqs_sin,
                cross_attention_kv_cache,
            )
            manager.set_Fn_buffer(fn_residual, f"{prefix}_Fn_residual")
            manager.set_Bn_buffer(residual, f"{prefix}_Bn_residual")

        output = self._compiled_cache_dit_finalize(
            prepared_hidden_states,
            temb,
            hidden_states,
        )
        output.reshape(-1)[0].item()
        if return_cross_attention_kv_cache:
            return (output, *cross_attention_kv_cache)
        if not return_dict:
            return (output,)
        return Transformer2DModelOutput(sample=output)

    # ------------------------------------------------------------------
    # Spectrum (``cache_backend: spectrum``). Its hook replaces ``forward`` and decides on the
    # host, step by step, whether the blocks run or their output is forecast. Each kind of step
    # is one graph, so a forward is one launch, as it is without Spectrum. (With
    # ``spectrum_split_epilogue`` a step that runs the blocks is two.) The adapter is in
    # ``wan2_2/spectrum.py``.
    # ------------------------------------------------------------------

    def compile_spectrum(self, *args, options=None, **kwargs) -> None:
        """Compile the Spectrum graphs as independent fullgraphs, in place of the full DiT graphs:

        - ``wan_transformer_spectrum`` and ``wan_transformer_spectrum_cache_gen``: ``forward``
          with the last block's output as one more output, for a step that runs the blocks.
          As without Spectrum there are two: the steady-state graph consumes K/V, and the
          first-step graph generates and returns them;
        - ``wan_transformer_spectrum_skip``: the forecast of that output and the output head on
          it, for a step that skips the blocks.

        With ``spectrum_split_epilogue`` (see ``NeuronSpectrumBackend``) the first two stop at the
        last block's output and are named ``wan_transformer_spectrum_blocks`` and
        ``wan_transformer_spectrum_blocks_cache_gen``. ``wan_transformer_spectrum_epilogue`` is the
        output head on that output.
        """
        base_options = dict(options or {})
        compile_kwargs = {
            **kwargs,
            "dynamic": False,
            "fullgraph": True,
        }
        if getattr(self, "_spectrum_split_epilogue", False):
            graphs = (
                ("blocks", "wan_transformer_spectrum_blocks"),
                ("blocks_cache_gen", "wan_transformer_spectrum_blocks_cache_gen"),
                ("epilogue", "wan_transformer_spectrum_epilogue"),
                ("skip", "wan_transformer_spectrum_skip"),
            )
        else:
            graphs = (
                ("full", "wan_transformer_spectrum"),
                ("full_cache_gen", "wan_transformer_spectrum_cache_gen"),
                ("skip", "wan_transformer_spectrum_skip"),
            )
        for name, model_name in graphs:
            setattr(
                self,
                f"_compiled_spectrum_{name}",
                torch.compile(
                    getattr(self, f"_spectrum_{name}"),
                    *args,
                    options={**base_options, "model_name": model_name},
                    **compile_kwargs,
                ),
            )

    def _spectrum_full(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.LongTensor,
        encoder_hidden_states: torch.Tensor,
        encoder_hidden_states_image: torch.Tensor | None,
        cross_attention_kv_cache: tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """A step that runs the blocks, in the steady state: ``forward``'s noise prediction and
        the last block's output on this rank's shard, which Spectrum stores and forecasts."""
        # The class's forward, because the hook has replaced the instance's.
        return WanTransformer3DModel.forward(
            self,
            hidden_states,
            timestep,
            encoder_hidden_states,
            encoder_hidden_states_image,
            return_dict=False,
            cross_attention_kv_cache=cross_attention_kv_cache,
            _return_block_output=True,
        )

    def _spectrum_full_cache_gen(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.LongTensor,
        encoder_hidden_states: torch.Tensor,
        encoder_hidden_states_image: torch.Tensor | None,
    ) -> tuple[torch.Tensor, ...]:
        """A first step, as ``forward_and_cache_cross_attention_kv`` runs it: ``_spectrum_full``'s
        two outputs, then the K/V it generated."""
        return WanTransformer3DModel.forward(
            self,
            hidden_states,
            timestep,
            encoder_hidden_states,
            encoder_hidden_states_image,
            return_dict=False,
            cross_attention_kv_cache=None,
            _return_cross_attention_kv_cache=True,
            _return_block_output=True,
        )

    def _spectrum_blocks(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.LongTensor,
        encoder_hidden_states: torch.Tensor,
        encoder_hidden_states_image: torch.Tensor | None,
        cross_attention_kv_cache: tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor]:
        """``_spectrum_full`` up to the last block, for ``spectrum_split_epilogue``: the last
        block's output on this rank's shard."""
        return WanTransformer3DModel.forward(
            self,
            hidden_states,
            timestep,
            encoder_hidden_states,
            encoder_hidden_states_image,
            return_dict=False,
            cross_attention_kv_cache=cross_attention_kv_cache,
            _blocks_only=True,
        )

    def _spectrum_blocks_cache_gen(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.LongTensor,
        encoder_hidden_states: torch.Tensor,
        encoder_hidden_states_image: torch.Tensor | None,
    ) -> tuple[torch.Tensor, ...]:
        """``_spectrum_full_cache_gen`` up to the last block: its output, then the K/V."""
        return WanTransformer3DModel.forward(
            self,
            hidden_states,
            timestep,
            encoder_hidden_states,
            encoder_hidden_states_image,
            return_dict=False,
            cross_attention_kv_cache=None,
            _return_cross_attention_kv_cache=True,
            _blocks_only=True,
        )

    def _spectrum_epilogue(
        self,
        block_output: torch.Tensor,
        hidden_states: torch.Tensor,
        timestep: torch.LongTensor,
        encoder_hidden_states: torch.Tensor,
        encoder_hidden_states_image: torch.Tensor | None,
    ) -> tuple[torch.Tensor]:
        """``forward``'s output head on the last block's output, the second graph of a step that
        ``_spectrum_blocks`` began. As in ``_spectrum_skip``, ``hidden_states`` gives the latent
        shape only and the condition embedder runs for ``temb``."""
        if timestep.shape[0] == 1 and hidden_states.shape[0] > 1:
            timestep = timestep.repeat(hidden_states.shape[0])
        temb = self.condition_embedder(
            timestep, encoder_hidden_states, encoder_hidden_states_image
        )[0]
        return (self._cache_dit_finalize(block_output, temb, hidden_states),)

    def _spectrum_skip(
        self,
        weights: torch.Tensor,
        hidden_states: torch.Tensor,
        timestep: torch.LongTensor,
        encoder_hidden_states: torch.Tensor,
        encoder_hidden_states_image: torch.Tensor | None,
        generate_kv: bool,
        *history: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        """A step that skips the blocks: the forecast of the last block's output, the weighted
        sum of the stored outputs ``history``, and ``forward``'s output head on it.

        ``hidden_states`` gives the latent shape only. The condition embedder runs for ``temb``,
        which the head reads; nothing else of the prologue runs. With ``generate_kv`` the K/V
        are projected and returned after the noise prediction: a call that brought none expects
        them back, whichever kind of step it is.
        """
        if timestep.shape[0] == 1 and hidden_states.shape[0] > 1:
            timestep = timestep.repeat(hidden_states.shape[0])
        temb, _, encoder_hidden_states, encoder_hidden_states_image = self.condition_embedder(
            timestep, encoder_hidden_states, encoder_hidden_states_image
        )
        output = self._cache_dit_finalize(weighted_sum(weights, *history), temb, hidden_states)
        if not generate_kv:
            return (output,)
        encoder_context = self._concat_encoder_context(
            encoder_hidden_states, encoder_hidden_states_image
        )
        return (output, *self.project_cross_attention_kv(encoder_context))

    def load_weights(
        self,
        model_name_or_path: str,
        device: torch.device = torch.device("cpu"),
        cache_dir: str | None = None,
    ) -> None:
        """
        Loads a rank-sharded checkpoint to device with pipelined data movement for efficiency.

        Implements a three-stage pipeline:
        1. Cache thread loads files into OS page cache
        2. Main thread reads rank-specific tensor shards from each file
        3. Device thread transfers tensors from CPU to HBM (device memory)

        This pipelining hides I/O latency by overlapping disk reads, CPU processing,
        and host-to-device transfers.

        Args:
            model_name_or_path: HuggingFace model name or directory containing the model weights
            device: Device to load weights to
            cache_dir: Optional cache directory to download model to if loading from HuggingFace
        """
        # Preserve sensitive checkpoint values in both checkpoint formats.
        # Promoting after loading cannot undo an intermediate BF16 rounding.
        for name, param in self.named_parameters():
            if _WAN_FP32_PARAMETER_MODULES.intersection(name.split(".")):
                param.data = param.data.float()

        # A quantized checkpoint needs its own mapping + loaders (different key
        # namespace, packed weights plus scale tensors), so the FP8 path branches
        # before the BF16 mapping below.
        if self._quantization_mode == "fp8_row_mx":
            return self._load_weights_fp8(model_name_or_path, device, cache_dir)

        tp_rank = get_tensor_model_parallel_rank()
        tp_size = get_tensor_model_parallel_world_size()

        # Build explicit mappings (model param name -> checkpoint key(s))
        mappings: dict[str, str | list[str]] = {}
        for i in range(self.num_local_layers):
            # Self-attention: fused QKV
            mappings[f"blocks.{i}.attn1.qkv_proj_weight"] = [
                f"blocks.{i}.attn1.to_q.weight",
                f"blocks.{i}.attn1.to_k.weight",
                f"blocks.{i}.attn1.to_v.weight",
            ]
            mappings[f"blocks.{i}.attn1.qkv_proj_bias"] = [
                f"blocks.{i}.attn1.to_q.bias",
                f"blocks.{i}.attn1.to_k.bias",
                f"blocks.{i}.attn1.to_v.bias",
            ]
            # Self-attention: output projection (to_out.0 in checkpoint)
            mappings[f"blocks.{i}.attn1.o_proj_weight"] = f"blocks.{i}.attn1.to_out.0.weight"
            mappings[f"blocks.{i}.attn1.o_proj_bias"] = f"blocks.{i}.attn1.to_out.0.bias"
            # Cross-attention: individual projections (name change: *_proj_weight -> to_*.weight)
            mappings[f"blocks.{i}.attn2.q_proj_weight"] = f"blocks.{i}.attn2.to_q.weight"
            mappings[f"blocks.{i}.attn2.q_proj_bias"] = f"blocks.{i}.attn2.to_q.bias"
            mappings[f"blocks.{i}.attn2.k_proj_weight"] = f"blocks.{i}.attn2.to_k.weight"
            mappings[f"blocks.{i}.attn2.k_proj_bias"] = f"blocks.{i}.attn2.to_k.bias"
            mappings[f"blocks.{i}.attn2.v_proj_weight"] = f"blocks.{i}.attn2.to_v.weight"
            mappings[f"blocks.{i}.attn2.v_proj_bias"] = f"blocks.{i}.attn2.to_v.bias"
            mappings[f"blocks.{i}.attn2.o_proj_weight"] = f"blocks.{i}.attn2.to_out.0.weight"
            mappings[f"blocks.{i}.attn2.o_proj_bias"] = f"blocks.{i}.attn2.to_out.0.bias"
            # Cross-attention: optional image projections
            if self.config.added_kv_proj_dim is not None:
                mappings[f"blocks.{i}.attn2.add_k_proj_weight"] = (
                    f"blocks.{i}.attn2.add_k_proj.weight"
                )
                mappings[f"blocks.{i}.attn2.add_k_proj_bias"] = f"blocks.{i}.attn2.add_k_proj.bias"
                mappings[f"blocks.{i}.attn2.add_v_proj_weight"] = (
                    f"blocks.{i}.attn2.add_v_proj.weight"
                )
                mappings[f"blocks.{i}.attn2.add_v_proj_bias"] = f"blocks.{i}.attn2.add_v_proj.bias"
            # FFN (net.0.proj -> up_proj, net.2 -> down_proj in checkpoint)
            mappings[f"blocks.{i}.ffn.up_proj_weight"] = f"blocks.{i}.ffn.net.0.proj.weight"
            mappings[f"blocks.{i}.ffn.up_proj_bias"] = f"blocks.{i}.ffn.net.0.proj.bias"
            mappings[f"blocks.{i}.ffn.down_proj_weight"] = f"blocks.{i}.ffn.net.2.weight"
            mappings[f"blocks.{i}.ffn.down_proj_bias"] = f"blocks.{i}.ffn.net.2.bias"

        mappings = _shift_block_checkpoint_keys(
            mappings, [name for name, _ in self.named_parameters()], self.start_layer
        )
        checkpoint = SafetensorsCheckpoint(model_name_or_path, cache_dir)
        logged_casts: set = set()
        for name, param in self.named_parameters():
            set_weight_loader(
                param,
                cast_weight_loader(get_weight_loader(param), param.dtype, name, logged_casts),
            )

        load_result = checkpoint.load_sharded_pipelined(
            tp_rank,
            tp_size,
            self,
            mappings,
            device,
        )
        state_dict = load_result.state_dict

        self.load_state_dict(state_dict, strict=False, assign=True)

    def _attach_fp8_dequant_loaders(self, tp_size: int) -> None:
        """Attach CPU-dequant loaders to the skip-listed projection groups.

        Native ROW_MX leaves own their packed-layout loaders because they declare
        the corresponding parameters and kernel contracts.
        """
        for block in self.blocks:
            a1 = block.attn1
            if "attn1" not in self._native_fp8_modules:
                q_size = a1.qkv_split[0]
                kv_size = a1.qkv_split[1] - a1.qkv_split[0]
                set_weight_loader(
                    a1.qkv_proj_weight,
                    dequant_fused_qkv_weight_loader(q_size, kv_size, tp_size),
                )
                set_weight_loader(
                    a1.o_proj_weight,
                    dequant_transposed_sharded_weight_loader(
                        shard_dim=0,
                        shard_size=a1.o_proj_weight.shape[0],
                        num_shards=tp_size,
                    ),
                )

            a2 = block.attn2
            if "attn2" not in self._native_fp8_modules:
                for projection in ("q", "k", "v"):
                    weight = getattr(a2, f"{projection}_proj_weight")
                    set_weight_loader(
                        weight,
                        dequant_transposed_sharded_weight_loader(
                            shard_dim=1,
                            shard_size=weight.shape[1],
                            num_shards=tp_size,
                        ),
                    )
                set_weight_loader(
                    a2.o_proj_weight,
                    dequant_transposed_sharded_weight_loader(
                        shard_dim=0,
                        shard_size=a2.o_proj_weight.shape[0],
                        num_shards=tp_size,
                    ),
                )

            if "ffn" not in self._native_fp8_modules:
                ff = block.ffn
                set_weight_loader(
                    ff.up_proj_weight,
                    dequant_transposed_sharded_weight_loader(
                        shard_dim=1,
                        shard_size=ff.up_proj_weight.shape[1],
                        num_shards=tp_size,
                    ),
                )
                set_weight_loader(
                    ff.down_proj_weight,
                    dequant_transposed_sharded_weight_loader(
                        shard_dim=0,
                        shard_size=ff.down_proj_weight.shape[0],
                        num_shards=tp_size,
                    ),
                )

        # Replicated (unsharded) condition-embedder linears + final head: dequant whole.
        for model_prefix in FP8_TOP_LINEAR_MAP.values():
            if f"{model_prefix}.weight" in self._pp_missing_parameters:
                continue
            weight = self.get_parameter(f"{model_prefix}.weight")
            set_weight_loader(
                weight,
                dequant_replicated_weight_loader(dtype=weight.dtype),
            )

    def _load_weights_fp8(
        self,
        model_name_or_path: str,
        device: torch.device = torch.device("cpu"),
        cache_dir: str | None = None,
    ) -> None:
        """Load the ComfyUI checkpoint with role-selected native ROW_MX modules.

        Modules excluded from ``modules_to_not_convert`` stay FP8 in
        kernel-specific layouts. Skip-listed modules, condition embedding, and
        the final head are CPU-dequantized to their parameter dtype: FP32 for
        the time embedder, BF16 for the other linear weights.

        1. **Bijectivity** — the model->checkpoint mapping keys must equal the model's
           parameter names exactly (catches a missed norm/modulation rename: a dropped
           rename leaves a real param unmapped and an orphan mapping key).
        2. **Not-FP8 guard** — a clear pre-load error if pointed at a non-FP8 (e.g. BF16)
           checkpoint, instead of a confusing failure deep in the load.
        3. **Missing keys** — the strict load raises, naming the parameter, if any mapped
           ComfyUI key is absent (a wrong or incomplete checkpoint).
        4. **Post-load** — every quantized weight must have populated.
        """
        if self.config.added_kv_proj_dim is not None:
            raise NotImplementedError(
                "fp8_row_mx load path does not support image cross-attention "
                "(added_kv_proj_dim is set); the Wan2.2 T2V ComfyUI checkpoint has no "
                "add_k/add_v projections."
            )

        tp_rank = get_tensor_model_parallel_rank()
        tp_size = get_tensor_model_parallel_world_size()

        mappings = {
            name: keys
            for name, keys in build_fp8_mappings(
                self.num_local_layers,
                self._native_fp8_modules,
            ).items()
            if name not in self._pp_missing_parameters
        }

        # (1) Bijectivity: mapping keys must be exactly the model's parameter names.
        model_param_names = {name for name, _ in self.named_parameters()}
        mapping_names = set(mappings)
        unmapped = sorted(model_param_names - mapping_names)
        orphan = sorted(mapping_names - model_param_names)
        if unmapped or orphan:
            raise RuntimeError(
                "fp8_row_mx mapping is not bijective with the model parameters "
                f"(unmapped params: {unmapped[:8]}; orphan mapping keys: {orphan[:8]}). "
                "A missing norm3->norm2 / modulation->scale_shift_table rename or a "
                "condition-embedder name drift is the usual cause."
            )

        mappings = _shift_block_checkpoint_keys(
            mappings, sorted(model_param_names), self.start_layer
        )
        self._attach_fp8_dequant_loaders(tp_size)

        # (2) Validate every mapped FP8 weight and scale.
        if not os.path.isfile(model_name_or_path):
            raise FileNotFoundError(f"FP8 checkpoint file not found: {model_name_or_path}")
        validate_fp8_checkpoint(
            read_safetensors_header(model_name_or_path),
            self.config.num_layers,
        )

        # (3) Load and transform on the loader threads. strict=True (default) raises,
        # naming the parameter, if any mapped ComfyUI key is absent — so a wrong or
        # incomplete checkpoint fails loudly here.
        # SafetensorsCheckpoint accepts directories but not exact files. Isolate a
        # downloaded expert behind a temporary one-file directory so the loader cannot
        # also discover the other expert in the shared Hugging Face cache directory.
        with tempfile.TemporaryDirectory(prefix="vllm-omni-neuron-fp8-") as checkpoint_dir:
            os.symlink(
                os.path.realpath(model_name_or_path),
                os.path.join(checkpoint_dir, os.path.basename(model_name_or_path)),
            )
            checkpoint = SafetensorsCheckpoint(checkpoint_dir, cache_dir)
            load_result = checkpoint.load_sharded_pipelined(
                tp_rank,
                tp_size,
                self,
                mappings,
                device,
            )
        state_dict = load_result.state_dict

        # Preserve every parameter according to the dtype declared by its leaf.
        # This remains correct if a future kernel uses an integer packed layout.
        parameter_dtypes = {name: parameter.dtype for name, parameter in self.named_parameters()}
        for name, tensor in state_dict.items():
            target_dtype = parameter_dtypes[name]
            if tensor.dtype != target_dtype:
                state_dict[name] = tensor.to(target_dtype)

        # (4) Post-load: every quantized weight must have populated.
        unloaded = [
            name
            for name in fp8_transformed_parameter_names(
                self.num_local_layers,
                self._native_fp8_modules,
            )
            if name not in state_dict and name not in self._pp_missing_parameters
        ]
        if unloaded:
            raise RuntimeError(f"fp8_row_mx: quantized weight(s) failed to load: {unloaded[:8]}")

        self.load_state_dict(state_dict, strict=False, assign=True)


# Register the Spectrum adapter on import. spectrum does not import this module at all: it reaches
# the DiT through the instance it is handed.
try:
    from vllm_omni_neuron.diffusion.models.wan2_2.spectrum import register as _register_spectrum

    _register_spectrum()
except Exception as exc:  # pragma: no cover - Spectrum is optional
    logger.warning("Spectrum adapter for Wan2.2 not registered: %s", exc)
