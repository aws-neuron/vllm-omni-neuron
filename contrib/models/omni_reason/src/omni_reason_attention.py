# SPDX-License-Identifier: Apache-2.0
"""Masked self-attention for Omni-Reason-1 on Neuron: nkilib ``attention_cte`` with per-query key bounds.

Omni-Reason packs ``[condition tokens | target tokens]`` and isolates the conditions with a
boolean self-attention mask: a condition row attends only the condition keys, a target row
attends every key. Each row therefore attends one contiguous key interval ``[lo, hi)``, which is
exactly what ``attention_cte`` takes as ``bound_min`` / ``bound_max`` (``[B*H, S_q, 1]`` int32;
key ``j`` is visible when ``bound_min <= j < bound_max``). The kernel runs non-causal with an
fp32 softmax.

The plugin's LTX-2 attention core sends any masked attention to the upstream SDPA path,
because its ``attention_cte`` call takes no mask. This module adds a third local path:

    masked bool attention whose rows are single intervals  -> ``attention_cte`` with bounds
    unmasked bf16 attention                                 -> the plugin's ``attention_cte``
    anything else                                           -> upstream SDPA

Kernel contract (nkilib 2.34 / nki 0.8):
  * the bounds path asserts ``scale == 1.0``, so Q is pre-scaled by ``softmax_scale``;
  * the bounds are read in 128-query tiles, so S_q is padded to a multiple of 128. A pad row
    gets the empty interval ``[0, 0)``; real rows never reach pad keys because their
    ``bound_max`` is at most the real length;
  * K/V shorter than one 128-row tile gives wrong results in the compiled DiT, so short K/V
    takes the SDPA path (Omni-Reason's self-attention K/V is >= 1008 rows).

The bounds are derived from the mask by the producer (the pipeline packs the sequence and knows
the intervals) and passed through ``AttentionMetadata.extra["kv_bounds"]``. The mask itself is
kept on the metadata, so the SDPA fallback and CPU mode stay exact.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

import nki
import nki.language as nl
import torch
import torch.nn.functional as F
from nkilib.core.attention.attention_cte import attention_cte

from vllm_omni_neuron.diffusion.device import can_run_kernel
from vllm_omni_neuron.diffusion.models.ltx2.ltx2_attention import (
    SUPPORTED_LNC,
    _NeuronLTX2ParallelAttention,
    _nki_attend,
)
from vllm_omni_neuron.kernels.kernel_choice import device_reason, record_kernel_choice
from vllm_omni_neuron.lite_compat import wrap_nki_kernel

logger = logging.getLogger(__name__)

#: attention_cte reads the KV bounds in 128-query tiles (NCC_IBIR243 / OOB DMA otherwise).
Q_TILE = 128
#: attention_cte gives wrong results for K/V shorter than one tile in the compiled DiT.
MIN_KV = 128
#: attention_cte limits (B*H fold, head_dim).
MAX_BH = 512
MAX_HEAD_DIM = 128


@nki.jit
def _bounded_attention_kernel(q, k, v, bound_min, bound_max):
    """Non-causal flash attention of every query over its keys ``[bound_min, bound_max)``.

    q ``[BH, S_q, D]`` (pre-scaled), k/v ``[BH, S_kv, D]``, bounds ``[BH, S_q, 1]`` int32;
    out ``[BH, S_q, D]``.
    """
    return attention_cte(
        q=q,
        k=k,
        v=v,
        scale=1.0,
        causal_mask=False,
        tp_q=True,
        tp_k=True,
        tp_out=False,
        cache_softmax=False,
        softmax_dtype=nl.float32,
        mm_out_dtype=nl.float32,
        bound_min=bound_min,
        bound_max=bound_max,
    )


_bounded_launch: Callable[..., torch.Tensor] | None = None


def get_bounded_launch() -> Callable[..., torch.Tensor]:
    """Build the Lite HOP once, in eager code (see ltx2_attention._get_ltx2_attention_launch)."""
    global _bounded_launch
    if _bounded_launch is None:
        _bounded_launch = wrap_nki_kernel(_bounded_attention_kernel, supported_lnc=SUPPORTED_LNC)
    return _bounded_launch


def row_bounds_from_mask(mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row key interval ``(lo, hi)`` of a bool mask ``[..., S_q, S_kv]`` (host or device).

    Raises ``ValueError`` when a row is not one contiguous interval. Run on the host, once per
    request: the result feeds the kernel and must not depend on traced values.
    """
    m = mask.to(torch.bool)
    s_kv = m.shape[-1]
    idx = torch.arange(s_kv, device=m.device)
    any_row = m.any(-1)
    lo = torch.where(m, idx, s_kv).amin(-1)
    hi = torch.where(m, idx + 1, 0).amax(-1)
    lo = torch.where(any_row, lo, 0)
    hi = torch.where(any_row, hi, 0)
    if not bool(((hi - lo) == m.sum(-1)).all()):
        raise ValueError("attention mask rows are not single contiguous key intervals")
    return lo.to(torch.int32), hi.to(torch.int32)


def kernel_bounds(lo: torch.Tensor, hi: torch.Tensor, heads: int, s_q_padded: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``(B, S_q)`` intervals -> ``[B*heads, S_q_padded, 1]`` int32 kernel bounds (pad rows ``[0,0)``)."""
    b, s_q = lo.shape
    pad = s_q_padded - s_q
    if pad:
        lo = F.pad(lo, (0, pad))
        hi = F.pad(hi, (0, pad))
    lo = lo[:, None, :, None].expand(b, heads, s_q_padded, 1).reshape(b * heads, s_q_padded, 1)
    hi = hi[:, None, :, None].expand(b, heads, s_q_padded, 1).reshape(b * heads, s_q_padded, 1)
    return lo.to(torch.int32).contiguous(), hi.to(torch.int32).contiguous()


def bounded_attend(query, key, value, scale: float, bound_min, bound_max):
    """``attention_cte`` with key bounds. q/k/v ``[B, S, H, D]`` in, ``[B, S_q, H, D]`` out.

    ``bound_min`` / ``bound_max`` are ``[B*H, S_q_padded, 1]`` (``kernel_bounds``).
    """
    b, s_q, h, d = query.shape
    s_kv = key.shape[1]
    s_pad = bound_min.shape[1]
    q = (query.transpose(1, 2).reshape(b * h, s_q, d) * scale)
    if s_pad != s_q:
        q = F.pad(q, (0, 0, 0, s_pad - s_q))
    q = q.contiguous()
    k = key.transpose(1, 2).reshape(b * h, s_kv, d).contiguous()
    v = value.transpose(1, 2).reshape(b * h, s_kv, d).contiguous()
    out = get_bounded_launch()(q, k, v, bound_min, bound_max)
    out = out[:, :s_q]
    return out.reshape(b, h, s_q, d).transpose(1, 2)


def _masked_path(query, key, attn_metadata) -> str:
    mask = getattr(attn_metadata, "attn_mask", None) if attn_metadata is not None else None
    if mask is None:
        return "unmasked"
    bounds = (attn_metadata.extra or {}).get("kv_bounds")
    if bounds is None:
        record_kernel_choice("omni_reason_bounded_attention", False, "mask without kv_bounds", by_design=True)
        return "upstream"
    if query.dtype == torch.float32:
        record_kernel_choice("omni_reason_bounded_attention", False, "float32 query", by_design=True)
        return "upstream"
    if not can_run_kernel(query):
        record_kernel_choice("omni_reason_bounded_attention", False, device_reason(query))
        return "upstream"
    b, s_q, h, d = query.shape
    if b * h > MAX_BH or d > MAX_HEAD_DIM or key.shape[1] < MIN_KV:
        record_kernel_choice("omni_reason_bounded_attention", False, "shape outside the kernel limits", by_design=True)
        return "upstream"
    record_kernel_choice("omni_reason_bounded_attention", True, "eligible")
    return "bounded"


class OmniReasonParallelAttention(_NeuronLTX2ParallelAttention):
    """LTX-2 Neuron attention core with the bounded (masked) ``attention_cte`` path.

    TP only (no SP / ring): Omni-Reason runs TP4 per chip, CFG across chips.
    """

    def _run_local_attention(self, query, key, value, attn_metadata):
        path = _masked_path(query, key, attn_metadata)
        if path == "bounded":
            bmin, bmax = attn_metadata.extra["kv_bounds"]
            return bounded_attend(query, key, value, self.softmax_scale, bmin, bmax)
        if path == "unmasked":
            if query.dtype != torch.float32 and can_run_kernel(query) and key.shape[1] >= MIN_KV:
                record_kernel_choice("omni_reason_cross_attention_cte", True, "eligible")
                return _nki_attend(query, key, value, scale=self.softmax_scale)
            record_kernel_choice("omni_reason_cross_attention_cte", False, "fp32, short K/V or no kernel", by_design=True)
            return self._upstream_run_local_attention(query, key, value, attn_metadata)
        return self._upstream_run_local_attention(query, key, value, attn_metadata)


def install_omni_reason_attention(transformer) -> int:
    """Swap every LTX2Attention core to ``OmniReasonParallelAttention``; build launchers eagerly."""
    from vllm_omni.diffusion.models.ltx2.ltx2_transformer import LTX2Attention, _LTX2ParallelAttention

    from vllm_omni_neuron.diffusion.models.ltx2.ltx2_attention import _get_ltx2_attention_launch

    try:
        get_bounded_launch()
        _get_ltx2_attention_launch()
    except (ImportError, ValueError) as exc:  # CPU mode without Lite, or an unsupported LNC
        logger.warning("[OmniReason] NKI attention launchers unavailable (%s); SDPA only", exc)
    import torch._dynamo as dynamo

    dynamo.config.cache_size_limit = max(dynamo.config.cache_size_limit, 128)
    dynamo.config.recompile_limit = max(dynamo.config.recompile_limit, 128)
    n = 0
    for module in transformer.modules():
        if isinstance(module, LTX2Attention):
            attn = getattr(module, "attn", None)
            if attn is not None and type(attn) in (_LTX2ParallelAttention, _NeuronLTX2ParallelAttention):
                attn.__class__ = OmniReasonParallelAttention
                attn.skip_sequence_parallel = True
                n += 1
    logger.info("[OmniReason] bounded attention installed on %d attention cores", n)
    return n
