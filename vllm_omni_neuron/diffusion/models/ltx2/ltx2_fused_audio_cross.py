# SPDX-License-Identifier: Apache-2.0
"""Run LTX-2 attentions through the ``audio_cross_attention_ltx2`` NKI kernel.

One launch does one attention sublayer for one TP rank:

    Q projection, K|V projection -> Q/K RMS norm (TP all-reduce inside) ->
    optional split RoPE on Q and on K -> softmax attention

The output is ``[1, T, inner_rank]``, before the output projection. The caller applies
``to_out``.

The pipeline uses the kernel for five attentions:

* ``audio_attn2``: audio-text cross-attention, no RoPE.
* ``audio_to_video_attn``: Q is the video shard of this rank, K/V is the full audio.
* ``video_to_audio_attn``: Q is the full audio, K/V is the video. Under SP, the caller
  runs the kernel with ``sp_partial`` and merges the result with ``merge_sp_partials``.
* ``audio_attn1``: the audio self-attention. The STG blocks keep the module path.
* ``attn2``: the video-text cross-attention.

The kernel takes no mask, so a text cross-attention (``audio_attn2``, ``attn2``) uses the
kernel only when its text mask is all zero.

Example::

    packed = pack_cross_attention(_host_view_cross(block.audio_attn2)).to(device)
    out = fused_audio_cross_attention(q_in, kv_in, packed, None, None, groups)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch

from vllm_omni_neuron.diffusion.models.ltx2.ltx2_fused_attention import (
    call_kernel,
    move_tensor_fields,
)

#: The kernel, from the vendored copy of its library (see ``kernels/nkilib_ltx2``).
_KERNEL_MODULE = (
    "vllm_omni_neuron.kernels.nkilib_ltx2.experimental.attention.audio_cross_attention_ltx2"
)


@dataclass
class PackedCrossAttention:
    """The per-rank weights of one cross-attention, in the kernel layout."""

    w_q: torch.Tensor  # [Dq_model, inner_rank], or [Dq_model, inner_rank + num_heads] with the gate
    w_kv: torch.Tensor  # [Dkv_model, 2 * inner_rank], columns K | V
    q_bias: torch.Tensor  # [1, inner_rank], or [1, inner_rank + num_heads] with the gate
    k_bias: torch.Tensor  # [1, inner_rank]
    v_bias: torch.Tensor  # [1, inner_rank]
    q_gamma: torch.Tensor  # [1, inner_rank]
    k_gamma: torch.Tensor  # [1, inner_rank]
    w_o: torch.Tensor  # [inner_rank, Dq_model]; the kernel takes it but the caller projects
    num_heads: int
    d_head: int
    eps: float
    #: True when w_q / q_bias carry the gate columns: the kernel then returns the gated output.
    gate_in_q: bool = False

    def to(self, device: Any) -> "PackedCrossAttention":
        """Return a copy with every tensor field on ``device``.

        Example::

            packed = pack_cross_attention(attn).to("neuron:0")
        """
        return move_tensor_fields(self, device)


_WRAPPED: dict[str, Any] = {}


def prepare_kernel() -> Any:
    """Import and wrap the kernel. Call it eagerly, before tracing.

    Example::

        prepare_kernel()  # at weight-load time
    """
    wrapped = _WRAPPED.get("audio_cross_attention_ltx2")
    if wrapped is None:
        import importlib

        from vllm_omni_neuron.kernels.nki_hop_compat import wrap_nki

        module = importlib.import_module(_KERNEL_MODULE)
        wrapped = wrap_nki(module.audio_cross_attention_ltx2)
        _WRAPPED["audio_cross_attention_ltx2"] = wrapped
    return wrapped


def _kernel():
    wrapped = _WRAPPED.get("audio_cross_attention_ltx2")
    if wrapped is None:
        raise RuntimeError(
            "audio_cross_attention_ltx2 is not prepared. Call prepare_kernel() before the "
            "forward is traced."
        )
    return wrapped


def pack_cross_attention(attn: Any, fuse_gate: bool = False) -> PackedCrossAttention:
    """Build the kernel layout from an ``LTX2Attention`` with separate Q, K, V projections.

    ``fuse_gate`` appends the per-head gate (``to_gate_logits``) to ``w_q`` and ``q_bias``.
    The kernel then returns the gated output. The transformer stores one gate row for each
    channel (``load_weights`` expands each per-head logit), so the per-head gate is each
    ``d_head``-th row.

    ``attn`` must hold host tensors, because Neuron eager mode cannot copy a device view (see
    ``_host_view`` and ``_host_view_cross`` in ``ltx2_transformer``).

    Example::

        packed = pack_cross_attention(_host_view_cross(block.audio_attn2), fuse_gate=True)
    """

    def _bias(linear, width):
        bias = linear.bias
        if bias is None:
            return torch.zeros(1, width, dtype=linear.weight.dtype)
        return bias.detach().reshape(1, -1).contiguous()

    w_q = attn.to_q.weight.detach()
    inner = w_q.shape[0]
    w_o = attn.to_out[0].weight.detach()
    q_cols, q_bias = w_q.t(), _bias(attn.to_q, inner)
    gate = getattr(attn, "to_gate_logits", None) if fuse_gate else None
    if gate is not None:
        gate_w = gate.weight.detach()[:: attn.head_dim]  # [num_heads, Dq_model]
        gate_b = (
            gate.bias.detach()[:: attn.head_dim]
            if gate.bias is not None
            else torch.zeros(gate_w.shape[0], dtype=gate_w.dtype)
        )
        q_cols = torch.cat([q_cols, gate_w.t()], dim=1)
        q_bias = torch.cat([q_bias, gate_b.reshape(1, -1)], dim=1)
    return PackedCrossAttention(
        w_q=q_cols.contiguous(),
        w_kv=torch.cat(
            [attn.to_k.weight.detach().t(), attn.to_v.weight.detach().t()], dim=1
        ).contiguous(),
        q_bias=q_bias.contiguous(),
        k_bias=_bias(attn.to_k, inner),
        v_bias=_bias(attn.to_v, inner),
        q_gamma=attn.norm_q.weight.detach().reshape(1, -1).contiguous(),
        k_gamma=attn.norm_k.weight.detach().reshape(1, -1).contiguous(),
        # RowParallelLinear stores [Dq_model, inner_rank]; the kernel wants [inner_rank, Dq_model].
        w_o=(w_o if w_o.shape[0] == inner else w_o.t()).contiguous(),
        num_heads=inner // attn.head_dim,
        d_head=attn.head_dim,
        eps=float(getattr(attn.norm_q, "eps", getattr(attn.norm_q, "variance_epsilon", 1e-6))),
        gate_in_q=gate is not None,
    )


def merge_sp_partials(
    numerator: torch.Tensor, row_sum: torch.Tensor, neg_scaled_max: torch.Tensor, sp_group: Any
) -> torch.Tensor:
    """Merge the per-rank softmax partials of an ``sp_partial`` call into the full attention.

    With ``m_r = -neg_scaled_max_r``, ``M = max_r m_r`` and ``w_r = exp(m_r - M)``:
    ``out = sum_r numerator_r * w_r / sum_r row_sum_r * w_r``, per query token and head.

    Args:
        numerator: ``[1, T, H * d_head]``, the unnormalized attention of this rank's K|V shard.
        row_sum: ``[1, T, H]`` float32 softmax denominators of this rank's shard.
        neg_scaled_max: ``[1, T, H]`` float32 ``-scale * row max`` of this rank's shard.
        sp_group: the group of the active SP layout (``get_active_cp_group()``).

    Returns:
        ``[1, T, H * d_head]`` in the dtype of ``numerator``.

    Example::

        out = merge_sp_partials(
            *fused_audio_cross_attention(..., sp_partial=True), get_active_cp_group()
        )
    """
    _, t_len, num_heads = row_sum.shape
    inner = numerator.shape[-1]
    num = sp_group.all_gather(numerator.contiguous(), dim=0).float()  # [R, T, inner]
    rsum = sp_group.all_gather(row_sum.contiguous(), dim=0).float()  # [R, T, H]
    m = -sp_group.all_gather(neg_scaled_max.contiguous(), dim=0).float()  # [R, T, H]
    w = torch.exp(m - m.amax(dim=0, keepdim=True))  # [R, T, H]
    num = num.reshape(-1, t_len, num_heads, inner // num_heads) * w.unsqueeze(-1)
    den = (rsum * w).sum(dim=0)  # [T, H]
    out = num.sum(dim=0) / den.unsqueeze(-1)  # [T, H, d_head]
    return out.reshape(1, t_len, inner).to(numerator.dtype)


def fused_audio_cross_attention(
    hidden_q: torch.Tensor,
    hidden_kv: torch.Tensor,
    packed: PackedCrossAttention,
    q_rope: tuple[torch.Tensor, torch.Tensor] | None,
    k_rope: tuple[torch.Tensor, torch.Tensor] | None,
    groups: Any,
    kv_projected: torch.Tensor | None = None,
    k_sqsum_partial: torch.Tensor | None = None,
    sp_partial: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the kernel for this rank.

    Args:
        hidden_q: the modulated query input ``[1, T, Dq_model]``.
        hidden_kv: the modulated context ``[1, S, Dkv_model]``.
        packed: this rank's weights, from ``pack_cross_attention``.
        q_rope, k_rope: split-RoPE caches ``(cos, sin)`` for this rank's heads,
            ``[num_heads, T, d_head // 2]`` and ``[num_heads, S, d_head // 2]``, or None.
        groups: a ``FusedAttentionGroups``; only the TP partition is used.
        kv_projected: optional ``[1, S, 2 * inner_rank]`` K|V that the caller projected
            with the biases. The kernel then skips its K|V projection.
        k_sqsum_partial: ``[1, S, 1]`` float32 sum of K squared over this rank's heads.
            Required with ``kv_projected``.
        sp_partial: attend over this rank's K|V shard only and return the softmax partials
            ``(numerator [1, T, inner], row_sum [1, T, H], -scale * row_max [1, T, H])`` for
            ``merge_sp_partials``. Requires ``kv_projected`` (the local shard).

    Returns:
        Without ``sp_partial``: the attention output before the output projection,
        ``[1, T, num_heads * d_head]``. The kernel applies the gate when
        ``packed.gate_in_q`` is True. With ``sp_partial``: the softmax partials
        ``(numerator, row_sum, -scale * row_max)`` for ``merge_sp_partials``.

    Example::

        out = fused_audio_cross_attention(q_in, kv_in, packed, q_rope, k_rope, groups)
    """
    kwargs: dict[str, Any] = dict(
        hidden_q=hidden_q.contiguous(),
        hidden_kv=hidden_kv.contiguous(),
        w_q=packed.w_q,
        w_kv=packed.w_kv,
        q_gamma=packed.q_gamma,
        k_gamma=packed.k_gamma,
        w_o=packed.w_o,
        num_heads=packed.num_heads,
        d_head=packed.d_head,
        eps=packed.eps,
        scale=1.0 / math.sqrt(packed.d_head),
        q_bias=packed.q_bias,
        tp_size=groups.tp_size,
    )
    if kv_projected is None:
        kwargs["k_bias"], kwargs["v_bias"] = packed.k_bias, packed.v_bias
    else:
        if k_sqsum_partial is None:
            raise ValueError(
                "kv_projected needs k_sqsum_partial. Pass the sum of K squared over the "
                "heads of this rank, [1, S, 1] float32."
            )
        kwargs["kv_projected"] = kv_projected.contiguous()
        kwargs["k_sqsum_partial"] = k_sqsum_partial.contiguous()
    if sp_partial:
        if kv_projected is None:
            raise ValueError("sp_partial needs kv_projected, the K|V of this rank's shard.")
        if packed.gate_in_q:
            raise ValueError(
                "sp_partial returns the ungated numerator. Pack this attention without "
                "fuse_gate and apply the gate after merge_sp_partials."
            )
        kwargs["sp_partial"] = True
    if q_rope is not None:
        kwargs["q_cos"], kwargs["q_sin"] = (t.contiguous() for t in q_rope)
    if k_rope is not None:
        kwargs["k_cos"], kwargs["k_sin"] = (t.contiguous() for t in k_rope)

    return call_kernel(_kernel(), kwargs, groups.tp_groups if groups.tp_size > 1 else (), ())
