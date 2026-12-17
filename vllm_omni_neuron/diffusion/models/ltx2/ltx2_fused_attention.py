# SPDX-License-Identifier: Apache-2.0
"""The LTX-2 video self-attention megakernel (``attention_ltx2``).

One launch does one video self-attention sublayer for one TP rank:

    AdaLN-modulated RMS norm -> fused Q|K|V projection -> Q/K RMS norm (TP
    all-reduce inside) -> split RoPE -> flash attention (SP K/V exchange inside)

The output is ``[1, Sq, inner_rank]``, before the output projection. The caller applies
``to_out``.

Dynamo cannot trace nki ``ReplicaGroup`` objects. ``_register_constants`` builds them
outside the graph, and the graph carries only an int key.

Example::

    out = fused_video_self_attention(hidden, packed, cos_h, sin_h, scale, shift, groups)
"""

from __future__ import annotations

import dataclasses
import hashlib
import logging
import math
from dataclasses import dataclass
from typing import Any

import torch

from vllm_omni_neuron import envs

logger = logging.getLogger(__name__)

#: The kernel, from the vendored copy of its library (see ``kernels/ltx2/nkilib_ltx2``).
_KERNEL_MODULE = "vllm_omni_neuron.kernels.ltx2.nkilib_ltx2.experimental.attention.attention_ltx2"


@dataclass(frozen=True)
class FusedAttentionGroups:
    """The full TP and SP partitions of the world, as tuples of global-rank tuples.

    All ranks share one SPMD graph, so each collective must name every group of its
    partition. If a collective names only the group of this rank, the latent becomes NaN.
    An empty tuple means a degree of 1.
    """

    tp_groups: tuple[tuple[int, ...], ...]
    sp_groups: tuple[tuple[int, ...], ...]

    @property
    def tp_size(self) -> int:
        return len(self.tp_groups[0]) if self.tp_groups else 1

    @property
    def sp_size(self) -> int:
        return len(self.sp_groups[0]) if self.sp_groups else 1


def move_tensor_fields(packed: Any, device: Any) -> Any:
    """Return a copy of the dataclass ``packed`` with every tensor field on ``device``.

    Example::

        moved = move_tensor_fields(packed, "neuron:0")
    """
    return dataclasses.replace(
        packed,
        **{
            f.name: v.to(device)
            for f in dataclasses.fields(packed)
            if isinstance(v := getattr(packed, f.name), torch.Tensor)
        },
    )


@dataclass
class PackedSelfAttention:
    """The per-rank weights of one video self-attention, in the kernel layout."""

    w_qkv: torch.Tensor  # [D_model, 3 * inner_rank], columns Q | K | V
    qkv_bias: torch.Tensor  # [1, 3 * inner_rank]
    w_o: torch.Tensor  # [inner_rank, D_model]; the kernel takes it but the caller projects
    q_gamma: torch.Tensor  # [1, inner_rank]
    k_gamma: torch.Tensor  # [1, inner_rank]
    num_heads: int  # heads on this rank
    d_head: int
    eps: float
    #: >0 when w_qkv / qkv_bias carry this many trailing gate-logit columns (the compact
    #: per-head gate, zero-padded). The kernel then applies the gate itself.
    gate_cols: int = 0
    #: The static fp8 QKV projection (see ``quantize_qkv_fp8``): e4m3 weights, one dequant
    #: scale per 512-column group ``[1, G]``, and the e4m3 max of the kernel. None for bf16.
    w_qkv8: torch.Tensor | None = None
    w_qkv8_scale: torch.Tensor | None = None
    fp8_max: float = 240.0

    def to(self, device: Any) -> "PackedSelfAttention":
        """Return a copy with every tensor field on ``device``.

        Example::

            packed = pack_self_attention(attn).to("neuron:0")
        """
        return move_tensor_fields(self, device)


#: The kernel evicts the fp8 QKV projection in groups of this many columns, one scale each.
QKV_FP8_GROUP = 512


def qkv_fp8_max() -> float:
    """Return the e4m3 maximum for the kernel: 448 on trn3 (OCP e4m3fn), and 240 on trn2.

    Call it at load time, outside a traced region. For an unknown platform, the function
    logs a warning and returns 240. This value is in range on trn2 and on trn3.

    Example::

        packed = quantize_qkv_fp8(packed, qkv_fp8_max())
    """
    try:
        from vllm_omni_neuron.lite_compat import get_platform_target

        target = get_platform_target()
    except (RuntimeError, ImportError) as exc:  # no Lite, or Lite cannot detect the platform
        logger.warning(
            "[NeuronLTX2] The platform target is unknown (%s). The fp8 QKV projection uses the "
            "trn2 e4m3 maximum 240. On trn3, set NEURON_PLATFORM_TARGET_OVERRIDE=trn3 to use "
            "448.",
            exc,
        )
        return 240.0
    return 448.0 if target.startswith("trn3") else 240.0


def quantize_qkv_fp8(packed: PackedSelfAttention, fp8_max: float) -> PackedSelfAttention:
    """Return a copy of ``packed`` with the static fp8 weights of the QKV projection (host tensors).

    Each 512-column group of ``w_qkv`` (Q, K, V and the gate columns) gets one scale, so the
    groups do not share one e4m3 range. The kernel applies the scale at the eviction.

    Example::

        packed = quantize_qkv_fp8(pack_self_attention(attn), qkv_fp8_max())
    """
    w = packed.w_qkv.float()
    d_model, cols = w.shape
    groups = -(-cols // QKV_FP8_GROUP)
    padded = torch.nn.functional.pad(w, (0, groups * QKV_FP8_GROUP - cols))
    group_max = padded.abs().reshape(d_model, groups, QKV_FP8_GROUP).amax(dim=2).amax(dim=0)
    scale = (group_max / fp8_max).clamp(min=1e-12)
    col_scale = scale.repeat_interleave(QKV_FP8_GROUP)[:cols].reshape(1, -1)
    return dataclasses.replace(
        packed,
        w_qkv8=(w / col_scale).to(torch.float8_e4m3fn).contiguous(),
        w_qkv8_scale=scale.reshape(1, groups).contiguous(),
        fp8_max=fp8_max,
    )


_WRAPPED: dict[str, Any] = {}


def prepare_kernel() -> Any:
    """Import and wrap the kernel. Call it before tracing, because dynamo cannot trace ``importlib``.

    The function also writes the ring variables of the kernel (see ``set_kernel_ring_env``),
    because the kernel reads them at import.

    Example::

        prepare_kernel()  # at weight-load time
    """
    wrapped = _WRAPPED.get("attention_ltx2")
    if wrapped is None:
        import importlib

        from vllm_omni_neuron.diffusion.models.ltx2.ltx2_precision import set_kernel_ring_env
        from vllm_omni_neuron.kernels.nki_hop_compat import wrap_nki

        set_kernel_ring_env()
        module = importlib.import_module(_KERNEL_MODULE)
        wrapped = wrap_nki(module.attention_ltx2)
        _WRAPPED["attention_ltx2"] = wrapped
    return wrapped


def _kernel():
    wrapped = _WRAPPED.get("attention_ltx2")
    if wrapped is None:
        raise RuntimeError(
            "attention_ltx2 is not prepared. Call prepare_kernel() before the forward is traced."
        )
    return wrapped


@torch._dynamo.assume_constant_result
def _register_constants(
    kernel_idx: int, constants: dict, tp_groups: tuple, sp_groups: tuple
) -> int:
    """Register the kernel constants and the ReplicaGroups, and return a stable int key.

    The key is an md5 of the constants' ``repr``. The default key of ``nki_hop`` is the
    ``hash()`` of the constants, and a ReplicaGroup has no stable hash. So the default key
    does not work for these constants.
    """
    from nki.collectives import ReplicaGroup

    from vllm_omni_neuron.kernels.nki_hop_compat import kernel_registry

    args = dict(constants)
    args["replica_group"] = ReplicaGroup([list(g) for g in tp_groups]) if tp_groups else None
    if sp_groups:
        args["sp_replica_group"] = ReplicaGroup([list(g) for g in sp_groups])
    canonical = "|".join(f"{n}={v!r}" for n, v in sorted(args.items()))
    key = int(hashlib.md5(f"{kernel_idx}|{canonical}".encode()).hexdigest()[:15], 16)
    kernel_registry.add_constant_args(args, key)
    return key


def call_kernel(wrapped: Any, kwargs: dict[str, Any], tp_groups: tuple, sp_groups: tuple) -> Any:
    """Call a prepared kernel. Give the tensors to the graph and the other values as constants.

    The collective groups go to the registry with the constants (see ``_register_constants``).
    Give an empty tuple for a degree of 1.

    Example::

        out = call_kernel(_kernel(), kwargs, groups.tp_groups, ())
    """
    from vllm_omni_neuron.diffusion.models.ltx2.ltx2_attention import SUPPORTED_LNC
    from vllm_omni_neuron.kernels.nki_hop_compat import nki_kernel_wrapper
    from vllm_omni_neuron.lite_compat import coerce_lnc

    tensor_names, tensor_args, constants = [], [], {}
    for name in wrapped.kernel_arg_names:
        if name in ("replica_group", "sp_replica_group") or name not in kwargs:
            continue
        value = kwargs[name]
        if isinstance(value, torch.Tensor):
            tensor_names.append(name)
            tensor_args.append(value)
        else:
            constants[name] = value
    key = _register_constants(wrapped.kernel_idx, constants, tp_groups, sp_groups)
    return nki_kernel_wrapper(
        kernel_idx=wrapped.kernel_idx,
        grid=wrapped[coerce_lnc(envs.NEURON_LOGICAL_NC_CONFIG, supported_lnc=SUPPORTED_LNC)].grid,
        backend_config="",
        operand_output_aliases={},
        args=tuple(tensor_args),
        arg_names=tensor_names,
        constant_args_key=key,
    )


#: Width of the gate-logit tile that gate-in-QKV appends to the packed QKV weight: one
#: column per head, zero-padded to one full 128-column tile.
GATE_QKV_COLS = 128


def pack_self_attention(attn: Any, gate_in_qkv: bool = False) -> PackedSelfAttention:
    """Build the kernel layout from a self-attention with one fused ``to_qkv``.

    The kernel takes the transpose of the ``[3 * inner_rank, D_model]`` QKV weight.

    ``gate_in_qkv`` appends the per-head gate (``to_gate_logits``) as ``GATE_QKV_COLS``
    trailing columns, and the kernel applies the gate. The transformer stores one gate row for
    each channel (``load_weights`` expands each per-head logit), so the per-head gate is each
    ``d_head``-th row. The kernel accepts this only with SP and TP.

    ``attn`` must hold host tensors, because Neuron eager mode cannot copy a device view (see
    ``_host_view`` and ``_host_view_cross`` in ``ltx2_transformer``). ``_host_view`` gives one
    ``to_qkv`` also when the module has separate ``to_q``, ``to_k`` and ``to_v``.

    Example::

        packed = pack_self_attention(_host_view(block.attn1), gate_in_qkv=True).to(device)
    """
    weight = attn.to_qkv.weight.detach()
    bias = attn.to_qkv.bias
    # The kernel asserts the shape of w_o and returns the attention BEFORE the projection,
    # so give it the real weight rather than an uninitialized buffer.
    w_o = attn.to_out[0].weight.detach()
    inner = weight.shape[0] // 3
    if bias is None:
        bias = torch.zeros(3 * inner, dtype=weight.dtype, device=weight.device)
    w_qkv, qkv_bias = weight.t(), bias.detach().reshape(1, -1)
    gate = getattr(attn, "to_gate_logits", None) if gate_in_qkv else None
    gate_cols = 0
    if gate is not None:
        gate_w = gate.weight.detach()[:: attn.head_dim].t()  # [D_model, num_heads]
        gate_b = (
            gate.bias.detach()[:: attn.head_dim]
            if gate.bias is not None
            else torch.zeros(gate_w.shape[1], dtype=gate_w.dtype, device=gate_w.device)
        )
        pad = GATE_QKV_COLS - gate_w.shape[1]
        w_qkv = torch.cat([w_qkv, torch.nn.functional.pad(gate_w, (0, pad))], dim=1)
        qkv_bias = torch.cat(
            [qkv_bias, torch.nn.functional.pad(gate_b.reshape(1, -1), (0, pad))], dim=1
        )
        gate_cols = GATE_QKV_COLS
    return PackedSelfAttention(
        w_qkv=w_qkv.contiguous(),
        qkv_bias=qkv_bias.contiguous(),
        # RowParallelLinear stores [D_model, inner_rank]; the kernel wants [inner_rank, D_model].
        w_o=(w_o if w_o.shape[0] == inner else w_o.t()).contiguous(),
        q_gamma=attn.norm_q.weight.detach().reshape(1, -1).contiguous(),
        k_gamma=attn.norm_k.weight.detach().reshape(1, -1).contiguous(),
        num_heads=inner // attn.head_dim,
        d_head=attn.head_dim,
        eps=float(getattr(attn.norm_q, "eps", getattr(attn.norm_q, "variance_epsilon", 1e-6))),
        gate_cols=gate_cols,
    )


def fused_video_self_attention(
    hidden: torch.Tensor,
    packed: PackedSelfAttention,
    cos_h: torch.Tensor,
    sin_h: torch.Tensor,
    scale: torch.Tensor | None,
    shift: torch.Tensor | None,
    groups: FusedAttentionGroups,
    gate_skip: bool = False,
) -> torch.Tensor:
    """Run the megakernel on this rank's query shard.

    Args:
        hidden: the block input ``[1, Sq, D_model]``. With ``scale``, it is the RAW input,
            and the kernel applies the RMS norm and the modulation. With ``scale`` None, it
            is the normed and modulated input, and the kernel applies no input norm.
        packed: this rank's weights, from ``pack_self_attention``.
        cos_h, sin_h: split-RoPE caches for this rank's heads and query shard,
            ``[num_heads, Sq, d_head // 2]``.
        scale, shift: the AdaLN modulation of the attention input (``[1, D_model]`` each),
            or None for no modulation. A None shift with a scale applies the scale only.
        groups: the full TP and SP partitions (``FusedAttentionGroups``).
        gate_skip: do not apply the gate columns of ``packed`` (the caller gates). The
            kernel applies them only with the fused AdaLN, so a pre-modulated ``hidden``
            (``scale`` None) needs this.

    Returns:
        The attention output before the output projection, ``[1, Sq, num_heads * d_head]``.
        It is gated when ``packed.gate_cols`` is set and ``gate_skip`` is False, and
        ungated otherwise.

    Example::

        out = fused_video_self_attention(x, packed, cos_h, sin_h, scale, shift, groups)
    """
    # NKI kernels need contiguous HBM inputs. Under SP the RoPE caches are sharded views.
    # Copy them inside the graph, because Neuron eager mode cannot copy a device view.
    hidden, cos_h, sin_h = hidden.contiguous(), cos_h.contiguous(), sin_h.contiguous()
    if scale is not None:
        scale = scale.contiguous()
    if shift is not None:
        shift = shift.contiguous()
    kwargs: dict[str, Any] = dict(
        hidden=hidden,
        w_qkv=packed.w_qkv,
        q_gamma=packed.q_gamma,
        k_gamma=packed.k_gamma,
        cos_cache=cos_h,
        sin_cache=sin_h,
        w_o=packed.w_o,
        num_heads=packed.num_heads,
        d_head=packed.d_head,
        eps=packed.eps,
        scale=1.0 / math.sqrt(packed.d_head),
        qkv_bias=packed.qkv_bias,
        tp_size=groups.tp_size,
    )
    if scale is not None:
        kwargs["input_norm_weights"] = (1 + scale).reshape(1, -1)
        if shift is not None:
            kwargs["input_norm_bias"] = shift.reshape(1, -1)
    if groups.sp_size > 1:
        kwargs["sp_size"] = groups.sp_size
    if packed.gate_cols:
        kwargs["qkv_gate_cols"] = packed.gate_cols
        kwargs["qkv_gate_skip"] = gate_skip
    if packed.w_qkv8 is not None and groups.sp_size > 1 and scale is not None:
        # The input scale is a bound on the fused-norm output: |rms_norm(x) * g + b| is at most
        # sqrt(D) * max|g| + max|b|.
        g_max = kwargs["input_norm_weights"].float().abs().amax(dim=-1, keepdim=True)
        b_max = shift.float().abs().amax(dim=-1, keepdim=True) if shift is not None else 0.0
        bound = math.sqrt(hidden.shape[-1]) * g_max + b_max
        kwargs["w_qkv"] = packed.w_qkv8
        kwargs["qkv_fp8_static"] = True
        kwargs["qkv_w_scale"] = packed.w_qkv8_scale
        kwargs["qkv_in_scale"] = (bound / packed.fp8_max).clamp(min=1e-12).reshape(1, 1)

    return call_kernel(
        _kernel(),
        kwargs,
        groups.tp_groups if groups.tp_size > 1 else (),
        groups.sp_groups if groups.sp_size > 1 else (),
    )
