# SPDX-License-Identifier: Apache-2.0
"""The attention output projection through the ``output_projection_cte`` NKI kernel.

The fused attention kernels return ``[1, S, inner_rank]``. A torch linear on this layout
makes the compiler add a transpose for each input tile. The kernel reads a
``[1, S, num_heads, d_head]`` view, and a DMA transposes ``d_head`` on load.

The kernel computes the partial sum of this rank. It also adds the bias divided by the TP size
and applies an optional per-channel gate. The TP all-reduce stays in torch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from vllm_omni_neuron.diffusion.models.ltx2.ltx2_fused_attention import move_tensor_fields
from vllm_omni_neuron.kernels.kernel_choice import record_kernel_choice


@dataclass
class PackedOutputProjection:
    """One attention output projection in the kernel layout."""

    weight_t: torch.Tensor  # [inner_rank, D_model]
    bias: torch.Tensor | None  # [1, D_model]. Each rank adds bias / tp in the kernel.
    num_heads: int
    d_head: int

    def to(self, device: Any) -> "PackedOutputProjection":
        """Return a copy with every tensor field on ``device``.

        Example::

            packed = pack_output_projection(linear, d_head=128).to("neuron:0")
        """
        return move_tensor_fields(self, device)


def pack_output_projection(linear: Any, d_head: int) -> PackedOutputProjection:
    """Build the kernel layout from a ``RowParallelLinear`` (host tensors).

    ``RowParallelLinear`` stores this rank's weight as ``[D_model, inner_rank]``; the kernel
    wants ``[inner_rank, D_model]``.

    Example::

        packed = pack_output_projection(host_view.to_out[0], d_head=128)
    """
    weight = linear.weight.detach()
    inner = weight.shape[1]
    if inner % d_head:
        raise ValueError(
            f"The output projection width {inner} is not a multiple of d_head {d_head}. "
            "Pass the head dimension of the attention as d_head."
        )
    bias = getattr(linear, "bias", None)
    return PackedOutputProjection(
        weight_t=weight.t().contiguous(),
        bias=bias.detach().reshape(1, -1).contiguous() if bias is not None else None,
        num_heads=inner // d_head,
        d_head=d_head,
    )


def output_projection_eligible(packed: PackedOutputProjection) -> bool:
    """Return True when the kernel accepts this projection.

    The kernel accepts at most 17 heads. This function also requires a ``d_head`` of at most
    128, and an even ``D_model``, because the two LNC cores split ``D_model``. The decision
    reports through ``record_kernel_choice``.

    Example::

        if output_projection_eligible(packed): ...
    """
    if packed.d_head > 128:
        return record_kernel_choice("ltx2_o_proj", False, "d_head is larger than 128")
    if packed.num_heads > 17:
        return record_kernel_choice("ltx2_o_proj", False, "more than 17 heads on this rank")
    if packed.weight_t.shape[1] % 2:
        return record_kernel_choice("ltx2_o_proj", False, "D_model is odd")
    return record_kernel_choice("ltx2_o_proj", True, "eligible")


def _kernel() -> Any:
    from vllm_omni_neuron.diffusion.models.ltx2.ltx2_attention import SUPPORTED_LNC
    from vllm_omni_neuron.kernels.ltx2.nkilib_ltx2.core.output_projection.output_projection_cte import (
        output_projection_cte,
    )
    from vllm_omni_neuron.lite_compat import wrap_nki_kernel

    return wrap_nki_kernel(output_projection_cte, supported_lnc=SUPPORTED_LNC)


def fused_output_projection(
    attn_out: torch.Tensor,
    packed: PackedOutputProjection,
    bias: torch.Tensor | None = None,
    out_gate: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return the partial output projection of this rank for ``attn_out`` ``[1, S, inner_rank]``.

    The result is ``[1, S, D_model]``, before the TP all-reduce. The kernel adds ``bias`` and
    multiplies by ``out_gate`` when they are not None. ``bias`` is the share of this rank,
    ``packed.bias / tp`` (see ``_kernel_bias_and_gate``). The function does not read
    ``packed.bias``.

    Example::

        partial = fused_output_projection(out, packed, bias=bias, out_gate=gate)
        out = tensor_model_parallel_all_reduce(partial)
    """
    from vllm_omni_neuron.kernels.ltx2.nkilib_ltx2.core.utils.common_types import (
        OProjAttentionLayout,
    )

    b, s, _ = attn_out.shape
    view = attn_out.contiguous().view(b, s, packed.num_heads, packed.d_head)
    # The launcher gives each other kernel argument its signature default.
    return _kernel()(
        attention=view,
        weight=packed.weight_t,
        bias=bias,
        attention_layout=OProjAttentionLayout.BSNd,
        out_gate=out_gate,
    )


def _kernel_bias_and_gate(packed: PackedOutputProjection, out_gate: torch.Tensor | None, dtype):
    """The bias and the gate for the kernel. Each rank adds ``bias / tp`` inside the kernel, so
    the TP all-reduce sums the full bias. A bias or a gate on the full ``[S, D]`` output after
    the reduce makes the compiler transpose that tensor to put D on the partitions."""
    from vllm.distributed import get_tensor_model_parallel_world_size

    tp = get_tensor_model_parallel_world_size()
    bias = None if packed.bias is None else (packed.bias / tp).to(dtype)
    gate = None if out_gate is None else out_gate.reshape(1, -1).to(dtype).contiguous()
    return bias, gate


def project_and_reduce(
    attn_out: torch.Tensor, packed: PackedOutputProjection, out_gate: torch.Tensor | None = None
) -> torch.Tensor:
    """The full output projection, ``out_gate * (attn_out @ W + bias)``, with the bias and the
    gate inside the kernel, then the TP all-reduce.

    Example::

        out = project_and_reduce(out, attn._fused_oproj, gate_msa)
    """
    from vllm.distributed import (
        get_tensor_model_parallel_world_size,
        tensor_model_parallel_all_reduce,
    )

    bias, gate = _kernel_bias_and_gate(packed, out_gate, attn_out.dtype)
    out = fused_output_projection(attn_out, packed, bias=bias, out_gate=gate)
    if get_tensor_model_parallel_world_size() > 1:
        out = tensor_model_parallel_all_reduce(out)
    return out
