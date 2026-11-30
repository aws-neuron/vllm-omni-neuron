# SPDX-License-Identifier: Apache-2.0
"""The LTX-2 FeedForward through the head-first ``hf_ffn`` NKI kernel.

One launch computes the partial of ``GELU_tanh(x @ W_in + b_in) @ W_out`` for this rank.
The two LNC cores split the FF axis. The TP all-reduce and the ``proj_out`` bias stay in torch.

The kernel reads ``W_in`` as ``[D, FF_rank]`` and ``W_out`` as ``[FF_rank, D]``.
``pack_feed_forward`` builds these on the host, because Neuron eager mode cannot copy a
device view.

Example::

    packed = pack_feed_forward(block.ff, tp_size=4).to(device)
    out = fused_feed_forward(norm_hidden_states, packed)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from vllm_omni_neuron.diffusion.models.ltx2.ltx2_fused_attention import move_tensor_fields
from vllm_omni_neuron.kernels.kernel_choice import record_kernel_choice

#: The kernel splits ``proj_out`` in 512-column blocks of D. Each LNC core takes one half of the
#: 512-wide FF blocks, so FF_rank must be a multiple of 1024.
_D_BLOCK = 512
_FF_BLOCK = 1024
#: The double_row matmuls of the fp8 kernels need a token count that is a multiple of 16.
_FP8_TOKEN_MULTIPLE = 16


@dataclass
class PackedFeedForward:
    """The per-rank weights of one FeedForward, in the kernel layout."""

    w_in: torch.Tensor  # [D, FF_rank]
    b_in: torch.Tensor  # [1, FF_rank]
    w_out: torch.Tensor  # [FF_rank, D]
    b_out: torch.Tensor | None  # [D], added once after the TP all-reduce
    tp_size: int
    #: fp8 weights: e4m3 W_in [D, FF_rank] with scale [FF_rank, 1], and e4m3 W_out
    #: [FF_rank, D] with scale [1, D]. ``w_in`` and ``w_out`` are then empty.
    w_in8: torch.Tensor | None = None
    w_in_sc: torch.Tensor | None = None
    w_out8: torch.Tensor | None = None
    w_out_sc: torch.Tensor | None = None

    def to(self, device: Any) -> "PackedFeedForward":
        """Return a copy with every tensor field on ``device``.

        Example::

            packed = pack_feed_forward(ff, tp_size=4).to("neuron:0")
        """
        return move_tensor_fields(self, device)


def pack_feed_forward(ff: Any, tp_size: int, fp8: bool = False) -> PackedFeedForward:
    """Build the kernel layout from an upstream ``LTX2FeedForward`` (host tensors).

    ``net[0].proj`` is the column-parallel ``proj_in`` (``[FF_rank, D]``) and ``net[2]`` the
    row-parallel ``proj_out`` (``[D, FF_rank]``).

    ``fp8`` quantizes both projections to e4m3 with one scale per output column.
    This changes the numerics.

    Example::

        packed = pack_feed_forward(block.ff, tp_size=4, fp8=True)
    """
    proj_in, proj_out = ff.net[0].proj, ff.net[2]
    w_in = proj_in.weight.detach().cpu()
    ff_rank = w_in.shape[0]
    b_in = proj_in.bias
    b_in = b_in.detach().cpu() if b_in is not None else torch.zeros(ff_rank, dtype=w_in.dtype)
    b_out = proj_out.bias
    packed = PackedFeedForward(
        w_in=w_in.t().contiguous(),
        b_in=b_in.reshape(1, -1).contiguous(),
        w_out=proj_out.weight.detach().cpu().t().contiguous(),
        b_out=b_out.detach().cpu().contiguous() if b_out is not None else None,
        tp_size=tp_size,
    )
    if fp8:
        from vllm_omni_neuron.kernels.hf_ffn import ffn_fp8_pack, ffn_fp8_pack_out

        packed.w_in8, packed.w_in_sc = ffn_fp8_pack(packed.w_in)
        packed.w_out8, packed.w_out_sc = ffn_fp8_pack_out(packed.w_out)
        packed.w_in = packed.w_out = torch.empty(0, dtype=packed.w_in.dtype)
    return packed


def feed_forward_eligible(x: torch.Tensor, packed: PackedFeedForward) -> bool:
    """Return True when ``x`` (``[B, S, D]``) can run the kernel with these weights.

    The fp8 kernels take one batch row. The decision reports through
    ``record_kernel_choice``. The function branches with ``if``, so that each reason is a
    constant at trace time.

    Example::

        if feed_forward_eligible(x, packed):
            out = fused_feed_forward(x, packed)
    """
    fp8 = packed.w_in8 is not None
    d_model, ff_rank = (packed.w_in8 if fp8 else packed.w_in).shape
    if x.dim() != 3:
        return record_kernel_choice("ltx2_ffn", False, "input is not [B, S, D]")
    if x.shape[-1] != d_model:
        return record_kernel_choice("ltx2_ffn", False, "input width is not D_model")
    if d_model % _D_BLOCK:
        return record_kernel_choice("ltx2_ffn", False, f"D_model is not a multiple of {_D_BLOCK}")
    if ff_rank % _FF_BLOCK:
        return record_kernel_choice("ltx2_ffn", False, f"FF_rank is not a multiple of {_FF_BLOCK}")
    if fp8 and x.shape[0] != 1:
        return record_kernel_choice("ltx2_ffn", False, "fp8 weights with more than one batch row")
    return record_kernel_choice("ltx2_ffn", True, "eligible (fp8)" if fp8 else "eligible (bf16)")


def fused_feed_forward(x: torch.Tensor, packed: PackedFeedForward) -> torch.Tensor:
    """``LTX2FeedForward(x)`` through the kernel: ``[B, S, D]`` in, ``[B, S, D]`` out.

    Example::

        out = fused_feed_forward(norm_hidden_states, packed)
    """
    from vllm.distributed import tensor_model_parallel_all_reduce

    from vllm_omni_neuron.kernels.hf_ffn import hf_ffn_proj, hf_ffn_proj_fp8n

    if packed.w_in8 is not None:
        # The FeedForward acts on each token alone, so zero tokens at the end do not change the
        # other tokens. The max of |x| for the e4m3 scale also does not change.
        tokens = x.shape[1]
        pad = -tokens % _FP8_TOKEN_MULTIPLE
        out = hf_ffn_proj_fp8n(
            torch.nn.functional.pad(x, (0, 0, 0, pad)) if pad else x,
            packed.w_in8,
            packed.w_in_sc,
            packed.w_out8,
            packed.w_out_sc,
            packed.b_in,
        )
        if pad:
            out = out[:, :tokens]
    else:
        out = hf_ffn_proj(x, packed.w_in, packed.w_out, b_in=packed.b_in)
    if packed.tp_size > 1:
        out = tensor_model_parallel_all_reduce(out)
    if packed.b_out is not None:
        out = out + packed.b_out
    return out
