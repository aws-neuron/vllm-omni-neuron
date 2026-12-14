# SPDX-License-Identifier: Apache-2.0
"""NKI flash and ring attention, the context-parallel self-attention core and the o-projection."""

import nki
import nki.language as nl
import torch
from nkilib.core.attention.attention_cte import attention_cte
from nkilib.core.output_projection.output_projection_cte import output_projection_cte
from nkilib.core.utils.common_types import QuantizationType
from vllm_neuron.functional.attention.attention_cte import MAX_BS, MAX_HEAD_DIM, MAX_SEQLEN

from vllm_omni_neuron.diffusion.device import can_run_kernel
from vllm_omni_neuron.kernels.kernel_choice import device_reason, record_kernel_choice
from vllm_omni_neuron.lite_compat import wrap_nki_kernel


@nki.jit
def _wan_attention_kernel(q, k, v):
    """Non-causal flash attention with a **d-major** output (``tp_out=True``).

    Takes ``[BN, S, D]`` q/k/v and returns ``[BN, D, S_q]`` rather than
    ``[BN, S_q, D]``, because every consumer of Wan attention is an o-projection
    kernel that wants ``[B, N, D, S]`` — so emitting d-major here removes an HBM
    transpose of the whole attention output at each call site.

    ``tp_out`` only swaps which MM2 operand is stationary (both orientations need
    the same internal P-transpose), so the added in-kernel cost is just a 128xD
    ``nc_transpose`` of the softmax reciprocal per Q group.
    """
    return attention_cte(
        q=q,
        k=k,
        v=v,
        scale=1.0,
        causal_mask=False,
        tp_q=True,
        tp_k=True,
        tp_out=True,
        cache_softmax=False,
        softmax_dtype=nl.float32,
        mm_out_dtype=nl.float32,
    )


# Wrapped once, at import, like vllm-neuron's module-level launchers (e.g. wrapped_mlp in
# vllm_neuron/functional/mlp.py). Calling wrap_nki inside compiled code makes Dynamo guard
# on the @nki.jit object's __wrapped__, which a precompile warm start restores as _Missing.
# Lite fixes that in aws-neuron/private-torch-neuronx#2267 (_install_guarded_function_reducer),
# which the images we run on do not carry yet. Launch at the configured LNC (1 or 2).
# TODO: Lite 3407 carries #2267 (vllm-neuron-dependencies image 6538946009, py314, vllm 0.31).
# Once the code is updated to run on that newest release image, inline
# wrap_nki(kernel)[2](...) calls restore too; revisit whether to keep these launchers.
_wan_attention_launch = wrap_nki_kernel(_wan_attention_kernel, supported_lnc=(1, 2))


def _wan_nki_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> torch.Tensor:
    return _wan_attention_launch(q, k, v)


MAX_O_PROJ_HEADS = 17


def _can_use_wan_o_proj_kernel(
    active: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> bool:
    if not can_run_kernel(active):
        return record_kernel_choice("wan_o_proj", False, device_reason(active))

    if active.dim() != 4 or weight.dim() != 2:
        return record_kernel_choice("wan_o_proj", False, "unexpected operand rank")

    B, N, D, S = active.shape
    ND, H = weight.shape

    if bias.dim() != 2 or bias.shape != (1, H):
        return record_kernel_choice("wan_o_proj", False, "unexpected bias shape")

    eligible = (
        N * D == ND
        and N <= MAX_O_PROJ_HEADS
        and D <= 128
        and H <= 16384 + 4321
        and B * S <= 128 * 1024
        and H % 2 == 0
    )
    if not eligible:
        return record_kernel_choice("wan_o_proj", False, "shape outside the kernel limits")
    return record_kernel_choice("wan_o_proj", True, "eligible")


@nki.jit
def _wan_o_proj_kernel(
    active,
    weight,
    bias,
):
    """Wan output projection using the NKI-Lib CTE kernel.

    Input:
        active: [B, N, D, S]
        weight: [N*D, H]
        bias:   [1, H]

    Output:
        [B, S, H]
    """
    return output_projection_cte(
        active,
        weight,
        bias,
        QuantizationType.NONE,
        None,
        None,
    )


_wan_o_proj_launch = wrap_nki_kernel(_wan_o_proj_kernel, supported_lnc=(1, 2))


def _wan_nki_o_proj(
    active: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    # LNC 2 matches vllm_neuron.functional.o_proj; the kernel also runs on one core (LNC 1).
    return _wan_o_proj_launch(
        active,
        weight,
        bias,
    )


def o_proj(
    active: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    if _can_use_wan_o_proj_kernel(active, weight, bias):
        return _wan_nki_o_proj(active, weight, bias)

    B, N, D, S = active.shape
    x = active.reshape(B, N * D, S).transpose(1, 2)
    return torch.matmul(x, weight) + bias


def _can_use_wan_attention_kernel(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
) -> bool:
    """Whether the NKI ``attention_cte`` kernel can run for these Wan inputs.

    Same contract as :func:`_can_use_wan_o_proj_kernel`: returns False (so the
    caller takes the torch fallback) when NKI kernels can't run on this device
    (CPU mode, native fake-tensor tracing, or kernels disabled — via
    ``can_run_kernel``) or when the reshaped ``[B*N, S, D]`` operands exceed the
    kernel's batch / sequence / head-dim tiling limits.
    """
    if not can_run_kernel(value):
        return record_kernel_choice("wan_attention", False, device_reason(value))

    # query/key/value are 4D [B, N, S, D]; the kernel folds B*N into its batch.
    if query.dim() != 4 or key.dim() != 4 or value.dim() != 4:
        return record_kernel_choice("wan_attention", False, "q/k/v are not 4D [B, N, S, D]")

    B, N, S_q, D = query.shape
    S_k = key.shape[2]

    if B * N > MAX_BS:
        return record_kernel_choice("wan_attention", False, "B*N exceeds the kernel batch limit")
    if S_q > MAX_SEQLEN or S_k > MAX_SEQLEN:
        return record_kernel_choice("wan_attention", False, "sequence exceeds the kernel limit")
    if D > MAX_HEAD_DIM:
        return record_kernel_choice("wan_attention", False, "head dim exceeds the kernel limit")

    return record_kernel_choice("wan_attention", True, "eligible")


def _torch_attend(query, key, value, scale):
    """PyTorch fallback for :func:`nki_attend` (non-causal softmax attention).

    Matches the ``attention_cte`` math used by :func:`_wan_attention_kernel`
    (``causal_mask=False``): ``softmax(scale * Q @ K^T) @ V`` with Q/K/V in the
    ``[B, N, S, D]`` layout. Softmax runs in float32 for parity with the kernel's
    ``softmax_dtype=nl.float32`` before casting back to the input dtype.
    """
    scores = torch.matmul(query.float() * scale, key.float().transpose(-2, -1))
    attn = torch.softmax(scores, dim=-1)
    return torch.matmul(attn, value.float()).to(query.dtype)


def nki_attend(query, key, value, scale):
    """Non-causal flash attention over ``[B, N, S, D]`` q/k/v, with a torch fallback.

    Returns **d-major** ``[B, N, D, S_q]`` — the layout the o-projection kernels
    consume — straight from the kernel (``tp_out=True``, see
    :func:`_wan_attention_kernel`) rather than transposing the output afterwards.
    """
    if not _can_use_wan_attention_kernel(query, key, value):
        return _torch_attend(query, key, value, scale).transpose(2, 3).contiguous()

    B, N, S_q, D = query.shape
    S_k = key.shape[2]

    # Wrapper configuration:
    # tp_q=True  -> [BN, S_q, D]
    # tp_k=True  -> [BN, S_k, D]
    # tp_out=True -> [BN, D, S_q]
    q_3d = (query.reshape(B * N, S_q, D) * scale).contiguous()
    k_3d = key.reshape(B * N, S_k, D).contiguous()
    v_3d = value.reshape(B * N, S_k, D).contiguous()

    return _wan_nki_attention(q_3d, k_3d, v_3d).reshape(B, N, D, S_q)


def _can_use_wan_ring_attention_kernel(value: torch.Tensor) -> bool:
    """Whether the ring-attention kernel can run. It has no shape limits, only this check."""
    if not can_run_kernel(value):
        return record_kernel_choice("wan_ring_attention", False, device_reason(value))
    return record_kernel_choice("wan_ring_attention", True, "eligible")


def _nf_ring_attend(
    query,
    key,
    value,
    replica_groups,
    num_workers,
    scale,
    num_pad_keys=0,
    fuse_kv_permute=False,
):
    """Ring attention via the NKI ``ring_attention_const_max_fwd`` kernel.

    The kernel needs no online-max pass: it bounds the softmax maximum at one value per
    query row from the Cauchy–Schwarz L2 bound on the scaled scores,
    ``c_i = scale·‖q_i‖·max_j‖k_j‖``. Query rows do not rotate through the ring, so every
    ``c_i`` is static across ring steps and the cross-step reduction is pure addition.

    The kernel source is vendored in-tree at ``vllm_omni_neuron.kernels.nkilib`` (not
    imported from the installed nkilib wheel). It transposes Q/K to d-major internally, so
    no tp_q/tp_k flags are needed.

    Input is **token-major** ``[B, local_S, N, D]`` — the layout the qkv projection + qk-norm
    + RoPE already produce, so nothing transposes on the way in. Output is d-major
    ``[B, N, D, local_S]``, which the kernel writes straight out of its normalize pass. The kernel
    takes 4D directly and folds ``B*N`` into its batch internally (no 3D reshape, unlike
    :func:`nki_attend`).

    Unlike the all-gather CP path, K and V stay LOCAL (``local_S``): the kernel drives
    its own ring of ``collective_permute_implicit`` exchanges across the CP group and
    merges the partial attention via online softmax. WAN self-attention is non-causal,
    so ``softmax_scale`` is passed directly (no scale=1.0 / causal-mask constraint that
    the core attention_cte CP mode requires).

    ``replica_groups`` is a tuple-of-tuples of the GLOBAL ranks of every CP ring; each
    SPMD rank resolves its own ring internally. ``num_workers`` is the CP degree.

    Imports are lazy (matching the ``ActFnType`` pattern in ``TPFeedForward.forward``)
    so importing this module stays free of the hardware-only nkilib dependency.
    """
    from vllm_omni_neuron.kernels.nkilib.experimental.attention.ring_attention_const_max_fwd import (
        ring_attention_const_max_fwd,
    )

    return wrap_nki_kernel(ring_attention_const_max_fwd, supported_lnc=(2,))(
        q=query,
        k=key,
        v=value,
        replica_groups=replica_groups,
        num_workers=num_workers,
        softmax_scale=scale,
        training=False,  # no LSE out for inference
        num_pad_keys=num_pad_keys,
        fuse_kv_permute=fuse_kv_permute,
        tp_out=True,
    )


def cp_self_attention(
    query,
    key,
    value,
    scale,
    cp_size,
    cp_group,
    cp_replica_groups,
    kv_valid=None,
    num_pad=0,
    fuse_kv_permute=False,
):
    """Context-parallel self-attention core, shared by the self-attention implementations.

    Takes already-projected, RoPE'd, head-split q/k/v **token-major** in
    ``[B, local_S, N, D]`` and returns the attention output **d-major** as
    ``[B, N, D, local_S]`` — the layout the o-projection kernels consume.

    ``kv_valid`` ``[1, local_S]`` (1 real, 0 pad) marks this rank's pad keys and ``num_pad`` counts
    them over the CP group, where they end the sequence. Both paths exclude them exactly.
    ``fuse_kv_permute`` makes the ring kernel rotate K and V as one joint buffer (one permute per step).

    Ring attention on local K/V is the only path. Where the ring kernel cannot run (CPU mode,
    fake-tensor tracing, NKI kernels disabled) it falls back to all-gathering K/V across the
    CP group to the full sequence and running local flash attention — a capability check, not
    a setting.
    """
    if kv_valid is not None:
        # Zero K keeps the pad keys out of the softmax bound's max‖k‖, and zero K and V let the ring
        # kernel subtract their exact share of each row's sum.
        valid = kv_valid.to(key.dtype)[:, :, None, None]
        key = key * valid
        value = value * valid

    if cp_size > 1 and _can_use_wan_ring_attention_kernel(value):
        return _nf_ring_attend(
            query,
            key,
            value,
            replica_groups=cp_replica_groups,
            num_workers=cp_size,
            scale=scale,
            num_pad_keys=num_pad,
            fuse_kv_permute=fuse_kv_permute,
        )

    # Only the fallback needs head-major
    query = query.transpose(1, 2)  # [B, local_S, N, D] -> [B, N, local_S, D]
    key = key.transpose(1, 2)
    value = value.transpose(1, 2)
    if cp_size > 1:
        # Fallback: all-gather K/V across the CP group to the full sequence
        # ([B, N, local_S, D] -> [B, N, S, D]), then local flash attention.
        key = cp_group.all_gather(key.contiguous(), dim=2)
        value = cp_group.all_gather(value.contiguous(), dim=2)
        if num_pad:
            key, value = key[:, :, :-num_pad], value[:, :, :-num_pad]
    return nki_attend(query, key, value, scale)
