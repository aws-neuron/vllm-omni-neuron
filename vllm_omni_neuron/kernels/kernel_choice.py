# SPDX-License-Identifier: Apache-2.0
"""Log each NKI-kernel-versus-torch-fallback decision, and optionally forbid the fallback.

These kernel gates return through :func:`record_kernel_choice`:

- Wan DiT: adaln, wan_attention, wan_ring_attention, wan_mlp, wan_o_proj, wan_bf16_qkv (the
  BF16 fused QKV CTE, which the LingBot DiT self-attention also uses).
- Wan VAE: vae_conv3d, vae_conv2d (static gate, checked when the filters are packed).
- LingBot DiT: fa2_paged_cache_attention (attention of a chunk over its paged K/V history),
  lingbot_cache_attention (its attention_cte fallback), lingbot_residual_norm (the block norm
  sites on the AdaLN kernel, whose launches report as adaln).
- FLUX DiT: flux_gather_attention, flux_gather_kv_attend, flux_ring_attention.
- FLUX VAE: flux_group_norm; its NKI convs report as vae_conv2d.
- FLUX.3 Action DiT: flux3_ring_attention (the d-major QKV kernel into the ring kernel), flux3_fp8_mlp.
- FLUX.3 Action VAE: flux3_vae_neighborhood_attention, flux3_vae_block_chain (a wide Swin block as one
  kernel chain).
- HunyuanVideo-1.5 VAE: hunyuan_vae_channel_norm (falls back to diffusers' norm + SiLU).
- HunyuanVideo-1.5 DiT: hunyuan_qkv, hunyuan_attention, hunyuan_ring_attention,
  hunyuan_post_attention (no torch fallback on device: a refused kernel raises ``RuntimeError``;
  at any TP degree but 4 hunyuan_post_attention takes its unfused path by design).
- Wan VAE attention: vae_attention. Spatially-sharded Wan VAE layers record their compiler conv
  as vae_conv3d / vae_conv2d.
- LTX-2 DiT: ltx2_video_self_attention, ltx2_audio_cross, ltx2_o_proj and ltx2_ffn (the fused
  kernels, checked at install and at trace time), ltx2_attention_cte and ltx2_ring_attention
  (the attention core of the unfused path).

Dynamo folds the call to a constant (``assume_constant_result``), so it runs at trace time, off
the graph. This also works under ``fullgraph=True``, where a bare ``logger.info`` is a hard
failure.

Each new decision gives one greppable line::

    [nki_kernel] wan_attention path=torch reason=can_run_kernel=False (device=cpu)

Set ``VLLM_OMNI_NEURON_REQUIRE_NKI_KERNELS=1`` to change a fallback in these gates into
:class:`NkiKernelRequiredError`. A test sets it to prove that the model runs these NKI kernels and
does not silently take a torch fallback. A fallback that the gate marks ``by_design`` is logged,
but it does not raise.
"""

from __future__ import annotations

import logging

import torch
from vllm_neuron import envs as vllm_neuron_envs

from vllm_omni_neuron import envs

logger = logging.getLogger(__name__)

# The decisions already logged, so that each decision is logged only once.
_LOGGED: set[tuple[str, bool, str]] = set()


class NkiKernelRequiredError(RuntimeError):
    """A kernel took its torch fallback while ``VLLM_OMNI_NEURON_REQUIRE_NKI_KERNELS`` is set."""


@torch._dynamo.assume_constant_result
def record_kernel_choice(name: str, use_kernel: bool, reason: str, by_design: bool = False) -> bool:
    """Log the decision of one kernel gate and return ``use_kernel``.

    Pass Python bools and a constant str. A symbolic size or bool is not a constant, and it
    fails the trace.

    Args:
        name: Stable kernel name, for example ``"wan_attention"``.
        use_kernel: True if the gate selects the NKI kernel, False for the torch fallback.
        reason: Why the gate decided this. For a fallback, give the failed condition.
        by_design: True if the torch path is the measured choice for this shape, for example a
            VAE conv with too few channels, or the only path this configuration supports. The
            fallback is logged, but it never raises.

    Raises:
        NkiKernelRequiredError: ``use_kernel`` and ``by_design`` are False, and
            ``VLLM_OMNI_NEURON_REQUIRE_NKI_KERNELS`` is set.
    """
    decision = (name, use_kernel, reason)
    if decision not in _LOGGED:
        _LOGGED.add(decision)
        logger.info(
            "[nki_kernel] %s path=%s reason=%s%s",
            name,
            "nki" if use_kernel else "torch",
            reason,
            " (by design)" if by_design else "",
        )
    if not use_kernel and not by_design and envs.VLLM_OMNI_NEURON_REQUIRE_NKI_KERNELS:
        raise NkiKernelRequiredError(
            f"[nki_kernel] {name} took the torch fallback: {reason}. "
            "VLLM_OMNI_NEURON_REQUIRE_NKI_KERNELS is set."
        )
    return use_kernel


def device_reason(device: torch.Tensor | str) -> str:
    """Fallback reason for a tensor or device string that ``can_run_kernel`` refused.

    Checks the same conditions as ``vllm_neuron.utils.neuron_utils.can_run_kernel``, in the same
    order: NKI kernels disabled, CPU mode without the NKI simulator, then the CPU device. Each
    condition is a trace-time constant.
    """
    if vllm_neuron_envs.VLLM_NEURON_DISABLE_NKI_KERNELS:
        return "can_run_kernel=False (VLLM_NEURON_DISABLE_NKI_KERNELS is set)"
    if vllm_neuron_envs.VLLM_NEURON_CPU_MODE:
        return "can_run_kernel=False (VLLM_NEURON_CPU_MODE is set without NKI_SIMULATOR=1)"
    device_type = device.device.type if isinstance(device, torch.Tensor) else device
    return f"can_run_kernel=False (device={device_type})"
