# SPDX-License-Identifier: Apache-2.0
"""Neuron SDPA attention backend for diffusion models."""

import torch
from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.backends.sdpa import SDPABackend, SDPAImpl


class NeuronSDPAImpl(SDPAImpl):
    """SDPA implementation for Neuron — bypasses platform dispatch."""

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        return self._forward_impl(query, key, value, attn_metadata, mask_mode="broadcast_k")


class NeuronSDPABackend(SDPABackend):
    """SDPA backend that uses NeuronSDPAImpl."""

    @staticmethod
    def get_impl_cls() -> type[NeuronSDPAImpl]:
        return NeuronSDPAImpl


_installed = False


def install_neuron_sdpa_fallback() -> bool:
    """Make the attention layer build its SDPA fallback from the Neuron backend.

    This patch applies to every model. It replaces ``SDPABackend`` in
    ``vllm_omni.diffusion.attention.layer``, which builds each ``sdpa_fallback``.
    ``SDPAImpl.forward`` dispatches by platform and raises ``NotImplementedError`` on
    Neuron. vLLM-Omni uses the fallback for each masked LTX-2 attention.
    ``NeuronSDPABackend`` runs the same torch SDPA without the platform dispatch. Without
    this patch, each call of the fallback raises.
    Thus the patch changes no path that works without it, and no compile-cache key.

    The import of ``diffusion_worker`` calls this function one time in each worker process.
    Return True when the call changes the layer module. A second call returns False.

    Example::

        install_neuron_sdpa_fallback()  # call before you build the model
    """
    global _installed
    from vllm_omni.diffusion.attention import layer

    if _installed or getattr(layer, "SDPABackend", None) is not SDPABackend:
        return False
    layer.SDPABackend = NeuronSDPABackend
    _installed = True
    return True
