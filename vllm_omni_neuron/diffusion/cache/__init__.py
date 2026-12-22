# SPDX-License-Identifier: Apache-2.0
"""Cache backends that the plugin adds to those of vLLM-Omni."""

from __future__ import annotations

from typing import Any


def get_neuron_cache_backend(cache_backend: str | None, cache_config: Any):
    """vLLM-Omni's ``get_cache_backend``, extended by the backends of this plugin.

    ``spectrum`` resolves to :class:`NeuronSpectrumBackend`. Every other name, ``None`` included,
    goes to vLLM-Omni's selector unchanged, which also raises for a name it does not know.
    """
    if cache_backend != "spectrum":
        from vllm_omni.diffusion.cache.selector import get_cache_backend

        return get_cache_backend(cache_backend, cache_config)

    from vllm_omni.diffusion.data import DiffusionCacheConfig

    from vllm_omni_neuron.diffusion.cache.spectrum_neuron import NeuronSpectrumBackend

    if isinstance(cache_config, dict):
        cache_config = DiffusionCacheConfig.from_dict(cache_config)
    return NeuronSpectrumBackend(cache_config)
