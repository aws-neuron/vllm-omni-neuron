# SPDX-License-Identifier: Apache-2.0
"""The plugin's own cache backends, next to those of vLLM-Omni."""

from __future__ import annotations

from typing import Any


def get_neuron_cache_backend(cache_backend: str | None, cache_config: Any):
    """vLLM-Omni's ``get_cache_backend``, with :class:`NeuronMagCacheBackend` for ``mag_cache``.

    Every other name, ``None`` included, goes to vLLM-Omni's selector unchanged.
    """
    if cache_backend != "mag_cache":
        from vllm_omni.diffusion.cache.selector import get_cache_backend

        return get_cache_backend(cache_backend, cache_config)

    from vllm_omni.diffusion.data import DiffusionCacheConfig

    from vllm_omni_neuron.diffusion.cache.mag_cache import NeuronMagCacheBackend

    if isinstance(cache_config, dict):
        cache_config = DiffusionCacheConfig.from_dict(cache_config)
    return NeuronMagCacheBackend(cache_config)
