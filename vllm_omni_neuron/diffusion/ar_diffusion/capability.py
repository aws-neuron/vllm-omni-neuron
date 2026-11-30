# SPDX-License-Identifier: Apache-2.0
"""Pipeline contract of the Neuron AR-Diffusion runner, beside upstream's
``vllm_omni.experimental.ar_diffusion.capability`` protocols.

A pipeline on ``NeuronARDiffusionModelRunner`` implements upstream's
``SupportsARDiffusionPipeline`` and :class:`SupportsNeuronARDiffusionKV`: the Neuron cache has no
upstream ``key_cache`` / ``value_cache`` / ``write_chunk_kv`` and its contexts carry only the
paged inputs, so the model reads and writes the pool through the views it binds here.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from vllm_omni_neuron.diffusion.ar_diffusion.kv_cache import NeuronARDiffusionKVCache


@runtime_checkable
class SupportsNeuronARDiffusionKV(Protocol):
    """Required pipeline capability for the Neuron paged KV pool."""

    def bind_neuron_kv_cache(self, kv_cache: NeuronARDiffusionKVCache) -> None:
        """Bind ``kv_cache.pool.flat()`` (``(k_0, v_0, k_1, v_1, ...)``) into the model.

        Called once after the pool is allocated and before the warm-up; the model's compiled
        graphs take the views as persistent inputs.
        """
        ...


def require_neuron_kv_capability(pipeline: object) -> SupportsNeuronARDiffusionKV:
    """``pipeline`` as :class:`SupportsNeuronARDiffusionKV`, or ``TypeError`` naming the method."""
    if not isinstance(pipeline, SupportsNeuronARDiffusionKV):
        raise TypeError(
            f"{type(pipeline).__name__} must implement bind_neuron_kv_cache(kv_cache) "
            "(SupportsNeuronARDiffusionKV) to run on the Neuron AR-Diffusion runner: its model "
            "reads and writes the Neuron paged KV pool through the views bound there"
        )
    return pipeline
