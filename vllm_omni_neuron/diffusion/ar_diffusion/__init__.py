# SPDX-License-Identifier: Apache-2.0
"""Neuron real-time (AR-Diffusion) runtime over upstream vllm-omni's paged KV cache.

See ``docs/design/ar_diffusion.md``. Modules:
``capability`` (the pipeline's ``SupportsNeuronARDiffusionKV``), ``memory`` (KV budget),
``kv_cache`` (the pre-registered paged pool, upstream cache/state
subclasses, the per-pass paged inputs) and ``runner`` (NeuronARDiffusionModelRunner).
"""
