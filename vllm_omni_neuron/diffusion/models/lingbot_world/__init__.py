# SPDX-License-Identifier: Apache-2.0
"""Neuron LingBot-World-V2 (causal-fast) components: the DiT, its cache attention and runtime,
the serving pipeline and its encode / decode roles.

No ``PIPELINE_REGISTRY`` here, and no eager imports: the spawned role workers import
``role_workers`` from this package before they pin their NeuronCores. The pipeline is
registered by :mod:`vllm_omni_neuron.diffusion.models.lingbot_world_registry`.
"""
