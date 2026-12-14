# SPDX-License-Identifier: Apache-2.0
"""The Neuron LingBot-World pipeline's ``PIPELINE_REGISTRY`` (registration only).

It replaces upstream's ``LingBotWorldCausalDMDPipeline`` under the same architecture name, with
upstream's pre- and post-processing, so the upstream ``lingbot_world`` topology and deploy
configs select the Neuron pipeline.

The registry lives in this top-level module rather than in the ``lingbot_world`` package's
``__init__``: the registry's names must be bound where it is read (this module imports the
pipeline), and the package stays import-light, because the spawned role workers import
``lingbot_world.role_workers`` before they pin their NeuronCores.
"""

from vllm_omni.diffusion.models.lingbot_world.pipeline import (
    get_lingbot_world_post_process_func,
    get_lingbot_world_pre_process_func,
)

from vllm_omni_neuron.diffusion.models.lingbot_world.pipeline_lingbot_world import (
    NeuronLingBotWorldPipeline,
)

PIPELINE_REGISTRY = [
    {
        "model_arch": "LingBotWorldCausalDMDPipeline",
        "class_name": "NeuronLingBotWorldPipeline",
        "pre_process_func_name": "get_lingbot_world_pre_process_func",
        "post_process_func_name": "get_lingbot_world_post_process_func",
    },
]

__all__ = [
    "PIPELINE_REGISTRY",
    "NeuronLingBotWorldPipeline",
    "get_lingbot_world_post_process_func",
    "get_lingbot_world_pre_process_func",
]
