# SPDX-License-Identifier: Apache-2.0
"""Neuron implementation of the FLUX.3 Action DROID robot policy."""

from .pipeline_flux3_action import NeuronFlux3ActionPipeline

PIPELINE_REGISTRY = [
    {"model_arch": "Flux3ActionPipeline", "class_name": "NeuronFlux3ActionPipeline"},
]


def register_config_resolution() -> None:
    """Resolve an explicitly selected ``Flux3ActionPipeline`` without a Diffusers index: the released
    checkpoint ships a LeRobot-style ``config.json`` (``type: flux3``) that vllm-omni does not map."""
    from vllm_omni.diffusion.data import OmniDiffusionConfig, TransformerConfig

    original = OmniDiffusionConfig.enrich_config
    if getattr(original, "_flux3_action", False):
        return

    def enrich_config(self) -> None:
        if self.model_class_name != "Flux3ActionPipeline":
            return original(self)
        self.set_tf_model_config(TransformerConfig())
        self.update_multimodal_support()

    enrich_config._flux3_action = True
    OmniDiffusionConfig.enrich_config = enrich_config


__all__ = ["PIPELINE_REGISTRY", "NeuronFlux3ActionPipeline", "register_config_resolution"]
