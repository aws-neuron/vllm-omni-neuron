# SPDX-License-Identifier: Apache-2.0
"""Wan2.1 image-to-video on the Neuron Wan I2V pipeline, with a Neuron CLIP image encoder.

Wan2.1-I2V-14B conditions the DiT on the VAE-encoded first frame, as Wan2.2-I2V does,
and also on CLIP ViT-H/14 image features through the DiT's image cross-attention.
``NeuronWanI2VPipeline`` handles the first; this subclass adds the second by running
the CLIP vision tower as a compiled, TP-sharded Neuron graph
(:class:`NeuronClipVisionEncoder`).
"""

import os

import torch
from transformers import CLIPImageProcessor
from vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2_i2v import (
    get_wan22_i2v_post_process_func,  # noqa: F401 — looked up by the registry
    get_wan22_i2v_pre_process_func,  # noqa: F401 — looked up by the registry
)

from vllm_omni_neuron.diffusion.models.wan2_2.pipeline_wan2_2_i2v import NeuronWanI2VPipeline

from .clip_vision_encoder import NeuronClipVisionEncoder


class NeuronWan21I2VPipeline(NeuronWanI2VPipeline):
    """Wan2.1 I2V on Neuron: the Wan I2V pipeline plus a compiled CLIP image encoder."""

    def __init__(self, *, od_config, prefix: str = ""):
        # The base __init__ loads the diffusers CLIPVisionModel onto the device as an
        # eager module when the checkpoint ships an image_encoder; Wan2.1 replaces it
        # with the compiled Neuron encoder, so hide the component from the base.
        self._hide_image_encoder = True
        super().__init__(od_config=od_config, prefix=prefix)
        self._hide_image_encoder = False

        model = od_config.model
        local_files_only = os.path.isdir(model)
        model_index = NeuronWanI2VPipeline._load_model_index(model, local_files_only)
        self.has_image_encoder = (
            "image_encoder" in model_index and model_index["image_encoder"][0] is not None
        )
        if not self.has_image_encoder:
            raise ValueError(f"{model} has no image_encoder; Wan2.1 I2V needs its CLIP encoder.")
        self.image_processor = CLIPImageProcessor.from_pretrained(
            model, subfolder="image_processor", local_files_only=local_files_only
        )
        # Built on CPU like every other component; ``to`` places it on the device and
        # ``load_weights`` loads its weights.
        self.image_encoder = NeuronClipVisionEncoder(
            self._component_dir(model, "image_encoder"),
            dtype=getattr(od_config, "dtype", torch.bfloat16),
        )

    def _load_model_index(self, model: str, local_files_only: bool) -> dict:
        model_index = NeuronWanI2VPipeline._load_model_index(model, local_files_only)
        if getattr(self, "_hide_image_encoder", False):
            model_index = {k: v for k, v in model_index.items() if k != "image_encoder"}
        return model_index

    def compile(self, *args, **kwargs):
        """Compile the text encoder, VAE and transformer, then the CLIP image encoder."""
        super().compile(*args, **kwargs)
        # NeuronClipVisionEncoder.compile sets its own model_name and compiler_args.
        kwargs.pop("options", None)
        self.image_encoder.compile(*args, **kwargs)
        return self

    def load_weights(self, weights=None):
        """Load the base components, then the CLIP image encoder."""
        result = super().load_weights(weights)
        self.image_encoder.load_weights(self._component_dir(self.od_config.model, "image_encoder"))
        return result

    def encode_image(self, image, device=None):
        """CLIP image embedding for the DiT's image cross-attention.

        The dtype cast happens on CPU before the device move: a combined
        ``.to(device=neuron, dtype=...)`` is rejected by the Neuron copy.
        """
        device = device or self.device
        pixel_values = self.image_processor(images=image, return_tensors="pt").pixel_values
        pixel_values = pixel_values.to(dtype=self.image_encoder.dtype).to(device)
        return self.image_encoder(pixel_values)

    @staticmethod
    def _component_dir(model: str, subfolder: str) -> str:
        """Return the local directory of one checkpoint component (download if needed)."""
        if os.path.isdir(model):
            return os.path.join(model, subfolder)
        from huggingface_hub import snapshot_download

        return os.path.join(snapshot_download(model, allow_patterns=[f"{subfolder}/*"]), subfolder)
