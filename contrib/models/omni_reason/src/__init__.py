# SPDX-License-Identifier: Apache-2.0
"""Omni-Reason-1 video-to-video on vLLM-Omni Neuron (contrib model).

``register`` is the package's ``vllm_omni.general_plugins`` entry point (see
``pyproject.toml``). vLLM-Omni calls it in every process, including the spawned
diffusion workers, so installing the package is all the registration it needs.
"""


def register() -> None:
    """Map Omni-Reason-1 (``model_index.json`` ``_class_name="OmniReasonPipeline"``) to the
    Neuron pipeline, and set its serving metadata."""
    from vllm_omni.diffusion.registry import register_diffusion_model

    register_diffusion_model(
        model_arch="OmniReasonPipeline",
        module_name=f"{__name__}.pipeline_omni_reason",
        class_name="NeuronOmniReasonPipeline",
        post_process_func_name="get_omni_reason_post_process_func",
    )
    _register_serving_metadata()


def _register_serving_metadata() -> None:
    """Serving metadata, kept by vLLM-Omni in static tables keyed by pipeline class name.

    * mixed references: ``/v1/videos`` ``input_references`` uploads keep videos as files and
      images as images (the Omni-Reason media loader resamples the original file to 24 fps);
    * reference-image size: the pipeline resizes and crops references itself, so the server
      must not pre-resize them.
    """
    try:
        from vllm_omni.diffusion import model_metadata as mm
        from vllm_omni.model_extras import registry as extras

        mm._DIFFUSION_MODEL_METADATA.setdefault("OmniReasonPipeline", mm.DiffusionModelMetadata(
            supports_multimodal_inputs=True, supports_mixed_reference_inputs=True, final_output_type="video"))
        extras._EXTRA_SPECS.setdefault("OmniReasonPipeline", {
            "reference_image_size_resolver": extras._always_preserve_reference_image_size})
    except (ImportError, AttributeError):  # other vLLM-Omni layouts: requests still work, see README
        pass
