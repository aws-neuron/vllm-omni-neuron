# SPDX-License-Identifier: Apache-2.0
"""DreamZero world action model on vLLM-Omni Neuron (contrib model).

``register`` is the package's ``vllm_omni.general_plugins`` entry point (see
``pyproject.toml``). vLLM-Omni calls it in every process, including the spawned
diffusion workers, so installing the package is all the registration it needs.
"""

MODEL_ARCH = "DreamZeroPipeline"


def register() -> None:
    """Map vLLM-Omni's ``DreamZeroPipeline`` architecture to the Neuron pipeline.

    vLLM-Omni ships a GPU ``DreamZeroPipeline`` under the same name, selected by
    ``pipeline: dreamzero`` in the deploy config; this replaces that mapping, so the upstream
    ``dreamzero`` stage topology and the OpenPI endpoint apply unchanged.
    """
    from vllm_omni.diffusion.registry import register_diffusion_model

    register_diffusion_model(
        model_arch=MODEL_ARCH,
        module_name=f"{__name__}.pipeline_dreamzero",
        class_name="NeuronDreamZeroPipeline",
    )
