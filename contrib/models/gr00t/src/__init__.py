# SPDX-License-Identifier: Apache-2.0
"""GR00T N1.7 robot policy on vLLM-Omni Neuron (contrib model).

``register`` is the package's ``vllm_omni.general_plugins`` entry point (see
``pyproject.toml``). vLLM-Omni calls it in every process, including the spawned
diffusion workers, so installing the package is all the registration it needs.
"""

MODEL_ARCH = "Gr00tN1d7Pipeline"


def register() -> None:
    """Map vLLM-Omni's ``Gr00tN1d7Pipeline`` architecture to the Neuron pipeline.

    vLLM-Omni ships a GPU ``Gr00tN1d7Pipeline`` under the same name, selected by
    ``pipeline: Gr00tN1d7`` in the deploy config; this replaces that mapping, so the upstream
    ``Gr00tN1d7`` stage topology and the OpenPI endpoint apply unchanged.
    """
    from vllm_omni.diffusion.registry import register_diffusion_model

    register_diffusion_model(
        model_arch=MODEL_ARCH,
        module_name=f"{__name__}.pipeline_gr00t",
        class_name="NeuronGr00tN1d7Pipeline",
    )
