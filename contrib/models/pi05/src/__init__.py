# SPDX-License-Identifier: Apache-2.0
"""pi0.5 robot policy on vLLM-Omni Neuron (contrib model).

``register`` is the package's ``vllm_omni.general_plugins`` entry point (see
``pyproject.toml``). vLLM-Omni calls it in every process, including the spawned
diffusion workers, so installing the package is all the registration it needs.
"""

MODEL_ARCH = "Pi05Pipeline"


def register() -> None:
    """Map vLLM-Omni's ``Pi05Pipeline`` architecture to the Neuron pipeline.

    vLLM-Omni ships a GPU ``Pi05Pipeline`` under the same name, selected by ``pipeline: pi05``
    in the deploy config; this replaces that mapping, so the upstream ``pi05`` stage topology
    and the OpenPI endpoint apply unchanged.
    """
    from vllm_omni.diffusion.registry import register_diffusion_model

    register_diffusion_model(
        model_arch=MODEL_ARCH,
        module_name=f"{__name__}.pipeline_pi05",
        class_name="NeuronPi05Pipeline",
        post_process_func_name="get_pi05_post_process_func",
    )
