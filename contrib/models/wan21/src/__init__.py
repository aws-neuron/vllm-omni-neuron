# SPDX-License-Identifier: Apache-2.0
"""Wan2.1 T2V and I2V on vLLM-Omni Neuron (contrib model).

``register`` is the package's ``vllm_omni.general_plugins`` entry point (see
``pyproject.toml``). vLLM-Omni calls it in every process, including the spawned
diffusion workers, so installing the package is all the registration it needs.
"""


def register() -> None:
    """Map the Wan2.1 diffusers pipeline classes to the Neuron Wan pipelines."""
    from vllm_omni.diffusion.registry import register_diffusion_model

    # Wan2.1-T2V-14B (model_index.json ``_class_name="WanPipeline"``) has one DiT
    # expert, so the plugin's NeuronWanPipeline single-expert path
    # (``boundary_ratio: 0.0``, no ``transformer_2``) runs it unchanged.
    register_diffusion_model(
        model_arch="WanPipeline",
        module_name="vllm_omni_neuron.diffusion.models.wan2_2.pipeline_wan2_2",
        class_name="NeuronWanPipeline",
        pre_process_func_name="get_wan22_pre_process_func",
        post_process_func_name="get_neuron_wan22_post_process_func",
    )
    # Wan2.1-I2V-14B (``_class_name="WanImageToVideoPipeline"``) also conditions on
    # CLIP image features; this package's pipeline runs the CLIP tower on Neuron.
    register_diffusion_model(
        model_arch="WanImageToVideoPipeline",
        module_name=f"{__name__}.pipeline_wan21_i2v",
        class_name="NeuronWan21I2VPipeline",
        pre_process_func_name="get_wan22_i2v_pre_process_func",
        post_process_func_name="get_wan22_i2v_post_process_func",
    )
