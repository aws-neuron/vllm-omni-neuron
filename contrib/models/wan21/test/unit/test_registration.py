# SPDX-License-Identifier: Apache-2.0
"""CPU check that the package's plugin entry point registers both Wan2.1 pipelines."""

import pytest

pytest.importorskip("vllm_omni.diffusion.registry", reason="vllm_omni not installed")


def test_register_maps_wan21_pipelines():
    import wan21_neuron
    from vllm_omni.diffusion import registry

    wan21_neuron.register()
    assert registry._DIFFUSION_MODELS["WanPipeline"] == (
        "vllm_omni_neuron.diffusion.models.wan2_2.pipeline_wan2_2",
        "",
        "NeuronWanPipeline",
    )
    assert registry._DIFFUSION_MODELS["WanImageToVideoPipeline"] == (
        "wan21_neuron.pipeline_wan21_i2v",
        "",
        "NeuronWan21I2VPipeline",
    )
    assert registry._DIFFUSION_PRE_PROCESS_FUNCS["WanImageToVideoPipeline"] == (
        "get_wan22_i2v_pre_process_func"
    )


def test_entry_point_is_installed():
    from importlib.metadata import entry_points

    names = {ep.name: ep.value for ep in entry_points(group="vllm_omni.general_plugins")}
    assert names.get("wan21_neuron") == "wan21_neuron:register"
