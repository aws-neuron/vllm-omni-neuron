# SPDX-License-Identifier: Apache-2.0
"""CPU check that the package's plugin entry point registers the pi0.5 pipeline."""

import pytest

pytest.importorskip("vllm_omni.diffusion.registry", reason="vllm_omni not installed")


def test_register_maps_pi05_pipeline():
    import pi05_neuron
    from vllm_omni.diffusion import registry

    pi05_neuron.register()
    assert registry._DIFFUSION_MODELS["Pi05Pipeline"] == (
        "pi05_neuron.pipeline_pi05",
        "",
        "NeuronPi05Pipeline",
    )
    assert registry._DIFFUSION_POST_PROCESS_FUNCS["Pi05Pipeline"] == "get_pi05_post_process_func"


def test_entry_point_is_installed():
    from importlib.metadata import entry_points

    names = {ep.name: ep.value for ep in entry_points(group="vllm_omni.general_plugins")}
    assert names.get("pi05_neuron") == "pi05_neuron:register"
