# SPDX-License-Identifier: Apache-2.0
"""CPU check that the package's plugin entry point registers the GR00T N1.7 pipeline."""

import pytest

pytest.importorskip("vllm_omni.diffusion.registry", reason="vllm_omni not installed")


def test_register_maps_gr00t_pipeline():
    import gr00t_neuron
    from vllm_omni.diffusion import registry

    gr00t_neuron.register()
    assert registry._DIFFUSION_MODELS["Gr00tN1d7Pipeline"] == (
        "gr00t_neuron.pipeline_gr00t",
        "",
        "NeuronGr00tN1d7Pipeline",
    )


def test_entry_point_is_installed():
    from importlib.metadata import entry_points

    names = {ep.name: ep.value for ep in entry_points(group="vllm_omni.general_plugins")}
    assert names.get("gr00t_neuron") == "gr00t_neuron:register"
