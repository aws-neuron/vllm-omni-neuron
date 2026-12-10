# SPDX-License-Identifier: Apache-2.0
"""CPU check that the package's plugin entry point registers the DreamZero pipeline."""

import pytest

pytest.importorskip("vllm_omni.diffusion.registry", reason="vllm_omni not installed")


def test_register_maps_dreamzero_pipeline():
    import dreamzero_neuron
    from vllm_omni.diffusion import registry

    dreamzero_neuron.register()
    assert registry._DIFFUSION_MODELS["DreamZeroPipeline"] == (
        "dreamzero_neuron.pipeline_dreamzero",
        "",
        "NeuronDreamZeroPipeline",
    )


def test_entry_point_is_installed():
    from importlib.metadata import entry_points

    names = {ep.name: ep.value for ep in entry_points(group="vllm_omni.general_plugins")}
    assert names.get("dreamzero_neuron") == "dreamzero_neuron:register"
