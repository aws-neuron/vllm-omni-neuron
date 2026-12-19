# SPDX-License-Identifier: Apache-2.0
"""CPU checks: the entry point registers Omni-Reason-1, and the packed-mask helpers are exact."""

import pytest

pytest.importorskip("vllm_omni.diffusion.registry", reason="vllm_omni not installed")


def test_register_maps_omni_reason_pipeline():
    import omni_reason_neuron
    from vllm_omni.diffusion import registry

    omni_reason_neuron.register()
    assert registry._DIFFUSION_MODELS["OmniReasonPipeline"] == (
        "omni_reason_neuron.pipeline_omni_reason",
        "",
        "NeuronOmniReasonPipeline",
    )


def test_entry_point_is_installed():
    from importlib.metadata import entry_points

    names = {ep.name: ep.value for ep in entry_points(group="vllm_omni.general_plugins")}
    assert names.get("omni_reason_neuron") == "omni_reason_neuron:register"


def test_row_bounds_and_kernel_bounds_match_the_packed_mask():
    import torch

    from omni_reason_neuron.omni_reason_attention import kernel_bounds, row_bounds_from_mask

    t, p = 1008, 560
    mask = torch.zeros(1, t, t, dtype=torch.bool)
    mask[:, :p, :p] = True                     # condition rows: condition keys only
    mask[:, p:, :] = True                      # target rows: every key
    lo, hi = row_bounds_from_mask(mask)
    assert lo.eq(0).all() and hi[0, :p].eq(p).all() and hi[0, p:].eq(t).all()
    bmin, bmax = kernel_bounds(lo, hi, heads=8, s_q_padded=1024)
    assert bmin.shape == bmax.shape == (8, 1024, 1)
    assert bmax[:, t:].eq(0).all()             # pad query rows attend nothing
    bad = mask.clone()
    bad[0, 0, 5] = False                       # a row with a hole is not one interval
    with pytest.raises(ValueError):
        row_bounds_from_mask(bad)


def test_reference_image_lists_are_images_and_frame_lists_are_one_video():
    from PIL import Image

    from omni_reason_neuron.pipeline_omni_reason import _as_list

    a, b = Image.new("RGB", (8, 8)), Image.new("RGB", (8, 8))
    assert _as_list([a, b], images=True) == [a, b]     # two reference images
    assert _as_list([a, b]) == [[a, b]]                # decoded frames: one video
    assert _as_list("clip.mp4") == ["clip.mp4"] and _as_list(None) == []
