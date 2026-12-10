# SPDX-License-Identifier: Apache-2.0
"""CPU check of the camera and text buckets: the padding that a request leaves out does not
change the tables of the tokens it keeps, and the startup inputs run every shape."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("vllm_omni.diffusion.models.pi05", reason="vllm_omni not installed")

CAMERAS = 3
TEXT = 200
HORIZON = 50
# (cameras present, real text tokens) per padding.
PADDINGS = (
    ((True, True, True), 48),
    ((True, True, False), 200),
    ((True, False, False), 20),
    ((False, True, True), 152),
    ((True, False, True), 153),
    ((False, False, True), 0),
)
# (camera_buckets, text_buckets) per model; the last one has no buckets.
BUCKETS = (
    ((1, 2, 3), (32, 152, 200)),
    ((2, 3), (152, 200)),
    ((3,), (200,)),
)


@pytest.mark.parametrize("camera_buckets, text_buckets", BUCKETS)
@pytest.mark.parametrize("cameras, text_len", PADDINGS)
def test_kept_tokens_keep_their_tables(cameras, text_len, camera_buckets, text_buckets):
    from pi05_neuron.model import kept_tokens, padding_tables
    from pi05_neuron.vision import TOKENS

    image_masks = [torch.tensor([present]) for present in cameras]
    lang_masks = torch.zeros(1, TEXT, dtype=torch.bool)
    lang_masks[0, :text_len] = True
    slots, kept_text = kept_tokens(image_masks, lang_masks, camera_buckets, text_buckets)
    assert len(slots) in camera_buckets and kept_text in text_buckets
    if camera_buckets == (CAMERAS,) and text_buckets == (TEXT,):
        assert (slots, kept_text) == (list(range(CAMERAS)), TEXT)

    pad = torch.cat([m.reshape(1, 1).expand(1, TOKENS) for m in image_masks] + [lang_masks], dim=1)
    kept = torch.cat(
        [torch.arange(slot * TOKENS, (slot + 1) * TOKENS) for slot in slots]
        + [CAMERAS * TOKENS + torch.arange(kept_text)]
    )
    assert pad[0, kept].sum() == pad.sum()  # only padding is left out

    whole = padding_tables(pad, HORIZON)
    part = padding_tables(pad[:, kept], HORIZON)
    assert torch.equal(part.cos, whole.cos[:, kept])
    assert torch.equal(part.sin, whole.sin[:, kept])
    assert torch.equal(part.mask, whole.mask[:, :, kept][:, :, :, kept])
    assert torch.equal(part.action_cos, whole.action_cos)
    assert torch.equal(part.action_sin, whole.action_sin)
    actions = pad.shape[1] + torch.arange(HORIZON)
    assert torch.equal(part.action_mask, whole.action_mask[..., torch.cat([kept, actions])])


def test_bucket_sizes():
    from pi05_neuron.model import bucket_sizes

    assert bucket_sizes(None, 200, "text_buckets") == (200,)
    assert bucket_sizes([168, 152, 200], 200, "text_buckets") == (152, 168, 200)
    for bad in ([0], [201], [152.0], 152):
        with pytest.raises(ValueError, match="text_buckets"):
            bucket_sizes(bad, 200, "text_buckets")


def test_warmup_inputs_run_every_shape():
    from pi05_neuron.model import bucket_sizes, kept_tokens
    from pi05_neuron.pipeline_pi05 import NeuronPi05Pipeline

    camera_buckets = bucket_sizes([1, 2], CAMERAS, "camera_buckets")
    text_buckets = bucket_sizes([152, 168], TEXT, "text_buckets")
    shapes = [(cameras, text) for cameras in camera_buckets for text in text_buckets]
    model = SimpleNamespace(
        cameras=CAMERAS, text_len=TEXT, text_buckets=text_buckets, shapes=shapes
    )
    inputs = NeuronPi05Pipeline.warmup_inputs(SimpleNamespace(model=model))
    ran = []
    for images, image_masks, lang_tokens, lang_masks in inputs:
        assert len(images) == CAMERAS and lang_tokens.shape == (1, TEXT)
        slots, text = kept_tokens(image_masks, lang_masks, camera_buckets, text_buckets)
        ran.append((len(slots), text))
    assert ran == shapes
