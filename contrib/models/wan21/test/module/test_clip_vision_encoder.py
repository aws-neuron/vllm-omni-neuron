#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Accuracy check: CLIP vision encoder (Wan2.1 I2V) with TP sharding on Neuron.

Tests NeuronClipVisionEncoder (TP-sharded attention and MLP on vllm-neuron
kernels) against HF CLIPVisionModel ``hidden_states[-2]``, the tensor that
Wan2.1 I2V feeds to the DiT image-token cross-attention. Three-way comparison:
  baseline = HF CPU FP32
  expected = HF CPU BF16
  actual   = Neuron BF16

Usage (from the repository root, with this package installed)::

    WAN21_MODEL_PATH=/path/to/Wan2.1-I2V-14B-480P-Diffusers \\
        pytest contrib/models/wan21/test/module/test_clip_vision_encoder.py -v -s

Without ``WAN21_MODEL_PATH`` the test fetches only the CLIP components of the checkpoint.
"""

import os
from functools import partial

import PIL.Image
import pytest
import torch
from transformers import CLIPImageProcessor, CLIPVisionModel
from vllm_neuron import envs
from vllm_neuron.accuracy.testing import assert_close_three_way
from vllm_neuron.envs import get_compile_backend_name
from vllm_neuron.utils.executor import MPExecutor

from test.neuron.conftest import assert_neuron_cores

DEFAULT_MODEL_ID = "Wan-AI/Wan2.1-I2V-14B-480P-Diffusers"
DEFAULT_S3_SUBPATH = "wan-2.1/Wan2.1-I2V-14B-480P-Diffusers"
# The test needs only the CLIP components of the checkpoint.
CLIP_SUBFOLDERS = ("image_encoder", "image_processor")
I2V_INPUT_IMAGE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    *([".."] * 5),
    "examples",
    "wan22",
    "i2v_input.JPG",
)


def _resolve_model_path():
    override = os.environ.get("WAN21_MODEL_PATH")
    if override:
        return override
    from pathlib import Path

    from test.utils.fsx_utils.model_path import resolve_model_dir
    from test.utils.s3_utils.download import download_model

    path, _ = resolve_model_dir(DEFAULT_MODEL_ID)
    if os.path.isdir(path):
        return path
    cache_root = Path(os.environ.get("NEURON_TEST_WEIGHTS_DIR", "/tmp"))
    # Its own directory: a partial (CLIP-only) checkpoint must not be reused as the full one.
    local = cache_root / "wan21_clip_weights" / DEFAULT_MODEL_ID.replace("/", "_")
    for subfolder in CLIP_SUBFOLDERS:
        download_model(f"{DEFAULT_S3_SUBPATH}/{subfolder}", local / subfolder)
    return str(local)


def _images():
    """Return 8 test images: the I2V input image, 5 variants of it, and 2 synthetic images.

    One image gives a noisy error ratio through 31 layers, so the check aggregates
    the error over several inputs.
    """
    base = PIL.Image.open(I2V_INPUT_IMAGE).convert("RGB")
    w, h = base.size
    images = [
        base,
        base.transpose(PIL.Image.Transpose.FLIP_LEFT_RIGHT),
        base.crop((0, 0, w // 2, h // 2)),
        base.crop((w // 4, h // 4, 3 * w // 4, 3 * h // 4)),
        base.rotate(90, expand=True),
        PIL.Image.merge("RGB", base.split()[::-1]),
    ]
    gen = torch.Generator().manual_seed(42)
    noise = (torch.rand(224, 224, 3, generator=gen) * 255).to(torch.uint8).numpy()
    images.append(PIL.Image.fromarray(noise))
    ramp = torch.linspace(0, 255, 224).to(torch.uint8)
    gradient = torch.stack(
        [
            ramp[None, :].expand(224, 224),
            ramp[:, None].expand(224, 224),
            ramp.flip(0)[None, :].expand(224, 224),
        ],
        dim=-1,
    ).contiguous()
    images.append(PIL.Image.fromarray(gradient.numpy()))
    return images


def _pixel_values(model_path):
    """Return a list of [1, 3, 224, 224] pixel tensors, one per test image."""
    processor = CLIPImageProcessor.from_pretrained(model_path, subfolder="image_processor")
    return [processor(images=img, return_tensors="pt").pixel_values for img in _images()]


def _model_load(checkpoint_path, *, cpu_mode):
    """Build, load, and compile NeuronClipVisionEncoder as the I2V pipeline does."""
    from wan21_neuron.clip_vision_encoder import NeuronClipVisionEncoder

    encoder = NeuronClipVisionEncoder(checkpoint_path, dtype=torch.bfloat16)
    encoder.load_weights(checkpoint_path)
    # Use the production compiler options (NeuronClipVisionEncoder defaults).
    encoder.compile(backend=get_compile_backend_name())
    device = "cpu" if cpu_mode else f"neuron:{torch.accelerator.current_device_index()}"
    encoder.to(device)
    return encoder


def _run_neuron(model_path, pixel_list, world_size):
    cpu_mode = envs.VLLM_NEURON_CPU_MODE
    executor = MPExecutor(
        world_size=world_size,
        model_load=partial(
            _model_load, os.path.join(model_path, "image_encoder"), cpu_mode=cpu_mode
        ),
        device="cpu" if cpu_mode else "neuron:0",
    )
    results = []
    for pixel_values in pixel_list:
        executor.dispatch_per_rank([(pixel_values.to(torch.bfloat16),) for _ in range(world_size)])
        outputs = [o.cpu().float() for o in executor.collect()]
        for rank in range(1, world_size):
            torch.testing.assert_close(
                outputs[0], outputs[rank], atol=0, rtol=0, msg=f"Rank 0 and rank {rank} differ"
            )
        results.append(outputs[0])
    return results


def _run_hf(model_path, pixel_list, dtype):
    model = CLIPVisionModel.from_pretrained(
        model_path, subfolder="image_encoder", torch_dtype=dtype
    ).eval()
    outputs = []
    with torch.no_grad():
        for pixel_values in pixel_list:
            hs = model(pixel_values.to(dtype), output_hidden_states=True).hidden_states
            outputs.append(hs[-2].float())
    return outputs


@pytest.mark.neuron
@pytest.mark.parametrize("world_size", [4, 8])
def test_clip_vision_encoder_accuracy(world_size):
    """Neuron BF16 CLIP penultimate hidden state vs HF, three-way."""
    assert_neuron_cores(world_size)
    model_path = _resolve_model_path()
    pixel_list = _pixel_values(model_path)

    baseline = _run_hf(model_path, pixel_list, torch.float32)
    expected = _run_hf(model_path, pixel_list, torch.bfloat16)
    actual = _run_neuron(model_path, pixel_list, world_size)

    assert [a.shape for a in actual] == [b.shape for b in baseline]
    assert_close_three_way(
        baseline=baseline,
        expected=expected,
        actual=actual,
        name=f"clip_vision_tp{world_size}",
    )
