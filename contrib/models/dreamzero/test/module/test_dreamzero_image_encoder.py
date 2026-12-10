#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Accuracy check: DreamZero image encoder with TP sharding on Neuron.

Tests ClipImageEncoder, split over the TP group, against vLLM-Omni's ``DreamZeroImageEncoder`` on
the same frames. Three-way comparison of the image tokens:

  baseline = vLLM-Omni CPU FP32
  expected = vLLM-Omni CPU BF16
  actual   = Neuron BF16

Usage (from the repository root, with this package installed)::

    DREAMZERO_MODEL_PATH=/path/to/DreamZero-DROID \\
        pytest contrib/models/dreamzero/test/module/test_dreamzero_image_encoder.py -v -s

Without ``DREAMZERO_MODEL_PATH`` the test downloads ``GEAR-Dreams/DreamZero-DROID``.
"""

import os
from functools import partial

import pytest
import torch
from vllm_neuron import envs
from vllm_neuron.accuracy.testing import assert_close_three_way
from vllm_neuron.envs import get_compile_backend_name
from vllm_neuron.utils.executor import MPExecutor

DEFAULT_MODEL_ID = "GEAR-Dreams/DreamZero-DROID"
# Height and width of the stitched camera frame.
FRAME_SIZE = (352, 640)
FRAMES = 8
SEED = 42
# The first frame compiles the graph.
COLLECT_TIMEOUT_S = 3600


def _resolve_model_path():
    override = os.environ.get("DREAMZERO_MODEL_PATH")
    if override:
        return override
    from huggingface_hub import snapshot_download

    return snapshot_download(DEFAULT_MODEL_ID, allow_patterns=["*.json", "*.safetensors"])


def _frames():
    """Frames ``[1, 3, H, W]`` in [-1, 1]: noise of one grain per frame, from a value per pixel to
    a value per 128 pixels. One frame gives a noisy error ratio through 31 blocks, so the check
    aggregates the error over several."""
    generator = torch.Generator().manual_seed(SEED)
    frames = []
    for index in range(FRAMES):
        grain = 2**index
        size = [-(-side // grain) for side in FRAME_SIZE]
        noise = torch.rand(1, 3, *size, generator=generator)
        frame = torch.nn.functional.interpolate(noise, size=FRAME_SIZE, mode="bilinear")
        frames.append(frame * 2.0 - 1.0)
    return frames


def _model_load(model_path, *, cpu_mode):
    """Build, load, and compile ClipImageEncoder over the TP group."""
    from dreamzero_neuron.checkpoint import DreamZeroCheckpoint
    from dreamzero_neuron.image_encoder import ClipImageEncoder
    from dreamzero_neuron.model import compile_unit, worker_tp_layout

    tp, tp_rank, all_reduce = worker_tp_layout()
    encoder = ClipImageEncoder(torch.bfloat16, tp, tp_rank, all_reduce).eval()
    encoder.load_weights(DreamZeroCheckpoint(model_path))
    if not cpu_mode:
        encoder.to(f"neuron:{torch.accelerator.current_device_index()}")
    return compile_unit(encoder, "dreamzero_image_encoder", backend=get_compile_backend_name())


def _run_neuron(model_path, frames, world_size):
    from dreamzero_neuron.image_encoder import preprocess

    cpu_mode = envs.VLLM_NEURON_CPU_MODE
    executor = MPExecutor(
        world_size=world_size,
        model_load=partial(_model_load, model_path, cpu_mode=cpu_mode),
        device="cpu" if cpu_mode else "neuron:0",
    )
    results = []
    try:
        for frame in frames:
            executor.dispatch(preprocess(frame))
            outputs = [o.cpu().float() for o in executor.collect(timeout=COLLECT_TIMEOUT_S)]
            for rank in range(1, world_size):
                torch.testing.assert_close(
                    outputs[0], outputs[rank], atol=0, rtol=0, msg=f"Rank 0 and rank {rank} differ"
                )
            results.append(outputs[0])
    finally:
        executor.shutdown()
    return results


def _run_reference(model_path, frames, dtype):
    """vLLM-Omni's ``DreamZeroImageEncoder`` on CPU, loaded with its pipeline's key remapping and
    run as its pipeline runs it: in BF16 under the pipeline's autocast."""
    from dreamzero_neuron.checkpoint import IMAGE_ENCODER, DreamZeroCheckpoint
    from vllm_omni.diffusion.models.dreamzero.image_encoder import DreamZeroImageEncoder
    from vllm_omni.diffusion.models.dreamzero.pipeline_dreamzero import DreamZeroPipeline

    encoder = DreamZeroImageEncoder().to(dtype).eval()
    # vLLM-Omni's pipeline holds the encoder under this name.
    params = {"image_encoder." + name: param for name, param in encoder.named_parameters()}
    checkpoint = DreamZeroCheckpoint(model_path)
    loaded = set()
    for name in checkpoint.names(IMAGE_ENCODER):
        DreamZeroPipeline._remap_image_encoder_key(
            None, name, checkpoint.tensor(name), params, loaded
        )
    assert loaded == set(params)
    autocast = torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=dtype == torch.bfloat16)
    outputs = []
    with torch.inference_mode(), autocast:
        for frame in frames:
            # encode_image takes [batch, frames, 3, H, W].
            outputs.append(encoder.encode_image(frame[None].to(dtype)).float())
    return outputs


@pytest.mark.neuron
@pytest.mark.parametrize("world_size", [1, 4])
def test_dreamzero_image_encoder_accuracy(world_size):
    """Neuron BF16 image tokens vs vLLM-Omni, three-way."""
    model_path = _resolve_model_path()
    frames = _frames()

    baseline = _run_reference(model_path, frames, torch.float32)
    expected = _run_reference(model_path, frames, torch.bfloat16)
    actual = _run_neuron(model_path, frames, world_size)

    assert [a.shape for a in actual] == [b.shape for b in baseline]
    assert_close_three_way(
        baseline=baseline,
        expected=expected,
        actual=actual,
        name=f"dreamzero_image_encoder_tp{world_size}",
    )
