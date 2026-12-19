#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Accuracy check: pi0.5 model with TP sharding on Neuron.

Tests NeuronPi05Model (vision tower, Gemma prefix and action expert) against vLLM-Omni's
``Pi05ForActionPrediction`` on the same model inputs and initial noise. Three-way comparison:

  baseline = vLLM-Omni CPU FP32
  expected = vLLM-Omni CPU BF16
  actual   = Neuron BF16

The check runs at the maximum shape and with camera and text buckets, where each request runs
graphs of its own shape, and with ``output_rank_denoiser``, where rank 0 alone runs the action
expert.

Usage (from the repository root, with this package installed)::

    PI05_MODEL_PATH=/path/to/pi05_base \\
        pytest contrib/models/pi05/test/module/test_pi05_model.py -v -s

Without ``PI05_MODEL_PATH`` the test downloads ``lerobot/pi05_base``.
"""

import os
from functools import partial

import pytest
import torch
from safetensors.torch import load_file
from vllm_neuron import envs
from vllm_neuron.accuracy.testing import assert_close_three_way
from vllm_neuron.envs import get_compile_backend_name
from vllm_neuron.utils.executor import MPExecutor

DEFAULT_MODEL_ID = "lerobot/pi05_base"
VOCAB_SIZE = 257152
# (cameras present, instruction tokens) per request.
REQUESTS = (
    ((True, True, True), 48),
    ((True, True, False), 200),
    ((True, False, False), 20),
)
# Buckets that give each of the requests another shape: 3 x 64, 2 x 200 and 1 x 32.
BUCKETS = {"camera_buckets": [1, 2], "text_buckets": [32, 64]}


def _resolve_model_path():
    override = os.environ.get("PI05_MODEL_PATH")
    if override:
        return override
    from huggingface_hub import snapshot_download

    return snapshot_download(DEFAULT_MODEL_ID, allow_patterns=["*.json", "*.safetensors"])


def _inputs(model_path):
    """Return one (images, image_masks, lang_tokens, lang_masks, noise) tuple per request."""
    from vllm_omni.diffusion.models.pi05 import Pi05Config

    config = Pi05Config.from_pretrained(model_path)
    gen = torch.Generator().manual_seed(42)
    inputs = []
    for cameras, text_len in REQUESTS:
        images = []
        for present in cameras:
            pixels = torch.rand(1, 3, 224, 224, generator=gen) * 2.0 - 1.0
            # An absent camera is an all -1 image with a false mask.
            images.append(pixels if present else torch.full_like(pixels, -1.0))
        lang_tokens = torch.zeros(1, config.tokenizer_max_length, dtype=torch.int64)
        lang_tokens[0, :text_len] = torch.randint(2, VOCAB_SIZE, (text_len,), generator=gen)
        lang_masks = torch.zeros(1, config.tokenizer_max_length, dtype=torch.bool)
        lang_masks[0, :text_len] = True
        noise = torch.randn(1, config.chunk_size, config.max_action_dim, generator=gen)
        inputs.append(
            (
                torch.stack(images),  # [3, 1, 3, 224, 224]
                torch.tensor(cameras, dtype=torch.bool)[:, None],  # [3, 1]
                lang_tokens,
                lang_masks,
                noise,
            )
        )
    return inputs


def _model_load(model_path, options, *, cpu_mode):
    """Build, load, and compile NeuronPi05Model as the pipeline does."""
    from pi05_neuron.model import NeuronPi05Model, worker_tp_layout
    from vllm_omni.diffusion.models.pi05 import Pi05Config

    tp, tp_rank, all_reduce = worker_tp_layout()
    model = NeuronPi05Model(
        Pi05Config.from_pretrained(model_path),
        model_path,
        torch.bfloat16,
        tp=tp,
        tp_rank=tp_rank,
        all_reduce=all_reduce,
        **options,
    ).eval()
    model.load_weights()
    if not cpu_mode:
        model.to(f"neuron:{torch.accelerator.current_device_index()}")
    model.compile(backend=get_compile_backend_name())

    def sample_actions(images, image_masks, lang_tokens, lang_masks, noise):
        actions = model.sample_actions(
            list(images), list(image_masks), lang_tokens, lang_masks, noise
        )
        # MPExecutor collects a tensor from every rank: an empty one where there are no actions.
        return torch.empty(0) if actions is None else actions

    return sample_actions


def _run_neuron(model_path, inputs, world_size, options):
    cpu_mode = envs.VLLM_NEURON_CPU_MODE
    executor = MPExecutor(
        world_size=world_size,
        model_load=partial(_model_load, model_path, options, cpu_mode=cpu_mode),
        device="cpu" if cpu_mode else "neuron:0",
    )
    results = []
    try:
        for request in inputs:
            executor.dispatch(*request)
            outputs = [o.cpu().float() for o in executor.collect()]
            for rank in range(1, world_size):
                if options.get("output_rank_denoiser"):
                    assert outputs[rank].numel() == 0, f"Rank {rank} returned actions"
                    continue
                torch.testing.assert_close(
                    outputs[0], outputs[rank], atol=0, rtol=0, msg=f"Rank 0 and rank {rank} differ"
                )
            results.append(outputs[0])
    finally:
        executor.shutdown()
    return results


def _run_reference(model_path, inputs, dtype):
    from vllm_omni.diffusion.models.pi05 import Pi05Config, Pi05ForActionPrediction
    from vllm_omni.diffusion.models.pi05.pipeline_pi05 import _set_inference_dtype

    model = Pi05ForActionPrediction(Pi05Config.from_pretrained(model_path))
    _set_inference_dtype(model, dtype)
    model.load_weights(load_file(os.path.join(model_path, "model.safetensors")).items())
    model.eval()
    outputs = []
    with torch.no_grad():
        for images, image_masks, lang_tokens, lang_masks, noise in inputs:
            actions = model.sample_actions(
                list(images), list(image_masks), lang_tokens, lang_masks, noise=noise
            )
            outputs.append(actions.float())
    return outputs


def _check_accuracy(world_size, options, name):
    model_path = _resolve_model_path()
    inputs = _inputs(model_path)

    baseline = _run_reference(model_path, inputs, torch.float32)
    expected = _run_reference(model_path, inputs, torch.bfloat16)
    actual = _run_neuron(model_path, inputs, world_size, options)

    assert [a.shape for a in actual] == [b.shape for b in baseline]
    assert_close_three_way(
        baseline=baseline,
        expected=expected,
        actual=actual,
        name=name,
    )


@pytest.mark.neuron
@pytest.mark.parametrize("world_size", [1, 4])
def test_pi05_model_accuracy(world_size):
    """Neuron BF16 action chunk vs vLLM-Omni, three-way."""
    _check_accuracy(world_size, {}, f"pi05_tp{world_size}")


@pytest.mark.neuron
@pytest.mark.parametrize("world_size", [1, 4])
def test_pi05_bucket_accuracy(world_size):
    """The same check with each request in the graphs of its own bucket shape."""
    _check_accuracy(world_size, BUCKETS, f"pi05_buckets_tp{world_size}")


@pytest.mark.neuron
@pytest.mark.parametrize("name, buckets", [("pi05", {}), ("pi05_buckets", BUCKETS)])
def test_pi05_output_rank_accuracy(name, buckets):
    """The same checks at TP 4 with the action expert on rank 0 only."""
    _check_accuracy(4, {**buckets, "output_rank_denoiser": True}, f"{name}_output_rank_tp4")
