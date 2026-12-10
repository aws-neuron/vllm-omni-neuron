#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Accuracy check: GR00T N1.7 model with TP sharding on Neuron.

Tests NeuronGr00tModel (vision tower, language model and action head) against vLLM-Omni's
``Gr00tN1d7`` on the same model inputs and initial noise. Three-way comparison:

  baseline = vLLM-Omni CPU FP32
  expected = vLLM-Omni CPU BF16
  actual   = Neuron BF16

Each TP size runs with the model's default options, with ``OPTIONS``, with ``RANK_OPTIONS`` and
with both.

Usage (from the repository root, with this package installed)::

    GR00T_MODEL_PATH=/path/to/GR00T-N1.7-3B \\
        pytest contrib/models/gr00t/test/module/test_gr00t_model.py -v -s

Without ``GR00T_MODEL_PATH`` the test downloads ``nvidia/GR00T-N1.7-3B``.
"""

import os
from functools import partial

import numpy as np
import pytest
import torch
from vllm_neuron import envs
from vllm_neuron.accuracy.testing import assert_close_three_way
from vllm_neuron.envs import get_compile_backend_name
from vllm_neuron.utils.executor import MPExecutor

DEFAULT_MODEL_ID = "nvidia/GR00T-N1.7-3B"
EMBODIMENT_TAG = "OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT"
IMAGE_RESOLUTION = (180, 320)
MAX_PROMPT_TOKENS = 51
# Instruction per request.
INSTRUCTIONS = (
    "pick up the red block and place it in the bin",
    "open the top drawer",
    "wipe the table with the sponge",
    "push the button",
)
# Prompt buckets that put a request in each (the instructions take 3 to 11 tokens), with the
# cross-attention key/value cache.
OPTIONS = {"prompt_token_buckets": (4, 8), "cross_attention_kv_cache": True}
# The denoiser on the output rank only, uint8 pixels and text rows as the uploads, and sharded
# patch mergers.
RANK_OPTIONS = {
    "output_rank_denoiser": True,
    "compact_uploads": True,
    "sharded_patch_mergers": True,
}
SEED = 42


def _resolve_model_path():
    override = os.environ.get("GR00T_MODEL_PATH")
    if override:
        return override
    from huggingface_hub import snapshot_download

    return snapshot_download(DEFAULT_MODEL_ID, allow_patterns=["*.json", "*.safetensors"])


def _inputs(model_path, uint8_pixels=False):
    """Return the model inputs of a blank observation (the token layout) and one
    (model inputs, noise seed) pair per request; with ``uint8_pixels`` the images are the uint8
    pixels that a model with ``compact_uploads`` takes."""
    from gr00t_neuron.pipeline_gr00t import NeuronGr00tPolicy

    policy = NeuronGr00tPolicy(EMBODIMENT_TAG, model_path, uint8_pixels=uint8_pixels)
    layout, _ = policy.model_inputs(policy.blank_observation(*IMAGE_RESOLUTION))
    rng = np.random.default_rng(SEED)
    requests = []
    for i, instruction in enumerate(INSTRUCTIONS):
        obs = policy.blank_observation(*IMAGE_RESOLUTION)
        for frames in obs["video"].values():
            frames[:] = rng.integers(0, 256, frames.shape, dtype=np.uint8)
        for state in obs["state"].values():
            state[:] = rng.uniform(-1.0, 1.0, state.shape)
        obs["language"] = {policy.language_key: [[instruction]]}
        requests.append((dict(policy.model_inputs(obs)[0]), SEED + i))
    return dict(layout), requests


def _model_load(model_path, layout, options, *, cpu_mode):
    """Build, load, and compile NeuronGr00tModel as the pipeline does."""
    from gr00t_neuron.model import NeuronGr00tModel, worker_tp_layout
    from vllm_omni.diffusion.models.gr00t.configs.gr00t_n1d7 import Gr00tN1d7Config

    tp, tp_rank, all_reduce = worker_tp_layout()
    model = NeuronGr00tModel(
        Gr00tN1d7Config.from_pretrained(model_path),
        model_path,
        int(layout["embodiment_id"][0]),
        layout["input_ids"][0],
        tuple(layout["image_grid_thw"][0, 1:].tolist()),
        MAX_PROMPT_TOKENS,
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
    return partial(_get_action, model)


def _get_action(model, inputs, noise):
    """The model's chunk; a rank without the denoiser has none and returns an empty tensor, as
    the executor takes a tensor from every rank."""
    actions = model.get_action(inputs, noise)
    return torch.empty(0) if actions is None else actions


def _noise(model_path, seed):
    from vllm_omni.diffusion.models.gr00t.configs.gr00t_n1d7 import Gr00tN1d7Config

    config = Gr00tN1d7Config.from_pretrained(model_path)
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(1, config.action_horizon, config.max_action_dim, generator=generator)


def _run_neuron(model_path, layout, requests, world_size, options):
    cpu_mode = envs.VLLM_NEURON_CPU_MODE
    executor = MPExecutor(
        world_size=world_size,
        model_load=partial(_model_load, model_path, layout, options, cpu_mode=cpu_mode),
        device="cpu" if cpu_mode else "neuron:0",
    )
    results = []
    try:
        for inputs, seed in requests:
            executor.dispatch(inputs, _noise(model_path, seed))
            outputs = [o.cpu().float() for o in executor.collect()]
            for rank in range(1, world_size):
                if options.get("output_rank_denoiser"):
                    assert outputs[rank].numel() == 0, f"Rank {rank} ran the denoiser"
                    continue
                torch.testing.assert_close(
                    outputs[0], outputs[rank], atol=0, rtol=0, msg=f"Rank 0 and rank {rank} differ"
                )
            results.append(outputs[0])
    finally:
        executor.shutdown()
    return results


def _run_reference(model_path, requests, dtype):
    from vllm_omni.diffusion.models.gr00t.modeling.gr00t_n1d7 import Gr00tN1d7
    from vllm_omni.diffusion.models.gr00t.policy import _rec_to_dtype

    model = Gr00tN1d7.from_pretrained(model_path, torch_dtype=torch.bfloat16).eval()
    if dtype == torch.float32:
        model.float()
    outputs = []
    with torch.inference_mode():
        for inputs, seed in requests:
            # The action head draws the initial noise from this generator.
            options = {"generator": torch.Generator().manual_seed(seed)}
            actions = model.get_action(_rec_to_dtype(dict(inputs), dtype=dtype), options=options)
            outputs.append(actions["action_pred"].float())
    return outputs


@pytest.mark.neuron
@pytest.mark.parametrize(
    "options",
    [{}, OPTIONS, RANK_OPTIONS, {**OPTIONS, **RANK_OPTIONS}],
    ids=["default", "buckets_kv_cache", "rank_options", "all_options"],
)
@pytest.mark.parametrize("world_size", [1, 4])
def test_gr00t_model_accuracy(world_size, options):
    """Neuron BF16 action chunk vs vLLM-Omni, three-way."""
    model_path = _resolve_model_path()
    layout, requests = _inputs(model_path)

    baseline = _run_reference(model_path, requests, torch.float32)
    expected = _run_reference(model_path, requests, torch.bfloat16)
    if options.get("compact_uploads"):
        # The same requests, their images as uint8 pixels.
        layout, requests = _inputs(model_path, uint8_pixels=True)
    actual = _run_neuron(model_path, layout, requests, world_size, options)

    assert [a.shape for a in actual] == [b.shape for b in baseline]
    sets = (("_options", OPTIONS), ("_rank_options", RANK_OPTIONS))
    tags = "".join(tag for tag, on in sets if on.keys() <= options.keys())
    assert_close_three_way(
        baseline=baseline,
        expected=expected,
        actual=actual,
        name=f"gr00t_tp{world_size}{tags}",
    )
