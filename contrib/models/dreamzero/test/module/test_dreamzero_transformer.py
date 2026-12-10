#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Accuracy check: DreamZero diffusion transformer with TP sharding on Neuron.

Tests CausalWanTransformer against vLLM-Omni's ``CausalWanModel`` on the same inputs: a commit
pass of a window's first frame, then a denoise pass of the next chunk over its keys and values.
Three-way comparison of the video and action velocities:

  baseline = vLLM-Omni CPU FP32
  expected = vLLM-Omni CPU BF16
  actual   = Neuron BF16

Usage (from the repository root, with this package installed)::

    DREAMZERO_MODEL_PATH=/path/to/DreamZero-DROID \\
        pytest contrib/models/dreamzero/test/module/test_dreamzero_transformer.py -v -s

Without ``DREAMZERO_MODEL_PATH`` the test downloads ``GEAR-Dreams/DreamZero-DROID``.
"""

import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import pytest
import torch
from vllm_neuron import envs
from vllm_neuron.accuracy.testing import assert_close_three_way
from vllm_neuron.envs import get_compile_backend_name
from vllm_neuron.utils.executor import MPExecutor

DEFAULT_MODEL_ID = "GEAR-Dreams/DreamZero-DROID"
# Token grid (rows, columns) of a latent frame of the 352x640 stitched camera frame.
GRID = (22, 40)
# Video and action timestep per request.
TIMESTEPS = ((999, 999), (624, 624))
SEED = 42
# The first request compiles the graphs.
COLLECT_TIMEOUT_S = 3600


def _resolve_model_path():
    override = os.environ.get("DREAMZERO_MODEL_PATH")
    if override:
        return override
    from huggingface_hub import snapshot_download

    return snapshot_download(DEFAULT_MODEL_ID, allow_patterns=["*.json", "*.safetensors"])


def _config(model_path):
    with open(os.path.join(model_path, "config.json")) as f:
        return json.load(f)["action_head_cfg"]["config"]


def _inputs(model_path):
    """Per request: prompt embeddings, CLIP features, the first-frame latent, the image condition
    of the first frame and the chunk, and the chunk's noisy latents, noisy actions and state."""
    config = _config(model_path)
    dit = config["diffusion_model_cfg"]
    frames, size = dit["num_frame_per_block"], (2 * GRID[0], 2 * GRID[1])
    generator = torch.Generator().manual_seed(SEED)

    def randn(*shape):
        return torch.randn(*shape, generator=generator)

    return [
        (
            randn(1, 512, 4096),
            randn(1, 257, 1280),
            randn(1, 16, 1, *size),
            randn(1, 20, 1 + frames, *size),
            randn(1, 16, frames, *size),
            randn(1, config["action_horizon"], config["action_dim"]),
            randn(1, 1, config["max_state_dim"]),
        )
        for _ in TIMESTEPS
    ]


def _model_load(model_path, *, cpu_mode):
    """Build, load, and compile CausalWanTransformer; return its passes over one request."""
    from dreamzero_neuron.checkpoint import DreamZeroCheckpoint
    from dreamzero_neuron.model import compile_unit, worker_tp_layout
    from dreamzero_neuron.transformer import CausalWanTransformer, TimeConditioning, rope_tables

    config = _config(model_path)
    dit = config["diffusion_model_cfg"]
    frames, horizon = dit["num_frame_per_block"], dit["num_action_per_block"]
    tp, tp_rank, all_reduce = worker_tp_layout()
    model = CausalWanTransformer(config, GRID, torch.bfloat16, tp, tp_rank, all_reduce).eval()
    checkpoint = DreamZeroCheckpoint(model_path)
    model.load_weights(checkpoint)
    conditioning = TimeConditioning(checkpoint, config)
    if not cpu_mode:
        model.to(f"neuron:{torch.accelerator.current_device_index()}")
    device = model.head.weight.device
    backend = get_compile_backend_name()
    cross_keys = compile_unit(model.cross_keys, "dreamzero_condition", backend=backend)
    commit = compile_unit(model.commit, "dreamzero_first_frame", backend=backend)
    denoise = compile_unit(model.denoise, "dreamzero_denoise", backend=backend)

    head_dim = dit["dim"] // dit["num_heads"]
    video = frames * GRID[0] * GRID[1]
    which = torch.zeros(video + horizon + 1, 2)
    which[:video, 0] = 1.0
    which[video:, 1] = 1.0
    tables = [
        conditioning.blocks(0.0),
        *rope_tables(head_dim, GRID, range(0, 1)),
        which,
        *rope_tables(head_dim, GRID, range(1, 1 + frames), (range(horizon), range(1))),
    ]
    commit_mods, first_cos, first_sin, which, cos, sin = (t.to(device) for t in tables)
    steps = {
        times: tuple(
            t.to(device)
            for t in (
                conditioning.action(times[1]),
                conditioning.blocks(*times),
                conditioning.head(times[0]),
            )
        )
        for times in TIMESTEPS
    }

    @torch.no_grad()
    def run(text, clip, first, image, noisy, actions, state, index):
        cross = cross_keys(text, clip)
        history = commit(first, image[:, :, :1], commit_mods, first_cos, first_sin, cross)
        return denoise(
            noisy,
            image[:, :, 1:],
            actions,
            state,
            *steps[TIMESTEPS[index]],
            which,
            cos,
            sin,
            cross,
            history,
            None,
        )

    return run


def _run_neuron(model_path, requests, world_size):
    cpu_mode = envs.VLLM_NEURON_CPU_MODE
    executor = MPExecutor(
        world_size=world_size,
        model_load=partial(_model_load, model_path, cpu_mode=cpu_mode),
        device="cpu" if cpu_mode else "neuron:0",
    )
    results = []
    try:
        for index, inputs in enumerate(requests):
            executor.dispatch(*inputs, index)
            outputs = [
                [o.cpu().float() for o in rank]
                for rank in executor.collect(timeout=COLLECT_TIMEOUT_S)
            ]
            for rank in range(1, world_size):
                for first, other in zip(outputs[0], outputs[rank]):
                    torch.testing.assert_close(
                        first, other, atol=0, rtol=0, msg=f"Rank 0 and rank {rank} differ"
                    )
            results.extend(outputs[0])
    finally:
        executor.shutdown()
    return results


def _reference(model_path, requests, fp32, rendezvous):
    """vLLM-Omni's ``CausalWanModel`` on CPU, on one rank of its own parallel state, with its dense
    keys and values."""
    from dreamzero_neuron.checkpoint import TRANSFORMER, DreamZeroCheckpoint
    from torch import nn
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm_omni.diffusion.distributed.parallel_state import (
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm_omni.diffusion.models.dreamzero.causal_wan_model import CausalWanModel
    from vllm_omni.diffusion.models.dreamzero.pipeline_dreamzero import DreamZeroPipeline

    init_method = f"file://{rendezvous}"
    torch.distributed.init_process_group("gloo", init_method=init_method, world_size=1, rank=0)
    init_distributed_environment(1, 0, init_method, 0, "gloo")
    initialize_model_parallel()

    dtype = torch.float32 if fp32 else torch.bfloat16
    config = _config(model_path)
    dit = config["diffusion_model_cfg"]
    kwargs = {k: v for k, v in dit.items() if k not in ("_convert_", "_target_")}
    for key in ("action_dim", "max_state_dim", "num_frame_per_block"):
        kwargs[key] = config[key]
    # vLLM-Omni's pipeline loads the transformer under this name, with its key remapping.
    holder = nn.Module()
    with set_current_vllm_config(VllmConfig()):
        holder.transformer = CausalWanModel(**kwargs).to(dtype).eval()
    checkpoint = DreamZeroCheckpoint(model_path)
    weights = ((name, checkpoint.tensor(name)) for name in checkpoint.names(TRANSFORMER))
    DreamZeroPipeline.load_weights(holder, weights)
    model = holder.transformer

    layers, heads = dit["num_layers"], dit["num_heads"]
    frames, horizon = dit["num_frame_per_block"], config["action_horizon"]
    tokens = GRID[0] * GRID[1]
    outputs = []
    with torch.inference_mode():
        for (video_t, action_t), inputs in zip(TIMESTEPS, requests):
            text, clip, first, image, noisy, actions, state = (t.to(dtype) for t in inputs)
            # Dense keys and values per layer, [2, 1, tokens, heads, head_dim], empty at first.
            empty = torch.zeros(2, 1, 0, heads, dit["dim"] // heads, dtype=dtype)
            cross = [{"is_init": False} for _ in range(layers)]
            _, _, history = model(
                x=first,
                timestep=torch.zeros(1, 1, dtype=torch.long),
                context=text,
                seq_len=tokens,
                kv_cache=[empty] * layers,
                current_start_frame=0,
                crossattn_cache=cross,
                y=image[:, :, :1],
                clip_feature=clip,
            )
            velocity, action_velocity, _ = model(
                x=noisy,
                timestep=torch.full((1, frames), video_t, dtype=torch.long),
                context=text,
                seq_len=frames * tokens,
                kv_cache=history,
                current_start_frame=1,
                crossattn_cache=cross,
                y=image[:, :, 1:],
                clip_feature=clip,
                action=actions,
                timestep_action=torch.full((1, horizon), action_t, dtype=torch.long),
                state=state,
                embodiment_id=torch.zeros(1, dtype=torch.long),
            )
            outputs.extend([velocity.float(), action_velocity.float()])
    return outputs


def _run_reference(model_path, requests, dtype, tmp_path):
    # A process per run: vLLM-Omni's parallel state is process-wide.
    rendezvous = str(tmp_path / f"reference_{str(dtype).split('.')[-1]}")
    spawn = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=1, mp_context=spawn) as pool:
        return pool.submit(
            _reference, model_path, requests, dtype == torch.float32, rendezvous
        ).result()


@pytest.mark.neuron
@pytest.mark.parametrize("world_size", [1, 4])
def test_dreamzero_transformer_accuracy(world_size, tmp_path):
    """Neuron BF16 video and action velocities vs vLLM-Omni, three-way."""
    model_path = _resolve_model_path()
    requests = _inputs(model_path)

    baseline = _run_reference(model_path, requests, torch.float32, tmp_path)
    expected = _run_reference(model_path, requests, torch.bfloat16, tmp_path)
    actual = _run_neuron(model_path, requests, world_size)

    assert [a.shape for a in actual] == [b.shape for b in baseline]
    assert_close_three_way(
        baseline=baseline,
        expected=expected,
        actual=actual,
        name=f"dreamzero_transformer_tp{world_size}",
    )
