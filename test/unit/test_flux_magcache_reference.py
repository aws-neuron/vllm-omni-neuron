# SPDX-License-Identifier: Apache-2.0
"""Whole FLUX.1 MagCache denoise runs on CPU against diffusers with the original MagCache logic.

Both sides load one diffusers checkpoint and get the same noise, conditioning, timesteps and
scheduler settings; the Neuron side loads it through ``load_weights`` and so through its TP shards.
"""

import contextlib
import dataclasses
from unittest import mock

import pytest
import torch
import torch.multiprocessing as mp
from diffusers import FlowMatchEulerDiscreteScheduler, FluxPipeline, FluxTransformer2DModel
from test_flux_magcache import (
    SCHEDULER,
    SIZE,
    _reference_skips,
    magcache,  # noqa: F401  a fixture
    pipeline_module,
    process_group,
    timestep_shift,
)

GUIDANCE = 3.5
DEFAULTS = {"threshold": 0.24, "max_skips": 5, "retention": 0.1}
CASES = [  # (steps, options)
    (28, {}),
    (28, {"threshold": 0.06}),
    (28, {"threshold": 0.12}),
    (28, {"threshold": 0.5}),
    (28, {"max_skips": 2, "retention": 0.2}),
    (8, {}),
    (20, {}),
    (50, {}),
]
CASE_IDS = ["-".join([f"{n}", *(f"{k}={v}" for k, v in options.items())]) for n, options in CASES]


@dataclasses.dataclass
class Inputs:
    """What both implementations start from, in fp32."""

    path: str  # diffusers transformer directory
    latents: torch.Tensor
    text: torch.Tensor
    pooled: torch.Tensor
    blocks: tuple[int, int]  # double and single blocks

    def tensors(self, dtype):
        return (t.to(dtype) for t in (self.latents, self.text, self.pooled))


def make_inputs(path, blocks):
    torch.manual_seed(0)
    model = FluxTransformer2DModel(
        num_layers=blocks[0],
        num_single_layers=blocks[1],
        attention_head_dim=16,
        num_attention_heads=4,
        joint_attention_dim=32,
        pooled_projection_dim=24,
        axes_dims_rope=(4, 6, 6),
        guidance_embeds=True,
    )
    for param in model.parameters():
        torch.nn.init.normal_(param, std=0.1)
    model.save_pretrained(path)
    # bf16 values, so that both dtypes start from the same numbers.
    draws = (torch.randn(shape) for shape in ((1, 1024, 64), (1, 512, 32), (1, 24)))
    return Inputs(str(path), *(draw.to(torch.bfloat16).float() for draw in draws), blocks)


@pytest.fixture(scope="module")
def inputs(tmp_path_factory):
    return make_inputs(tmp_path_factory.mktemp("transformer"), blocks=(2, 4))


@torch.no_grad()
def reference_run(inputs, dtype, num_steps, skips):
    """Latents after every step, ``[n, 1, N, 64]``: ``magcache_forward`` of
    MagCache4FLUX/magcache_flux.py on the diffusers blocks, and the diffusers scheduler."""
    model = FluxTransformer2DModel.from_pretrained(inputs.path, torch_dtype=dtype)
    latents, text, pooled = inputs.tensors(dtype)
    side = SIZE // 16
    ids = FluxPipeline._prepare_latent_image_ids(1, side, side, "cpu", torch.float32)
    rope = model.pos_embed(torch.cat([torch.zeros(text.shape[1], 3), ids]))
    scheduler = FlowMatchEulerDiscreteScheduler(**SCHEDULER)
    sigmas = torch.linspace(1, 1 / num_steps, num_steps, dtype=torch.float64).tolist()
    scheduler.set_timesteps(sigmas=sigmas, mu=timestep_shift(latents.shape[1]))
    guidance = torch.tensor([GUIDANCE], dtype=torch.bfloat16) * 1000
    residual, steps = None, []
    for t, skip in zip(scheduler.timesteps, skips, strict=True):
        # The bf16 pipeline's timestep; the Neuron pipeline uses it for every model dtype.
        timestep = (t.to(torch.bfloat16) / 1000 * 1000).reshape(1)
        temb = model.time_text_embed(timestep, guidance, pooled)
        x = model.x_embedder(latents)
        if skip:
            h = x + residual
        else:
            c, h = model.context_embedder(text), x
            for block in (*model.transformer_blocks, *model.single_transformer_blocks):
                c, h = block(
                    hidden_states=h, encoder_hidden_states=c, temb=temb, image_rotary_emb=rope
                )
            residual = h - x
        out = model.proj_out(model.norm_out(h, temb))
        latents = scheduler.step(out, t, latents, return_dict=False)[0]
        steps.append(latents)
    return torch.stack(steps)


def load(built, inputs, dtype, options):
    """The Neuron pipeline with this rank's shards of the reference checkpoint.

    vLLM-Neuron's loader needs a default process group: call it inside ``process_group``.
    """
    pipe = built.build(magcache=options)
    pipe.transformer.to(dtype).load_weights(inputs.path)
    pipe.transformer.requires_grad_(False)
    return pipe


def denoise(built, pipe, inputs, dtype, num_steps):
    """Latents after every step of ``NeuronFluxPipeline.denoise``."""
    latents, text, pooled = inputs.tensors(dtype)
    built.updates.clear()
    embeds = built.pf.FluxPromptEmbeds(text, pooled)
    cond = pipe.condition(embeds, SIZE, SIZE, num_steps, GUIDANCE)
    final, _ = pipe.denoise(latents, cond, SIZE, SIZE, num_steps, GUIDANCE)
    steps = torch.stack([result for _, _, result in built.updates])
    assert steps.dtype == dtype and torch.equal(steps[-1], final)
    return steps


def errors(actual, expected):
    """Relative L2 difference of the latents after each step."""
    actual, expected = actual.double().flatten(1), expected.double().flatten(1)
    return (actual - expected).norm(dim=1) / expected.norm(dim=1)


def check(actual, inputs, dtype, num_steps, skips):
    """Compare every step's latents with the reference in ``dtype``."""
    exact = reference_run(inputs, torch.float32, num_steps, skips)
    # Skipping must matter far more than any tolerance below, or the comparison would prove nothing.
    uncached = reference_run(inputs, torch.float32, num_steps, [False] * num_steps)
    assert errors(exact, uncached)[-1] > 0.05
    if dtype == torch.float32:
        assert errors(actual, exact).max() < 2e-6
        return
    # bf16 rounds differently wherever the math is ordered differently, so the bound is the
    # rounding error of the bf16 reference itself: be hardly further from the fp32 run than it is.
    rounding = errors(reference_run(inputs, dtype, num_steps, skips), exact)
    assert (errors(actual, exact) < 1.25 * rounding).all()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("num_steps, options", CASES, ids=CASE_IDS)
def test_run_matches_the_original_magcache(
    inputs,
    magcache,  # noqa: F811
    tmp_path,
    dtype,
    num_steps,
    options,
):
    skips = _reference_skips(magcache.FLUX_RATIOS, num_steps, *{**DEFAULTS, **options}.values())
    with process_group(tmp_path / "init"), pipeline_module() as built:
        actual = denoise(built, load(built, inputs, dtype, options), inputs, dtype, num_steps)
        assert built.calls == ["mag_reuse" if skip else "tail_capture" for skip in skips]
    check(actual, inputs, dtype, num_steps, skips)


def _parallel_worker(rank, tp_size, cp_size, long, runs, inputs, out):
    torch.set_num_threads(1)
    results = {}
    group = process_group(f"{out}/init", rank, tp_size, cp_size)
    with group as (tp, cp), pipeline_module(tp, cp) as built:
        limit = mock.patch.object(built.ft, "_CP_GATHER_MAX_TOKENS", 0)
        with limit if long else contextlib.nullcontext():
            for dtype, num_steps, options in runs:
                pipe = load(built, inputs, dtype, options)
                steps = denoise(built, pipe, inputs, dtype, num_steps)
                results[dtype, num_steps] = steps, list(built.calls)
    torch.save(results, f"{out}/{rank}.pt")


@pytest.mark.parametrize(
    "tp_size, cp_size, long",
    [(2, 1, False), (1, 2, False), (2, 2, False), (4, 2, False), (2, 2, True)],
    ids=["tp2", "cp2", "tp2cp2", "tp4cp2", "tp2cp2-long-sequence-path"],
)
def test_sharded_run_matches_the_original_magcache(
    inputs,
    magcache,  # noqa: F811
    tmp_path,
    tp_size,
    cp_size,
    long,
):
    options = {"threshold": 0.12}
    runs = [
        (torch.float32, 28, {}),
        (torch.bfloat16, 28, {}),
        (torch.float32, 20, options),
    ]
    world = tp_size * cp_size
    mp.spawn(
        _parallel_worker, args=(tp_size, cp_size, long, runs, inputs, str(tmp_path)), nprocs=world
    )
    ranks = [torch.load(tmp_path / f"{rank}.pt") for rank in range(world)]
    for dtype, num_steps, options in runs:
        skips = _reference_skips(magcache.FLUX_RATIOS, num_steps, *{**DEFAULTS, **options}.values())
        steps, calls = ranks[0][dtype, num_steps]
        assert calls == ["mag_reuse" if skip else "tail_capture" for skip in skips]
        assert all(torch.equal(other[dtype, num_steps][0], steps) for other in ranks[1:])
        check(steps, inputs, dtype, num_steps, skips)


def _end_to_end_worker(rank, tp_size, cp_size, options, inputs, out):
    """Two requests through ``NeuronFluxPipeline.forward`` in each dtype, two images in the first."""
    torch.set_num_threads(1)
    results = {}
    group = process_group(f"{out}/init", rank, tp_size, cp_size)
    with group as (tp, cp), pipeline_module(tp, cp, inputs.blocks) as built:
        for dtype in (torch.float32, torch.bfloat16):
            pipe = load(built, inputs, dtype, options)
            _, text, pooled = inputs.tensors(dtype)
            pipe.encode_prompt = lambda prompt: built.pf.FluxPromptEmbeds(text, pooled)
            draw = pipe.prepare_latents
            pipe.prepare_latents = lambda *args: draw(*args).to(dtype)
            built.updates.clear()
            images = [built.generate(pipe, seeds=seeds, num_steps=5) for seeds in ((1, 2), (3,))]
            starts = torch.stack([sample for sample, _, _ in built.updates[::5]])
            steps = torch.stack([result for _, _, result in built.updates]).unflatten(0, (3, 5))
            assert torch.equal(steps[:, -1, 0], torch.cat(images))
            assert built.live_at_decode[-3:] == [0, 0, 0]
            results[dtype] = starts, steps, list(built.calls)
    torch.save(results, f"{out}/{rank}.pt")


@pytest.mark.parametrize("tp_size, cp_size", [(1, 1), (2, 2)], ids=["single", "tp2cp2"])
@pytest.mark.parametrize(
    "options, schedule",
    [({}, "FRRRR"), ({"max_skips": 1}, "FRFRF"), ({"threshold": 0.12}, "FRRRF")],
    ids=["default", "max_skips=1", "threshold=0.12"],
)
def test_three_layers_five_steps_end_to_end(
    magcache,  # noqa: F811
    tmp_path,
    options,
    schedule,
    tp_size,
    cp_size,
):
    """The reduced run: whole requests on 3 blocks, full (F) and reuse (R) steps as scheduled, every
    image starting anew and every step equal to the original MagCache."""
    small = make_inputs(tmp_path / "transformer", blocks=(1, 2))
    world = tp_size * cp_size
    args = (tp_size, cp_size, options, small, str(tmp_path))
    mp.spawn(_end_to_end_worker, args=args, nprocs=world)
    ranks = [torch.load(tmp_path / f"{rank}.pt") for rank in range(world)]
    skips = _reference_skips(magcache.FLUX_RATIOS, 5, *{**DEFAULTS, **options}.values())
    assert "".join("R" if skip else "F" for skip in skips) == schedule
    for dtype, (starts, steps, calls) in ranks[0].items():
        assert calls == ["mag_reuse" if skip else "tail_capture" for skip in skips] * 3
        assert all(torch.equal(other[dtype][1], steps) for other in ranks[1:])
        for start, image_steps in zip(starts, steps, strict=True):
            image_inputs = dataclasses.replace(small, latents=start.float())
            check(image_steps, image_inputs, dtype, 5, skips)


def _compile_worker(rank, inputs, init_file):
    graphs = []

    def backend(graph, example_inputs, options):
        graphs.append(options["model_name"])
        return graph

    units = ["flux_condition", "flux_head", "flux_mag_reuse", "flux_single_x2", "flux_tail_capture"]
    with process_group(init_file), pipeline_module() as built:
        # The recorder of Euler updates is not traceable.
        with mock.patch.object(built.ft, "flow_match_euler_step", built.euler):
            pipe = load(built, inputs, torch.float32, {})
            pipe.transformer.compile(backend=backend)

            def run(num_steps, **options):
                graphs.clear()
                pipe._magcache_options = options
                latents, text, pooled = inputs.tensors(torch.float32)
                embeds = built.pf.FluxPromptEmbeds(text, pooled)
                cond = pipe.condition(embeds, SIZE, SIZE, num_steps, GUIDANCE)
                final, _ = pipe.denoise(latents, cond, SIZE, SIZE, num_steps, GUIDANCE)
                return final, sorted(graphs)

            first, compiled = run(28)
            assert compiled == units
            again, compiled = run(28)
            assert compiled == [] and torch.equal(again, first)
            for threshold in (0.06, 0.12, 0.5):
                assert run(28, threshold=threshold)[1] == []
            # The modulation rows of all steps are one graph input, so their count is a new shape.
            assert run(20)[1] == units
            assert run(28)[1] == []


def test_runs_compile_each_unit_once_per_step_count(inputs, tmp_path):
    # In its own process, as test_units_compile_once_across_steps.
    mp.spawn(_compile_worker, args=(inputs, tmp_path / "init"))
