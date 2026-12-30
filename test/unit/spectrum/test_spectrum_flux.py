# SPDX-License-Identifier: Apache-2.0
"""Spectrum on the real Neuron FLUX.1 DiT, small and with random weights. CPU mode, no device.

The FLUX DiT's kernels have a PyTorch fallback, so the real class runs here: the adapter's two
kinds of step are compared with the DiT's own ``forward``, and the hook runs on it through a
denoise loop like the pipeline's. What stays outside: the pipeline around it, more than one rank,
and neuronx-cc.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("vllm_neuron")  # absent where only upstream vLLM-Omni is installed

from torch._dynamo.utils import counters  # noqa: E402
from vllm_neuron.envs import get_compile_backend_name  # noqa: E402
from vllm_omni.inputs.data import OmniDiffusionSamplingParams  # noqa: E402

from vllm_omni_neuron.diffusion.cache import get_neuron_cache_backend, spectrum_neuron  # noqa: E402
from vllm_omni_neuron.diffusion.cache.spectrum import core  # noqa: E402
from vllm_omni_neuron.diffusion.models.flux import flux_transformer as flux  # noqa: E402
from vllm_omni_neuron.diffusion.models.flux import spectrum as fs  # noqa: E402
from vllm_omni_neuron.diffusion.models.flux.pipeline_flux import NeuronFluxPipeline  # noqa: E402

pytestmark = pytest.mark.usefixtures("one_process_parallel_state")

EXAMPLES = Path(__file__).resolve().parents[3] / "examples" / "flux"

NUM_STEPS = 8


def _tiny_flux(seed: int = 0) -> flux.NeuronFluxTransformer2DModel:
    dit = flux.NeuronFluxTransformer2DModel(
        num_layers=2,
        num_single_layers=6,  # three graphs of two: two of them before the tail
        attention_head_dim=16,
        num_attention_heads=2,
        joint_attention_dim=24,
        pooled_projection_dim=12,
        in_channels=8,
        guidance_embeds=True,
        axes_dims_rope=(4, 6, 6),
        blocks_per_graph=(2, 2),
    )
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in dit.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.05)
    return dit.eval()


def _twin(dit):
    twin = _tiny_flux()
    twin.load_state_dict(dit.state_dict())
    return twin


def _request(dit, num_steps: int = NUM_STEPS, seed: int = 3):
    """What the pipeline prepares for one request at 512x512: layout, conditioning, noise, dt."""
    generator = torch.Generator().manual_seed(seed)
    layout = dit.sequence_layout(512, 512)
    t_proj = dit.time_projection(torch.linspace(1000, 1000 / num_steps, num_steps))
    g_proj = dit.time_projection(torch.tensor([3500.0]))
    prompt = torch.randn(1, flux.T5_SEQ_LEN, 24, generator=generator)
    pooled = torch.randn(1, 12, generator=generator)
    cond = dit.condition(prompt, pooled, t_proj, g_proj, layout)
    latents = torch.randn(1, layout.image_tokens, 8, generator=generator)
    dt = [torch.tensor([-1.0 / num_steps]) for _ in range(num_steps)]
    return SimpleNamespace(layout=layout, cond=cond, latents=latents, dt=dt)


def _enabled(dit, num_steps: int = NUM_STEPS, config=None):
    backend = get_neuron_cache_backend(
        "spectrum", config or {"spectrum_params": {"warmup_steps": 3}}
    )
    pipeline = SimpleNamespace(transformer=dit)
    backend.enable(pipeline)
    backend.refresh(pipeline, num_steps)
    return backend


def _count_head_runs(dit) -> list[int]:
    runs: list[int] = []
    head = dit._head_graph

    def counting(*args):
        runs.append(len(runs))
        return head(*args)

    dit._head_graph = counting
    return runs


def _tracked(dit) -> list[torch.Size]:
    """Record the outputs the DiT is told to track, which is what bounds the graphs in flight."""
    shapes: list[torch.Size] = []
    track = dit._track

    def recording(tensor):
        shapes.append(tensor.shape)
        return track(tensor)

    dit._track = recording
    return shapes


def _count_launches(dit, monkeypatch) -> list[str]:
    """Record every graph a step launches on the folded path, by the name of its unit."""
    launches: list[str] = []

    def counting(name: str, graph):
        def launch(*args):
            launches.append(name)
            return graph(*args)

        return launch

    dit._head_graph = counting("head", dit._head_graph)
    dit._single_graph = counting("single", dit._single_graph)
    plain_tail = type(dit)._tail
    # The DiT's own tail: counted, and still the uncompiled function to the adapter (``_unit``).
    monkeypatch.setattr(type(dit), "_tail", counting("tail", plain_tail))
    dit._tail_graph = type(dit)._tail
    monkeypatch.setattr(
        fs, "tail_with_block_output", counting("spectrum_tail", fs.tail_with_block_output)
    )
    monkeypatch.setattr(fs, "skip_blocks", counting("spectrum_skip", fs.skip_blocks))
    return launches


# ----------------------------------------------------------------------------- the two kinds of step


def test_the_adapter_is_registered_for_the_dit_class():
    adapter = spectrum_neuron.NEURON_SPECTRUM_ADAPTERS[fs.TRANSFORMER_CLS_NAME]
    assert fs.TRANSFORMER_CLS_NAME == flux.NeuronFluxTransformer2DModel.__name__
    assert adapter.build_context is fs.build_context
    assert adapter.forecast is fs.forecast and adapter.error_fn is fs.forecast_error
    assert adapter.max_history == spectrum_neuron.FORECAST_SLOTS


def test_the_adapter_names_the_step_count_the_pipeline_defaults_to():
    """The pipeline's ``forward`` picks it for a request that gives none; its stages are stubs."""
    seen = []

    def denoise(latents, cond, height, width, num_steps, guidance_scale):
        seen.append(num_steps)
        return latents, []

    pipeline = SimpleNamespace(
        transformer=SimpleNamespace(sequence_layout=lambda height, width: None),
        encode_prompt=lambda prompt: None,
        prepare_latents=lambda height, width, generator: None,
        condition=lambda *args: None,
        denoise=denoise,
        decode=lambda *args: None,
        is_output_rank=False,
    )
    request = SimpleNamespace(
        num_reqs=1,
        prompts=["a fox"],
        sampling_params_list=[OmniDiffusionSamplingParams()],
        collate_request_generators=lambda count, device: None,
    )
    NeuronFluxPipeline.forward(pipeline, request)
    adapter = spectrum_neuron.NEURON_SPECTRUM_ADAPTERS[fs.TRANSFORMER_CLS_NAME]
    assert seen == [adapter.default_steps]


@torch.inference_mode()
@pytest.mark.parametrize("with_dt", [True, False])
def test_a_step_that_runs_the_blocks_is_the_forward(with_dt):
    """The folded path: as many graphs per step as in ``forward``, tracked alike. The tail graph
    also returns the last single block's output."""
    dit = _tiny_flux()
    r = _request(dit)
    assert dit.folds(r.layout)
    dt = r.dt[2] if with_dt else None
    tracked = _tracked(dit)
    expected = dit(r.latents, r.cond, 2, r.layout, dt)
    by_forward = list(tracked)
    tracked.clear()
    ctx = fs.build_context(dit, r.latents, r.cond, 2, r.layout, dt)
    assert ctx.step_index == 2
    feature = ctx.run_blocks()
    assert torch.equal(ctx.finalize(feature), expected)
    assert tracked == by_forward and len(tracked) == 4
    # The feature is what the rest of the tail was given: the rest of the tail on it is the output.
    rest = fs._tail_after_blocks(
        dit, feature, r.cond.final, r.cond.steps[2], r.layout.joint_image_rows, r.latents, dt
    )
    assert torch.equal(rest, expected)


@torch.inference_mode()
def test_a_step_launches_as_many_graphs_as_without_spectrum(monkeypatch):
    dit = _tiny_flux()
    r = _request(dit)
    launches = _count_launches(dit, monkeypatch)
    dit(r.latents, r.cond, 2, r.layout, r.dt[2])
    assert launches == ["head", "single", "single", "tail"]  # the DiT's own forward
    launches.clear()
    ctx = fs.build_context(dit, r.latents, r.cond, 2, r.layout, r.dt[2])
    feature = ctx.run_blocks()
    ctx.finalize(feature)
    # The same four; "tail" is the DiT's method, which Spectrum's tail graph calls for its end.
    assert launches == ["head", "single", "single", "spectrum_tail", "tail"]
    launches.clear()
    ctx.skip([feature], ctx.prepare(np.ones(1)))
    assert launches == ["spectrum_skip", "tail"]  # one graph


@torch.inference_mode()
@pytest.mark.parametrize("with_dt", [True, False])
def test_a_step_that_runs_the_blocks_is_the_forward_on_the_per_block_path(with_dt, monkeypatch):
    """Sequences too long to chain run one graph per block; at 512x512 that is forced here."""
    monkeypatch.setattr(flux, "_CHAIN_MAX_TOKENS", 0)
    dit = _tiny_flux()
    r = _request(dit)
    assert not dit.folds(r.layout)
    dt = r.dt[2] if with_dt else None
    tracked = _tracked(dit)
    expected = dit(r.latents, r.cond, 2, r.layout, dt)
    by_forward = list(tracked)
    tracked.clear()
    ctx = fs.build_context(dit, r.latents, r.cond, 2, r.layout, dt)
    assert torch.equal(ctx.finalize(ctx.run_blocks()), expected)
    assert tracked == by_forward and len(tracked) == 1 + 2 + 1 + 6 + 1


# ----------------------------------------------------------------------------- the hook on the DiT


def _denoise(dit, r, num_steps: int = NUM_STEPS):
    """The pipeline's loop: every step's input and output latents."""
    latents, trace = r.latents, []
    for index in range(num_steps):
        out = dit(latents, r.cond, index, r.layout, r.dt[index])
        trace.append((latents, out))
        latents = out
    return trace


@torch.inference_mode()
def test_a_hooked_dit_runs_the_blocks_on_the_planned_steps():
    dit = _tiny_flux()
    plain = _twin(dit)
    backend = _enabled(dit)
    runs = _count_head_runs(dit)
    r = _request(dit)
    trace = _denoise(dit, r)
    real = core.planned_real_steps(backend.params, NUM_STEPS)
    assert real == [0, 1, 2, 4, 6] and len(runs) == len(real)
    for index in real:
        latents, out = trace[index]
        assert torch.equal(out, plain(latents, r.cond, index, r.layout, r.dt[index]))
    summary = dit._hook_registry.get_hook("spectrum").summaries["positive"]
    assert summary["real_steps"] == real and summary["steps"] == NUM_STEPS


@torch.inference_mode()
def test_a_forecast_step_is_the_tail_of_the_weighted_sum():
    dit = _tiny_flux()
    plain = _twin(dit)
    backend = _enabled(dit)
    r = _request(dit)
    trace = _denoise(dit, r, num_steps=4)  # step 3 is the first forecast
    features = [
        fs.run_blocks(plain, trace[index][0], r.cond, r.cond.steps[index], r.layout, r.dt[index])[0]
        for index in range(3)
    ]
    weights = core.forecast_weights([0, 1, 2], 3, backend.params)
    latents, out = trace[3]
    expected = fs._tail_after_blocks(
        plain,
        core.eager_forecast(features, weights),
        r.cond.final,
        r.cond.steps[3],
        r.layout.joint_image_rows,
        latents,
        r.dt[3],
    )
    torch.testing.assert_close(out, expected)


@torch.inference_mode()
def test_a_forecast_step_on_the_per_block_path_is_the_same_graph(monkeypatch):
    monkeypatch.setattr(flux, "_CHAIN_MAX_TOKENS", 0)
    dit = _tiny_flux()
    plain = _twin(dit)
    backend = _enabled(dit)
    r = _request(dit)
    assert not dit.folds(r.layout)
    trace = _denoise(dit, r, num_steps=4)
    for index in range(3):  # the steps that run the blocks are the DiT's own forward
        latents, out = trace[index]
        assert torch.equal(out, plain(latents, r.cond, index, r.layout, r.dt[index]))
    features = [
        fs.run_blocks(plain, trace[index][0], r.cond, r.cond.steps[index], r.layout, r.dt[index])[0]
        for index in range(3)
    ]
    weights = core.forecast_weights([0, 1, 2], 3, backend.params)
    latents, out = trace[3]
    expected = fs._tail_after_blocks(
        plain,
        core.eager_forecast(features, weights),
        r.cond.final,
        r.cond.steps[3],
        r.layout.joint_image_rows,
        latents,
        r.dt[3],
    )
    torch.testing.assert_close(out, expected)


@torch.inference_mode()
def test_the_weights_of_a_request_go_to_the_device_on_its_first_step(monkeypatch):
    """A copy on a later step would wait for the work queued on the device."""
    uploads = spectrum_neuron.WeightUploads()
    monkeypatch.setattr(spectrum_neuron, "_uploads", uploads)
    dit = _tiny_flux()
    _enabled(dit)
    r = _request(dit)
    latents = dit(r.latents, r.cond, 0, r.layout, r.dt[0])
    assert len(uploads) == 3  # steps 3, 5 and 7 of the eight
    for index in range(1, NUM_STEPS):
        latents = dit(latents, r.cond, index, r.layout, r.dt[index])
    assert len(uploads) == 3


@torch.inference_mode()
def test_the_weights_are_copied_once_the_condition_graph_has_finished(monkeypatch, uploads):
    """The pipeline copies its noise before that graph starts, because a host-to-device copy made
    while it runs can corrupt its outputs. The weights come after it, so they wait for it."""
    dit = _tiny_flux()
    backend = _enabled(dit)
    events, conditions = [], []
    condition, head, copy = dit._condition_graph, dit._head_graph, uploads.get

    def launch_condition(*args):
        events.append("condition")
        conditions.append(condition(*args))
        return conditions[-1]

    def launch_head(*args):
        events.append("head")
        return head(*args)

    def wait(tensor):
        assert any(tensor is output for output in conditions[-1])
        events.append("wait")

    def get(*args):
        known = len(uploads)
        tensor = copy(*args)
        events.extend(["copy"] * (len(uploads) - known))
        return tensor

    dit._condition_graph, dit._head_graph = launch_condition, launch_head
    monkeypatch.setattr(fs, "await_device_tensor", wait)
    monkeypatch.setattr(uploads, "get", get)
    _denoise(dit, _request(dit), num_steps=2)
    assert events == ["condition", "wait", "copy", "copy", "copy", "head", "head"]
    # The next request finds the weights on the device: nothing to copy, nothing to wait for.
    events.clear()
    backend.refresh(SimpleNamespace(transformer=dit), NUM_STEPS)
    _denoise(dit, _request(dit), num_steps=2)
    assert events == ["condition", "head", "head"]


@torch.inference_mode()
def test_the_zeros_of_the_open_slots_wait_for_the_condition_graph_too(monkeypatch, uploads):
    """With a warm-up of one step the second step forecasts, while that graph may still run. The
    first forecast of an image size copies zeros, even when the weights are on the device."""
    dit = _tiny_flux()
    backend = _enabled(dit, config={"spectrum_params": {"warmup_steps": 1}})
    _denoise(dit, _request(dit), num_steps=2)
    events, fillers = [], spectrum_neuron.SlotFillers()  # as after a request of another size
    head, skip = dit._head_graph, fs.skip_blocks

    def launch(name, graph):
        return lambda *args: (events.append(name), graph(*args))[1]

    dit._head_graph = launch("head", head)
    monkeypatch.setattr(fs, "skip_blocks", launch("skip", skip))
    monkeypatch.setattr(fs, "await_device_tensor", lambda tensor: events.append("wait"))
    monkeypatch.setattr(spectrum_neuron, "_fillers", fillers)
    for expected in (["head", "wait", "skip"], ["head", "skip"]):
        events.clear()
        backend.refresh(SimpleNamespace(transformer=dit), NUM_STEPS)
        _denoise(dit, _request(dit), num_steps=2)
        assert events == expected


@torch.inference_mode()
def test_a_second_image_of_the_same_request_restarts_the_schedule():
    """The pipeline runs its loop once per image without a refresh in between."""
    dit = _tiny_flux()
    _enabled(dit)
    runs = _count_head_runs(dit)
    r = _request(dit)
    first = _denoise(dit, r)
    registered = dit._hook_registry.get_hook("spectrum")
    assert registered.summaries["positive"]["real_steps"] == [0, 1, 2, 4, 6]
    second = _denoise(dit, r)
    assert len(runs) == 2 * 5
    assert registered.summaries["positive"]["real_steps"] == [0, 1, 2, 4, 6]
    # The same noise and the same schedule: the same image.
    assert torch.equal(first[-1][1], second[-1][1])


@torch.inference_mode()
def test_the_history_is_released_after_the_last_step():
    dit = _tiny_flux()
    _enabled(dit)
    r = _request(dit)
    latents = r.latents
    stepper = None
    for index in range(NUM_STEPS):
        latents = dit(latents, r.cond, index, r.layout, r.dt[index])
        stepper = dit._hook_registry.get_hook("spectrum").state_manager.get_state()
        if index == NUM_STEPS - 2:
            assert len(stepper.features) == 5
    assert stepper.features == []


# ----------------------------------------------------------------------------- compiled


@pytest.fixture
def traced(monkeypatch):
    """Dynamo's graph count from zero, and the GELU the worker installs on a device."""
    monkeypatch.setattr(torch.nn.functional, "gelu", torch.ops.aten.gelu.default)
    graphs = (fs._forecast_graph, fs._error_graph, fs._tail_graph, fs._skip_graph)
    torch._dynamo.reset()
    for graph in graphs:
        graph.cache_clear()
    counters.clear()
    yield counters
    for graph in graphs:
        graph.cache_clear()
    torch._dynamo.reset()


def test_the_graphs_have_the_documented_names(monkeypatch):
    compiled = []
    monkeypatch.setattr(
        flux,
        "compile_unit",
        lambda fn, name, flags, backend: compiled.append((fn.__name__, name)),
    )
    for graph in (fs._tail_graph, fs._skip_graph, fs._forecast_graph, fs._error_graph):
        graph.__wrapped__()
    assert compiled == [
        ("tail_with_block_output", "flux_spectrum_tail"),
        ("skip_blocks", "flux_spectrum_skip"),
        ("weighted_sum", "flux_spectrum_forecast"),
        ("relative_l2_ratio", "flux_spectrum_error"),
    ]


def test_the_forecast_and_the_error_are_small_graphs_of_their_own(traced):
    features = [torch.randn(1, 8, 32).to(torch.bfloat16) for _ in range(5)]
    weights = np.linspace(-1.0, 1.5, 5)
    uploaded = spectrum_neuron.upload_weights(weights, features[0].device)
    assert torch.equal(fs.forecast(features, uploaded), core.eager_forecast(features, weights))
    error = fs.forecast_error(features[0], features[1])
    assert error == pytest.approx(core.relative_l2(features[0], features[1]), rel=1e-6)
    assert traced["stats"]["unique_graphs"] == 2


@torch.inference_mode()
def test_the_two_spectrum_graphs_trace_as_fullgraphs_and_give_the_eager_result(traced):
    """In CPU mode the backend runs the traced graph on the CPU: this covers the trace, not neuronx-cc.

    Only the tail unit of the DiT is compiled here, which is what tells the adapter to launch its
    own two graphs compiled; every other unit runs eagerly.
    """
    dit = _tiny_flux()
    plain = _twin(dit)
    backend = _enabled(dit)
    dit._tail_graph = flux.compile_unit(
        type(dit)._tail,
        "flux_tail",
        flux.TRANSFORMER_COMPILER_ARGS,
        backend=get_compile_backend_name(),
    )
    r = _request(dit)
    trace = _denoise(dit, r)
    for index in core.planned_real_steps(backend.params, NUM_STEPS):
        latents, out = trace[index]
        expected = plain(latents, r.cond, index, r.layout, r.dt[index])
        torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-6)
    features = [
        fs.run_blocks(plain, trace[index][0], r.cond, r.cond.steps[index], r.layout, r.dt[index])[0]
        for index in range(3)
    ]
    weights = core.forecast_weights([0, 1, 2], 3, backend.params)
    latents, out = trace[3]
    expected = fs._tail_after_blocks(
        plain,
        core.eager_forecast(features, weights),
        r.cond.final,
        r.cond.steps[3],
        r.layout.joint_image_rows,
        latents,
        r.dt[3],
    )
    torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-6)
    # Spectrum's tail graph, and one skip graph for histories of 3, 4 and 5.
    assert traced["stats"]["unique_graphs"] == 2


# ----------------------------------------------------------------------------- example config


def test_the_example_config_with_spectrum_is_the_documented_one():
    assert [path.name for path in EXAMPLES.glob("*spectrum*.yaml")] == ["flux_stage_spectrum.yaml"]


def test_the_example_config_runs_the_blocks_on_the_planned_steps(spectrum_stage_config):
    params, steps = spectrum_stage_config(EXAMPLES / "flux_stage_spectrum.yaml")
    real = core.planned_real_steps(params, steps)
    assert (steps, real) == (28, [0, 1, 2, 3, 4, 6, 8, 11, 15, 20, 25])
    assert params.w == 1.0  # SGLang's forecast
