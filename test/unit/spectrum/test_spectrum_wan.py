# SPDX-License-Identifier: Apache-2.0
"""Spectrum on the real Neuron Wan2.2 DiT, small and with random weights. CPU mode, no device.

The Wan DiT's kernels have a PyTorch fallback, so unlike HunyuanVideo-1.5 the real class runs here:
its Spectrum graphs are compared with its own ``forward``, and the hook runs on it. What stays
outside: the pipeline around it, more than one rank, and neuronx-cc (in CPU mode the backend hands
a traced graph back to run on the CPU).
"""

from __future__ import annotations

import inspect
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("vllm_neuron")  # absent where only upstream vLLM-Omni is installed

from torch._dynamo.utils import counters  # noqa: E402
from vllm_neuron.envs import get_compile_backend_name  # noqa: E402

from vllm_omni_neuron.diffusion.cache import get_neuron_cache_backend, spectrum_neuron  # noqa: E402
from vllm_omni_neuron.diffusion.cache.spectrum import core  # noqa: E402
from vllm_omni_neuron.diffusion.models.wan2_2 import spectrum as ws  # noqa: E402
from vllm_omni_neuron.diffusion.models.wan2_2 import wan2_2_transformer as wan  # noqa: E402

pytestmark = pytest.mark.usefixtures("one_process_parallel_state")

EXAMPLES = Path(__file__).resolve().parents[3] / "examples" / "wan22"

TEXT_ROWS = 512  # the cross-attention splits image and text context by this length


def _tiny_wan(seed: int = 0) -> wan.WanTransformer3DModel:
    dit = wan.WanTransformer3DModel(
        patch_size=(1, 2, 2),
        num_attention_heads=2,
        attention_head_dim=16,
        in_channels=4,
        out_channels=4,
        text_dim=16,
        freq_dim=16,
        ffn_dim=32,
        num_layers=2,
    )
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in dit.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.05)
    return dit.eval()


def _twin(dit: wan.WanTransformer3DModel) -> wan.WanTransformer3DModel:
    """A second DiT with the same weights, to stay unhooked."""
    twin = _tiny_wan()
    twin.load_state_dict(dit.state_dict())
    return twin


@pytest.fixture
def inputs():
    generator = torch.Generator().manual_seed(7)
    return SimpleNamespace(
        latents=torch.randn(1, 4, 2, 4, 4, generator=generator),
        positive=torch.randn(1, TEXT_ROWS, 16, generator=generator),
        negative=torch.randn(1, TEXT_ROWS, 16, generator=generator),
    )


def _timestep(step: int) -> torch.Tensor:
    return torch.tensor([1000 - 20 * step])


def _enabled(num_steps: int, config=None, **transformers):
    backend = get_neuron_cache_backend("spectrum", config or {})
    pipeline = SimpleNamespace(**transformers)
    backend.enable(pipeline)
    backend.refresh(pipeline, num_steps)
    return backend, pipeline


def _hook(dit):
    return dit._hook_registry.get_hook("spectrum")


GRAPHS = ("full", "full_cache_gen", "blocks", "blocks_cache_gen", "epilogue", "skip")


def _count(dit) -> SimpleNamespace:
    """Record the launches of the Spectrum graphs, which then run uncompiled."""
    launches = SimpleNamespace(**{name: [] for name in GRAPHS})

    def counting(name: str):
        graph = getattr(dit, f"_spectrum_{name}")

        def launch(*args):
            getattr(launches, name).append(args)
            return graph(*args)

        return launch

    for name in GRAPHS:
        setattr(dit, f"_compiled_spectrum_{name}", counting(name))
    return launches


def _temb(dit, step: int, context: torch.Tensor) -> torch.Tensor:
    return dit.condition_embedder(_timestep(step), context, None)[0]


# ----------------------------------------------------------------------------- the graphs

#: The pipeline passes one timestep for the whole batch; the DiT's ``forward`` also takes one each.
BATCHES = pytest.mark.parametrize("batch, timesteps", [(1, [900]), (2, [900]), (2, [900, 860])])


def test_the_adapter_is_registered_for_the_dit_class():
    adapter = spectrum_neuron.NEURON_SPECTRUM_ADAPTERS[ws.TRANSFORMER_CLS_NAME]
    assert ws.TRANSFORMER_CLS_NAME == wan.WanTransformer3DModel.__name__
    assert adapter.build_context is ws.build_context and adapter.install is ws.install
    assert adapter.forecast is ws.forecast and adapter.error_fn is ws.forecast_error
    assert adapter.max_history == spectrum_neuron.FORECAST_SLOTS


def test_the_adapter_names_the_step_count_the_pipelines_default_to():
    """Both plugin pipelines leave the choice to the ``forward`` of the vLLM-Omni class they extend."""
    from vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2 import Wan22Pipeline
    from vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2_i2v import Wan22I2VPipeline

    steps = spectrum_neuron.NEURON_SPECTRUM_ADAPTERS[ws.TRANSFORMER_CLS_NAME].default_steps
    for pipeline in (Wan22Pipeline, Wan22I2VPipeline):
        source = inspect.getsource(pipeline.forward)
        assert f"num_steps = {steps} if common.num_inference_steps is None else" in source


@torch.no_grad()
def test_the_first_step_graph_is_the_forward_with_the_last_blocks_output_added(inputs):
    dit = _tiny_wan()
    expected, *kv = dit.forward_and_cache_cross_attention_kv(
        inputs.latents, _timestep(0), inputs.positive
    )
    output, feature, *made_kv = dit._spectrum_full_cache_gen(
        inputs.latents, _timestep(0), inputs.positive, None
    )
    assert torch.equal(output, expected)
    assert len(made_kv) == dit.cross_attention_kv_cache_size == len(kv)
    assert all(torch.equal(a, b) for a, b in zip(made_kv, kv, strict=True))
    # The second output is what the output head was given: the head on it is the output again.
    assert feature.shape == (1, 8, 32)
    head = dit._cache_dit_finalize(feature, _temb(dit, 0, inputs.positive), inputs.latents)
    assert torch.equal(head, expected)


@torch.no_grad()
def test_the_steady_graph_consumes_the_cross_attention_kv_like_the_forward(inputs):
    dit = _tiny_wan()
    # The K/V of another text: with the call's own text, a graph that projected the K/V again on
    # every step would give the same output.
    _, *kv = dit.forward_and_cache_cross_attention_kv(inputs.latents, _timestep(0), inputs.negative)
    call = (inputs.latents, _timestep(3), inputs.positive)
    expected = dit(*call, return_dict=False, cross_attention_kv_cache=tuple(kv))[0]
    assert not torch.equal(expected, dit(*call, return_dict=False)[0])
    output, feature = dit._spectrum_full(
        inputs.latents, _timestep(3), inputs.positive, None, tuple(kv)
    )
    assert torch.equal(output, expected)
    head = dit._cache_dit_finalize(feature, _temb(dit, 3, inputs.positive), inputs.latents)
    assert torch.equal(head, expected)


@torch.no_grad()
@BATCHES
def test_the_two_graphs_of_a_split_step_are_the_whole_dit_graph(inputs, batch, timesteps):
    dit = _tiny_wan()
    latents, context = (t.expand(batch, *t.shape[1:]) for t in (inputs.latents, inputs.positive))
    call = (latents, torch.tensor(timesteps), context, None)
    output, feature, *kv = dit._spectrum_full_cache_gen(*call)
    blocks, *made_kv = dit._spectrum_blocks_cache_gen(*call)
    assert torch.equal(blocks, feature)
    assert all(torch.equal(a, b) for a, b in zip(made_kv, kv, strict=True))
    (epilogue,) = dit._spectrum_epilogue(blocks, *call)
    assert torch.equal(epilogue, output)
    # The steady state: the K/V come with the call, here with other values than its text gives.
    given = tuple(2 * t for t in kv)
    output, feature = dit._spectrum_full(*call, given)
    (blocks,) = dit._spectrum_blocks(*call, given)
    assert torch.equal(blocks, feature)
    assert torch.equal(dit._spectrum_epilogue(blocks, *call)[0], output)


@torch.no_grad()
def test_the_forward_returns_what_it_did_when_the_block_output_is_not_asked_for(inputs):
    dit = _tiny_wan()
    as_tuple = dit(inputs.latents, _timestep(0), inputs.positive, return_dict=False)
    assert isinstance(as_tuple, tuple) and len(as_tuple) == 1
    as_object = dit(inputs.latents, _timestep(0), inputs.positive)
    assert torch.equal(as_object.sample, as_tuple[0])
    with_kv = dit.forward_and_cache_cross_attention_kv(
        inputs.latents, _timestep(0), inputs.positive
    )
    assert len(with_kv) == 1 + dit.cross_attention_kv_cache_size


@torch.no_grad()
def test_a_stage_that_is_not_the_last_returns_its_block_output_as_before(inputs):
    """Pipeline parallelism, which runs without Spectrum, shares the code above the output head."""
    dit = _tiny_wan()
    call = (inputs.latents, _timestep(3), inputs.positive)
    _, feature, *kv = dit._spectrum_full_cache_gen(*call, None)
    dit.is_last_pp_stage = False
    (output,) = dit(*call, return_dict=False)
    assert torch.equal(output, feature)
    output, *made_kv = dit.forward_and_cache_cross_attention_kv(*call)
    assert torch.equal(output, feature)
    assert all(torch.equal(a, b) for a, b in zip(made_kv, kv, strict=True))


@torch.no_grad()
@BATCHES
def test_the_skip_graph_is_the_output_head_on_the_forecast(inputs, batch, timesteps):
    dit = _tiny_wan()
    timestep = torch.tensor(timesteps)
    generator = torch.Generator().manual_seed(5)
    features = [torch.randn(batch, 8, 32, generator=generator) for _ in range(3)]
    weights = np.array([0.4, -0.9, 1.3])
    latents, context = (t.expand(batch, *t.shape[1:]) for t in (inputs.latents, inputs.positive))
    call = (
        spectrum_neuron.upload_weights(weights, torch.device("cpu")),
        latents,
        timestep,
        context,
        None,
    )
    padded = spectrum_neuron.pad_features(features)
    (output,) = dit._spectrum_skip(*call, False, *padded)
    temb = dit.condition_embedder(timestep.expand(batch), context, None)[0]
    expected = dit._cache_dit_finalize(core.eager_forecast(features, weights), temb, latents)
    assert torch.equal(output, expected) and output.shape == latents.shape
    # A call that brought no K/V gets them back from a step that skips the blocks too.
    with_kv = dit._spectrum_skip(*call, True, *padded)
    _, *kv = dit.forward_and_cache_cross_attention_kv(latents, timestep, context)
    assert torch.equal(with_kv[0], output) and len(with_kv) == 1 + len(kv)
    assert all(torch.equal(a, b) for a, b in zip(with_kv[1:], kv, strict=True))


# ----------------------------------------------------------------------------- the hook on the DiT


@torch.no_grad()
def test_enabling_marks_the_dit_for_the_pipelines_compile():
    dit = _tiny_wan()
    assert not getattr(dit, "_spectrum_enabled", False)
    _enabled(8, transformer=dit)
    assert dit._spectrum_enabled is True
    assert type(_hook(dit)) is spectrum_neuron.NeuronSpectrumHook


@pytest.mark.parametrize("missing", ["is_first_pp_stage", "is_last_pp_stage"])
def test_pipeline_parallelism_is_refused_on_every_stage(missing):
    """As Cache-DiT refuses it: the last block's output is on the last stage only."""
    dit = _tiny_wan()
    setattr(dit, missing, False)
    with pytest.raises(NotImplementedError, match="pipeline parallelism"):
        _enabled(8, transformer=dit)
    assert not getattr(dit, "_spectrum_enabled", False)


@torch.no_grad()
def test_a_hooked_dit_runs_the_blocks_on_the_planned_steps(inputs):
    dit = _tiny_wan()
    plain = _twin(dit)
    backend, _ = _enabled(8, {"spectrum_params": {"warmup_steps": 3}}, transformer=dit)
    launches = _count(dit)
    outputs = [
        dit(inputs.latents, _timestep(step), inputs.positive, return_dict=False)[0]
        for step in range(8)
    ]
    real = core.planned_real_steps(backend.params, 8)
    # One launch a forward, as without Spectrum. These calls bring no K/V, so the steps that run
    # the blocks take the first-step graph.
    assert real == [0, 1, 2, 4, 6] and len(launches.full_cache_gen) == len(real)
    assert len(launches.skip) == 8 - len(real) and launches.full == []
    assert not any(launch[5] for launch in launches.skip)  # no K/V asked for, none projected
    for step in real:
        expected = plain(inputs.latents, _timestep(step), inputs.positive, return_dict=False)[0]
        assert torch.equal(outputs[step], expected)
    assert _hook(dit).summaries["positive"]["real_steps"] == real


@torch.no_grad()
def test_a_forecast_step_is_the_head_of_the_weighted_sum(inputs):
    dit = _tiny_wan()
    plain = _twin(dit)
    backend, _ = _enabled(8, {"spectrum_params": {"warmup_steps": 3}}, transformer=dit)
    outputs = [
        dit(inputs.latents, _timestep(step), inputs.positive, return_dict=False)[0]
        for step in range(4)  # step 3 is the first forecast
    ]
    features = [
        plain._spectrum_full_cache_gen(inputs.latents, _timestep(step), inputs.positive, None)[1]
        for step in range(3)
    ]
    weights = core.forecast_weights([0, 1, 2], 3, backend.params)
    expected = plain._cache_dit_finalize(
        core.eager_forecast(features, weights), _temb(plain, 3, inputs.positive), inputs.latents
    )
    torch.testing.assert_close(outputs[3], expected)


@torch.no_grad()
def test_the_first_call_returns_the_cross_attention_kv_through_the_hook(inputs):
    dit = _tiny_wan()
    plain = _twin(dit)
    _enabled(8, transformer=dit)
    launches = _count(dit)
    result = dit.forward_and_cache_cross_attention_kv(inputs.latents, _timestep(0), inputs.positive)
    expected = plain.forward_and_cache_cross_attention_kv(
        inputs.latents, _timestep(0), inputs.positive
    )
    assert len(result) == 1 + dit.cross_attention_kv_cache_size
    assert all(torch.equal(a, b) for a, b in zip(result, expected, strict=True))
    steady = dit(
        inputs.latents,
        _timestep(1),
        inputs.positive,
        return_dict=False,
        cross_attention_kv_cache=tuple(result[1:]),
    )
    assert isinstance(steady, tuple) and len(steady) == 1
    as_object = dit(
        inputs.latents, _timestep(2), inputs.positive, cross_attention_kv_cache=tuple(result[1:])
    )
    assert as_object.sample.shape == inputs.latents.shape
    # The first-step graph once, then the steady-state graph, as without Spectrum.
    assert len(launches.full_cache_gen) == 1 and len(launches.full) == 2 and launches.skip == []


@torch.no_grad()
def test_with_the_output_head_split_off_every_step_gives_the_same_output(inputs, capsys):
    dit = _tiny_wan()
    split = _twin(dit)
    _enabled(8, {"spectrum_params": {"warmup_steps": 3}}, transformer=dit)
    _enabled(
        8,
        {"spectrum_params": {"warmup_steps": 3}, "spectrum_split_epilogue": True},
        transformer=split,
    )
    launches = _count(split)
    first = (inputs.latents, _timestep(0), inputs.positive)
    whole, ours = (model.forward_and_cache_cross_attention_kv(*first) for model in (dit, split))
    assert len(ours) == 1 + dit.cross_attention_kv_cache_size
    assert all(torch.equal(a, b) for a, b in zip(ours, whole, strict=True))
    kv = tuple(whole[1:])
    for step in range(1, 8):
        call = (inputs.latents, _timestep(step), inputs.positive)
        whole, ours = (model(*call, cross_attention_kv_cache=kv).sample for model in (dit, split))
        assert torch.equal(ours, whole)
    # Two launches for each of the five steps that run the blocks, one for each of the others.
    counts = {name: len(getattr(launches, name)) for name in GRAPHS}
    assert counts == {
        "full": 0,
        "full_cache_gen": 0,
        "blocks": 4,
        "blocks_cache_gen": 1,
        "epilogue": 5,
        "skip": 3,
    }
    whole, ours = capsys.readouterr().out.splitlines()
    assert whole.startswith("SPECTRUM_SUMMARY rank=0 branch=positive steps=8 real=5 ")
    assert ours == whole.replace("branch=positive", "branch=positive split_epilogue=True")


@torch.no_grad()
def test_a_step_that_skips_the_blocks_still_returns_the_kv_a_call_asks_for(inputs):
    """The pipeline asks for K/V when its cache has none for the context; that can be any step."""
    dit = _tiny_wan()
    plain = _twin(dit)
    _enabled(8, {"spectrum_params": {"warmup_steps": 1}}, transformer=dit)
    launches = _count(dit)
    dit.forward_and_cache_cross_attention_kv(inputs.latents, _timestep(0), inputs.positive)
    result = dit.forward_and_cache_cross_attention_kv(inputs.latents, _timestep(1), inputs.positive)
    assert len(launches.skip) == 1  # step 1 is a forecast
    expected = plain.forward_and_cache_cross_attention_kv(
        inputs.latents, _timestep(1), inputs.positive
    )
    assert len(result) == 1 + dit.cross_attention_kv_cache_size
    assert all(torch.equal(a, b) for a, b in zip(result[1:], expected[1:], strict=True))


@torch.no_grad()
def test_the_kv_a_call_brings_come_back_as_they_are(inputs):
    """As from ``forward``: a call that brings K/V and asks for them gets the same tensors."""
    dit = _tiny_wan()
    _enabled(8, {"spectrum_params": {"warmup_steps": 1}}, transformer=dit)
    launches = _count(dit)
    first = dit.forward_and_cache_cross_attention_kv(inputs.latents, _timestep(0), inputs.positive)
    kv = tuple(first[1:])
    for step in (1, 2):  # a forecast, then a step that runs the blocks
        result = dit(
            inputs.latents,
            _timestep(step),
            inputs.positive,
            return_dict=False,
            cross_attention_kv_cache=kv,
            _return_cross_attention_kv_cache=True,
        )
        assert all(a is b for a, b in zip(result[1:], kv, strict=True))
    assert len(launches.full) == len(launches.skip) == 1 and not launches.skip[0][5]


@torch.no_grad()
def test_the_weights_of_an_expert_go_to_the_device_on_its_first_step(inputs, monkeypatch):
    """A copy on a later step would wait for the work queued on the device."""
    uploads = spectrum_neuron.WeightUploads()
    monkeypatch.setattr(spectrum_neuron, "_uploads", uploads)
    dit = _tiny_wan()
    _enabled(8, {"spectrum_params": {"warmup_steps": 3}}, transformer=dit)
    launches = _count(dit)
    for context in (inputs.positive, inputs.negative):
        dit(inputs.latents, _timestep(0), context, return_dict=False)
    # Steps 3, 5 and 7, uploaded once for the two CFG branches, before any of them runs.
    assert len(uploads) == 3 and launches.skip == []
    held = list(uploads._tensors.values())
    for step in range(1, 8):
        for context in (inputs.positive, inputs.negative):
            dit(inputs.latents, _timestep(step), context, return_dict=False)
    assert len(uploads) == 3 and len(launches.skip) == 6
    assert all(any(launch[0] is tensor for tensor in held) for launch in launches.skip)


@torch.no_grad()
def test_the_weights_of_both_experts_go_to_the_device_on_the_first_step(inputs, uploads):
    high, low = _tiny_wan(0), _tiny_wan(1)
    _, pipeline = _enabled(
        20, {"spectrum_params": {"warmup_steps": 3}}, transformer=high, transformer_2=low
    )
    timesteps = [float(_timestep(step)) for step in range(20)]
    ws.announce_experts(pipeline, timesteps, boundary=timesteps[7])  # not below it: high-noise
    held = []
    for step in range(20):
        for context in (inputs.positive, inputs.negative):
            model = high if step < 8 else low
            model(inputs.latents, _timestep(step), context, return_dict=False)
        held.append(len(uploads))
    assert held == [3 + 6] * 20  # 3 of the first expert's 8 steps are forecasts, 6 of the other 12


@pytest.mark.parametrize("task", ["t2v", "i2v"])
@pytest.mark.parametrize(
    ("boundary", "loaded", "steps"),
    [
        (875.0, (True, True), (range(0, 2), range(2, 4))),
        (900.0, (True, True), (range(0, 2), range(2, 4))),
        (None, (True, True), (None, None)),
        (875.0, (True, False), (None,)),
    ],
)
def test_the_pipelines_announce_the_steps_of_the_experts(
    task, boundary, loaded, steps, monkeypatch
):
    from vllm_omni_neuron.diffusion.models.wan2_2 import pipeline_wan2_2, pipeline_wan2_2_i2v

    cls, upstream = {
        "t2v": (pipeline_wan2_2.NeuronWanPipeline, pipeline_wan2_2.Wan22Pipeline),
        "i2v": (pipeline_wan2_2_i2v.NeuronWanI2VPipeline, pipeline_wan2_2_i2v.Wan22I2VPipeline),
    }[task]
    pipeline = cls.__new__(cls)
    torch.nn.Module.__init__(pipeline)
    pipeline.transformer, pipeline.transformer_2 = (_tiny_wan() if x else None for x in loaded)
    pipeline.od_config = SimpleNamespace(parallel_config=SimpleNamespace(pipeline_parallel_size=1))
    experts = [t for t in (pipeline.transformer, pipeline.transformer_2) if t is not None]
    backend = get_neuron_cache_backend("spectrum", {})
    backend.enable(pipeline)
    backend.refresh(pipeline, 4)
    seen = []
    monkeypatch.setattr(
        upstream, "diffuse", lambda *_, **__: seen.extend(_hook(t).steps for t in experts)
    )
    pipeline.scheduler = SimpleNamespace(host_timesteps=[999.0, 900.0, 800.0, 500.0])
    arguments = ("prompt_embeds", "negative_prompt_embeds", "guidance_low", "guidance_high")
    pipeline.diffuse(
        latents=torch.zeros(1),
        timesteps=torch.tensor(pipeline.scheduler.host_timesteps),
        boundary_timestep=boundary,
        dtype=torch.float32,
        attention_kwargs=None,
        **dict.fromkeys(arguments),
    )
    assert tuple(seen) == steps


# ----------------------------------------------------------------------------- experts and branches


@torch.no_grad()
def test_two_experts_and_two_cfg_branches_keep_four_schedules(inputs, capsys):
    """The loop of the pipeline: the high-noise expert, then the low-noise one, both branches."""
    high, low = _tiny_wan(0), _tiny_wan(1)
    _enabled(20, {"spectrum_params": {"warmup_steps": 3}}, transformer=high, transformer_2=low)
    high_runs, low_runs = _count(high), _count(low)
    boundary = 8
    for step in range(20):
        model = high if step < boundary else low
        for context in (inputs.positive, inputs.negative):
            model(inputs.latents, _timestep(step), context, return_dict=False)
        if step == boundary:
            # The first expert is done: it has its summaries and has released what it stored.
            assert sorted(_hook(high).summaries) == ["negative", "positive"]
            assert all(not s.features for s in _hook(high).state_manager._states.values())
    # Every schedule starts with its own warm-up; the step indices are those of the request.
    high_real = [0, 1, 2, 4, 6]
    low_real = [8, 9, 10, 12, 14, 17]
    for branch in ("positive", "negative"):
        assert _hook(high).summaries[branch]["real_steps"] == high_real
        assert _hook(low).summaries[branch]["real_steps"] == low_real
        assert _hook(low).summaries[branch]["steps"] == 20 - boundary
    assert len(high_runs.full_cache_gen) == 2 * len(high_real)
    assert len(low_runs.full_cache_gen) == 2 * len(low_real)
    assert len(high_runs.skip) == 2 * (boundary - len(high_real))
    assert len(low_runs.skip) == 2 * (20 - boundary - len(low_real))
    lines = [line for line in capsys.readouterr().out.splitlines() if "SPECTRUM_SUMMARY" in line]
    assert len(lines) == 4
    assert sum("model=transformer " in line for line in lines) == 2
    assert sum("model=transformer_2 " in line for line in lines) == 2


@torch.no_grad()
def test_the_branches_are_told_apart_by_their_encoder_context(inputs):
    dit = _tiny_wan()
    _enabled(6, {"spectrum_params": {"warmup_steps": 2}}, transformer=dit)
    for step in range(6):
        for context in (inputs.positive, inputs.negative):
            dit(inputs.latents, _timestep(step), context, return_dict=False)
    states = _hook(dit).state_manager._states
    assert sorted(states) == ["spectrum_negative", "spectrum_positive"]
    assert all(state.calls == 6 for state in states.values())


@torch.no_grad()
def test_the_published_step_index_is_the_time_axis(inputs, monkeypatch):
    """Wan's pipeline publishes the step; an expert that starts late then fits on the right axis."""
    from vllm_omni_neuron.diffusion.cache.spectrum import hook as generic

    low = _tiny_wan(1)
    _enabled(40, {"spectrum_params": {"warmup_steps": 2}}, transformer_2=low)
    current = {"step": 0}
    monkeypatch.setattr(generic, "published_step_index", lambda: current["step"])
    for step in range(17, 23):
        current["step"] = step
        low(inputs.latents, _timestep(step), inputs.positive, return_dict=False)
    stepper = _hook(low).state_manager.get_state()
    assert stepper.steps == [17, 18, 19, 20, 21, 22]
    assert stepper.real_steps == [17, 18, 20, 22]


# ----------------------------------------------------------------------------- compiled


@pytest.fixture
def traced(monkeypatch):
    """Dynamo's graph count from zero, and the GELU the worker installs on a device.

    Importing Lite wraps ``F.gelu`` around the C builtin, which Dynamo cannot trace in a fullgraph;
    the plugin's worker puts the aten op back before it compiles anything, except in CPU mode.
    """
    monkeypatch.setattr(torch.nn.functional, "gelu", torch.ops.aten.gelu.default)
    torch._dynamo.reset()
    ws._forecast_graph.cache_clear()
    counters.clear()
    yield counters
    ws._forecast_graph.cache_clear()
    torch._dynamo.reset()


@torch.no_grad()
@pytest.mark.parametrize("split", [False, True])
def test_the_graphs_trace_as_fullgraphs_and_give_the_eager_result(split, inputs, traced):
    """In CPU mode the backend runs the traced graph on the CPU: this covers the trace, not neuronx-cc."""
    dit = _tiny_wan()
    plain = _twin(dit)
    config = {"spectrum_params": {"warmup_steps": 3}, "spectrum_split_epilogue": split}
    backend, _ = _enabled(8, config, transformer=dit)
    dit.compile_spectrum(backend=get_compile_backend_name())
    first = dit.forward_and_cache_cross_attention_kv(inputs.latents, _timestep(0), inputs.positive)
    kv = tuple(first[1:])
    outputs = [first[0]]
    for step in range(1, 8):
        outputs.append(
            dit(
                inputs.latents,
                _timestep(step),
                inputs.positive,
                return_dict=False,
                cross_attention_kv_cache=kv,
            )[0]
        )
    for step in core.planned_real_steps(backend.params, 8):
        expected = plain(inputs.latents, _timestep(step), inputs.positive, return_dict=False)[0]
        torch.testing.assert_close(outputs[step], expected, rtol=1e-5, atol=1e-6)
    features = [
        plain._spectrum_full_cache_gen(inputs.latents, _timestep(step), inputs.positive, None)[1]
        for step in range(3)
    ]
    weights = core.forecast_weights([0, 1, 2], 3, backend.params)
    expected = plain._cache_dit_finalize(
        core.eager_forecast(features, weights), _temb(plain, 3, inputs.positive), inputs.latents
    )
    torch.testing.assert_close(outputs[3], expected, rtol=1e-5, atol=1e-6)
    # The first-step graph, the steady-state graph, when they are split the output head of both, and
    # one skip graph for histories of 3, 4 and 5.
    assert traced["stats"]["unique_graphs"] == (4 if split else 3)


def test_the_forecast_and_the_error_are_small_graphs_of_their_own(traced):
    ws._error_graph.cache_clear()
    features = [torch.randn(1, 8, 32).to(torch.bfloat16) for _ in range(5)]
    weights = np.linspace(-1.0, 1.5, 5)
    uploaded = spectrum_neuron.upload_weights(weights, features[0].device)
    assert torch.equal(ws.forecast(features, uploaded), core.eager_forecast(features, weights))
    error = ws.forecast_error(features[0], features[1])
    assert error == pytest.approx(core.relative_l2(features[0], features[1]), rel=1e-6)
    assert traced["stats"]["unique_graphs"] == 2
    ws._error_graph.cache_clear()


@pytest.mark.parametrize(
    ("split", "graphs"),
    [
        (
            False,
            {
                "wan_transformer_spectrum": "_spectrum_full",
                "wan_transformer_spectrum_cache_gen": "_spectrum_full_cache_gen",
                "wan_transformer_spectrum_skip": "_spectrum_skip",
            },
        ),
        (
            True,
            {
                "wan_transformer_spectrum_blocks": "_spectrum_blocks",
                "wan_transformer_spectrum_blocks_cache_gen": "_spectrum_blocks_cache_gen",
                "wan_transformer_spectrum_epilogue": "_spectrum_epilogue",
                "wan_transformer_spectrum_skip": "_spectrum_skip",
            },
        ),
    ],
)
def test_compile_spectrum_names_the_graphs(split, graphs, monkeypatch):
    compiled = {}

    def fake_compile(fn, *args, **kwargs):
        compiled[kwargs["options"]["model_name"]] = (fn.__name__, kwargs)
        return fn

    monkeypatch.setattr(wan.torch, "compile", fake_compile)
    dit = _tiny_wan()
    _enabled(8, {"spectrum_split_epilogue": split}, transformer=dit)
    dit.compile_spectrum(backend="some-backend", options={"compiler_args": ["-O1"]})
    assert {name: fn for name, (fn, _) in compiled.items()} == graphs
    for _, kwargs in compiled.values():
        assert kwargs["backend"] == "some-backend"
        assert kwargs["fullgraph"] is True and kwargs["dynamic"] is False
        assert kwargs["options"]["compiler_args"] == ["-O1"]
    assert dit._compiled_call_impl is None  # the module's call stays the hook's


# ----------------------------------------------------------------------------- the pipeline's compile


@pytest.mark.parametrize("marked", [True, False])
def test_the_pipeline_compiles_the_spectrum_graphs_only_when_spectrum_is_installed(
    marked, monkeypatch
):
    from vllm_omni_neuron.diffusion.models.wan2_2 import pipeline_wan2_2

    calls = []
    monkeypatch.setattr(
        pipeline_wan2_2.torch, "compile", lambda fn, *args, **kwargs: calls.append("generator")
    )
    dit = SimpleNamespace(
        **({"_spectrum_enabled": True} if marked else {}),  # a DiT without Spectrum has no mark
        compile_spectrum=lambda *args, **kwargs: calls.append(("spectrum", kwargs)),
        compile=lambda *args, **kwargs: calls.append(("full", kwargs)),
        forward_and_cache_cross_attention_kv=lambda **kwargs: None,
    )
    pipeline = SimpleNamespace(_compiled_cross_attention_kv_generators={})
    pipeline_wan2_2.NeuronWanPipeline.compile_transformer(pipeline, dit, backend="some-backend")
    if marked:
        (graphs,) = calls
        assert graphs[0] == "spectrum" and graphs[1]["fullgraph"] is True
        assert "-O1" in graphs[1]["options"]["compiler_args"]  # the DiT's own flags
        generator = pipeline._compiled_cross_attention_kv_generators[id(dit)]
        assert generator is dit.forward_and_cache_cross_attention_kv  # not compiled: it is the hook
    else:
        assert [c if isinstance(c, str) else c[0] for c in calls] == ["full", "generator"]


# ----------------------------------------------------------------------------- the pipeline's loop


@torch.no_grad()
def test_the_launches_between_two_waits_fit_the_lite_runtimes_queue(
    launch_queue, uploads, monkeypatch
):
    """T2V's own loop, under Lite and CFG-parallel: the layout of the example configs, and the one
    with the most launches between two waits. On the meta device, which is enough to count them."""
    from vllm_omni_neuron.diffusion.distributed import cfg_parallel
    from vllm_omni_neuron.diffusion.distributed.autoencoders.autoencoder_kl_minimax_h3_audio import (
        _MAX_INFLIGHT_GRAPHS as LITE_QUEUE,
    )
    from vllm_omni_neuron.diffusion.models.wan2_2 import pipeline_wan2_2

    monkeypatch.setattr(pipeline_wan2_2, "is_lite_runtime", lambda: True)
    monkeypatch.setattr(cfg_parallel, "get_classifier_free_guidance_world_size", lambda: 2)
    group = SimpleNamespace(all_gather=lambda pred, separate_tensors: [pred, pred])
    monkeypatch.setattr(cfg_parallel, "get_cfg_group", lambda: group)

    def run(split: bool):
        queue = launch_queue()
        monkeypatch.setattr(cfg_parallel.NeuronCFGParallelMixin, "_compiled_gather_combine", None)

        class Pipeline(pipeline_wan2_2.NeuronWanPipeline):
            def __init__(self):
                torch.nn.Module.__init__(self)
                self.od_config = SimpleNamespace(
                    parallel_config=SimpleNamespace(pipeline_parallel_size=1)
                )
                self.expand_timesteps = self.is_dmd = False
                self.transformer = _tiny_wan().to("meta", torch.bfloat16)
                self.transformer_2 = None
                self.scheduler = pipeline_wan2_2.NeuronFlowUniPCMultistepScheduler(
                    shift=5.0, prediction_type="flow_prediction", solver_order=2
                )
                self._cross_attention_kv_cache_expert_id = None
                self._cross_attention_kv_cache = {}
                self._compiled_cross_attention_kv_generators = {}

            def scheduler_step_maybe_with_cfg(self, *args, **kwargs):
                latents = super().scheduler_step_maybe_with_cfg(*args, **kwargs)
                queue.wait(latents)  # the method ends in a copy of them, which waits
                return latents

        pipeline = Pipeline()
        config = {"spectrum_params": {"warmup_steps": 3}, "spectrum_split_epilogue": split}
        backend = get_neuron_cache_backend("spectrum", config)
        backend.enable(pipeline)
        backend.refresh(pipeline, 8)
        pipeline.compile_transformer(pipeline.transformer)
        pipeline.scheduler.compile()
        pipeline.scheduler.set_timesteps(8, device="meta")
        context = [torch.empty(1, TEXT_ROWS, 16, dtype=torch.bfloat16, device="meta")] * 2
        latents = torch.empty(1, 4, 2, 4, 4, device="meta")
        pipeline.diffuse(
            latents, pipeline.scheduler.timesteps, *context, 4.0, 4.0, None, torch.bfloat16, None
        )
        return queue

    whole, split = run(split=False), run(split=True)
    assert whole.launched.count("wan_transformer_spectrum_skip") == 3
    assert split.launched.count("wan_transformer_spectrum_epilogue") == 5
    assert len(split.launched) == len(whole.launched) + 5
    # 7 become 8, all the queue takes: a split step has no room for one more without another wait.
    assert whole.deepest + 1 == split.deepest <= LITE_QUEUE


# ----------------------------------------------------------------------------- example configs


def test_the_example_configs_with_spectrum_are_the_documented_ones():
    assert sorted(path.name for path in EXAMPLES.glob("*spectrum*.yaml")) == [
        "wan22_i2v_stage_tp4cp8cfg2_spectrum.yaml",
        "wan22_stage_tp4cp8cfg2_spectrum.yaml",
        "wan22_stage_tp4cp8cfg2_spectrum_smoke.yaml",
    ]


#: ``high`` is the number of steps the first expert runs of 40: where the timestep crosses
#: ``boundary_ratio``, by the flow UniPC scheduler at ``flow_shift`` 5.0. The configs' header
#: comments give these numbers.
@pytest.mark.parametrize(
    ("name", "high", "high_real", "low_real"),
    [
        (
            "wan22_stage_tp4cp8cfg2_spectrum.yaml",
            17,
            [0, 1, 2, 3, 4, 6, 8, 11, 15],
            [17, 18, 19, 20, 21, 23, 25, 28, 32, 37],
        ),
        (
            "wan22_i2v_stage_tp4cp8cfg2_spectrum.yaml",
            15,
            [0, 1, 2, 3, 4, 6, 8, 11],
            [15, 16, 17, 18, 19, 21, 23, 26, 30, 35],
        ),
    ],
)
def test_each_expert_of_a_full_config_has_a_schedule_of_its_own(
    name, high, high_real, low_real, spectrum_stage_config
):
    """Two experts, each with a schedule of its own that starts with a warm-up."""
    params, steps = spectrum_stage_config(EXAMPLES / name)
    assert steps == 40
    assert core.planned_real_steps(params, high) == high_real
    assert [high + step for step in core.planned_real_steps(params, steps - high)] == low_real
    # The blend weight changes no schedule. T2V takes 0.5, which came closer to the uncached render
    # on GPUs, as its header comment says; I2V has not been rendered and keeps SGLang's 1.0.
    assert params.w == (0.5 if name == "wan22_stage_tp4cp8cfg2_spectrum.yaml" else 1.0)


def test_the_smoke_config_has_five_steps_on_each_expert(spectrum_stage_config):
    """With --dev: 10 steps, five on each expert, as its header comment says."""
    params, steps = spectrum_stage_config(EXAMPLES / "wan22_stage_tp4cp8cfg2_spectrum_smoke.yaml")
    assert steps == 10
    assert core.planned_real_steps(params, 5) == [0, 1, 3]
    assert params.w == 1.0
