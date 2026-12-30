# SPDX-License-Identifier: Apache-2.0
"""Tests of the HunyuanVideo-1.5 adapter on Neuron that need no device: its registration, its
contract with the DiT, its compiled graphs, the control flow of a request, the Lite check, and the
example configs.

They run in CPU mode (``VLLM_NEURON_CPU_MODE=1``). Two things stay outside their reach: a request
through the real DiT with the hook in place, because the HunyuanVideo-1.5 DiT's kernels have no
PyTorch fallback; and the forecast graph as neuronx-cc compiles it, because in CPU mode the backend
hands the traced graph back to run on the CPU. Those belong to the device test. The trace of the
forecast and its guards are covered here: how many graphs it takes is decided there.

What stands in for the DiT is a stub with the three methods the adapter calls. A separate test
compares the adapter with the real class, by signature only.
"""

from __future__ import annotations

import inspect
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
import pytest
import torch

pytest.importorskip("vllm_neuron")  # absent where only upstream vLLM-Omni is installed

from torch._dynamo.utils import counters  # noqa: E402
from vllm_omni.diffusion.cache.teacache.hook import TeaCacheHook  # noqa: E402
from vllm_omni.diffusion.hooks import ModelHook  # noqa: E402

from vllm_omni_neuron.diffusion.cache import get_neuron_cache_backend, spectrum_neuron  # noqa: E402
from vllm_omni_neuron.diffusion.cache.spectrum import core  # noqa: E402
from vllm_omni_neuron.diffusion.cache.spectrum import hook as generic  # noqa: E402
from vllm_omni_neuron.diffusion.models.hunyuan_video_1_5 import (  # noqa: E402
    hunyuan_video_1_5_transformer as dit,
)
from vllm_omni_neuron.diffusion.models.hunyuan_video_1_5 import spectrum as hy  # noqa: E402
from vllm_omni_neuron.diffusion.models.hunyuan_video_1_5.teacache import (  # noqa: E402
    LiteTeaCacheHook,
)

EXAMPLES = Path(__file__).resolve().parents[3] / "examples" / "hunyuan"
DEFAULT_REAL_STEPS = [0, 1, 2, 3, 4, 6, 8, 11, 15, 20, 25, 31, 38, 46]
FORWARD_ARGS = [
    "hidden_states",
    "timestep",
    "encoder_hidden_states",
    "encoder_attention_mask",
    "encoder_hidden_states_2",
    "encoder_perm",
    "encoder_out_mask",
    "rotary_emb",
]


# ----------------------------------------------------------------------------- registration


def test_importing_the_dit_registers_its_adapter():
    adapter = spectrum_neuron.NEURON_SPECTRUM_ADAPTERS[hy.TRANSFORMER_CLS_NAME]
    assert hy.TRANSFORMER_CLS_NAME == dit.HunyuanVideo15Transformer3DModel.__name__
    assert adapter.build_context is hy.build_context
    assert adapter.forecast is hy.forecast
    assert adapter.error_fn is hy.forecast_error
    assert adapter.max_history == hy.FORECAST_SLOTS == 16


def test_the_adapter_names_the_step_count_the_pipeline_defaults_to():
    """The plugin's pipeline leaves the choice to vLLM-Omni's ``forward``."""
    from vllm_omni.diffusion.models.hunyuan_video.pipeline_hunyuan_video_1_5 import (
        HunyuanVideo15Pipeline,
    )

    default = inspect.signature(HunyuanVideo15Pipeline.forward).parameters["num_inference_steps"]
    adapter = spectrum_neuron.NEURON_SPECTRUM_ADAPTERS[hy.TRANSFORMER_CLS_NAME]
    assert adapter.default_steps == default.default


# ----------------------------------------------------------------------------- contract with DiT


def _parameters(function) -> list[str]:
    return [name for name in inspect.signature(function).parameters if name != "self"]


def test_the_adapter_takes_the_arguments_of_the_dits_forward():
    """The hook hands ``build_context`` whatever ``forward`` was called with."""
    cls = dit.HunyuanVideo15Transformer3DModel
    forward = _parameters(cls.forward)
    assert forward[:8] == FORWARD_ARGS
    assert set(forward[8:]) == {"return_dict", "timestep_key"}
    build_context = _parameters(hy.build_context)
    assert build_context == ["module", *FORWARD_ARGS, "kwargs"]


def test_the_dit_has_the_three_methods_with_the_arguments_the_adapter_passes():
    cls = dit.HunyuanVideo15Transformer3DModel
    assert _parameters(cls._prologue) == [*FORWARD_ARGS, "timestep_key"]
    assert _parameters(cls._run_blocks) == ["prep", "hidden_states", "encoder_tokens"]
    assert _parameters(cls._finalize) == ["video", "prep"]
    assert {"hidden", "encoder"} <= set(dit.PreparedInputs._fields)


# ----------------------------------------------------------------------------- the traced forecast


@pytest.fixture
def traced_forecast():
    """The forecast through the real ``compile_graph``, with Dynamo's graph count starting at zero.

    In CPU mode the backend hands the traced graph back to run on the CPU. So this covers the trace
    and its guards, which are the same on the device; it does not cover neuronx-cc.
    """
    torch._dynamo.reset()
    hy._forecast_graph.cache_clear()
    counters.clear()
    yield counters
    hy._forecast_graph.cache_clear()
    torch._dynamo.reset()


def test_every_history_length_runs_the_same_graph(traced_forecast):
    """A default run forecasts from 5 to 14 features; a graph per length would be ten compiles."""
    generator = torch.Generator().manual_seed(0)
    for _request in range(2):
        for count in range(1, hy.FORECAST_SLOTS + 1):
            features = [
                torch.randn(1, 24, 16, generator=generator).to(torch.bfloat16) for _ in range(count)
            ]
            weights = np.linspace(-1.0, 1.5, count)
            compiled = hy.forecast(features, hy.upload_weights(weights, features[0].device))
            assert compiled.dtype == torch.bfloat16
            assert torch.equal(compiled, core.eager_forecast(features, weights))
    assert traced_forecast["stats"]["unique_graphs"] == 1


def test_another_feature_shape_is_one_more_graph(traced_forecast):
    for shape in [(1, 24, 16), (1, 40, 16), (1, 24, 16)]:
        for count in (5, 9):
            features = [torch.ones(shape, dtype=torch.bfloat16) for _ in range(count)]
            hy.forecast(features, hy.upload_weights(np.ones(count), features[0].device))
    assert traced_forecast["stats"]["unique_graphs"] == 2


@pytest.fixture
def traced_error():
    """The error measure through the real ``compile_graph``, like ``traced_forecast``."""
    torch._dynamo.reset()
    hy._error_graph.cache_clear()
    counters.clear()
    yield counters
    hy._error_graph.cache_clear()
    torch._dynamo.reset()


def test_the_error_measure_is_one_compiled_graph_with_the_eager_value(traced_error):
    generator = torch.Generator().manual_seed(0)
    for _ in range(3):
        predicted = torch.randn(1, 24, 16, generator=generator).to(torch.bfloat16)
        actual = torch.randn(1, 24, 16, generator=generator).to(torch.bfloat16)
        error = hy.forecast_error(predicted, actual)
        assert isinstance(error, float)
        assert error == pytest.approx(core.relative_l2(predicted, actual), rel=1e-6)
    assert traced_error["stats"]["unique_graphs"] == 1


def test_the_two_graphs_have_the_documented_names(monkeypatch):
    compiled = []
    monkeypatch.setattr(hy, "compile_graph", lambda fn, name: compiled.append((fn.__name__, name)))
    for graph in (hy._forecast_graph, hy._error_graph):
        graph.__wrapped__()
    assert compiled == [
        ("weighted_sum", "hunyuan_spectrum_forecast"),
        ("relative_l2_ratio", "hunyuan_spectrum_error"),
    ]


# ----------------------------------------------------------------------------- control flow


class Prep(NamedTuple):
    hidden: torch.Tensor
    encoder: torch.Tensor
    step: float


class HunyuanVideo15Transformer3DModel(torch.nn.Module):
    """A stub under the real class name: the three methods, each counting its calls."""

    def __init__(self):
        super().__init__()
        self.calls = {"prologue": 0, "blocks": 0, "finalize": 0}
        self.timestep_keys: list = []

    def _prologue(
        self,
        hidden_states,
        timestep,
        enc,
        mask,
        enc_2,
        perm,
        out_mask,
        rotary_emb,
        timestep_key=None,
    ):
        self.calls["prologue"] += 1
        self.timestep_keys.append(timestep_key)
        return Prep(hidden=hidden_states + 0.5, encoder=enc, step=float(timestep))

    def _run_blocks(self, prep, hidden_states, encoder_tokens):
        self.calls["blocks"] += 1
        return hidden_states * (1.0 + 0.01 * prep.step) + 0.1 * prep.step, encoder_tokens

    def _finalize(self, video, prep):
        self.calls["finalize"] += 1
        return video * 2.0 - prep.step

    def forward(
        self,
        hidden_states,
        timestep,
        encoder_hidden_states,
        encoder_attention_mask,
        encoder_hidden_states_2,
        encoder_perm,
        encoder_out_mask,
        rotary_emb,
        return_dict=True,
        timestep_key=None,
    ):
        prep = self._prologue(
            hidden_states,
            timestep,
            encoder_hidden_states,
            encoder_attention_mask,
            encoder_hidden_states_2,
            encoder_perm,
            encoder_out_mask,
            rotary_emb,
            timestep_key,
        )
        video, _ = self._run_blocks(prep, prep.hidden, prep.encoder)
        return (self._finalize(video, prep),)


@pytest.fixture
def graph_calls(monkeypatch):
    """Replace the compiled forecast by the eager function it compiles, and record its inputs."""
    calls = []

    def graph(weights, *history):
        calls.append((weights.clone(), len(history)))
        return core.weighted_sum(weights, *history)

    monkeypatch.setattr(hy, "_forecast_graph", lambda: graph)
    return calls


def _call(model, step):
    """Call the stub the way the pipeline calls the DiT: by keyword."""
    x = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    return model(
        hidden_states=x,
        timestep=torch.tensor(float(step)),
        encoder_hidden_states=torch.zeros(1),
        encoder_attention_mask=None,
        encoder_hidden_states_2=None,
        encoder_perm=None,
        encoder_out_mask=None,
        rotary_emb=(None, None),
        return_dict=False,
        timestep_key=float(step),
    )


def _enabled(config=None):
    backend = get_neuron_cache_backend("spectrum", config or {})
    pipeline = SimpleNamespace(transformer=HunyuanVideo15Transformer3DModel())
    backend.enable(pipeline)
    backend.refresh(pipeline, 50)
    return backend, pipeline.transformer


def test_the_hook_on_the_dit_is_the_lite_safe_one():
    _, model = _enabled()
    registered = model._hook_registry.get_hook("spectrum")
    assert type(registered) is spectrum_neuron.NeuronSpectrumHook
    dit.require_lite_safe_hooks(model)  # does not raise


def test_blocks_run_on_real_steps_prologue_and_head_on_every_step(graph_calls):
    _, model = _enabled()
    outputs = [_call(model, step) for step in range(50)]
    assert model.calls == {"prologue": 50, "blocks": 14, "finalize": 50}
    assert all(isinstance(out, tuple) and len(out) == 1 for out in outputs)
    assert model.timestep_keys == [float(step) for step in range(50)]
    summary = model._hook_registry.get_hook("spectrum").summaries["positive"]
    assert summary["real_steps"] == DEFAULT_REAL_STEPS


def test_rank_zero_prints_one_summary_line_per_request(graph_calls, capsys):
    _, model = _enabled()
    for step in range(50):
        _call(model, step)
    lines = [line for line in capsys.readouterr().out.splitlines() if "SPECTRUM_SUMMARY" in line]
    assert len(lines) == 1
    assert lines[0] == (
        "SPECTRUM_SUMMARY rank=0 branch=positive steps=50 real=14 forecast=36 "
        f"real_steps={DEFAULT_REAL_STEPS} history_cap=16 capped_forecasts=0 shadow_errors={{}}"
    )


def test_the_summary_line_counts_the_forecasts_from_a_capped_history(graph_calls, capsys):
    # 18 real steps, two more than the slots
    _, model = _enabled({"spectrum_params": {"flex_window": 0.25}})
    for step in range(50):
        _call(model, step)
    (line,) = [line for line in capsys.readouterr().out.splitlines() if "SPECTRUM_SUMMARY" in line]
    assert "real=18 forecast=32" in line and "history_cap=16 capped_forecasts=8" in line


def test_in_debug_mode_the_errors_come_from_the_compiled_measure(graph_calls, monkeypatch, capsys):
    """One error per real step after warm-up, and every one of them through the adapter's graph."""
    measured = []

    def graph(predicted, actual):
        measured.append(predicted.shape)
        return core.relative_l2_ratio(predicted, actual)

    monkeypatch.setattr(hy, "_error_graph", lambda: graph)
    monkeypatch.setenv("VLLM_OMNI_NEURON_SPECTRUM_DEBUG", "1")
    _, model = _enabled()
    for step in range(50):
        _call(model, step)
    assert len(measured) == 9
    (line,) = [line for line in capsys.readouterr().out.splitlines() if "SPECTRUM_SUMMARY" in line]
    errors = line.split("shadow_errors=")[1]
    assert errors.startswith("{6: ") and errors.count(":") == 9
    assert len(graph_calls) == 36 + 9  # debug adds a forecast on each of those steps


def test_a_blend_weight_below_one_changes_the_weights_and_not_the_graph(graph_calls):
    backend, model = _enabled({"spectrum_params": {"w": 0.5}})
    for step in range(8):  # steps 5 and 7 are forecasts
        _call(model, step)
    assert {count for _, count in graph_calls} == {hy.FORECAST_SLOTS}  # the same 16 slots
    weights, _ = graph_calls[-1]  # step 7
    expected = core.forecast_weights([0, 1, 2, 3, 4, 6], 7, backend.params)
    np.testing.assert_allclose(weights[:6].numpy(), expected, rtol=1e-6)
    pure = core.chebyshev_weights([0, 1, 2, 3, 4, 6], 7, backend.params)
    assert not np.allclose(expected, pure) and torch.count_nonzero(weights[6:]) == 0


def test_real_steps_return_what_the_plain_forward_returns(graph_calls):
    _, model = _enabled()
    outputs = [_call(model, step) for step in range(50)]
    plain = HunyuanVideo15Transformer3DModel()
    for step in DEFAULT_REAL_STEPS:
        assert torch.equal(outputs[step][0], _call(plain, step)[0])


def test_every_forecast_is_one_launch_with_all_slots_filled(graph_calls):
    _enabled_backend, model = _enabled()
    for step in range(50):
        _call(model, step)
    assert len(graph_calls) == 36
    assert {count for _, count in graph_calls} == {hy.FORECAST_SLOTS}
    first_weights, _ = graph_calls[0]  # step 5: five real steps so far
    assert first_weights.dtype == torch.float32 and first_weights.shape == (hy.FORECAST_SLOTS,)
    expected = core.forecast_weights([0, 1, 2, 3, 4], 5, core.SpectrumParams())
    np.testing.assert_allclose(first_weights[:5].numpy(), expected, rtol=1e-6)
    assert torch.count_nonzero(first_weights[5:]) == 0


def test_a_forecast_step_is_the_head_of_the_weighted_sum(graph_calls):
    backend, model = _enabled()
    outputs = [_call(model, step) for step in range(6)]  # step 5 is the first forecast
    plain = HunyuanVideo15Transformer3DModel()
    x = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    features = []
    for step in range(5):
        prep = Prep(hidden=x + 0.5, encoder=torch.zeros(1), step=float(step))
        features.append(plain._run_blocks(prep, prep.hidden, prep.encoder)[0])
    weights = core.forecast_weights([0, 1, 2, 3, 4], 5, backend.params)
    prep_5 = Prep(hidden=x + 0.5, encoder=torch.zeros(1), step=5.0)
    expected = plain._finalize(core.eager_forecast(features, weights), prep_5)
    torch.testing.assert_close(outputs[5][0], expected)


def test_the_history_is_capped_at_the_slots_of_the_graph(graph_calls):
    # 18 real steps in 50, the last at step 45
    _, model = _enabled({"spectrum_params": {"flex_window": 0.25}})
    for step in range(49):  # one step short of the request: the last step releases the history
        _call(model, step)
    stepper = model._hook_registry.get_hook("spectrum").state_manager.get_state()
    assert sum(stepper.decisions) == 18
    assert len(stepper.features) == hy.FORECAST_SLOTS
    assert {count for _, count in graph_calls} == {hy.FORECAST_SLOTS}


def test_the_history_is_released_after_the_last_step(graph_calls):
    """It would otherwise stay on the device until the next request, through this one's decode."""
    _, model = _enabled()
    for step in range(49):
        _call(model, step)
    stepper = model._hook_registry.get_hook("spectrum").state_manager.get_state()
    assert len(stepper.features) == 14
    _call(model, 49)
    assert stepper.features == []


def test_under_lite_each_forecast_is_followed_by_one_wait(graph_calls, monkeypatch):
    waited = []
    monkeypatch.setattr(hy, "_lite_on_device", lambda tensor: True)
    monkeypatch.setattr(hy, "await_on_host", waited.append)
    _, model = _enabled()
    for step in range(50):
        _call(model, step)
    assert len(waited) == 36


def test_the_wait_is_for_a_lite_launch_on_a_device(monkeypatch):
    for lite in (True, False):
        monkeypatch.setattr(hy, "is_lite_runtime", lambda lite=lite: lite)
        assert hy._lite_on_device(torch.empty(1, device="meta")) is lite  # not on the CPU
        assert hy._lite_on_device(torch.empty(1)) is False


def test_off_lite_a_forecast_does_not_wait(graph_calls, monkeypatch):
    waited = []
    monkeypatch.setattr(hy, "await_on_host", waited.append)
    _, model = _enabled()
    for step in range(8):
        _call(model, step)
    assert waited == []


def test_a_second_request_starts_clean(graph_calls):
    backend, model = _enabled()
    for step in range(23):
        _call(model, step)
    backend.refresh(SimpleNamespace(transformer=model), 50)
    model.calls = {"prologue": 0, "blocks": 0, "finalize": 0}
    for step in range(50):
        _call(model, step)
    assert model.calls["blocks"] == 14


def test_the_weights_of_every_forecast_go_to_the_device_on_the_first_step(graph_calls, uploads):
    """A host-to-device copy waits for the work queued on the device, so none is left for later."""
    backend, model = _enabled()
    _call(model, 0)
    assert len(uploads) == 36  # the 36 forecasts of a default 50-step request
    assert graph_calls == []  # before the first of them is launched
    held = set(map(id, uploads._tensors.values()))
    for step in range(1, 50):
        _call(model, step)
    assert len(uploads) == 36
    assert {id(tensor) for tensor in uploads._tensors.values()} == held
    backend.refresh(SimpleNamespace(transformer=model), 50)
    for step in range(50):  # the next request with this schedule finds them there
        _call(model, step)
    assert {id(tensor) for tensor in uploads._tensors.values()} == held


def test_in_debug_mode_the_weights_of_the_shadow_forecasts_are_uploaded_with_the_rest(
    graph_calls, uploads, monkeypatch
):
    monkeypatch.setattr(hy, "_error_graph", lambda: core.relative_l2_ratio)
    monkeypatch.setenv("VLLM_OMNI_NEURON_SPECTRUM_DEBUG", "1")
    _, model = _enabled()
    _call(model, 0)
    assert len(uploads) == 36 + 9  # the forecasts, and one on each real step after warm-up
    for step in range(1, 50):
        _call(model, step)
    assert len(uploads) == 36 + 9


# ----------------------------------------------------------------------------- the Lite check


def _module_with_hooks(**hooks):
    return SimpleNamespace(_hook_registry=SimpleNamespace(_hooks=hooks))


def test_a_module_without_hooks_passes_the_lite_check():
    dit.require_lite_safe_hooks(SimpleNamespace())
    dit.require_lite_safe_hooks(_module_with_hooks())


def test_a_hook_that_declares_lite_safe_passes():
    adapter = spectrum_neuron.NEURON_SPECTRUM_ADAPTERS[hy.TRANSFORMER_CLS_NAME]
    spectrum_hook = spectrum_neuron.NeuronSpectrumHook(core.SpectrumParams(), adapter)
    dit.require_lite_safe_hooks(_module_with_hooks(spectrum=spectrum_hook))


def test_a_hook_that_does_not_declare_it_is_refused_by_name():
    with pytest.raises(NotImplementedError, match=r"\['other'\]"):
        dit.require_lite_safe_hooks(_module_with_hooks(other=ModelHook()))


def test_the_generic_spectrum_hook_is_refused_under_lite():
    adapter = generic.SpectrumAdapter(build_context=hy.build_context)
    with pytest.raises(NotImplementedError, match="spectrum"):
        dit.require_lite_safe_hooks(
            _module_with_hooks(spectrum=generic.SpectrumHook(core.SpectrumParams(), adapter))
        )


def test_upstreams_teacache_hook_is_swapped_for_the_compiled_one_and_passes():
    teacache_hook = TeaCacheHook.__new__(TeaCacheHook)  # the check reads the class only
    module = _module_with_hooks(teacache=teacache_hook)
    dit.require_lite_safe_hooks(module)
    assert type(teacache_hook) is LiteTeaCacheHook and LiteTeaCacheHook.lite_safe is True


def test_apply_compiler_runs_the_check_first_under_lite(monkeypatch):
    """Wiring: with an unsafe hook, ``apply_compiler`` raises before it touches anything else."""
    monkeypatch.setattr(dit, "is_lite_runtime", lambda: True)
    stub = _module_with_hooks(other=ModelHook())
    with pytest.raises(NotImplementedError, match="lite_safe"):
        dit.HunyuanVideo15Transformer3DModel.apply_compiler(stub)


# ----------------------------------------------------------------------------- example configs


def test_the_example_configs_with_spectrum_are_the_documented_ones():
    assert sorted(path.name for path in EXAMPLES.glob("*spectrum*.yaml")) == [
        "hunyuan_stage_tp4cp16_121f_spectrum.yaml",
        "hunyuan_stage_tp4cp16_spectrum_smoke.yaml",
        "hunyuan_stage_tp4cp8cfg2_121f_spectrum_480p.yaml",
        "hunyuan_stage_tp4cp8cfg2_121f_spectrum_720p.yaml",
    ]


@pytest.mark.parametrize(
    "name",
    [
        "hunyuan_stage_tp4cp16_121f_spectrum.yaml",
        "hunyuan_stage_tp4cp8cfg2_121f_spectrum_480p.yaml",
        "hunyuan_stage_tp4cp8cfg2_121f_spectrum_720p.yaml",
    ],
)
def test_the_full_configs_run_the_blocks_on_the_default_schedule(name, spectrum_stage_config):
    params, steps = spectrum_stage_config(EXAMPLES / name)
    assert (steps, core.planned_real_steps(params, steps)) == (50, DEFAULT_REAL_STEPS)
    assert params.w == 1.0  # SGLang's forecast; only the MiniMax-H3 and Wan2.2 T2V configs blend


def test_the_smoke_config_forecasts_within_a_few_steps(spectrum_stage_config):
    params, steps = spectrum_stage_config(EXAMPLES / "hunyuan_stage_tp4cp16_spectrum_smoke.yaml")
    assert (steps, core.planned_real_steps(params, steps)) == (8, [0, 1, 2, 4, 6])  # its header
    assert params.w == 1.0
