# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the generic Spectrum hook and backend, with a stub transformer. CPU only.

Needs vLLM-Omni for its hook framework, and nothing from Neuron. The subpackage is loaded by path
under a private name, the way the GPU reference adapter loads it.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("vllm_omni.diffusion.hooks")
from vllm_omni.diffusion.data import DiffusionCacheConfig  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
PACKAGE = REPO / "vllm_omni_neuron" / "diffusion" / "cache" / "spectrum"
NAME = "spectrum_generic_under_test"
DEFAULT_REAL_STEPS = [0, 1, 2, 3, 4, 6, 8, 11, 15, 20, 25, 31, 38, 46]


def _load_package():
    if NAME not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            NAME, PACKAGE / "__init__.py", submodule_search_locations=[str(PACKAGE)]
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[NAME] = module
        spec.loader.exec_module(module)
    return sys.modules[NAME], importlib.import_module(f"{NAME}.hook")


core, hook = _load_package()


class StubTransformer(torch.nn.Module):
    """Blocks and an output head that can be called apart, like the Neuron transformer's methods."""

    def __init__(self):
        super().__init__()
        self.block_calls = 0
        self.head_calls = 0

    def run_blocks(self, x: torch.Tensor, step: int) -> torch.Tensor:
        self.block_calls += 1
        return x * (1.0 + 0.01 * step) + 0.1 * step

    def head(self, feature: torch.Tensor) -> torch.Tensor:
        self.head_calls += 1
        return feature * 2.0 + 1.0

    def forward(self, x: torch.Tensor, step: int) -> torch.Tensor:
        return self.head(self.run_blocks(x, step))


class OtherTransformer(StubTransformer):
    pass


def _build_context(module, x, step):
    return hook.SpectrumContext(
        run_blocks=lambda: module.run_blocks(x, step),
        finalize=module.head,
    )


def _backend(config=None, adapter=None, env=None, monkeypatch=None):
    if env is not None:
        monkeypatch.setenv("VLLM_OMNI_SPECTRUM_DEBUG", env)

    class Backend(hook.SpectrumBackend):
        adapters = {
            "StubTransformer": adapter or hook.SpectrumAdapter(build_context=_build_context)
        }

    return Backend(DiffusionCacheConfig.from_dict(config or {}))


def _enabled(config=None, **kwargs):
    backend = _backend(config, **kwargs)
    pipeline = SimpleNamespace(transformer=StubTransformer())
    backend.enable(pipeline)
    return backend, pipeline


def _run_request(backend, pipeline, num_steps=50, branches=(None,), stop_after=None):
    """Refresh for ``num_steps`` and run them all, or only the first ``stop_after`` of them."""
    backend.refresh(pipeline, num_steps)
    x = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    outputs = []
    for step in range(num_steps if stop_after is None else stop_after):
        for branch in branches:
            pipeline.transformer.cfg_branch = branch
            outputs.append(pipeline.transformer(x, step))
    pipeline.transformer.cfg_branch = None
    return x, outputs


# ----------------------------------------------------------------------------- backend


def test_backend_reads_the_parameters_under_spectrum_params():
    backend = _backend(
        {
            "spectrum_params": {"warmup_steps": 3, "window_size": 3},
            "rel_l1_thresh": 0.2,  # another backend's key
            "some_other_key": 1,  # a key that vLLM-Omni does not know either
        }
    )
    assert backend.params == core.SpectrumParams(warmup_steps=3, window_size=3.0)


@pytest.mark.parametrize("config", [{}, {"spectrum_params": {}}, {"spectrum_params": None}])
def test_without_parameters_the_backend_takes_the_defaults(config):
    """YAML reads a key with nothing under it as ``None``."""
    assert _backend(config).params == core.SpectrumParams()


@pytest.mark.parametrize("value", [0, False, "w=0.5", ["w", 0.5]])
def test_spectrum_params_has_to_be_a_mapping(value):
    with pytest.raises(ValueError, match="spectrum_params must be a mapping"):
        _backend({"spectrum_params": value})


def test_backend_rejects_a_misspelt_parameter():
    with pytest.raises(ValueError, match="Unknown Spectrum parameters.*'warmup'"):
        _backend({"spectrum_params": {"warmup": 3}})


@pytest.mark.parametrize("key", ["spectrum_param", "spectrum_w", "enable_spectrum"])
def test_backend_rejects_a_spectrum_key_that_it_does_not_read(key):
    """A misspelt key, a parameter next to ``spectrum_params`` and SGLang's switch: each would do
    nothing, and nothing would say so."""
    message = rf"Unknown Spectrum keys.*'{key}'.*Valid keys: spectrum_params\. .*warmup_steps"
    with pytest.raises(ValueError, match=message):
        _backend({key: 1, "spectrum_params": {"m": 3}})


def test_a_subclass_can_have_keys_of_its_own():
    class Backend(hook.SpectrumBackend):
        own_keys = ("spectrum_mine",)

    config = {"spectrum_mine": 1, "spectrum_params": {"m": 3}}
    assert Backend(config).params == core.SpectrumParams(m=3)
    with pytest.raises(ValueError, match="spectrum_mine"):
        hook.SpectrumBackend(config)
    # A key that nobody reads is still an error, which then names the subclass's key as well.
    with pytest.raises(ValueError, match="yours.*Valid keys: spectrum_params, spectrum_mine"):
        Backend({"spectrum_yours": 1})


def test_backend_accepts_a_plain_mapping():
    class Backend(hook.SpectrumBackend):
        adapters = {}

    assert Backend({"spectrum_params": {"m": 3}}).params.m == 3


def test_enable_refuses_a_transformer_without_an_adapter():
    backend = _backend()
    with pytest.raises(NotImplementedError, match="OtherTransformer"):
        backend.enable(SimpleNamespace(transformer=OtherTransformer()))
    with pytest.raises(NotImplementedError, match="no transformer"):
        backend.enable(SimpleNamespace())
    assert not backend.is_enabled()


def test_enable_installs_once_and_registers_the_hook():
    installed = []
    adapter = hook.SpectrumAdapter(build_context=_build_context, install=installed.append)
    backend, pipeline = _enabled(adapter=adapter)
    assert backend.is_enabled()
    assert installed == [pipeline.transformer]
    registered = pipeline.transformer._hook_registry.get_hook("spectrum")
    assert isinstance(registered, hook.SpectrumHook)


def test_refresh_before_enable_is_a_no_op():
    _backend().refresh(SimpleNamespace(transformer=StubTransformer()), 50)


# ----------------------------------------------------------------------------- one request


def test_blocks_run_on_real_steps_and_the_head_on_every_step():
    backend, pipeline = _enabled()
    _run_request(backend, pipeline)
    assert pipeline.transformer.block_calls == 14
    assert pipeline.transformer.head_calls == 50


def test_real_steps_return_what_the_unhooked_model_returns():
    backend, pipeline = _enabled()
    x, outputs = _run_request(backend, pipeline)
    plain = StubTransformer()
    for step in DEFAULT_REAL_STEPS:
        assert torch.equal(outputs[step], plain(x, step))


def test_forecast_steps_return_the_head_of_the_weighted_sum():
    backend, pipeline = _enabled()
    x, outputs = _run_request(backend, pipeline, num_steps=8)  # steps 5 and 7 are forecasts
    plain = StubTransformer()
    for target, real in ((5, [0, 1, 2, 3, 4]), (7, [0, 1, 2, 3, 4, 6])):
        features = [plain.run_blocks(x, step) for step in real]
        weights = core.forecast_weights(real, target, backend.params)
        expected = plain.head(core.eager_forecast(features, weights))
        torch.testing.assert_close(outputs[target], expected)


def test_with_warmup_covering_the_run_the_hook_is_transparent():
    backend, pipeline = _enabled({"spectrum_params": {"warmup_steps": 50}})
    x, outputs = _run_request(backend, pipeline)
    plain = StubTransformer()
    assert pipeline.transformer.block_calls == 50
    assert all(torch.equal(out, plain(x, step)) for step, out in enumerate(outputs))


def test_a_second_request_starts_from_a_clean_state():
    backend, pipeline = _enabled()
    _run_request(backend, pipeline, num_steps=23)  # a request that stops early
    pipeline.transformer.block_calls = 0
    _run_request(backend, pipeline)
    assert pipeline.transformer.block_calls == 14


def test_a_call_without_a_refresh_is_an_error():
    """vLLM-Omni refreshes a backend only when it knows the request's step count."""
    _, pipeline = _enabled()
    with pytest.raises(RuntimeError, match="num_inference_steps"):
        pipeline.transformer(torch.zeros(1), 0)


def test_a_call_past_the_last_step_without_a_refresh_is_an_error():
    backend, pipeline = _enabled()
    x, _ = _run_request(backend, pipeline)
    with pytest.raises(RuntimeError, match="not refreshed"):
        pipeline.transformer(x, 50)
    _run_request(backend, pipeline)  # a refresh makes it usable again


def _refresh_like_the_runner(backend, pipeline, num_inference_steps):
    """vLLM-Omni's own method, for a request that gives this number of steps, or ``None``."""
    from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    params = OmniDiffusionSamplingParams(num_inference_steps=num_inference_steps)
    DiffusionModelRunner._refresh_cache_for_requests(
        SimpleNamespace(cache_backend=backend, pipeline=pipeline),
        [SimpleNamespace(sampling_params=params)],
        od_config=SimpleNamespace(cache_backend="spectrum"),
    )


def test_a_request_without_a_step_count_runs_the_models_default():
    """The image endpoint passes such a request on without the stage config's defaults."""
    adapter = hook.SpectrumAdapter(build_context=_build_context, default_steps=50)
    backend, pipeline = _enabled(adapter=adapter)
    registered = pipeline.transformer._hook_registry.get_hook("spectrum")
    x = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    for given, steps in ((None, 50), (20, 20), (None, 50)):
        _refresh_like_the_runner(backend, pipeline, given)
        for step in range(steps):
            pipeline.transformer(x, step)
        assert registered.summaries["positive"]["steps"] == steps


def test_the_default_step_count_is_set_only_where_there_is_none():
    adapter = hook.SpectrumAdapter(build_context=_build_context, default_steps=50)
    pipeline = SimpleNamespace(transformer=StubTransformer(), default_num_inference_steps=12)
    _backend(adapter=adapter).enable(pipeline)
    assert pipeline.default_num_inference_steps == 12  # the pipeline's own
    _, pipeline = _enabled()  # an adapter that names none
    assert not hasattr(pipeline, "default_num_inference_steps")


def test_the_last_step_releases_the_stored_features():
    """vLLM-Omni resets a hook when the next request starts; the features must not wait for that."""
    backend, pipeline = _enabled()
    registered = pipeline.transformer._hook_registry.get_hook("spectrum")
    x, _ = _run_request(backend, pipeline, stop_after=49)
    stepper = registered.state_manager.get_state()
    assert len(stepper.features) == 14  # kept while the request runs
    pipeline.transformer(x, 49)
    assert stepper.features == [] and stepper.real_steps == []
    assert registered.summaries["positive"]["real_steps"] == DEFAULT_REAL_STEPS


def test_each_cfg_branch_releases_after_its_own_last_step():
    backend, pipeline = _enabled()
    registered = pipeline.transformer._hook_registry.get_hook("spectrum")
    x, _ = _run_request(backend, pipeline, branches=("positive", "negative"), stop_after=49)
    states = registered.state_manager._states
    pipeline.transformer.cfg_branch = "positive"
    pipeline.transformer(x, 49)
    assert states["spectrum_positive"].features == []
    assert len(states["spectrum_negative"].features) == 14
    pipeline.transformer.cfg_branch = "negative"
    pipeline.transformer(x, 49)
    assert states["spectrum_negative"].features == []


# ----------------------------------------------------------------------------- the step index


def _indexed_context(module, x, step):
    """An adapter whose model is called with the step index, like the FLUX DiT."""
    return hook.SpectrumContext(
        run_blocks=lambda: module.run_blocks(x, step), finalize=module.head, step_index=step
    )


def test_a_step_index_from_the_adapter_is_the_steppers_time_axis():
    adapter = hook.SpectrumAdapter(build_context=_indexed_context)
    backend, pipeline = _enabled(adapter=adapter)
    backend.refresh(pipeline, 50)
    x = torch.zeros(2, 3)
    for step in range(8):
        pipeline.transformer(x, step)
    stepper = pipeline.transformer._hook_registry.get_hook("spectrum").state_manager.get_state()
    assert stepper.steps == list(range(8)) and stepper.real_steps == [0, 1, 2, 3, 4, 6]


def test_a_step_index_that_starts_over_restarts_the_schedule_without_a_refresh():
    """Several outputs for one prompt: the pipeline runs its loop again in the same request."""
    adapter = hook.SpectrumAdapter(build_context=_indexed_context)
    backend, pipeline = _enabled(adapter=adapter)
    x, first = _run_request(backend, pipeline)
    registered = pipeline.transformer._hook_registry.get_hook("spectrum")
    assert registered.summaries["positive"]["real_steps"] == DEFAULT_REAL_STEPS
    second = [pipeline.transformer(x, step) for step in range(50)]  # no refresh in between
    assert pipeline.transformer.block_calls == 2 * 14
    assert all(torch.equal(a, b) for a, b in zip(first, second, strict=True))
    assert registered.summaries["positive"]["real_steps"] == DEFAULT_REAL_STEPS
    # The shortest run starts over too: three outputs of one step each.
    backend.refresh(pipeline, 1)
    assert all(torch.equal(pipeline.transformer(x, 0), first[0]) for _ in range(3))


def test_the_step_a_pipeline_publishes_is_used_when_the_adapter_gives_none(monkeypatch):
    current = {"step": None}
    monkeypatch.setattr(hook, "published_step_index", lambda: current["step"])
    backend, pipeline = _enabled()
    backend.refresh(pipeline, 50)
    x = torch.zeros(2, 3)
    for step in range(30, 38):  # a hook that only sees the later steps of the request
        current["step"] = step
        pipeline.transformer(x, step)
    stepper = pipeline.transformer._hook_registry.get_hook("spectrum").state_manager.get_state()
    assert stepper.steps == list(range(30, 38)) and stepper.real_steps == [30, 31, 32, 33, 34, 36]


def test_the_published_step_is_none_without_a_forward_context(monkeypatch):
    assert hook.published_step_index() is None
    assert hook.published_total_steps() is None
    monkeypatch.setattr(hook, "is_forward_context_available", None)  # vLLM-Omni has no such module
    assert hook.published_step_index() is None
    assert hook.published_total_steps() is None


def test_the_step_and_the_step_count_are_read_from_the_forward_context():
    from vllm_omni.diffusion import forward_context as context

    with context.set_forward_context():
        assert (hook.published_step_index(), hook.published_total_steps()) == (None, None)
        context.set_forward_context_denoise_step_idx(3)
        context.set_forward_context_denoise_total_steps(49)
        assert (hook.published_step_index(), hook.published_total_steps()) == (3, 49)
    assert (hook.published_step_index(), hook.published_total_steps()) == (None, None)


def test_the_step_count_a_pipeline_publishes_ends_the_run(monkeypatch):
    """MiniMax-H3's loop runs one step fewer than the request's ``num_inference_steps``."""
    monkeypatch.setattr(hook, "published_total_steps", lambda: 49)
    backend, pipeline = _enabled()
    registered = pipeline.transformer._hook_registry.get_hook("spectrum")
    x, _ = _run_request(backend, pipeline, stop_after=48)  # refreshed with 50
    stepper = registered.state_manager.get_state()
    assert registered.summaries == {} and len(stepper.features) == 14
    pipeline.transformer(x, 48)
    assert registered.summaries["positive"]["steps"] == 49
    assert registered.summaries["positive"]["real_steps"] == DEFAULT_REAL_STEPS
    assert stepper.features == []
    with pytest.raises(RuntimeError, match="not refreshed"):
        pipeline.transformer(x, 49)


def test_without_a_published_step_count_the_refreshed_one_ends_the_run(monkeypatch):
    monkeypatch.setattr(hook, "published_total_steps", lambda: None)
    backend, pipeline = _enabled()
    registered = pipeline.transformer._hook_registry.get_hook("spectrum")
    x, _ = _run_request(backend, pipeline, stop_after=49)
    assert registered.summaries == {}
    pipeline.transformer(x, 49)
    assert registered.summaries["positive"]["steps"] == 50


# ----------------------------------------------------------------------------- two experts


def _two_experts(config=None, adapter=None):
    backend = _backend(config, adapter=adapter)
    pipeline = SimpleNamespace(transformer=StubTransformer(), transformer_2=StubTransformer())
    backend.enable(pipeline)
    return backend, pipeline


def _registered(module):
    return module._hook_registry.get_hook("spectrum")


def test_a_pipeline_with_two_transformers_gets_a_hook_on_each():
    backend, pipeline = _two_experts()
    first, second = _registered(pipeline.transformer), _registered(pipeline.transformer_2)
    assert first is not second and first.group is second.group
    assert (first.label, second.label) == ("transformer", "transformer_2")
    assert first.group.hooks == [first, second]
    backend.refresh(pipeline, 50)
    assert first.num_inference_steps == second.num_inference_steps == 50


def test_a_pipeline_with_one_transformer_has_no_label():
    _, pipeline = _enabled()
    assert _registered(pipeline.transformer).label is None


def test_a_missing_second_transformer_is_left_out():
    backend = _backend()
    pipeline = SimpleNamespace(transformer=StubTransformer(), transformer_2=None)
    backend.enable(pipeline)
    backend.refresh(pipeline, 50)
    assert _registered(pipeline.transformer).label is None


def test_the_second_expert_warms_up_again_on_the_requests_time_axis():
    """Wan2.2: the high-noise expert runs the first steps, the low-noise one the rest."""
    backend, pipeline = _two_experts()
    backend.refresh(pipeline, 50)
    x = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    boundary = 20
    for step in range(50):
        (pipeline.transformer if step < boundary else pipeline.transformer_2)(x, step)
    first, second = _registered(pipeline.transformer), _registered(pipeline.transformer_2)
    assert first.summaries["positive"]["real_steps"] == [s for s in DEFAULT_REAL_STEPS if s < 20]
    # 30 calls with the default schedule are real on calls 0-4, 6, 8, 11, 15, 20 and 25.
    assert second.summaries["positive"]["real_steps"] == [
        20, 21, 22, 23, 24, 26, 28, 31, 35, 40, 45,
    ]  # fmt: skip
    assert second.summaries["positive"]["steps"] == 30
    assert pipeline.transformer.block_calls == 9 and pipeline.transformer_2.block_calls == 11


def _run_experts(announced=None, runs=1, prepares=True):
    """Two experts that change on step 20 of 50. Returns the outputs and, for all the weights that
    were prepared, the step it happened on. ``announced``: the step they are said to change on.
    ``prepares``: whether their adapter has a ``prepare``."""
    prepared_at = []

    def build_context(module, x, step):
        def prepare(weights):
            prepared_at.append(step)
            return weights

        return _build_context(module, x, step)._replace(prepare=prepare if prepares else None)

    backend, pipeline = _two_experts(adapter=hook.SpectrumAdapter(build_context=build_context))
    backend.refresh(pipeline, 50)
    experts = (pipeline.transformer, pipeline.transformer_2)
    x = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    outputs = []
    for _ in range(runs):
        if announced is not None:
            hook.announce_steps(experts, (range(announced), range(announced, 50)))
        outputs += [experts[step >= 20](x, step) for step in range(50)]
    return outputs, prepared_at


def test_the_first_step_prepares_for_every_expert_whose_steps_are_announced():
    expected, prepared_at = _run_experts()
    # Unannounced: the first expert plans to the last step, the second when it takes over.
    assert prepared_at == [0] * 36 + [20] * 19
    outputs, prepared_at = _run_experts(announced=20)
    assert prepared_at == [0] * (11 + 19)  # the forecasts the two of them make, and no others
    assert all(torch.equal(a, b) for a, b in zip(outputs, expected, strict=True))


def test_experts_that_change_on_another_step_than_announced_get_the_right_weights():
    expected, _ = _run_experts()
    outputs, prepared_at = _run_experts(announced=25)
    assert max(prepared_at) > 25  # the plan does not fit the run, which prepares its own
    assert all(torch.equal(a, b) for a, b in zip(outputs, expected, strict=True))


def test_announced_steps_change_nothing_for_an_adapter_without_prepare():
    expected, _ = _run_experts()
    outputs, _ = _run_experts(announced=20, prepares=False)
    assert all(torch.equal(a, b) for a, b in zip(outputs, expected, strict=True))


def test_another_output_of_the_request_prepares_on_its_first_step_too(monkeypatch):
    published = iter([*range(50), *range(50)])
    monkeypatch.setattr(hook, "published_step_index", lambda: next(published))
    _, prepared_at = _run_experts(announced=20, runs=2)
    assert prepared_at == [0] * 60


def test_announced_steps_last_for_one_request():
    backend, pipeline = _two_experts()
    experts = (pipeline.transformer, pipeline.transformer_2)
    hook.announce_steps((*experts, StubTransformer()), [range(1)] * 3)  # the last one has no hook
    assert [_registered(expert).steps for expert in experts] == [range(1)] * 2
    backend.refresh(pipeline, 50)
    assert [_registered(expert).steps for expert in experts] == [None] * 2


def test_the_first_expert_releases_its_history_when_the_second_takes_over():
    backend, pipeline = _two_experts()
    backend.refresh(pipeline, 50)
    x = torch.zeros(2, 3)
    for step in range(20):
        pipeline.transformer(x, step)
    first = _registered(pipeline.transformer)
    stepper = first.state_manager.get_state()
    assert len(stepper.features) == 9 and first.summaries == {}
    pipeline.transformer_2(x, 20)
    assert stepper.features == [] and first.summaries["positive"]["steps"] == 20


def test_an_expert_that_is_called_again_after_it_finished_is_an_error():
    backend, pipeline = _two_experts()
    backend.refresh(pipeline, 50)
    x = torch.zeros(2, 3)
    for step in range(20):
        pipeline.transformer(x, step)
    pipeline.transformer_2(x, 20)
    with pytest.raises(RuntimeError, match="not refreshed"):
        pipeline.transformer(x, 21)


def test_a_call_past_the_last_step_on_the_other_expert_is_an_error():
    backend, pipeline = _two_experts()
    backend.refresh(pipeline, 8)
    x = torch.zeros(2, 3)
    for step in range(8):
        pipeline.transformer(x, step)
    with pytest.raises(RuntimeError, match="not refreshed"):
        pipeline.transformer_2(x, 8)


def test_a_branch_of_the_request_before_is_not_reported_again():
    """A request with CFG, then one without: the second has no negative branch."""
    backend, pipeline = _two_experts()
    x = torch.zeros(2, 3)
    for branches in (("positive", "negative"), ("positive",)):
        backend.refresh(pipeline, 20)
        for step in range(20):
            model = pipeline.transformer if step < 8 else pipeline.transformer_2
            for model.cfg_branch in branches:
                model(x, step)
        for model in (pipeline.transformer, pipeline.transformer_2):
            assert tuple(_registered(model).summaries) == branches


def test_a_refresh_resets_both_experts():
    backend, pipeline = _two_experts()
    for _request in range(2):
        backend.refresh(pipeline, 50)
        x = torch.zeros(2, 3)
        for step in range(50):
            (pipeline.transformer if step < 20 else pipeline.transformer_2)(x, step)
    assert pipeline.transformer.block_calls == 2 * 9
    assert pipeline.transformer_2.block_calls == 2 * 11


def test_the_summary_line_names_the_expert(monkeypatch):
    lines = []
    monkeypatch.setattr(hook.logger, "info", lambda message, *args: lines.append(message % args))
    backend, pipeline = _two_experts()
    backend.refresh(pipeline, 50)
    x = torch.zeros(2, 3)
    for step in range(50):
        (pipeline.transformer if step < 20 else pipeline.transformer_2)(x, step)
    summaries = [line for line in lines if line.startswith("Spectrum[positive]")]
    assert len(summaries) == 2
    assert summaries[0].startswith("Spectrum[positive] on transformer: 20 steps")
    assert summaries[1].startswith("Spectrum[positive] on transformer_2: 30 steps")


def test_each_expert_reports_once_per_output_of_a_request(monkeypatch):
    """Two outputs for one prompt: the loop runs twice, without a refresh in between."""
    lines = []
    monkeypatch.setattr(hook.logger, "info", lambda message, *args: lines.append(message % args))
    adapter = hook.SpectrumAdapter(build_context=_indexed_context)
    backend, pipeline = _two_experts(adapter=adapter)
    backend.refresh(pipeline, 20)
    x = torch.zeros(2, 3)
    for step in [*range(20), *range(20)]:
        (pipeline.transformer if step < 8 else pipeline.transformer_2)(x, step)
    summaries = [line.split(":")[0] for line in lines if line.startswith("Spectrum[positive]")]
    assert summaries == 2 * [
        "Spectrum[positive] on transformer",
        "Spectrum[positive] on transformer_2",
    ]


# ----------------------------------------------------------------------------- branch keys


def _keyed_context(module, x, step, key):
    return hook.SpectrumContext(
        run_blocks=lambda: module.run_blocks(x, step), finalize=module.head, branch_key=key
    )


def test_an_adapters_branch_key_names_the_branches_in_the_order_they_appear():
    """The second expert of Wan2.2 carries no stamp; its adapter keys the branches itself."""
    adapter = hook.SpectrumAdapter(build_context=_keyed_context)
    backend, pipeline = _two_experts(adapter=adapter)
    backend.refresh(pipeline, 50)
    x = torch.zeros(2, 3)
    keys = (("prompt",), ("negative prompt",))
    for step in range(50):
        model = pipeline.transformer if step < 20 else pipeline.transformer_2
        for key in keys:
            model(x, step, key)
    for model in (pipeline.transformer, pipeline.transformer_2):
        assert sorted(_registered(model).summaries) == ["negative", "positive"]
    assert _registered(pipeline.transformer).group.branch_names == {
        keys[0]: "positive",
        keys[1]: "negative",
    }
    assert (
        pipeline.transformer.block_calls == 2 * 9 and pipeline.transformer_2.block_calls == 2 * 11
    )


def test_a_third_branch_key_gets_a_name_of_its_own():
    adapter = hook.SpectrumAdapter(build_context=_keyed_context)
    backend, pipeline = _enabled(adapter=adapter)
    backend.refresh(pipeline, 50)
    for key in ("prompt", "negative prompt", "image only"):
        pipeline.transformer(torch.zeros(2, 3), 0, key)
    assert list(_registered(pipeline.transformer).state_manager._states) == [
        "spectrum_positive",
        "spectrum_negative",
        "spectrum_branch2",
    ]


def _cfg_ranks(monkeypatch, world_size: int, rank: int = 0) -> None:
    monkeypatch.setattr(hook, "is_cfg_group_initialized", lambda: True)
    monkeypatch.setattr(hook, "get_classifier_free_guidance_world_size", lambda: world_size)
    monkeypatch.setattr(hook, "get_classifier_free_guidance_rank", lambda: rank)


@pytest.mark.parametrize(("rank", "branch"), [(0, "positive"), (1, "negative")])
def test_under_cfg_parallel_a_branch_key_takes_the_name_of_the_ranks_branch(
    rank, branch, monkeypatch
):
    _cfg_ranks(monkeypatch, 2, rank)
    adapter = hook.SpectrumAdapter(build_context=_keyed_context)
    backend, pipeline = _enabled(adapter=adapter)
    backend.refresh(pipeline, 50)
    pipeline.transformer(torch.zeros(2, 3), 0, "the only context this rank sees")
    registered = _registered(pipeline.transformer)
    assert list(registered.state_manager._states) == [f"spectrum_{branch}"]


# ----------------------------------------------------------------------------- CFG branches


def test_stamped_cfg_branches_keep_separate_state():
    backend, pipeline = _enabled()
    _run_request(backend, pipeline, branches=("positive", "negative"))
    registered = pipeline.transformer._hook_registry.get_hook("spectrum")
    states = registered.state_manager._states
    assert sorted(states) == ["spectrum_negative", "spectrum_positive"]
    assert sorted(registered.summaries) == ["negative", "positive"]
    assert all(s["real_steps"] == DEFAULT_REAL_STEPS for s in registered.summaries.values())
    assert pipeline.transformer.block_calls == 2 * 14


def test_without_a_stamp_and_without_true_cfg_there_is_one_branch():
    backend, pipeline = _enabled()
    _run_request(backend, pipeline)
    registered = pipeline.transformer._hook_registry.get_hook("spectrum")
    assert list(registered.state_manager._states) == ["spectrum_positive"]


@pytest.mark.parametrize("groups", [False, True])
def test_without_a_stamp_sequential_cfg_calls_alternate(groups, monkeypatch):
    """Positive first. The parallel groups may exist, as they do on Neuron: CFG is then one rank."""
    if groups:
        _cfg_ranks(monkeypatch, 1)
    backend, pipeline = _enabled()
    pipeline.transformer.do_true_cfg = True
    x, _ = _run_request(backend, pipeline, branches=(None, None))  # two unstamped calls per step
    registered = pipeline.transformer._hook_registry.get_hook("spectrum")
    states = registered.state_manager._states
    assert list(states) == ["spectrum_positive", "spectrum_negative"]
    assert all(state.calls == 50 for state in states.values())
    # A request that broke off between the two calls of a step does not turn the order around.
    backend.refresh(pipeline, 50)
    pipeline.transformer(x, 0)
    _run_request(backend, pipeline, branches=(None, None))
    assert list(registered.summaries) == ["positive", "negative"]


@pytest.mark.parametrize(("rank", "branch"), [(0, "positive"), (1, "negative")])
def test_without_a_stamp_the_cfg_rank_names_the_branch_under_cfg_parallel(
    rank, branch, monkeypatch
):
    _cfg_ranks(monkeypatch, 2, rank)
    backend, pipeline = _enabled()
    pipeline.transformer.do_true_cfg = True
    _run_request(backend, pipeline)
    assert list(_registered(pipeline.transformer).summaries) == [branch]


def test_an_invalid_stamp_is_an_error():
    backend, pipeline = _enabled()
    backend.refresh(pipeline, 50)
    pipeline.transformer.cfg_branch = "both"
    with pytest.raises(ValueError, match="cfg_branch"):
        pipeline.transformer(torch.zeros(1), 0)


# ----------------------------------------------------------------------------- adapter options


def test_the_adapters_forecast_replaces_the_eager_one():
    calls = []

    def forecast(features, weights):
        calls.append((len(features), np.asarray(weights).shape))
        return core.eager_forecast(features, weights)

    adapter = hook.SpectrumAdapter(build_context=_build_context, forecast=forecast)
    backend, pipeline = _enabled(adapter=adapter)
    _run_request(backend, pipeline)
    assert len(calls) == 36 and calls[0] == (5, (5,))


def test_a_contexts_own_forecast_replaces_the_adapters():
    """For a forecast that needs arguments of the call, as MiniMax-H3's does."""
    calls = {"adapter": 0, "context": 0}

    def adapter_forecast(features, weights):
        calls["adapter"] += 1
        return core.eager_forecast(features, weights)

    def build_context(module, x, step):
        def forecast(features, weights):
            calls["context"] += 1
            return core.eager_forecast(features, weights) + step

        return hook.SpectrumContext(
            run_blocks=lambda: module.run_blocks(x, step), finalize=module.head, forecast=forecast
        )

    adapter = hook.SpectrumAdapter(build_context=build_context, forecast=adapter_forecast)
    backend, pipeline = _enabled(adapter=adapter)
    x, outputs = _run_request(backend, pipeline)
    assert calls == {"adapter": 0, "context": 36}
    features = [pipeline.transformer.run_blocks(x, step) for step in range(5)]
    weights = core.forecast_weights(list(range(5)), 5, backend.params)
    expected = pipeline.transformer.head(core.eager_forecast(features, weights) + 5)
    torch.testing.assert_close(outputs[5], expected)


def test_a_contexts_prepare_gets_every_forecast_of_the_request_on_its_first_call():
    """The hook gives the stepper the number of steps, so an adapter can copy the weights of the
    whole request to its device before the first step."""
    prepared_at = []

    def build_context(module, x, step):
        def prepare(weights):
            prepared_at.append(step)
            return ("prepared", np.array(weights))

        def forecast(features, prepared):
            assert prepared[0] == "prepared"
            return core.eager_forecast(features, prepared[1])

        return hook.SpectrumContext(
            run_blocks=lambda: module.run_blocks(x, step),
            finalize=module.head,
            forecast=forecast,
            prepare=prepare,
        )

    _, expected = _run_request(*_enabled())
    backend, pipeline = _enabled(adapter=hook.SpectrumAdapter(build_context=build_context))
    _, outputs = _run_request(backend, pipeline)
    assert prepared_at == [0] * 36
    assert all(torch.equal(a, b) for a, b in zip(outputs, expected, strict=True))


def test_a_contexts_skip_is_the_whole_of_a_forecast_step():
    """For a model that forecasts and runs its output head in one graph: what ``skip`` returns is
    the output, and the hook does not finalize it again."""

    def build_context(module, x, step):
        def skip(features, weights):
            return module.head(core.eager_forecast(features, weights)) + 100.0

        def forecast(features, weights):
            raise AssertionError("skip stands in for the forecast")

        return hook.SpectrumContext(
            run_blocks=lambda: module.run_blocks(x, step),
            finalize=module.head,
            forecast=forecast,
            skip=skip,
        )

    backend, pipeline = _enabled(adapter=hook.SpectrumAdapter(build_context=build_context))
    x, outputs = _run_request(backend, pipeline)
    model = pipeline.transformer
    assert model.block_calls == 14 and model.head_calls == 50  # one head a step, as before
    torch.testing.assert_close(outputs[4], StubTransformer()(x, 4))
    features = [model.run_blocks(x, step) for step in range(5)]
    weights = core.forecast_weights(list(range(5)), 5, backend.params)
    expected = model.head(core.eager_forecast(features, weights)) + 100.0
    torch.testing.assert_close(outputs[5], expected)


def test_the_adapters_error_measure_replaces_the_eager_one(monkeypatch):
    seen = []

    def error_fn(predicted, actual):
        seen.append((predicted.shape, actual.shape))
        return 0.125

    adapter = hook.SpectrumAdapter(build_context=_build_context, error_fn=error_fn)
    backend, pipeline = _enabled(adapter=adapter, env="1", monkeypatch=monkeypatch)
    _run_request(backend, pipeline)
    registered = pipeline.transformer._hook_registry.get_hook("spectrum")
    assert set(registered.summaries["positive"]["shadow_errors"].values()) == {0.125}
    assert len(seen) == 9  # the real steps after warm-up


def test_max_history_of_the_adapter_reaches_the_stepper():
    adapter = hook.SpectrumAdapter(build_context=_build_context, max_history=4)
    backend, pipeline = _enabled(adapter=adapter)
    _run_request(backend, pipeline, stop_after=49)  # the last step would release the history
    registered = pipeline.transformer._hook_registry.get_hook("spectrum")
    assert registered.state_manager.get_state().real_steps == DEFAULT_REAL_STEPS[-4:]


@pytest.mark.parametrize(
    ("value", "expected"),
    [("1", True), ("true", True)] + [(value, False) for value in ("0", "", "false", "No", " off ")],
)
def test_debug_comes_from_the_environment(monkeypatch, value, expected):
    backend, pipeline = _enabled(env=value, monkeypatch=monkeypatch)
    assert backend.debug is expected
    _run_request(backend, pipeline)
    registered = pipeline.transformer._hook_registry.get_hook("spectrum")
    errors = registered.state_manager.get_state().shadow_errors
    assert bool(errors) is expected
    if expected:
        assert sorted(errors) == [s for s in DEFAULT_REAL_STEPS if s >= 5]


def test_the_summary_is_logged_once_per_request_and_branch(monkeypatch):
    lines = []
    monkeypatch.setattr(hook.logger, "info", lambda message, *args: lines.append(message % args))
    backend, pipeline = _enabled()
    _run_request(backend, pipeline)
    summaries = [line for line in lines if line.startswith("Spectrum[positive]")]
    assert len(summaries) == 1
    assert "50 steps, 14 real, 36 forecast" in summaries[0]
    assert str(DEFAULT_REAL_STEPS) in summaries[0]
    assert "history cap 100, 0 forecasts from a capped history" in summaries[0]


def test_the_summary_says_how_many_forecasts_a_history_cap_changed(monkeypatch):
    lines = []
    monkeypatch.setattr(hook.logger, "info", lambda message, *args: lines.append(message % args))
    adapter = hook.SpectrumAdapter(build_context=_build_context, max_history=16)
    # 18 real steps
    backend, pipeline = _enabled({"spectrum_params": {"flex_window": 0.25}}, adapter=adapter)
    _run_request(backend, pipeline)
    registered = pipeline.transformer._hook_registry.get_hook("spectrum")
    assert registered.summaries["positive"]["capped_forecasts"] == 8
    (summary,) = [line for line in lines if line.startswith("Spectrum[positive]")]
    assert "history cap 16, 8 forecasts from a capped history" in summary


def test_a_blend_weight_below_one_reaches_the_forecast():
    backend, pipeline = _enabled({"spectrum_params": {"w": 0.5, "taylor_order": 2}})
    x, outputs = _run_request(backend, pipeline, num_steps=8)  # steps 5 and 7 are forecasts
    plain = StubTransformer()
    real = [0, 1, 2, 3, 4, 6]
    features = [plain.run_blocks(x, step) for step in real]
    weights = core.forecast_weights(real, 7, backend.params)
    assert backend.params.w == 0.5 and not np.allclose(
        weights, core.chebyshev_weights(real, 7, backend.params)
    )
    torch.testing.assert_close(outputs[7], plain.head(core.eager_forecast(features, weights)))


def test_the_summary_of_a_finished_request_is_kept_until_the_next_one_starts():
    backend, pipeline = _enabled()
    registered = pipeline.transformer._hook_registry.get_hook("spectrum")
    _run_request(backend, pipeline, num_steps=23)
    assert registered.summaries["positive"]["real_steps"] == [
        s for s in DEFAULT_REAL_STEPS if s < 23
    ]
    backend.refresh(pipeline, 50)
    assert registered.summaries == {}
