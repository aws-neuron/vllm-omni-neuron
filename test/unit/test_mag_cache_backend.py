# SPDX-License-Identifier: Apache-2.0
"""``cache_backend: mag_cache``: selection in the Neuron model runner, settings, and other backends.

``load_model`` of the real runner runs here. vLLM-Omni is used when it is installed; otherwise
stand-ins take the place of the few parts of its cache package that the plugin touches.
"""

import dataclasses
import importlib
import sys
import types
from unittest import mock

import pytest
import torch
from test_flux_magcache import pipeline_module

RUNNER = "vllm_omni_neuron.diffusion.worker.diffusion_model_runner"
CACHE = "vllm_omni.diffusion.cache"


@dataclasses.dataclass
class _CacheConfig:
    """vLLM-Omni's ``DiffusionCacheConfig``: the MagCache fields, one of TeaCache, and the rest."""

    rel_l1_thresh: float | None = None
    mag_threshold: float = 0.24
    mag_max_skip_steps: int = 5
    mag_retention_ratio: float = 0.1
    mag_ratios: list | None = None
    mag_calibrate: bool = False
    _extra_params: dict = dataclasses.field(default_factory=dict)

    @classmethod
    def from_dict(cls, data):
        names = {field.name for field in dataclasses.fields(cls)}
        known = {key: value for key, value in data.items() if key in names}
        extra = {key: value for key, value in data.items() if key not in names}
        return cls(**known, _extra_params=extra)


class _MagCacheBackend:
    """vLLM-Omni's hook-based ``MagCacheBackend``, recording its calls."""

    def __init__(self, config):
        self.config, self.enabled, self.hook_calls = config, False, []

    def enable(self, pipeline):
        self.hook_calls.append(("enable", pipeline))
        self.enabled = True

    def refresh(self, pipeline, num_inference_steps):
        self.hook_calls.append(("refresh", pipeline, num_inference_steps))

    def is_enabled(self):
        return self.enabled


class _BaseRunner:
    """vLLM-Omni's ``DiffusionModelRunner``."""

    def __init__(self, od_config):
        self.od_config, self.device = od_config, torch.device("cpu")


def _module(name, **attributes):
    module = types.ModuleType(name)
    module.__dict__.update(attributes)
    sys.modules[name] = module


@pytest.fixture
def load():
    """``load(cache_backend, cache_config)``: the runner after ``load_model`` of a tiny FLUX.1."""
    with pipeline_module() as built:
        if isinstance(sys.modules["vllm_omni"], mock.MagicMock):
            _module(
                "vllm_omni.diffusion.data",
                DiffusionCacheConfig=_CacheConfig,
                DiffusionOutput=types.SimpleNamespace,
            )
            _module(f"{CACHE}.magcache", MagCacheBackend=_MagCacheBackend)
            _module(f"{CACHE}.selector", get_cache_backend=mock.Mock(return_value=None))
            _module("vllm_omni.diffusion.registry", _NO_CACHE_ACCELERATION={"Refused"})
            _module(
                "vllm_omni.diffusion.worker.diffusion_model_runner",
                DiffusionModelRunner=_BaseRunner,
            )
            experimental = "vllm_omni.experimental.ar_diffusion"
            _module(f"{experimental}.capability", SupportsARDiffusionPipeline=type("AR", (), {}))
            _module(f"{experimental}.runner", ARDiffusionModelRunner=type("ARRunner", (), {}))
        for name in ("precompile", "worker.compile_cache"):
            _module(
                f"vllm_omni_neuron.diffusion.{name}",
                **{
                    "precompile_cases": None,
                    "precompile_requests": None,
                    "configure_torchinductor_cache_dir": lambda od_config: None,
                },
            )
        module = importlib.import_module(RUNNER)

        def run(cache_backend, cache_config=None, pipeline=None, name="Flux1Pipeline"):
            pipeline = pipeline or built.build()
            od_config = types.SimpleNamespace(
                cache_backend=cache_backend,
                cache_config=cache_config or {},
                model_class_name=name,
                enforce_eager=False,
                model_config={},
            )
            runner = module.NeuronDiffusionModelRunner.__new__(module.NeuronDiffusionModelRunner)
            _BaseRunner.__init__(runner, od_config)

            def compile_pipeline(**kwargs):
                runner.options_at_compile = getattr(pipeline, "_magcache_options", None)
                return pipeline

            pipeline.compile = compile_pipeline
            loader = mock.Mock()
            loader.return_value.load_model.return_value = pipeline
            with (
                mock.patch.object(module, "DiffusersPipelineLoader", loader),
                mock.patch.object(module, "envs", mock.Mock(VLLM_NEURON_CPU_COMPILE=False)),
                mock.patch.object(module, "is_lite_runtime", lambda: False),
            ):
                runner.load_model()
            return runner

        run.built, run.runner_module = built, module
        yield run


def test_the_runner_turns_magcache_on_before_compiling(load):
    config = {"mag_threshold": 0.12, "mag_max_skip_steps": 4, "mag_retention_ratio": 0.2}
    runner = load("mag_cache", config)
    options = {"threshold": 0.12, "max_skips": 4, "retention": 0.2}
    assert runner.options_at_compile == runner.pipeline._magcache_options == options
    assert type(runner.cache_backend).__name__ == "NeuronMagCacheBackend"
    assert runner.cache_backend.is_enabled()
    # Neither enabling nor refreshing it reaches the upstream hooks.
    parent = importlib.import_module(f"{CACHE}.magcache").MagCacheBackend
    with mock.patch.object(parent, "refresh") as refresh:
        runner.cache_backend.refresh(runner.pipeline, 28)
    refresh.assert_not_called()
    assert not any(hasattr(module, "_hook_registry") for module in runner.pipeline.modules())


def test_the_runner_and_direct_options_give_the_same_image(load):
    built = load.built
    images = {}
    for threshold in (0.06, 0.24):
        direct = built.generate(built.build({"threshold": threshold}))
        calls = built.calls
        runner = load("mag_cache", {"mag_threshold": threshold})
        runner.cache_backend.refresh(runner.pipeline, 28)
        images[threshold] = built.generate(runner.pipeline)
        assert torch.equal(images[threshold], direct) and built.calls == calls
        # A refresh between requests changes nothing.
        runner.cache_backend.refresh(runner.pipeline, 28)
        assert torch.equal(built.generate(runner.pipeline), direct)
    assert not torch.equal(images[0.06], images[0.24])


def test_the_default_settings_are_the_schedule_defaults(load):
    built = load.built
    default = built.generate(built.build({}))
    runner = load("mag_cache")
    assert torch.equal(built.generate(runner.pipeline), default)
    assert (built.calls.count("tail_capture"), built.calls.count("mag_reuse")) == (9, 19)
    # The runner refreshes a backend with this when a request gives no step count.
    assert runner.pipeline.default_num_inference_steps == 28


@pytest.mark.parametrize("name", [None, "none"])
def test_without_a_backend_flux_runs_uncached(load, name):
    built = load.built
    baseline = built.generate(built.build())
    runner = load(name)
    assert runner.cache_backend is None and runner.options_at_compile is None
    assert torch.equal(built.generate(runner.pipeline), baseline)
    assert built.calls == ["tail"] * 28


@pytest.mark.parametrize(
    "config, message",
    [
        ({"mag_treshold": 0.1}, "mag_treshold"),
        ({"threshold": 0.1}, "threshold"),
        ({"mag_ratios": [1.0] * 28}, "not supported"),
        ({"mag_calibrate": True}, "not supported"),
        ({"mag_threshold": -0.1}, "Invalid retention or threshold"),
        ({"mag_threshold": float("nan")}, "Invalid retention or threshold"),
        ({"mag_retention_ratio": 1.5}, "Invalid retention or threshold"),
        ({"mag_max_skip_steps": -1}, "Invalid num_steps or max_skips"),
        ({"mag_threshold": "0.12"}, "mag_threshold must be a number, got '0.12'"),
        ({"mag_threshold": None}, "mag_threshold must be a number"),
        ({"mag_retention_ratio": True}, "mag_retention_ratio must be a number"),
        ({"mag_max_skip_steps": 2.5}, "mag_max_skip_steps must be an integer"),
    ],
)
def test_bad_settings_fail_at_start_up(load, config, message):
    with pytest.raises(ValueError, match=message):
        load("mag_cache", config)


def test_settings_of_other_backends_are_reported(load, caplog):
    runner = load("mag_cache", {"rel_l1_thresh": 0.1, "mag_threshold": 0.12})
    assert "ignores the cache_config settings ['rel_l1_thresh']" in caplog.text
    assert runner.pipeline._magcache_options["threshold"] == 0.12
    caplog.clear()
    load("mag_cache", {"mag_threshold": 0.12})
    assert "ignores" not in caplog.text


class _OtherPipeline(torch.nn.Module):
    """A pipeline of another model, without a MagCache of its own."""


def test_other_pipelines_keep_the_upstream_magcache_hooks(load):
    pipeline = _OtherPipeline()
    parent = importlib.import_module(f"{CACHE}.magcache").MagCacheBackend
    # Settings that NeuronFluxPipeline refuses reach the upstream backend as they are.
    config = {"mag_ratios": [1.0, 1.1], "mag_threshold": 0.3, "own_key": 1}
    with (
        mock.patch.object(parent, "enable") as enable,
        mock.patch.object(parent, "refresh") as refresh,
    ):
        backend = load("mag_cache", config, pipeline, "OtherPipeline").cache_backend
        backend.refresh(pipeline, 40)
    enable.assert_called_once_with(pipeline)
    refresh.assert_called_once_with(pipeline, 40)
    assert backend.config.mag_ratios == [1.0, 1.1] and backend.config.mag_threshold == 0.3
    assert backend.config._extra_params == {"own_key": 1}


@pytest.mark.parametrize("name", ["tea_cache", "sea_cache", "step_cache", "unknown"])
def test_other_backends_come_from_upstream_unchanged(load, name):
    pipeline, config, upstream = _OtherPipeline(), {"rel_l1_thresh": 0.1}, mock.Mock()
    selector = importlib.import_module(f"{CACHE}.selector")
    with mock.patch.object(selector, "get_cache_backend", return_value=upstream) as select:
        runner = load(name, config, pipeline, "OtherPipeline")
    select.assert_called_once_with(name, config)
    assert runner.cache_backend is upstream
    upstream.enable.assert_called_once_with(pipeline)


def test_another_backend_does_not_turn_magcache_on(load):
    selector = importlib.import_module(f"{CACHE}.selector")
    with mock.patch.object(selector, "get_cache_backend", return_value=mock.Mock()):
        assert load("tea_cache").pipeline._magcache_options is None


def test_cache_dit_keeps_its_own_path(load):
    selector = importlib.import_module(f"{CACHE}.selector")
    module, pipeline = load.runner_module, _OtherPipeline()
    with (
        mock.patch.object(selector, "get_cache_backend", return_value=mock.Mock()) as select,
        mock.patch.object(module.NeuronDiffusionModelRunner, "_alias_cache_dit_enabler") as alias,
    ):
        runner = load("cache_dit", {}, pipeline, "OtherPipeline")
    select.assert_called_once_with("cache_dit", {})
    alias.assert_called_once_with()
    runner.cache_backend.enable.assert_called_once_with(pipeline)


def test_pipelines_without_cache_acceleration_still_refuse(load):
    pipeline = _OtherPipeline()
    refused = next(iter(load.runner_module._NO_CACHE_ACCELERATION))
    runner = load("mag_cache", {}, pipeline, refused)
    assert runner.cache_backend is None and runner.od_config.cache_backend is None
