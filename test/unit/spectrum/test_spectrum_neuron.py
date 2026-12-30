# SPDX-License-Identifier: Apache-2.0
"""Tests of the Neuron side of Spectrum that no model needs: selection, the adapter registry, the
key of the split layout, padding and the uploaded weights.

They run in CPU mode (``VLLM_NEURON_CPU_MODE=1``). Each model's adapter has its own tests, in
``test_spectrum_<model>.py``.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("vllm_neuron")  # absent where only upstream vLLM-Omni is installed

from vllm_omni.diffusion.data import DiffusionCacheConfig  # noqa: E402

import vllm_omni_neuron.diffusion.worker.diffusion_model_runner as runner_module  # noqa: E402
from vllm_omni_neuron.diffusion.cache import get_neuron_cache_backend, spectrum_neuron  # noqa: E402
from vllm_omni_neuron.diffusion.cache.spectrum import core  # noqa: E402
from vllm_omni_neuron.diffusion.cache.spectrum import hook as generic  # noqa: E402

SLOTS = spectrum_neuron.FORECAST_SLOTS


def _compiled_forecast(features, weights):
    """Stands in for an adapter's compiled forecast: the registry only checks that there is one."""
    return core.weighted_sum(weights, *features)


def _compiled_error(predicted, actual):
    """Stands in for an adapter's compiled error measure, like ``_compiled_forecast``."""
    return core.relative_l2(predicted, actual)


# ----------------------------------------------------------------------------- selection


def test_spectrum_resolves_to_the_neuron_backend():
    keys = {"spectrum_params": {"warmup_steps": 3}}
    for config in (keys, DiffusionCacheConfig.from_dict(keys)):  # the runner has the latter
        backend = get_neuron_cache_backend("spectrum", config)
        assert type(backend) is spectrum_neuron.NeuronSpectrumBackend
        assert backend.params == core.SpectrumParams(warmup_steps=3)
    assert get_neuron_cache_backend("spectrum", None).params == core.SpectrumParams()


def test_every_other_name_goes_to_upstream():
    assert get_neuron_cache_backend(None, {}) is None
    assert get_neuron_cache_backend("none", {}) is None
    assert type(get_neuron_cache_backend("tea_cache", {})).__name__ == "TeaCacheBackend"
    with pytest.raises(ValueError, match="Unsupported cache backend"):
        get_neuron_cache_backend("no_such_backend", {})


def test_the_runner_selects_through_the_plugin():
    assert runner_module.get_neuron_cache_backend is get_neuron_cache_backend
    assert not hasattr(runner_module, "get_cache_backend")


# ----------------------------------------------------------------------------- declarations


def test_the_neuron_hook_declares_itself_lite_safe_and_the_generic_one_does_not():
    assert spectrum_neuron.NeuronSpectrumHook.lite_safe is True
    assert not getattr(generic.SpectrumHook, "lite_safe", False)
    assert spectrum_neuron.NeuronSpectrumBackend.hook_cls is spectrum_neuron.NeuronSpectrumHook


def test_an_adapter_without_a_compiled_forecast_is_refused():
    adapter = generic.SpectrumAdapter(build_context=lambda module: None)
    with pytest.raises(ValueError, match="compiled forecast"):
        spectrum_neuron.register_adapter("SomeTransformer", adapter)
    assert "SomeTransformer" not in spectrum_neuron.NEURON_SPECTRUM_ADAPTERS


def test_an_adapter_without_a_compiled_error_measure_is_refused():
    """Debug mode would otherwise fall back to the eager measure, which is not Lite-safe."""
    adapter = generic.SpectrumAdapter(
        build_context=lambda module: None, forecast=_compiled_forecast
    )
    with pytest.raises(ValueError, match="error measure"):
        spectrum_neuron.register_adapter("SomeTransformer", adapter)
    assert "SomeTransformer" not in spectrum_neuron.NEURON_SPECTRUM_ADAPTERS


def test_an_adapter_that_forecasts_per_call_needs_no_forecast_of_its_own():
    """MiniMax-H3: the forecast takes arguments of the call, so each context carries it."""
    adapter = generic.SpectrumAdapter(build_context=lambda module: None, error_fn=_compiled_error)
    try:
        spectrum_neuron.register_adapter("PerCallTransformer", adapter, forecast_per_call=True)
        assert spectrum_neuron.NEURON_SPECTRUM_ADAPTERS["PerCallTransformer"] is adapter
    finally:
        spectrum_neuron.NEURON_SPECTRUM_ADAPTERS.pop("PerCallTransformer", None)
    without_error = generic.SpectrumAdapter(build_context=lambda module: None)
    with pytest.raises(ValueError, match="error measure"):
        spectrum_neuron.register_adapter(
            "PerCallTransformer", without_error, forecast_per_call=True
        )


def test_a_per_call_adapter_never_falls_back_to_the_eager_forecast():
    """The generic hook would use its eager forecast for a context that brings none."""
    adapter = generic.SpectrumAdapter(build_context=lambda module: None, error_fn=_compiled_error)
    hook = spectrum_neuron.NeuronSpectrumHook(core.SpectrumParams(), adapter)
    assert hook.forecast is not core.eager_forecast
    with pytest.raises(RuntimeError, match="carried no forecast"):
        hook.forecast([torch.zeros(1)], np.ones(1))
    with_forecast = adapter._replace(forecast=_compiled_forecast)
    assert (
        spectrum_neuron.NeuronSpectrumHook(core.SpectrumParams(), with_forecast).forecast
        is _compiled_forecast
    )


@pytest.mark.parametrize(("value", "expected"), [("1", True), ("0", False), (None, False)])
def test_debug_comes_from_the_plugins_environment_variable(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("VLLM_OMNI_NEURON_SPECTRUM_DEBUG", raising=False)
    else:
        monkeypatch.setenv("VLLM_OMNI_NEURON_SPECTRUM_DEBUG", value)
    assert get_neuron_cache_backend("spectrum", {}).debug is expected


# ----------------------------------------------------------------------------- the split layout


def test_the_split_key_is_the_neuron_backends_own():
    config = {"spectrum_split_epilogue": True, "spectrum_params": {"warmup_steps": 3}}
    backend = get_neuron_cache_backend("spectrum", config)
    assert backend.split_epilogue is True
    assert backend.params == core.SpectrumParams(warmup_steps=3)
    assert get_neuron_cache_backend("spectrum", {}).split_epilogue is False
    # Misspelt, it is an unknown key like any other. The generic backend does not know it at all.
    with pytest.raises(ValueError, match="spectrum_split_epilog'.*spectrum_split_epilogue"):
        get_neuron_cache_backend("spectrum", {"spectrum_split_epilog": True})
    with pytest.raises(ValueError, match="Unknown Spectrum keys"):
        generic.SpectrumBackend(config)
    # Its place is next to spectrum_params, which holds the parameters that SGLang has too.
    with pytest.raises(ValueError, match="Unknown Spectrum parameters"):
        get_neuron_cache_backend("spectrum", {"spectrum_params": {"spectrum_split_epilogue": True}})


@pytest.mark.parametrize("value", ["true", 1, None])
def test_the_split_key_takes_true_or_false_only(value):
    with pytest.raises(ValueError, match="spectrum_split_epilogue must be true or false"):
        get_neuron_cache_backend("spectrum", {"spectrum_split_epilogue": value})


def _pipeline_of(transformer_cls_name: str):
    """A pipeline whose transformer has that class name and nothing else."""
    return SimpleNamespace(transformer=type(transformer_cls_name, (torch.nn.Module,), {})())


def test_only_a_dit_that_is_one_graph_can_be_split():
    """The other two launch their output head apart from the blocks, or compile units."""
    from vllm_omni_neuron.diffusion.models.flux import flux_transformer  # noqa: F401
    from vllm_omni_neuron.diffusion.models.hunyuan_video_1_5 import (  # noqa: F401
        hunyuan_video_1_5_transformer,
    )
    from vllm_omni_neuron.diffusion.models.minimax_h3 import minimax_h3_transformer  # noqa: F401
    from vllm_omni_neuron.diffusion.models.wan2_2 import wan2_2_transformer  # noqa: F401

    split = {"MiniMaxH3Transformer3DModel", "WanTransformer3DModel"}
    assert spectrum_neuron.SPLIT_EPILOGUE_TRANSFORMERS == split
    others = set(spectrum_neuron.NEURON_SPECTRUM_ADAPTERS) - split
    assert others == {"NeuronFluxTransformer2DModel", "HunyuanVideo15Transformer3DModel"}
    backend = get_neuron_cache_backend("spectrum", {"spectrum_split_epilogue": True})
    for name in others:
        pipeline = _pipeline_of(name)
        with pytest.raises(NotImplementedError, match=f"spectrum_split_epilogue.*{name}"):
            backend.enable(pipeline)
        assert not hasattr(pipeline.transformer, "_hook_registry")  # refused before anything
    with pytest.raises(NotImplementedError, match="not implemented for SomeTransformer"):
        backend.enable(_pipeline_of("SomeTransformer"))


@pytest.mark.parametrize("value", [True, False])
def test_the_backend_marks_the_transformer_with_the_layout(value, monkeypatch):
    monkeypatch.setattr(spectrum_neuron, "SPLIT_EPILOGUE_TRANSFORMERS", set())
    monkeypatch.setattr(spectrum_neuron.NeuronSpectrumBackend, "adapters", adapters := {})
    monkeypatch.setattr(spectrum_neuron, "NEURON_SPECTRUM_ADAPTERS", adapters)
    seen = []
    adapter = generic.SpectrumAdapter(
        build_context=lambda module: None,
        forecast=_compiled_forecast,
        install=lambda transformer: seen.append(transformer._spectrum_split_epilogue),
        error_fn=_compiled_error,
    )
    spectrum_neuron.register_adapter("SomeTransformer", adapter, split_epilogue=value)
    pipeline = _pipeline_of("SomeTransformer")
    get_neuron_cache_backend("spectrum", {"spectrum_split_epilogue": value}).enable(pipeline)
    assert pipeline.transformer._spectrum_split_epilogue is value
    assert seen == [value]  # there when the adapter is installed, which may refuse the split


# ----------------------------------------------------------------------------- the summary line


@pytest.mark.parametrize(
    ("rank", "debug", "printed"), [(0, False, True), (3, False, False), (3, True, True)]
)
def test_rank_zero_prints_the_summary_and_in_debug_mode_every_rank(
    rank, debug, printed, monkeypatch, capsys
):
    monkeypatch.setattr(spectrum_neuron.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(spectrum_neuron.dist, "get_rank", lambda: rank)
    adapter = generic.SpectrumAdapter(
        build_context=lambda module: None, forecast=_compiled_forecast, error_fn=_compiled_error
    )
    params = core.SpectrumParams()
    hook = spectrum_neuron.NeuronSpectrumHook(params, adapter, debug=debug)
    hook._finish("positive", core.SpectrumStepper(params))
    line = f"SPECTRUM_SUMMARY rank={rank} branch=positive steps=0 "
    assert capsys.readouterr().out.startswith(line) is printed
    assert "positive" in hook.summaries  # kept on every rank


# ----------------------------------------------------------------------------- padding


def test_padding_fills_the_slots_with_zero_weights():
    features = [torch.full((2,), float(i)) for i in range(3)]
    padded = spectrum_neuron.pad_features(features, slots=5)
    weights = spectrum_neuron.pad_weights(np.array([0.5, -1.0, 1.5]), slots=5)
    assert len(padded) == 5 and all(t.shape == (2,) for t in padded)
    assert [p is f for p, f in zip(padded, features, strict=False)] == [True, True, True]
    np.testing.assert_array_equal(weights, [0.5, -1.0, 1.5, 0.0, 0.0])
    full = core.weighted_sum(torch.tensor(weights, dtype=torch.float32), *padded)
    torch.testing.assert_close(full, core.eager_forecast(features, np.array([0.5, -1.0, 1.5])))


def test_every_slot_holds_a_tensor_of_its_own():
    """One object in two slots would be one graph input, and a graph per history length."""
    features = [torch.ones(2, 3, dtype=torch.bfloat16) for _ in range(3)]
    padded = spectrum_neuron.pad_features(features)
    assert len({id(tensor) for tensor in padded}) == SLOTS
    for filler in padded[3:]:
        assert filler.shape == (2, 3) and filler.dtype == torch.bfloat16
        assert torch.count_nonzero(filler) == 0


def test_the_fillers_are_kept_for_one_shape_and_replaced_for_another():
    fillers = spectrum_neuron.SlotFillers()
    first = fillers.take(torch.ones(2, 3), 4)
    assert all(a is b for a, b in zip(fillers.take(torch.ones(2, 3), 4), first, strict=True))
    assert fillers.take(torch.ones(2, 3), 2)[0] is first[0]  # a longer history takes fewer of them
    other = fillers.take(torch.ones(4, 3), 4)
    assert all(tensor.shape == (4, 3) for tensor in other)
    assert len(fillers._tensors) == 4  # the first set is not kept
    # What has to happen before a copy happens before the first one, and only when there is one.
    held = []
    for count in (4, 6, 5, 6):
        fillers.take(torch.ones(4, 3), count, lambda: held.append(len(fillers._tensors)))
    assert held == [4]


def test_each_row_of_weights_is_padded():
    """One row of weights per group of rows, for an adapter that weights groups apart."""
    rows = np.array([[0.5, -1.0, 1.5], [0.0, 0.0, 1.0]])
    weights = spectrum_neuron.pad_weights(rows, slots=5)
    assert weights.shape == (2, 5)
    np.testing.assert_array_equal(weights[:, :3], rows)
    assert not weights[:, 3:].any()


def test_a_full_history_is_left_as_it_is():
    features = [torch.zeros(1) for _ in range(SLOTS)]
    padded = spectrum_neuron.pad_features(features)
    weights = spectrum_neuron.pad_weights(np.ones(SLOTS))
    assert all(a is b for a, b in zip(padded, features, strict=True))
    assert weights.shape == (SLOTS,) and weights.sum() == SLOTS


@pytest.mark.parametrize("count", [0, 6])
def test_padding_rejects_what_does_not_fit(count):
    with pytest.raises(ValueError):
        spectrum_neuron.pad_features([torch.zeros(1)] * count, slots=5)
    with pytest.raises(ValueError):
        spectrum_neuron.pad_weights(np.zeros(count), slots=5)
    with pytest.raises(ValueError):
        spectrum_neuron.pad_weights(np.zeros((2, count)), slots=5)  # rows of too many weights
    with pytest.raises(ValueError):
        spectrum_neuron.pad_weights(np.float64(1.0), slots=5)  # not an array of weights


# ----------------------------------------------------------------------------- the uploaded weights


def test_uploaded_weights_are_padded_fp32_on_the_device(uploads):
    device = torch.device("cpu")
    tensor = spectrum_neuron.upload_weights(np.array([0.5, -1.0, 1.5]), device)
    assert tensor.dtype == torch.float32 and tensor.shape == (SLOTS,)
    assert tensor.device == device
    np.testing.assert_array_equal(tensor[:3].numpy(), [0.5, -1.0, 1.5])
    assert torch.count_nonzero(tensor[3:]) == 0
    rows = spectrum_neuron.upload_weights(np.ones((2, 3)), device, slots=8)
    assert rows.shape == (2, 8)


def test_the_same_weights_are_uploaded_once(uploads):
    """Every request with a schedule, and both CFG branches of it, forecast with the same weights."""
    device = torch.device("cpu")
    upload = spectrum_neuron.upload_weights
    first = upload(np.array([0.5, -1.0, 1.5]), device)
    assert upload(np.array([0.5, -1.0, 1.5]), device) is first
    assert upload(np.array([0.5, -1.0, 1.5]), "cpu") is first
    assert len(uploads) == 1
    assert upload(np.array([0.5, -1.0, 1.25]), device) is not first
    assert upload(np.array([0.5, -1.0, 1.5]), device, slots=8) is not first
    assert len(uploads) == 3


def test_the_call_before_a_copy_is_made_for_new_weights_only(uploads):
    """Where FLUX.1 waits for the graph it must not copy next to."""
    seen = []
    for weights in (np.ones(2), np.ones(2), np.ones(3)):
        spectrum_neuron.upload_weights(
            weights, "cpu", before_copy=lambda: seen.append(len(uploads))
        )
    assert seen == [0, 1]  # before each of the two copies


def test_the_uploaded_weights_are_bounded_and_the_oldest_go_first():
    uploads = spectrum_neuron.WeightUploads(capacity=2)
    device = torch.device("cpu")
    one = uploads.get(np.array([1.0]), device)
    uploads.get(np.array([2.0]), device)
    assert uploads.get(np.array([1.0]), device) is one  # used again: now the newest
    three = uploads.get(np.array([3.0]), device)  # drops [2.0]
    assert len(uploads) == 2
    assert uploads.get(np.array([1.0]), device) is one
    assert uploads.get(np.array([3.0]), device) is three
