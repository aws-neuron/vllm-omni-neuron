# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the device-independent Spectrum core. CPU only, no model, no Neuron import.

The core is loaded by path and not through the ``vllm_omni_neuron`` package: the GPU reference
adapter loads it the same way, in an environment where the plugin is not installed.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import sys
import weakref
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[3]
PACKAGE = REPO / "vllm_omni_neuron" / "diffusion" / "cache" / "spectrum"
VECTORS = Path(__file__).resolve().parent / "data" / "spectrum_sglang_vectors.json"

# Real steps derived by hand from the schedule rule, for 50 steps unless noted.
DEFAULT_REAL_STEPS = [0, 1, 2, 3, 4, 6, 8, 11, 15, 20, 25, 31, 38, 46]
FLEX_3_REAL_STEPS = [0, 1, 2, 3, 4, 6, 11, 19, 30, 44]
WINDOW_3_WARMUP_3_REAL_STEPS_OF_30 = [0, 1, 2, 5, 8, 12, 17, 23, 29]


def _load_core():
    spec = importlib.util.spec_from_file_location("spectrum_core_under_test", PACKAGE / "core.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


core = _load_core()
SpectrumParams = core.SpectrumParams


# ----------------------------------------------------------------------------- parameters


def test_defaults_are_sglangs():
    p = SpectrumParams()
    assert (p.window_size, p.flex_window, p.warmup_steps) == (2.0, 0.75, 5)
    assert (p.m, p.lam, p.w, p.history_size, p.tau_num_steps) == (4, 0.1, 1.0, 100, 50)
    assert p.taylor_order == 1


def test_params_are_frozen():
    with pytest.raises(AttributeError):
        SpectrumParams().m = 3


@pytest.mark.parametrize(
    "kwargs",
    [
        {"window_size": 0},
        {"window_size": -1.0},
        {"window_size": float("nan")},
        {"window_size": True},
        {"window_size": "2"},
        {"flex_window": -0.1},
        {"flex_window": float("inf")},
        {"warmup_steps": 0},
        {"warmup_steps": -1},
        {"warmup_steps": 2.5},
        {"warmup_steps": True},
        {"m": 0},
        {"m": 4.0},
        {"lam": -1.0},
        {"lam": float("inf")},
        {"w": -0.1},
        {"w": 1.5},
        {"w": float("nan")},
        {"w": "0.5"},
        {"taylor_order": 0},
        {"taylor_order": 4},
        {"taylor_order": 1.0},
        {"taylor_order": True},
        {"history_size": 0},
        {"tau_num_steps": 0},
    ],
)
def test_invalid_params_are_rejected(kwargs):
    with pytest.raises(ValueError):
        SpectrumParams(**kwargs)


@pytest.mark.parametrize("w", [0.0, 0.5, 1.0, 1])
def test_w_between_zero_and_one_is_accepted(w):
    assert SpectrumParams(w=w, taylor_order=3).w == w


def test_from_mapping_reads_the_blend_keys():
    p = SpectrumParams.from_mapping({"spectrum_w": 0.5, "spectrum_taylor_order": 2})
    assert (p.w, p.taylor_order) == (0.5, 2)


def test_from_mapping_reads_prefixed_keys_and_leaves_the_rest():
    config = {
        "spectrum_window_size": 3,  # an integer from YAML for a float field
        "spectrum_warmup_steps": 3,
        "rel_l1_thresh": 0.2,  # another backend's key
        "coefficients": [1.0, 2.0],
    }
    p = SpectrumParams.from_mapping(config)
    assert p == SpectrumParams(window_size=3.0, warmup_steps=3)
    assert isinstance(p.window_size, float)


@pytest.mark.parametrize("config", [{"spectrum_window_size": "2"}, {"spectrum_lam": True}])
def test_from_mapping_converts_integers_and_nothing_else(config):
    """``2`` in a config means 2.0. A quoted number or a boolean is a mistake, and stays one."""
    with pytest.raises(ValueError, match="must be a finite number"):
        SpectrumParams.from_mapping(config)


def test_from_mapping_rejects_a_misspelt_key():
    with pytest.raises(ValueError, match="spectrum_warmup"):
        SpectrumParams.from_mapping({"spectrum_warmup": 3})


def test_from_mapping_leaves_the_keys_its_caller_reads():
    config = {"spectrum_w": 0.5, "spectrum_mine": 1}
    p = SpectrumParams.from_mapping(config, other_keys=("spectrum_mine",))
    assert p == SpectrumParams(w=0.5)
    with pytest.raises(ValueError, match="spectrum_mine"):
        SpectrumParams.from_mapping(config)
    # A key nobody reads is still an error, which then names the caller's keys too.
    with pytest.raises(ValueError, match="spectrum_yours.*Valid keys: .*spectrum_mine"):
        SpectrumParams.from_mapping({"spectrum_yours": 1}, other_keys=("spectrum_mine",))


def test_from_mapping_of_nothing_is_the_defaults():
    assert SpectrumParams.from_mapping({}) == SpectrumParams()


# ----------------------------------------------------------------------------- schedule


def test_default_schedule():
    assert core.planned_real_steps(SpectrumParams(), 50) == DEFAULT_REAL_STEPS


def test_schedule_with_a_wider_flex_window():
    assert core.planned_real_steps(SpectrumParams(flex_window=3.0), 50) == FLEX_3_REAL_STEPS


def test_schedule_with_other_window_warmup_and_step_count():
    params = SpectrumParams(window_size=3.0, warmup_steps=3)
    assert core.planned_real_steps(params, 30) == WINDOW_3_WARMUP_3_REAL_STEPS_OF_30


@pytest.mark.parametrize("warmup_steps", [50, 80])
def test_warmup_covering_the_run_makes_every_step_real(warmup_steps):
    assert core.planned_real_steps(SpectrumParams(warmup_steps=warmup_steps), 50) == list(range(50))


@pytest.mark.parametrize("window_size", [1.0, 1.9, 0.5])
def test_a_window_below_two_makes_every_step_real(window_size):
    params = SpectrumParams(window_size=window_size, flex_window=0.0)
    assert core.planned_real_steps(params, 50) == list(range(50))


def test_the_window_is_rounded_to_three_decimals_each_time_it_widens():
    """SGLang's rule. 2.0 widened six times by 0.1666 is 2.9996; rounded each time it is 3.002, so
    from step 17 on the blocks run on every third step instead of every second."""
    params = SpectrumParams(flex_window=0.1666)
    assert core.planned_real_steps(params, 23) == [*range(5), 6, 8, 10, 12, 14, 16, 19, 22]


def test_schedule_does_not_depend_on_the_run_length():
    params = SpectrumParams()
    assert core.planned_real_steps(params, 30) == [s for s in DEFAULT_REAL_STEPS if s < 30]


# ----------------------------------------------------------------------------- weights


def test_design_matrix_is_the_chebyshev_vandermonde():
    params = SpectrumParams(m=6)
    steps = [0, 3, 10, 49]
    tau = 2.0 * np.asarray(steps) / params.tau_num_steps - 1.0
    expected = np.polynomial.chebyshev.chebvander(tau, params.m)
    np.testing.assert_allclose(core.chebyshev_design(steps, params), expected, atol=1e-12)


def test_design_matrix_with_degree_one():
    design = core.chebyshev_design([0, 25, 50], SpectrumParams(m=1))
    np.testing.assert_allclose(design, [[1.0, -1.0], [1.0, 0.0], [1.0, 1.0]])


@pytest.mark.parametrize("target", [5, 7, 26, 49])
def test_without_ridge_a_polynomial_of_degree_m_is_reproduced(target):
    params = SpectrumParams(lam=0.0)
    coefficients = np.array([0.3, -1.2, 0.7, 2.0, -0.4])  # degree 4 == m, in tau

    def value(step):
        tau = 2.0 * step / params.tau_num_steps - 1.0
        return np.polynomial.polynomial.polyval(tau, coefficients)

    real_steps = [s for s in DEFAULT_REAL_STEPS if s < target]
    weights = core.forecast_weights(real_steps, target, params)
    forecast = float(weights @ np.array([value(s) for s in real_steps]))
    assert forecast == pytest.approx(value(target), abs=1e-8)


@pytest.mark.parametrize("lam", [0.1, 0.5, 2.0])
def test_weighted_sum_form_equals_coefficient_form(lam):
    params = SpectrumParams(lam=lam)
    real_steps, target = DEFAULT_REAL_STEPS[:9], 21
    rng = np.random.default_rng(0)
    h = rng.standard_normal((len(real_steps), 7))

    x = core.chebyshev_design(real_steps, params)
    x_star = core.chebyshev_design([target], params)[0]
    coef = np.linalg.solve(x.T @ x + lam * np.eye(params.m + 1), x.T @ h)
    by_coefficients = x_star @ coef

    by_weights = core.forecast_weights(real_steps, target, params) @ h
    np.testing.assert_allclose(by_weights, by_coefficients, atol=1e-10)


def test_without_ridge_and_too_few_steps_the_fit_interpolates():
    params = SpectrumParams(lam=0.0)  # 5 basis functions, 3 real steps
    real_steps = [0, 1, 2]
    weights = core.forecast_weights(real_steps, 1, params)
    np.testing.assert_allclose(weights, [0.0, 1.0, 0.0], atol=1e-9)
    # Of the many fits that do, it is the one the ridge solution tends to as lam goes to zero.
    almost = core.forecast_weights(real_steps, 3, SpectrumParams(lam=1e-10))
    np.testing.assert_allclose(core.forecast_weights(real_steps, 3, params), almost, rtol=1e-4)


def test_weights_from_a_single_real_step_are_finite():
    weights = core.forecast_weights([0], 1, SpectrumParams())
    assert weights.shape == (1,) and np.isfinite(weights).all()


def test_weights_are_float64():
    assert core.forecast_weights([0, 1, 2], 3, SpectrumParams()).dtype == np.float64
    assert core.forecast_weights([0, 1, 2], 3, SpectrumParams(w=0.5)).dtype == np.float64
    assert core.taylor_weights([0, 1, 2], 3, 3).dtype == np.float64


def _reference_taylor(h, t, target, order):
    """The local Taylor predictor as SGLang and the reference repository write it, on arrays."""
    h_i = h[-1]
    if len(t) < 2:
        return h_i
    k = (target - t[-1]) / max(t[-1] - t[-2], 1e-8)
    out = h_i + k * (h_i - h[-2])
    if order >= 2 and len(t) >= 3:
        out = out + 0.5 * k * (k - 1.0) * (h_i - 2 * h[-2] + h[-3])
    if order >= 3 and len(t) >= 4:
        out = out + (k * (k - 1.0) * (k - 2.0) / 6.0) * (h_i - 3 * h[-2] + 3 * h[-3] - h[-4])
    return out


def test_taylor_weights_of_order_one_extrapolate_from_the_last_two_real_steps():
    # k = (8 - 6) / (6 - 2) = 0.5, so h + 0.5 (h - h_prev): 1.5 on the newest, -0.5 on the one before.
    np.testing.assert_allclose(core.taylor_weights([0, 2, 6], 8, 1), [0.0, -0.5, 1.5])


def test_taylor_weights_with_one_real_step_repeat_its_feature():
    np.testing.assert_array_equal(core.taylor_weights([3], 7, 3), [1.0])


@pytest.mark.parametrize("order", [1, 2, 3])
@pytest.mark.parametrize("count", [1, 2, 3, 4, 9])
@pytest.mark.parametrize("target", [21, 24])
def test_taylor_weights_give_the_reference_predictor(order, count, target):
    """Every order, with every number of real steps: too few leave the higher differences out."""
    real_steps = DEFAULT_REAL_STEPS[:10][-count:]  # ends at step 20; the gaps are uneven
    h = np.random.default_rng(order * 10 + count).standard_normal((count, 6))
    by_weights = core.taylor_weights(real_steps, target, order) @ h
    np.testing.assert_allclose(
        by_weights, _reference_taylor(h, real_steps, target, order), atol=1e-12
    )


def test_taylor_weights_use_only_the_newest_real_steps():
    weights = core.taylor_weights(DEFAULT_REAL_STEPS, 47, 2)
    assert np.count_nonzero(weights) == 3 and np.count_nonzero(weights[-3:]) == 3


def test_taylor_of_order_one_is_the_straight_line_through_the_two_newest_real_steps():
    steps, target = [10, 12, 15, 20], 27  # uneven gaps: only the last one counts
    line = lambda t: 0.3 - 1.1 * t  # noqa: E731
    values = np.array([7.0, -2.0, line(15), line(20)])  # the older steps are off the line
    assert core.taylor_weights(steps, target, 1) @ values == pytest.approx(line(target), abs=1e-12)


def test_the_higher_orders_follow_sglangs_formula_not_the_exact_extrapolation():
    """They pair backward differences with forward-difference factors; see ``taylor_weights``."""
    steps, target = [10, 12, 14], 16  # evenly spaced, k = 1
    square = np.array([float(t * t) for t in steps])
    forecast = core.taylor_weights(steps, target, 2) @ square
    # k (k - 1) / 2 is 0 at k = 1, so the second difference drops out: the line through 12 and 14.
    assert forecast == pytest.approx(196.0 + (196.0 - 144.0), abs=1e-12)
    assert forecast != pytest.approx(256.0)  # what an exact quadratic extrapolation would give


@pytest.mark.parametrize(("w", "order"), [(0.5, 1), (0.3, 2), (0.9, 3)])
def test_forecast_weights_blend_the_two_predictors(w, order):
    params = SpectrumParams(w=w, taylor_order=order)
    real_steps, target = DEFAULT_REAL_STEPS[:11], 29
    chebyshev = core.chebyshev_weights(real_steps, target, params)
    taylor = core.taylor_weights(real_steps, target, order)
    np.testing.assert_allclose(
        core.forecast_weights(real_steps, target, params),
        w * chebyshev + (1 - w) * taylor,
        atol=1e-14,
    )


def test_w_one_is_the_chebyshev_forecast_and_w_zero_the_taylor_predictor():
    real_steps, target = DEFAULT_REAL_STEPS[:11], 29
    pure = core.forecast_weights(real_steps, target, SpectrumParams())
    np.testing.assert_array_equal(
        pure, core.chebyshev_weights(real_steps, target, SpectrumParams())
    )
    # With w == 1 the order is not read: the weights are the same, bit for bit.
    same = core.forecast_weights(real_steps, target, SpectrumParams(taylor_order=3))
    np.testing.assert_array_equal(same, pure)
    taylor_only = core.forecast_weights(real_steps, target, SpectrumParams(w=0.0, taylor_order=2))
    np.testing.assert_array_equal(taylor_only, core.taylor_weights(real_steps, target, 2))


# ----------------------------------------------------------------------------- the sum


def test_weighted_sum_in_float32():
    torch.manual_seed(0)
    history = [torch.randn(2, 3) for _ in range(4)]
    weights = torch.tensor([0.5, -1.5, 2.0, 0.25])
    expected = sum(w * h for w, h in zip(weights, history, strict=True))
    out = core.weighted_sum(weights, *history)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, expected)


def test_weighted_sum_accumulates_in_float32_and_casts_back_once():
    torch.manual_seed(0)
    history = [torch.randn(2, 3).to(torch.bfloat16) for _ in range(5)]
    weights = torch.tensor([0.3, -0.7, 1.1, 0.9, -0.6])
    in_float32 = sum(w * h.float() for w, h in zip(weights, history, strict=True))
    out = core.weighted_sum(weights, *history)
    assert out.dtype == torch.bfloat16
    assert torch.equal(out, in_float32.to(torch.bfloat16))


def test_weighted_sum_of_one_feature():
    feature = torch.ones(2, 2)
    torch.testing.assert_close(core.weighted_sum(torch.tensor([2.0]), feature), 2 * feature)


def test_eager_forecast_takes_float64_host_weights():
    features = [torch.full((2,), 1.0), torch.full((2,), 3.0)]
    out = core.eager_forecast(features, np.array([0.5, 0.5], dtype=np.float64))
    torch.testing.assert_close(out, torch.full((2,), 2.0))


# ----------------------------------------------------------------------------- stepper


class _Blocks:
    """Stands in for the transformer blocks: returns a recognisable feature and counts calls."""

    def __init__(self):
        self.calls = 0

    def __call__(self):
        self.calls += 1
        return torch.full((1, 2, 3), float(self.calls))


class _RecordingForecast:
    def __init__(self):
        self.calls = []

    def __call__(self, features, weights):
        self.calls.append((list(features), np.array(weights)))
        return core.eager_forecast(features, weights)


def _run(stepper, num_steps=50, blocks=None, forecast=None):
    blocks = blocks or _Blocks()
    forecast = forecast or _RecordingForecast()
    outputs = [stepper.step(blocks, forecast) for _ in range(num_steps)]
    return blocks, forecast, outputs


def test_blocks_run_only_on_real_steps():
    stepper = core.SpectrumStepper(SpectrumParams())
    blocks, forecast, outputs = _run(stepper)
    assert blocks.calls == len(DEFAULT_REAL_STEPS) == 14
    assert len(forecast.calls) == 50 - 14
    assert [i for i, real in enumerate(stepper.decisions) if real] == DEFAULT_REAL_STEPS
    assert all(o.shape == (1, 2, 3) for o in outputs)


def test_a_real_step_returns_the_blocks_output_itself():
    stepper = core.SpectrumStepper(SpectrumParams())
    feature = torch.zeros(1)
    assert stepper.step(lambda: feature) is feature


def test_forecast_gets_the_real_steps_so_far_and_their_weights():
    params = SpectrumParams()
    stepper = core.SpectrumStepper(params)
    _, forecast, _ = _run(stepper, num_steps=8)  # steps 5 and 7 are forecasts
    (features_5, weights_5), (features_7, weights_7) = forecast.calls
    assert [float(f[0, 0, 0]) for f in features_5] == [1.0, 2.0, 3.0, 4.0, 5.0]
    np.testing.assert_allclose(weights_5, core.forecast_weights([0, 1, 2, 3, 4], 5, params))
    assert [float(f[0, 0, 0]) for f in features_7] == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    np.testing.assert_allclose(weights_7, core.forecast_weights([0, 1, 2, 3, 4, 6], 7, params))


def test_two_branches_keep_separate_state():
    params = SpectrumParams()
    positive, negative = core.SpectrumStepper(params), core.SpectrumStepper(params)
    blocks_p, blocks_n = _Blocks(), _Blocks()
    forecast = _RecordingForecast()
    for _ in range(50):  # sequential CFG: positive call, then negative call, each step
        positive.step(blocks_p, forecast)
        negative.step(blocks_n, forecast)
    assert positive.decisions == negative.decisions
    assert blocks_p.calls == blocks_n.calls == 14
    assert positive.features is not negative.features
    assert all(a is not b for a, b in zip(positive.features, negative.features, strict=True))


def test_a_new_stepper_starts_from_a_clean_state():
    params = SpectrumParams()
    first = core.SpectrumStepper(params)
    _run(first, num_steps=23)  # a request that stops early
    second = core.SpectrumStepper(params)
    blocks, _, _ = _run(second)
    assert blocks.calls == 14 and second.real_steps == DEFAULT_REAL_STEPS


def test_history_is_bounded_by_history_size():
    stepper = core.SpectrumStepper(SpectrumParams(history_size=6))
    _run(stepper)
    assert stepper.real_steps == DEFAULT_REAL_STEPS[-6:]
    assert len(stepper.features) == 6


def test_max_history_caps_below_history_size_and_drops_the_oldest():
    stepper = core.SpectrumStepper(SpectrumParams(), max_history=4)
    _, forecast, _ = _run(stepper)
    assert stepper.max_history == 4
    assert stepper.real_steps == DEFAULT_REAL_STEPS[-4:]
    assert max(len(features) for features, _ in forecast.calls) == 4
    # blocks still run on the same steps: the cap changes the fit, not the schedule
    assert [i for i, real in enumerate(stepper.decisions) if real] == DEFAULT_REAL_STEPS


def test_max_history_above_history_size_changes_nothing():
    assert core.SpectrumStepper(SpectrumParams(history_size=8), max_history=16).max_history == 8


def test_max_history_must_be_positive():
    with pytest.raises(ValueError):
        core.SpectrumStepper(SpectrumParams(), max_history=0)
    assert core.SpectrumStepper(SpectrumParams(), max_history=1).max_history == 1


def test_debug_records_a_shadow_error_on_real_steps_after_warmup():
    seen = []

    def error_fn(predicted, actual):
        seen.append((predicted.shape, actual.shape))
        return 0.25

    stepper = core.SpectrumStepper(SpectrumParams(), debug=True, error_fn=error_fn)
    blocks, forecast, _ = _run(stepper)
    after_warmup = [s for s in DEFAULT_REAL_STEPS if s >= 5]
    assert sorted(stepper.shadow_errors) == after_warmup
    assert set(stepper.shadow_errors.values()) == {0.25}
    assert len(seen) == len(after_warmup)
    assert blocks.calls == 14  # debug adds forecasts, not block runs
    assert len(forecast.calls) == (50 - 14) + len(after_warmup)


def test_without_debug_no_shadow_error_is_computed():
    stepper = core.SpectrumStepper(SpectrumParams())
    _, forecast, _ = _run(stepper)
    assert stepper.shadow_errors == {} and len(forecast.calls) == 36


def test_a_blended_stepper_forecasts_with_both_predictors():
    params = SpectrumParams(w=0.5)
    stepper = core.SpectrumStepper(params)
    _, forecast, outputs = _run(stepper, num_steps=8)  # steps 5 and 7 are forecasts
    features, weights = forecast.calls[-1]  # step 7, from the real steps 0-4 and 6
    h = torch.stack(features).double()
    chebyshev = torch.tensordot(
        torch.tensor(core.chebyshev_weights([0, 1, 2, 3, 4, 6], 7, params)), h, dims=1
    )
    taylor = h[-1] + 0.5 * (h[-1] - h[-2])  # k = (7 - 6) / (6 - 4)
    torch.testing.assert_close(
        outputs[7].double(), 0.5 * taylor + 0.5 * chebyshev, atol=1e-5, rtol=0
    )
    np.testing.assert_allclose(weights, core.forecast_weights([0, 1, 2, 3, 4, 6], 7, params))


@pytest.mark.parametrize(
    ("kwargs", "max_history", "expected"),
    [
        ({}, 16, 0),  # 14 real steps: the cap of the Neuron forecast graph is never reached
        ({}, None, 0),
        ({"flex_window": 0.25}, 16, 8),  # 18 real steps: steps 41-44 and 46-49 fit to the newest 16
        ({"warmup_steps": 8}, 16, 0),  # 17 real steps, but the 17th is the last step of the run
        ({"history_size": 6}, None, 34),  # every forecast after the seventh real step, step 8
    ],
)
def test_capped_forecasts_counts_the_forecasts_that_lost_a_real_step(kwargs, max_history, expected):
    stepper = core.SpectrumStepper(SpectrumParams(**kwargs), max_history=max_history)
    _run(stepper)
    assert stepper.capped_forecasts == expected
    assert stepper.summary()["capped_forecasts"] == expected


def test_a_step_index_sets_the_time_axis_and_the_calls_set_the_schedule():
    """A stepper that takes over at step 30: its own warm-up, on the request's time axis."""
    params = SpectrumParams()
    stepper = core.SpectrumStepper(params)
    blocks, forecast = _Blocks(), _RecordingForecast()
    for index in range(30, 50):
        stepper.step(blocks, forecast, step_index=index)
    real = [30, 31, 32, 33, 34, 36, 38, 41, 45]  # the default schedule of 20 calls, shifted by 30
    assert stepper.summary()["real_steps"] == real and stepper.steps == list(range(30, 50))
    assert blocks.calls == len(real)
    features, weights = forecast.calls[0]  # the first forecast: step 35
    np.testing.assert_allclose(weights, core.forecast_weights(real[:5], 35, params))
    assert len(features) == 5


def test_without_a_step_index_the_calls_are_the_time_axis():
    stepper = core.SpectrumStepper(SpectrumParams())
    _run(stepper, num_steps=8)
    assert stepper.steps == list(range(8)) and stepper.real_steps == [0, 1, 2, 3, 4, 6]


def test_reset_starts_another_run_from_the_state_of_a_new_stepper():
    stepper = core.SpectrumStepper(SpectrumParams(), debug=True, error_fn=lambda *_: 0.5)
    _run(stepper, num_steps=23)
    stepper.release()
    stepper.reset()
    blocks, _, _ = _run(stepper)
    fresh = core.SpectrumStepper(SpectrumParams(), debug=True, error_fn=lambda *_: 0.5)
    _run(fresh)
    assert blocks.calls == 14 and stepper.summary() == fresh.summary()


def test_release_drops_the_features_and_keeps_the_record():
    stepper = core.SpectrumStepper(SpectrumParams(), debug=True, error_fn=lambda *_: 0.5)
    _run(stepper)
    before = stepper.summary()
    assert len(stepper.features) == 14
    stepper.release()
    assert stepper.features == [] and stepper.real_steps == []
    assert stepper.summary() == before and before["shadow_error_mean"] == 0.5


def test_a_released_stepper_refuses_another_step():
    stepper = core.SpectrumStepper(SpectrumParams())
    blocks, _, _ = _run(stepper, num_steps=3)
    stepper.release()
    with pytest.raises(RuntimeError, match="released"):
        stepper.step(blocks)
    assert blocks.calls == 3  # the blocks did not run again


def test_after_release_nothing_keeps_a_block_output_alive():
    stepper = core.SpectrumStepper(SpectrumParams())
    alive = []

    def blocks():
        feature = torch.zeros(1, 2, 3)
        alive.append(weakref.ref(feature))
        return feature

    for _ in range(50):
        stepper.step(blocks)
    assert sum(ref() is not None for ref in alive) == 14  # the history holds every real step
    stepper.release()
    assert all(ref() is None for ref in alive)


# ----------------------------------------------------------------------------- prepared weights, skip


class _Prepare:
    """Stands in for a copy to a device: wraps the weights, and records how many calls the stepper
    had had when each copy was made."""

    def __init__(self, stepper=None):
        self.stepper = stepper
        self.calls: list[int | None] = []

    def __call__(self, weights):
        self.calls.append(None if self.stepper is None else self.stepper.calls)
        return ("prepared", np.array(weights))


def _prepared_forecast(features, prepared):
    tag, weights = prepared
    assert tag == "prepared"
    return core.eager_forecast(features, weights)


def test_with_the_step_count_every_forecasts_weights_are_prepared_on_the_first_call():
    """A caller that copies the weights to a device then copies nothing on the later steps."""
    stepper = core.SpectrumStepper(SpectrumParams())
    prepare = _Prepare(stepper)
    blocks = _Blocks()
    stepper.step(blocks, _prepared_forecast, total_steps=50, prepare=prepare)
    assert prepare.calls == [0] * 36  # the 36 forecasts of a default 50-step run
    for _ in range(49):
        stepper.step(blocks, _prepared_forecast, total_steps=50, prepare=prepare)
    assert len(prepare.calls) == 36 and sum(stepper.decisions) == 14


def test_prepared_weights_give_the_forecasts_of_the_unprepared_run():
    _, _, expected = _run(core.SpectrumStepper(SpectrumParams(w=0.5)))
    stepper = core.SpectrumStepper(SpectrumParams(w=0.5))
    blocks, prepare = _Blocks(), _Prepare()
    outputs = [
        stepper.step(blocks, _prepared_forecast, total_steps=50, prepare=prepare) for _ in range(50)
    ]
    assert all(torch.equal(a, b) for a, b in zip(outputs, expected, strict=True))


def test_without_the_step_count_the_weights_are_prepared_step_by_step():
    stepper = core.SpectrumStepper(SpectrumParams())
    prepare = _Prepare(stepper)
    blocks = _Blocks()
    for _ in range(8):
        stepper.step(blocks, _prepared_forecast, prepare=prepare)
    assert prepare.calls == [5, 7]  # the two forecasts so far, each on its own step


def test_the_plan_starts_at_the_step_index_of_a_stepper_that_starts_late():
    """The second expert of a two-expert model: its own warm-up, the request's step indices."""
    params = SpectrumParams(warmup_steps=2)
    recorded = _RecordingForecast()
    plain, blocks = core.SpectrumStepper(params), _Blocks()
    for step in range(17, 30):
        plain.step(blocks, recorded, step)

    stepper = core.SpectrumStepper(params)
    prepare, blocks, seen = _Prepare(stepper), _Blocks(), []

    def forecast(features, prepared):
        seen.append(prepared[1])
        return core.eager_forecast(features, prepared[1])

    for step in range(17, 30):
        stepper.step(blocks, forecast, step, total_steps=30, prepare=prepare)
    assert len(seen) == len(recorded.calls) > 0
    assert prepare.calls == [0] * len(seen)  # every one of them on the first call
    for ours, (_, theirs) in zip(seen, recorded.calls, strict=True):
        np.testing.assert_array_equal(ours, theirs)


def test_a_planned_entry_is_not_used_when_the_run_took_another_path():
    """The plan assumes one call per step index. A run that jumps gets its weights computed on the
    spot, from the real steps it did have."""
    params = SpectrumParams(warmup_steps=2)
    stepper = core.SpectrumStepper(params)
    prepare, blocks, seen = _Prepare(stepper), _Blocks(), []

    def forecast(features, prepared):
        seen.append(prepared[1])
        return core.eager_forecast(features, prepared[1])

    for step in (0, 2, 4, 6):  # the third call is a forecast: step 4, from the real steps 0 and 2
        stepper.step(blocks, forecast, step, total_steps=12, prepare=prepare)
    assert stepper.decisions == [True, True, False, True]
    np.testing.assert_array_equal(seen[0], core.forecast_weights([0, 2], 4, params))
    assert prepare.calls[-1] == 2  # prepared when its step came


def test_skip_does_the_whole_forecast_step_and_its_result_is_marked():
    stepper = core.SpectrumStepper(SpectrumParams())
    blocks, skipped = _Blocks(), []

    def skip(features, weights):
        skipped.append((len(features), np.array(weights)))
        return "the model's output"

    def forecast(features, weights):
        raise AssertionError("skip stands in for the forecast")

    results = [stepper.step(blocks, forecast, skip=skip) for _ in range(8)]
    assert [isinstance(r, core.Skipped) for r in results] == [False] * 5 + [True, False, True]
    assert results[5].output == "the model's output" and torch.is_tensor(results[6])
    assert [count for count, _ in skipped] == [5, 6]
    expected = core.forecast_weights([0, 1, 2, 3, 4], 5, SpectrumParams())
    np.testing.assert_array_equal(skipped[0][1], expected)
    assert stepper.summary()["forecast"] == 2


def test_in_debug_mode_the_shadow_forecasts_are_planned_too_and_use_the_forecast():
    """A real step compares a forecast of the feature with the feature, whatever ``skip`` does."""
    stepper = core.SpectrumStepper(SpectrumParams(), debug=True)
    prepare, blocks, forecasts = _Prepare(stepper), _Blocks(), []

    def forecast(features, prepared):
        forecasts.append(len(features))
        return core.eager_forecast(features, prepared[1])

    for _ in range(50):
        stepper.step(
            blocks, forecast, total_steps=50, prepare=prepare, skip=lambda features, w: "output"
        )
    assert prepare.calls == [0] * (36 + 9)  # the forecasts, and the nine shadow forecasts
    assert len(forecasts) == 9 == len(stepper.shadow_errors)


def test_in_debug_mode_the_shadow_forecasts_start_right_after_the_warmup():
    """With a window of one every step is real, the first one after the warm-up too."""
    params = SpectrumParams(window_size=1.0, flex_window=0.0)
    stepper = core.SpectrumStepper(params, debug=True)
    prepare = _Prepare(stepper)
    for _ in range(8):
        stepper.step(_Blocks(), _prepared_forecast, total_steps=8, prepare=prepare)
    assert sorted(stepper.shadow_errors) == [5, 6, 7]
    assert prepare.calls == [0] * 3


def test_reset_and_release_drop_the_plan():
    stepper = core.SpectrumStepper(SpectrumParams())
    stepper.step(_Blocks(), _prepared_forecast, total_steps=50, prepare=_Prepare())
    assert len(stepper._planned) == 36
    stepper.reset()
    assert stepper._planned == {}
    stepper.step(_Blocks(), _prepared_forecast, total_steps=50, prepare=_Prepare())
    stepper.release()
    assert stepper._planned == {}


def test_relative_l2():
    actual = torch.tensor([3.0, 4.0])
    assert core.relative_l2(actual, actual) == 0.0
    assert core.relative_l2(torch.zeros(2), actual) == pytest.approx(1.0)


def test_relative_l2_ratio_is_the_same_measure_as_a_tensor():
    torch.manual_seed(0)
    predicted, actual = torch.randn(4, 5).to(torch.bfloat16), torch.randn(4, 5).to(torch.bfloat16)
    ratio = core.relative_l2_ratio(predicted, actual)
    assert ratio.shape == (1,) and ratio.dtype == torch.float32
    by_norms = torch.linalg.vector_norm(
        predicted.float() - actual.float()
    ) / torch.linalg.vector_norm(actual.float())
    assert float(ratio) == pytest.approx(float(by_norms), rel=1e-6)
    assert core.relative_l2(predicted, actual) == float(ratio)


def test_summary():
    stepper = core.SpectrumStepper(SpectrumParams())
    _run(stepper)
    assert stepper.summary() == {
        "steps": 50,
        "real": 14,
        "forecast": 36,
        "real_steps": DEFAULT_REAL_STEPS,
        "max_history": 100,
        "capped_forecasts": 0,
        "shadow_error_mean": None,
        "shadow_errors": {},
    }


# ----------------------------------------------------------------------------- against SGLang


def _sglang_cases():
    return json.loads(VECTORS.read_text())["cases"]


@pytest.mark.parametrize("case", _sglang_cases(), ids=lambda case: case["name"])
def test_forecasts_match_sglangs_forecaster(case):
    """Replays features recorded with SGLang's ``SpectrumForecaster`` and compares each forecast.

    The cases cover the Chebyshev forecast alone (``w == 1``), its blend with the Taylor predictor
    of every order, and the Taylor predictor alone. The vectors are float32; SGLang solves the fit
    in float32 on the features, this module solves for the weights in float64 and sums in float32,
    so the two agree to float32 accuracy.
    Regenerate with ``make_sglang_vectors.py`` in this directory.
    """
    params = SpectrumParams(**case["params"])
    shape = json.loads(VECTORS.read_text())["source"]["feature_shape"]
    assert core.planned_real_steps(params, case["num_steps"]) == case["real_steps"]

    features = iter(torch.tensor(f, dtype=torch.float32).reshape(shape) for f in case["features"])
    stepper = core.SpectrumStepper(params)
    compared = 0
    for step in range(case["num_steps"]):
        out = stepper.step(lambda: next(features))
        if str(step) in case["predictions"]:
            expected = torch.tensor(case["predictions"][str(step)], dtype=torch.float32).reshape(
                shape
            )
            torch.testing.assert_close(out, expected, rtol=0, atol=5e-5)
            compared += 1
    assert compared == len(case["predictions"]) == case["num_steps"] - len(case["real_steps"])


# ----------------------------------------------------------------------------- layering


def _absolute_imports(path: Path) -> set[str]:
    roots = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            roots.add(node.module.split(".")[0])
    return roots


def test_core_imports_only_the_standard_library_numpy_and_torch():
    allowed = {"__future__", "collections", "dataclasses", "math", "typing", "numpy", "torch"}
    assert _absolute_imports(PACKAGE / "core.py") <= allowed


def test_generic_subpackage_imports_nothing_from_neuron():
    forbidden = {
        "vllm_omni_neuron",
        "vllm_neuron",
        "torch_neuronx",
        "neuronxcc",
        "nki",
        "libneuronxla",
    }
    for path in sorted(PACKAGE.glob("*.py")):
        assert not (_absolute_imports(path) & forbidden), path.name
