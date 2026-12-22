# SPDX-License-Identifier: Apache-2.0
"""Spectrum step forecasting: the part that depends on neither a model nor a device.

Spectrum (https://arxiv.org/abs/2603.01623) runs the transformer blocks on a fixed subset of the
denoising steps. On every other step it forecasts the output of the last block from the outputs
stored at the steps that did run, by a ridge fit in a Chebyshev basis over the step index.

This module holds:

- :class:`SpectrumParams`: the parameters and their validation;
- :class:`SpectrumSchedule` and :func:`planned_real_steps`: which steps run the blocks;
- :func:`forecast_weights`: the forecast written as a weighted sum of the stored features, the
  Chebyshev fit alone or blended with a local Taylor predictor (``w < 1``);
- :func:`weighted_sum`: that sum as a pure torch function, run eagerly on a CPU or GPU and compiled
  on Neuron;
- :class:`SpectrumStepper`: the schedule and the history of one CFG branch. It also works out the
  weights of every forecast of a run before the run's first step, so that a caller can move them
  to its device once (``prepare``).

It imports the standard library, NumPy and torch only: nothing from vLLM, vLLM-Omni or Neuron. The
GPU reference adapter loads this file by path, and the file can go to upstream vLLM-Omni unchanged.

The schedule and the forecast follow SGLang's implementation
(``sglang/multimodal_gen/runtime/cache/spectrum.py``). Where this module differs, the place says so.
"""
# Adapted from python/sglang/multimodal_gen/runtime/cache/spectrum.py and
# python/sglang/multimodal_gen/configs/sample/spectrum.py of SGLang at commit 285fab5a1c.

from __future__ import annotations

import math
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, fields
from typing import Any, NamedTuple

import numpy as np
import torch

#: Called on a step that skips the blocks: ``forecast(features, weights) -> feature``. ``weights``
#: is the float64 array of :func:`forecast_weights`, or what the caller's ``prepare`` made of it.
Forecast = Callable[[list[torch.Tensor], Any], torch.Tensor]
#: ``prepare(weights) -> prepared``: turns the weights of one forecast into what the forecast takes,
#: for example a tensor on the model's device. Called for every forecast of a run before the run's
#: first step.
PrepareWeights = Callable[[np.ndarray], Any]
#: A step that skips the blocks, done in one call: ``skip(features, weights) -> output``, where the
#: output is the model's, not a feature.
Skip = Callable[[list[torch.Tensor], Any], Any]


class Skipped(NamedTuple):
    """What :meth:`SpectrumStepper.step` returns for a step that ``skip`` did: the model's output."""

    output: Any


_FLOAT_FIELDS = ("window_size", "flex_window", "lam", "w")
_INT_FIELDS = ("warmup_steps", "m", "history_size", "tau_num_steps", "taylor_order")


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class SpectrumParams:
    """Parameters of one Spectrum run. Names and defaults are SGLang's.

    One difference from SGLang: ``warmup_steps`` must be at least 1. With 0 the first step would be
    a forecast from an empty history, which SGLang answers by passing the block input through
    unchanged.
    """

    #: Initial skip window: after warm-up, the blocks run once every ``floor(window)`` steps.
    window_size: float = 2.0
    #: Added to the window after each real step, so the gaps widen as sampling progresses.
    flex_window: float = 0.75
    #: Number of leading steps that always run the blocks.
    warmup_steps: int = 5
    #: Degree of the Chebyshev fit; the design matrix has ``m + 1`` columns.
    m: int = 4
    #: Ridge strength of the fit.
    lam: float = 0.1
    #: Weight of the Chebyshev forecast in its blend with a local Taylor predictor:
    #: ``(1 - w) * taylor + w * chebyshev``. 1.0 is the paper's forecast. The blend is from the
    #: reference repository, whose README recommends 0.5 to 1.0; SGLang has it too.
    w: float = 1.0
    #: Order of that Taylor predictor, 1 to 3: how many finite differences of the newest real steps
    #: it uses. Read only when ``w < 1``. The reference repository fixes it at 1.
    taylor_order: int = 1
    #: Most recent real steps kept for the fit.
    history_size: int = 100
    #: Step count that maps a step index to Chebyshev time ``tau = 2 * step / tau_num_steps - 1``.
    #: Kept at 50 whatever ``num_inference_steps`` is, as in SGLang and the reference repository.
    tau_num_steps: int = 50

    def __post_init__(self) -> None:
        for name in _FLOAT_FIELDS:
            if not _is_number(getattr(self, name)):
                raise ValueError(
                    f"Spectrum {name} must be a finite number, got {getattr(self, name)!r}."
                )
        for name in _INT_FIELDS:
            if not _is_int(getattr(self, name)):
                raise ValueError(
                    f"Spectrum {name} must be an integer, got {getattr(self, name)!r}."
                )
        if self.window_size <= 0:
            raise ValueError("Spectrum window_size must be greater than zero.")
        if self.flex_window < 0:
            raise ValueError("Spectrum flex_window must not be negative.")
        if self.lam < 0:
            raise ValueError("Spectrum lam must not be negative.")
        if not 0.0 <= self.w <= 1.0:
            raise ValueError("Spectrum w must be between 0 and 1.")
        if self.taylor_order not in (1, 2, 3):
            raise ValueError("Spectrum taylor_order must be 1, 2 or 3.")
        if self.warmup_steps < 1:
            raise ValueError(
                "Spectrum warmup_steps must be at least 1: the first forecast needs a real step."
            )
        for name in ("m", "history_size", "tau_num_steps"):
            if getattr(self, name) < 1:
                raise ValueError(f"Spectrum {name} must be at least 1.")

    @classmethod
    def from_mapping(
        cls,
        config: Mapping[str, Any],
        prefix: str = "spectrum_",
        other_keys: Collection[str] = (),
    ) -> SpectrumParams:
        """Build from the ``<prefix><field>`` keys of ``config``; other keys are left alone.

        A key that starts with ``prefix`` and names no field is an error, so that a misspelt key
        does not silently fall back to the default. ``other_keys`` are keys with the prefix that
        the caller reads itself: they are left alone too, and the error lists them as valid.
        """
        names = {f.name for f in fields(cls)}
        given = {
            key[len(prefix) :]: value
            for key, value in config.items()
            if key.startswith(prefix) and key not in other_keys
        }
        unknown = sorted(set(given) - names)
        if unknown:
            wrong = [prefix + name for name in unknown]
            valid = ", ".join(sorted([*(prefix + name for name in names), *other_keys]))
            raise ValueError(f"Unknown Spectrum keys: {wrong}. Valid keys: {valid}.")
        for name in _FLOAT_FIELDS:
            if name in given and _is_int(given[name]):
                given[name] = float(given[name])
        return cls(**given)


class SpectrumSchedule:
    """Decides, call by call, whether the blocks run. One instance per CFG branch and request.

    Same rule as SGLang's ``begin_spectrum_step``: the first ``warmup_steps`` calls are real; after
    that a call is real when it is the ``floor(window)``-th since the last real one, and each real
    call after warm-up widens the window by ``flex_window``.
    """

    def __init__(self, params: SpectrumParams) -> None:
        self._params = params
        self._calls = 0
        self._skipped_in_a_row = 0
        self._window = params.window_size

    def next_is_real(self) -> bool:
        real = True
        if self._calls >= self._params.warmup_steps:
            window = max(1, math.floor(self._window))
            real = (self._skipped_in_a_row + 1) % window == 0
            if real:
                self._window = round(self._window + self._params.flex_window, 3)
        self._calls += 1
        self._skipped_in_a_row = 0 if real else self._skipped_in_a_row + 1
        return real


def planned_real_steps(params: SpectrumParams, num_steps: int) -> list[int]:
    """The steps of a ``num_steps`` run on which the blocks run."""
    schedule = SpectrumSchedule(params)
    return [step for step in range(num_steps) if schedule.next_is_real()]


def chebyshev_design(steps: Sequence[int], params: SpectrumParams) -> np.ndarray:
    """``[len(steps), m + 1]`` float64: ``T_0 .. T_m`` at ``tau = 2 * step / tau_num_steps - 1``."""
    tau = 2.0 * np.asarray(steps, dtype=np.float64) / params.tau_num_steps - 1.0
    columns = [np.ones_like(tau), tau]
    for _ in range(2, params.m + 1):
        columns.append(2.0 * tau * columns[-1] - columns[-2])
    return np.stack(columns[: params.m + 1], axis=1)


def chebyshev_weights(
    real_steps: Sequence[int], target_step: int, params: SpectrumParams
) -> np.ndarray:
    """Weights of the Chebyshev ridge forecast, the paper's: ``sum_k weights[k] * H[k]``.

    ``H[k]`` is the feature stored at ``real_steps[k]``. SGLang fits ``coef = A^-1 X^T H`` with
    ``A = X^T X + lam I`` and evaluates ``x* coef``; the same value is ``(X A^-1 x*) . H``, and that
    vector depends only on the step indices and the parameters.

    With ``lam == 0`` and fewer real steps than basis functions ``A`` is singular; the minimum-norm
    solution is used, which is the limit of the ridge solution as ``lam`` goes to zero.
    """
    x = chebyshev_design(real_steps, params)
    x_star = chebyshev_design([target_step], params)[0]
    if params.lam > 0:
        a = x.T @ x + params.lam * np.eye(x.shape[1])
        return x @ np.linalg.solve(a, x_star)
    return np.linalg.pinv(x).T @ x_star


def taylor_weights(real_steps: Sequence[int], target_step: int, order: int) -> np.ndarray:
    """Weights of the local Taylor predictor that the reference repository and SGLang blend in.

    It extrapolates from the newest real steps by finite differences: with ``h`` the newest feature
    and ``k`` the distance to ``target_step`` in units of the last gap between real steps,

        h + k * d1 + k (k - 1) / 2 * d2 + k (k - 1) (k - 2) / 6 * d3

    where ``d1``, ``d2``, ``d3`` are the first three backward differences of the newest features.
    Each difference is a fixed combination of features, so the predictor is a weighted sum of the
    newest ``order + 1`` of them. A difference that needs more real steps than there are is left
    out.

    This is SGLang's formula, term for term, so that the two agree numerically. Its first order is
    the straight line through the two newest real steps. Its second and third orders are not the
    exact extrapolation of a quadratic or a cubic: they treat the real steps as evenly spaced,
    which Spectrum's widening schedule is not, and they pair backward differences with the factors
    of the forward-difference formula (the backward one has ``k (k + 1) / 2``). The reference
    repository uses the first order only.
    """
    weights = np.zeros(len(real_steps), dtype=np.float64)
    weights[-1] = 1.0
    if len(real_steps) < 2:
        return weights
    # The clamp is theirs; real steps are distinct, so it never applies here.
    k = (target_step - real_steps[-1]) / max(real_steps[-1] - real_steps[-2], 1e-8)
    # Backward differences of orders 1 to 3, as coefficients on the newest features, newest first.
    differences = ((1.0, -1.0), (1.0, -2.0, 1.0), (1.0, -3.0, 3.0, -1.0))
    factors = (k, 0.5 * k * (k - 1.0), k * (k - 1.0) * (k - 2.0) / 6.0)
    for difference, factor in zip(differences[:order], factors, strict=False):
        if len(real_steps) < len(difference):
            break
        for back, coefficient in enumerate(difference, start=1):
            weights[-back] += factor * coefficient
    return weights


def forecast_weights(
    real_steps: Sequence[int], target_step: int, params: SpectrumParams
) -> np.ndarray:
    """Weights ``w`` such that the forecast at ``target_step`` is ``sum_k w[k] * H[k]``.

    The Chebyshev forecast and the Taylor predictor are both weighted sums of the stored features,
    so their blend ``(1 - w) * taylor + w * chebyshev`` is one too. The weights depend only on the
    step indices and the parameters; they are computed here in float64 on the host, and the device
    only has to form one weighted sum, whatever ``w`` is.
    """
    if params.w <= 0.0:
        return taylor_weights(real_steps, target_step, params.taylor_order)
    chebyshev = chebyshev_weights(real_steps, target_step, params)
    if params.w >= 1.0:
        return chebyshev
    taylor = taylor_weights(real_steps, target_step, params.taylor_order)
    return params.w * chebyshev + (1.0 - params.w) * taylor


def weighted_sum(weights: torch.Tensor, *history: torch.Tensor) -> torch.Tensor:
    """``sum_k weights[k] * history[k]``, accumulated in FP32 and cast back once.

    SGLang casts the fitted coefficients to the feature dtype and forms the forecast there, in BF16
    when the features are BF16. Accumulating in FP32 avoids the rounding of each BF16 product.
    """
    acc = history[0].float() * weights[0]
    for k in range(1, len(history)):
        acc = acc + history[k].float() * weights[k]
    return acc.to(history[0].dtype)


def eager_forecast(features: list[torch.Tensor], weights: np.ndarray) -> torch.Tensor:
    """The default :data:`Forecast`: :func:`weighted_sum` run eagerly on the features' device."""
    w = torch.as_tensor(weights, dtype=torch.float32, device=features[0].device)
    return weighted_sum(w, *features)


def relative_l2_ratio(predicted: torch.Tensor, actual: torch.Tensor) -> torch.Tensor:
    """``|predicted - actual| / |actual|`` in FP32, as a tensor of one element.

    A pure torch function like :func:`weighted_sum`: run eagerly on a CPU or GPU and compiled on
    Neuron, where the one element is then read to the host.
    """
    actual = actual.float()
    difference = predicted.float() - actual
    return torch.sqrt((difference * difference).sum() / (actual * actual).sum()).reshape(1)


def relative_l2(predicted: torch.Tensor, actual: torch.Tensor) -> float:
    """The default shadow-error measure: :func:`relative_l2_ratio` run eagerly, as a host float."""
    return float(relative_l2_ratio(predicted, actual))


class SpectrumStepper:
    """The schedule and the feature history of one CFG branch, for one request.

    ``step`` is called once per denoising step. It either runs the blocks and stores their output,
    or returns a forecast of that output. A new denoising run starts from a new instance, or from
    :meth:`reset`.

    Stored features are kept by reference: ``run_blocks`` must return a tensor that the caller does
    not modify in place afterwards. This module runs no tensor operation on a feature outside
    ``forecast`` and, in debug mode, ``error_fn``.

    The stepper does not know how many steps its request has, so the caller says when the run is
    over: :meth:`release` drops the stored features. A caller that does know the number passes it to
    :meth:`step` with a ``prepare``; the stepper then prepares the weights of every forecast of the
    run on its first call.
    """

    def __init__(
        self,
        params: SpectrumParams,
        max_history: int | None = None,
        debug: bool = False,
        error_fn: Callable[[torch.Tensor, torch.Tensor], float] = relative_l2,
    ) -> None:
        """``max_history`` caps the stored features below ``history_size``, for an adapter whose
        forecast takes a fixed number of inputs. ``debug`` also forecasts on real steps after
        warm-up and records ``error_fn(forecast, actual)`` per step in ``shadow_errors``."""
        if max_history is not None and max_history < 1:
            raise ValueError("max_history must be at least 1.")
        self.params = params
        self.max_history = (
            params.history_size if max_history is None else min(params.history_size, max_history)
        )
        self.debug = debug
        self._error_fn = error_fn
        self.reset()

    def reset(self) -> None:
        """Back to the state of a new instance: the start of another denoising run."""
        self._schedule = SpectrumSchedule(self.params)
        #: Number of calls so far. Without a ``step_index`` it is also the index of the next step.
        self.calls = 0
        #: Steps whose features are stored, oldest first, and the features themselves.
        self.real_steps: list[int] = []
        self.features: list[torch.Tensor] = []
        #: One entry per call: the step's index, and True when the blocks ran.
        self.steps: list[int] = []
        self.decisions: list[bool] = []
        self.shadow_errors: dict[int, float] = {}
        #: Forecast steps whose fit no longer saw every real step, because ``max_history`` had
        #: dropped the oldest. Zero means the cap changed nothing in this run.
        self.capped_forecasts = 0
        self._history_dropped = False
        self._released = False
        #: Step -> the real steps its forecast is fitted to, and its prepared weights (``plan``).
        self._planned: dict[int, tuple[tuple[int, ...], Any]] = {}

    def step(
        self,
        run_blocks: Callable[[], torch.Tensor],
        forecast: Forecast = eager_forecast,
        step_index: int | None = None,
        *,
        total_steps: int | None = None,
        prepare: PrepareWeights | None = None,
        skip: Skip | None = None,
    ) -> torch.Tensor | Skipped:
        """Run the blocks or forecast their output, as the schedule says for this call.

        ``step_index`` is the index of this denoising step in its request, when the caller knows
        it; the fit's time axis uses it. Without it the calls are counted, which is the same thing
        when the stepper sees every step. The schedule counts calls either way, so a stepper that
        takes over partway through a request (the second expert of a two-expert model) starts with
        its own warm-up, as in SGLang.

        ``prepare`` is applied to the weights of a forecast before ``forecast`` or ``skip`` gets
        them. With ``total_steps``, the number of steps of the request, the first call applies it
        for every forecast up to the last step: the weights depend on the step indices and the
        parameters alone. A caller whose ``prepare`` copies to a device then copies nothing during
        the later steps. A caller that has called :meth:`plan` itself leaves ``total_steps`` out.

        Returns the output of the last block, real or forecast. With ``skip``, a step that skips the
        blocks calls ``skip(features, weights)`` in place of ``forecast`` and returns its result as
        a :class:`Skipped`: the model's output, which the caller must not finalize again.
        """
        if self._released:
            raise RuntimeError(
                "This Spectrum stepper was released after the last step of its request; a new "
                "request starts from a new instance."
            )
        step = self.calls if step_index is None else step_index
        if self.calls == 0 and prepare is not None and total_steps is not None:
            self.plan(step, total_steps, prepare)
        real = self._schedule.next_is_real()
        result: torch.Tensor | Skipped
        if real:
            result = run_blocks()
            if self.debug and self.features and self.calls >= self.params.warmup_steps:
                predicted = forecast(self.features, self._weights(step, prepare))
                self.shadow_errors[step] = self._error_fn(predicted, result)
            self._record(step, result)
        else:
            weights = self._weights(step, prepare)
            if skip is not None:
                result = Skipped(skip(self.features, weights))
            else:
                result = forecast(self.features, weights)
            if self._history_dropped:
                self.capped_forecasts += 1
        self.steps.append(step)
        self.decisions.append(real)
        self.calls += 1
        return result

    def plan(self, first_step: int, total_steps: int, prepare: PrepareWeights) -> None:
        """Prepare the weights of every forecast from ``first_step`` to the last step of the run.

        :meth:`step` does this on the first call. For a stepper whose first call comes partway
        through a request, the caller can do it before.

        It replays the schedule on the steps ``first_step .. total_steps - 1`` the way :meth:`step`
        will walk them, one call per step. Each entry keeps the real steps it was fitted to, and
        :meth:`_weights` uses an entry only when the run got to its step with that history.
        """
        schedule = SpectrumSchedule(self.params)
        real_steps: list[int] = []
        for call, step in enumerate(range(first_step, total_steps)):
            real = schedule.next_is_real()
            # A real step forecasts too in debug mode, for the shadow error (see step).
            shadow = real and self.debug and bool(real_steps) and call >= self.params.warmup_steps
            if not real or shadow:
                weights = forecast_weights(real_steps, step, self.params)
                self._planned[step] = (tuple(real_steps), prepare(weights))
            if real:
                real_steps = [*real_steps, step][-self.max_history :]

    def _weights(self, step: int, prepare: PrepareWeights | None) -> Any:
        """The weights of the forecast at ``step``, prepared: from the plan, else computed now."""
        planned = self._planned.pop(step, None)
        if planned is not None and planned[0] == tuple(self.real_steps):
            return planned[1]
        weights = forecast_weights(self.real_steps, step, self.params)
        return weights if prepare is None else prepare(weights)

    def _record(self, step: int, feature: torch.Tensor) -> None:
        self.real_steps.append(step)
        self.features.append(feature)
        if len(self.features) > self.max_history:
            del self.real_steps[0], self.features[0]
            self._history_dropped = True

    def release(self) -> None:
        """Drop the stored features. Call after the last step of the request; a later ``step`` raises.

        Nothing reads the features after the last step, but the stepper itself lives until the next
        request replaces it, and until then it would keep them allocated: through this request's
        decode, on every rank. ``decisions`` and ``shadow_errors`` stay, for :meth:`summary`.
        """
        self.real_steps.clear()
        self.features.clear()
        self._planned.clear()
        self._released = True

    def summary(self) -> dict[str, Any]:
        """Counts and, in debug mode, the mean shadow error. For logs."""
        real = sum(self.decisions)
        errors = list(self.shadow_errors.values())
        return {
            "steps": len(self.decisions),
            "real": real,
            "forecast": len(self.decisions) - real,
            "real_steps": [
                step for step, was_real in zip(self.steps, self.decisions, strict=True) if was_real
            ],
            "max_history": self.max_history,
            "capped_forecasts": self.capped_forecasts,
            "shadow_error_mean": sum(errors) / len(errors) if errors else None,
            "shadow_errors": dict(self.shadow_errors),
        }
