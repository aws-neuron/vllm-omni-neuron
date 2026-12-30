# SPDX-License-Identifier: Apache-2.0
"""Spectrum step forecasting, generic part: no import from Neuron in this subpackage.

Imports inside the subpackage are relative, so that it also works when loaded by path, without
the ``vllm_omni_neuron`` package around it.
"""

from .core import (
    Forecast,
    PrepareWeights,
    Skip,
    Skipped,
    SpectrumParams,
    SpectrumSchedule,
    SpectrumStepper,
    chebyshev_design,
    chebyshev_weights,
    eager_forecast,
    forecast_weights,
    planned_real_steps,
    relative_l2,
    relative_l2_ratio,
    taylor_weights,
    weighted_sum,
)

__all__ = [
    "Forecast",
    "PrepareWeights",
    "Skip",
    "Skipped",
    "SpectrumParams",
    "SpectrumSchedule",
    "SpectrumStepper",
    "chebyshev_design",
    "chebyshev_weights",
    "eager_forecast",
    "forecast_weights",
    "planned_real_steps",
    "relative_l2",
    "relative_l2_ratio",
    "taylor_weights",
    "weighted_sum",
]
