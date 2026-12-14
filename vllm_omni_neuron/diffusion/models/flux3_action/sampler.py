# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Black Forest Labs. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Cosmos UniPC (order 2, bh2, predict-x0) of flux-action ``inference/sampling.py`` with fp32 solver
state, and the sampler settings of a released FLUX.3 Action policy directory."""

import json
import os
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import torch
from torch import Tensor

Samples = dict[str, Tensor]

SAMPLER_DEFAULTS: dict[str, Any] = {
    "num_inference_steps": 4,
    "guidance_scale": 4.0,
    "guidance_scale_action": 1.0,
    "sampler_shift": 5.0,
    "inference_seed": 0,
}


def sampler_settings(policy_dir: str, overrides: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """:data:`SAMPLER_DEFAULTS` updated from the checkpoint config, then from ``overrides``.

    Args:
        policy_dir: Checkpoint directory; null entries keep the defaults, and a missing config or a
            sampler other than cosmos_unipc raises.
        overrides: The stage ``model_config``; only its :data:`SAMPLER_DEFAULTS` keys apply, the
            rest belong to other components.
    """
    paths = [os.path.join(policy_dir, n) for n in ("config.native.json", "config.json")]
    path = next((p for p in paths if os.path.isfile(p)), None)
    if path is None:
        raise FileNotFoundError(f"{policy_dir} has no config.native.json or config.json")
    with open(path) as f:
        config = json.load(f)
    if config.get("sampler") not in (None, "cosmos_unipc"):
        raise ValueError(f"{path}: sampler {config['sampler']!r} is not cosmos_unipc")
    settings = {**SAMPLER_DEFAULTS}
    settings.update({k: config[k] for k in SAMPLER_DEFAULTS if config.get(k) is not None})
    settings.update({k: v for k, v in (overrides or {}).items() if k in SAMPLER_DEFAULTS})
    return settings


def cosmos_unipc_schedule(
    n_steps: int, shift: float, num_train_timesteps: int = 1000
) -> tuple[Tensor, Tensor]:
    """Float32 solver sigmas (``n_steps + 1``, last 0) and int64 model ticks (``n_steps``)."""
    if n_steps < 1:
        raise ValueError(f"n_steps must be >= 1, got {n_steps}")
    sigma_max = np.float32(1.0 - 1.0 / num_train_timesteps).item()
    sigmas_np = np.linspace(sigma_max, 0.0, n_steps + 1).copy()[:-1]
    sigmas_np = shift * sigmas_np / (1.0 + (shift - 1.0) * sigmas_np)
    model_timesteps = torch.from_numpy((sigmas_np * num_train_timesteps).astype(np.int64))
    sigmas = torch.from_numpy(np.concatenate([sigmas_np, [0.0]]).astype(np.float32))
    return sigmas, model_timesteps


def _bh_coefficients(h: Tensor, rks: list[Tensor], order: int, *, corrector: bool):
    """bh2 predictor / corrector coefficients (predict_x0=True), as in Cosmos."""
    hh = -h
    h_phi_1 = torch.expm1(hh)
    h_phi_k = h_phi_1 / hh - 1.0
    b_h = torch.expm1(hh)
    rks_t = torch.stack(list(rks) + [torch.ones_like(h)])
    rows, rhs = [], []
    factorial_i = 1
    for i in range(1, order + 1):
        rows.append(torch.pow(rks_t, i - 1))
        rhs.append(h_phi_k * factorial_i / b_h)
        factorial_i *= i + 1
        h_phi_k = h_phi_k / hh - 1.0 / factorial_i
    matrix, rhs_t = torch.stack(rows), torch.stack(rhs)
    if corrector:
        rhos = (
            torch.tensor([0.5], dtype=torch.float32)
            if order == 1
            else torch.linalg.solve(matrix, rhs_t).to(torch.float32)
        )
    elif order == 2:
        rhos = torch.tensor([0.5], dtype=torch.float32)
    else:
        rhos = None
    return h_phi_1, b_h, rhos


def _lam(s: Tensor) -> Tensor:
    return torch.log(1.0 - s) - torch.log(s)


def unipc_coefficients(
    n_steps: int, shift: float, num_train_timesteps: int = 1000
) -> list[dict[str, Any]]:
    """Per-step fp32 0-d coefficients of :func:`cosmos_unipc_order2`: ``sigma`` and the ``corrector``
    (``None`` at step 0) and ``predictor`` terms ``a``, ``b``, ``c``, ``rk`` and ``rho``."""
    sigmas, _ = cosmos_unipc_schedule(n_steps, shift, num_train_timesteps)
    solver_order = 2
    lower_order_nums = 0
    this_order = 1
    steps = []
    for step in range(n_steps):
        coef: dict[str, Any] = {"sigma": sigmas[step], "corrector": None}
        if step > 0:
            order_c = this_order
            sigma_t, sigma_s0 = sigmas[step], sigmas[step - 1]
            alpha_t = 1.0 - sigma_t
            h = _lam(sigma_t) - _lam(sigma_s0)
            rks = [(_lam(sigmas[step - (i + 1)]) - _lam(sigma_s0)) / h for i in range(1, order_c)]
            h_phi_1, b_h, rhos_c = _bh_coefficients(h, rks, order_c, corrector=True)
            coef["corrector"] = {
                "a": sigma_t / sigma_s0,
                "b": alpha_t * h_phi_1,
                "c": alpha_t * b_h,
                "rk": rks,
                "rho": list(rhos_c),
            }
        remaining = n_steps - step
        this_order = min(min(solver_order, remaining), lower_order_nums + 1)
        sigma_t, sigma_s0 = sigmas[step + 1], sigmas[step]
        alpha_t = 1.0 - sigma_t
        h = _lam(sigma_t) - _lam(sigma_s0)
        rks = [(_lam(sigmas[step - i]) - _lam(sigma_s0)) / h for i in range(1, this_order)]
        h_phi_1, b_h, rhos_p = _bh_coefficients(h, rks, this_order, corrector=False)
        coef["predictor"] = {
            "a": sigma_t / sigma_s0,
            "b": alpha_t * h_phi_1,
            "c": alpha_t * b_h,
            "rk": rks,
            "rho": [] if rhos_p is None else list(rhos_p),
        }
        if lower_order_nums < solver_order:
            lower_order_nums += 1
        steps.append(coef)
    return steps


def unipc_step(
    samples: Samples,
    velocity: Samples,
    last_sample: Samples | None,
    prev_x0: Samples | None,
    older_x0: Samples | None,
    coef: dict[str, Any],
) -> tuple[Samples, Samples, Samples]:
    """One UniPC step in the reference's op order: x0 of ``velocity``, the corrector of ``samples``
    from ``last_sample`` and the previous x0s, then the predictor; returns (next, corrected, x0)."""
    keys = list(samples)
    x0 = {k: samples[k].float() - coef["sigma"] * velocity[k].float() for k in keys}
    c = coef["corrector"]
    if c is not None:
        hist = [{k: (older_x0[k] - prev_x0[k]) / rk for k in keys} for rk in c["rk"]]
        corrected = {}
        for k in keys:
            base = c["a"] * last_sample[k].float() - c["b"] * prev_x0[k]
            residual = sum(rho * d[k] for rho, d in zip(c["rho"], hist)) if hist else 0.0
            corrected[k] = (base - c["c"] * (residual + c["rho"][-1] * (x0[k] - prev_x0[k]))).to(
                samples[k].dtype
            )
        samples = corrected
    p = coef["predictor"]
    hist = [{k: (prev_x0[k] - x0[k]) / rk for k in keys} for rk in p["rk"]]
    predicted = {}
    for k in keys:
        base = p["a"] * samples[k].float() - p["b"] * x0[k]
        if hist:
            base = base - p["c"] * sum(rho * d[k] for rho, d in zip(p["rho"], hist))
        predicted[k] = base.to(samples[k].dtype)
    return predicted, samples, x0


def cosmos_unipc_order2(
    samples: Samples,
    predict_velocity: Callable[[Samples, int], Samples],
    *,
    n_steps: int,
    shift: float,
    num_train_timesteps: int = 1000,
    coefficients: list[dict[str, Any]] | None = None,
    step_fn: Callable = unipc_step,
) -> Samples:
    """Cosmos UniPC over a dict of streams, ``predict_velocity(samples, step)`` giving the velocities;
    ``coefficients`` and ``step_fn`` default to :func:`unipc_coefficients` and :func:`unipc_step`."""
    coefs = (
        unipc_coefficients(n_steps, shift, num_train_timesteps)
        if coefficients is None
        else coefficients
    )
    last_sample = prev_x0 = older_x0 = None
    for step, coef in enumerate(coefs):
        velocity = predict_velocity(samples, step)
        samples, last_sample, x0 = step_fn(samples, velocity, last_sample, prev_x0, older_x0, coef)
        older_x0, prev_x0 = prev_x0, x0
    return samples
