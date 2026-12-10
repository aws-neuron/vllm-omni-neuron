# SPDX-License-Identifier: Apache-2.0
"""The DreamZero sampler step on Neuron: the guidance combination and one step of vLLM-Omni's
``FlowUniPCMultistepScheduler`` (UniPC of order 2, bh2, x0 prediction) as one graph.

    video velocity of each branch -> negative + scale * (positive - negative)
    per stream (video latents; actions):
        sample, velocity -> x0 = sample - sigma * velocity
        corrected sample of the step before, x0 of the two steps before, x0 -> corrected sample
        corrected sample, x0 of the step before, x0 -> next sample

A step's order and coefficients depend on the timesteps alone, so the host computes them once per
schedule with the scheduler's own arithmetic and they are a graph input. The terms a step does
not have (no corrector at the first step, order 1 at the first and last steps) have coefficient
0, so every step runs the same graph of one static shape.

Precision: float32, in the scheduler's order of operations.
"""

import torch
from vllm_omni.diffusion.models.schedulers.scheduling_flow_unipc_multistep import (
    FlowUniPCMultistepScheduler,
)
from vllm_omni.diffusion.utils.flow_matching import safe_linalg_solve

#: The scheduler's order; a step's order is at most this.
SOLVER_ORDER = 2


def _update(sigmas: torch.Tensor, start: int, order: int, corrector: bool) -> list:
    """An update from ``sigmas[start]`` to ``sigmas[start + 1]`` of the scheduler's
    ``multistep_uni_c_bh_update`` (``corrector``) or ``multistep_uni_p_bh_update``: the factor of
    the sample, of the x0 at ``start`` and of the residual, the ``rk`` of the x0 before it, and
    the weights of that x0's difference and (corrector) of the new x0's difference."""

    def lam(sigma):
        return torch.log(1 - sigma) - torch.log(sigma)

    sigma_t, sigma_s0 = sigmas[start + 1], sigmas[start]
    alpha_t = 1 - sigma_t
    h = lam(sigma_t) - lam(sigma_s0)
    rks = [(lam(sigmas[start - i]) - lam(sigma_s0)) / h for i in range(1, order)]
    rk = rks[0] if rks else 1.0
    rks = torch.tensor([*rks, 1.0])
    hh = -h
    h_phi_1 = torch.expm1(hh)
    h_phi_k = h_phi_1 / hh - 1
    b_h = torch.expm1(hh)
    rows, rhs, factorial = [], [], 1
    for i in range(1, order + 1):
        rows.append(torch.pow(rks, i - 1))
        rhs.append(h_phi_k * factorial / b_h)
        factorial *= i + 1
        h_phi_k = h_phi_k / hh - 1 / factorial
    if not corrector:
        weights = [0.5 if order == 2 else 0.0]
    elif order == 1:
        weights = [0.0, 0.5]
    else:
        weights = list(safe_linalg_solve(torch.stack(rows), torch.tensor(rhs)).to(torch.float32))
    return [sigma_t / sigma_s0, alpha_t * h_phi_1, alpha_t * b_h, rk, *weights]


def unipc_coefficients(sampler: FlowUniPCMultistepScheduler) -> torch.Tensor:
    """The coefficients ``[steps, 13]`` (float32) of :func:`unipc_step` for ``sampler``, set to
    its timesteps: per step sigma, 1 where the sample is not corrected, the corrector's six terms
    and the predictor's five (:func:`_update`)."""
    config, sigmas = sampler.config, sampler.sigmas
    if config.solver_order != SOLVER_ORDER or config.solver_type != "bh2" or not sampler.predict_x0:
        raise ValueError("the sampler graph is UniPC of order 2 with bh2 and x0 prediction")
    # The scheduler starts at the second of two equal first timesteps.
    if sampler.index_for_timestep(sampler.timesteps[0]) != 0:
        raise ValueError("the sampler graph starts at the first timestep, which is repeated")
    steps = len(sampler.timesteps)
    rows, order, lower = [], 1, 0
    for step in range(steps):
        row = [sigmas[step]]
        if step == 0:
            row += [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
        else:
            row += [0.0, *_update(sigmas, step - 1, order, corrector=True)]
        order = min(SOLVER_ORDER, steps - step) if config.lower_order_final else SOLVER_ORDER
        order = min(order, lower + 1)
        row += _update(sigmas, step, order, corrector=False)
        lower = min(lower + 1, SOLVER_ORDER)
        rows.append(torch.stack([torch.as_tensor(value, dtype=torch.float32) for value in row]))
    return torch.stack(rows)


def unipc_step(sample, velocity, last_sample, prev_x0, older_x0, coef):
    """One sampler step of a stream, float32: ``sample`` and its ``velocity``, the corrected
    sample ``last_sample`` and the x0 ``prev_x0`` of the step before, the x0 ``older_x0`` of the
    step before that, and the step's coefficients ``[13]`` -> the next sample, the corrected
    sample and x0."""
    sigma, keep, ca, cb, cc, crk, cw_older, cw_new, pa, pb, pc, prk, pw = coef.unbind(0)
    x0 = sample - sigma * velocity
    corrected = ca * last_sample - cb * prev_x0
    residual = cw_older * ((older_x0 - prev_x0) / crk) + cw_new * (x0 - prev_x0)
    corrected = keep * sample + (corrected - cc * residual)
    predicted = pa * corrected - pb * x0
    predicted = predicted - pc * (pw * ((prev_x0 - x0) / prk))
    return predicted, corrected, x0


def guided_step(velocity, negative, action_velocity, video, action, video_coef, action_coef, scale):
    """The guidance combination and one sampler step of both streams.

    velocity, negative: the video velocity of the prompt and of the negative-prompt branch (None
    without guidance); action_velocity: the prompt branch's; video, action: each stream's
    sample, corrected sample of the step before, and x0 of the two steps before; ``scale``: the
    guidance scale. Returns :func:`unipc_step`'s three tensors of the video, then of the actions.
    """
    if negative is not None:
        velocity = negative + scale * (velocity - negative)
    return (
        *unipc_step(video[0], velocity, *video[1:], video_coef),
        *unipc_step(action[0], action_velocity, *action[1:], action_coef),
    )
