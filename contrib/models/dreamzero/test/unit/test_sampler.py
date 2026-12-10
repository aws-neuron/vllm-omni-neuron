# SPDX-License-Identifier: Apache-2.0
"""CPU check that the sampler graph's step equals vLLM-Omni's UniPC sampler, bit for bit."""

import copy

import pytest
import torch

pytest.importorskip("vllm_omni.diffusion.models.schedulers", reason="vllm_omni not installed")

VIDEO, ACTION = (1, 16, 2, 8, 8), (1, 24, 32)
SHIFT, SCALE = 5.0, 5.0


def _samplers(steps: int, final_noise: float):
    """NeuronDreamZeroModel._samplers; ``final_noise`` is where a decoupled video sampler stops."""
    from vllm_omni.diffusion.models.schedulers.scheduling_flow_unipc_multistep import (
        FlowUniPCMultistepScheduler,
    )

    sampler = FlowUniPCMultistepScheduler(
        num_train_timesteps=1000, shift=1, use_dynamic_shifting=False
    )
    video, action = copy.deepcopy(sampler), copy.deepcopy(sampler)
    video.set_timesteps(steps, shift=SHIFT)
    action.set_timesteps(steps, shift=SHIFT)
    if final_noise:
        top = video.sigmas[0].item()
        video.sigmas = video.sigmas * (top - final_noise) / top + final_noise
        video.timesteps = (video.sigmas[:-1] * 1000).to(torch.int64)
    return video, action


def _velocities(x: torch.Tensor, actions: torch.Tensor, step: int):
    """A stand-in for the transformer: both branches' video velocity and the action velocity."""
    generator = torch.Generator().manual_seed(step)
    velocity = torch.tanh(x) + torch.randn(VIDEO, generator=generator)
    negative = torch.tanh(x) + torch.randn(VIDEO, generator=generator)
    return velocity, negative, torch.sin(actions) + torch.randn(ACTION, generator=generator)


@pytest.mark.parametrize("final_noise", [0.0, 0.8])
@pytest.mark.parametrize("steps", [16, 3, 2, 1])
def test_guided_step_equals_the_scheduler(steps, final_noise):
    from dreamzero_neuron.sampler import guided_step, unipc_coefficients

    generator = torch.Generator().manual_seed(0)
    noise = torch.randn(VIDEO, generator=generator)
    action_noise = torch.randn(ACTION, generator=generator)

    video_sampler, action_sampler = _samplers(steps, final_noise)
    x, actions = noise, action_noise
    coefficients = [unipc_coefficients(sampler) for sampler in _samplers(steps, final_noise)]
    video = (noise, *(torch.zeros(VIDEO) for _ in range(3)))
    action = (action_noise, *(torch.zeros(ACTION) for _ in range(3)))
    timesteps = zip(video_sampler.timesteps.tolist(), action_sampler.timesteps.tolist())
    for step, (video_t, action_t) in enumerate(timesteps):
        velocity, negative, action_velocity = _velocities(x, actions, step)
        guided = negative + SCALE * (velocity - negative)
        x = video_sampler.step(guided, video_t, x, return_dict=False)[0]
        actions = action_sampler.step(action_velocity, action_t, actions, return_dict=False)[0]

        velocity, negative, action_velocity = _velocities(video[0], action[0], step)
        coefs = (coefficients[0][step], coefficients[1][step])
        out = guided_step(velocity, negative, action_velocity, video, action, *coefs, SCALE)
        video, action = (*out[:3], video[2]), (*out[3:], action[2])
        assert torch.equal(video[0], x)
        assert torch.equal(action[0], actions)
