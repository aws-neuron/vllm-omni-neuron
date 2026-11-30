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
"""DROID packing and post-processing of FLUX.3 Action. The constants mirror canvas_hw, chunk_size, action_scale,
gripper_flip_dims and camera_keys shared by the base, gd and sd config.json; sampler_settings reads the sampler values."""

from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

COMPOSITE_HW = (540, 640)
CANVAS_HW = (544, 736)
LATENT_HW = (17, 20)
LATENT_CHANNELS = 96
VIDEO_FRAMES = 8
CHUNK = 32
ACTION_DIM = 8
ACTION_SCALE = 2.0
GRIPPER_FLIP_DIMS = (-1,)

IMAGE_KEY = "observation/image"
VIEW_KEYS = (
    "observation/wrist_image_left",
    "observation/exterior_image_1_left",
    "observation/exterior_image_2_left",
)
JOINT_KEY = "observation/joint_position"
GRIPPER_KEY = "observation/gripper_position"


def _rgb_uint8(value: Any, key: str) -> np.ndarray:
    image = np.asarray(value)
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(f"{key} must be an HWC RGB image, got shape {image.shape}")
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    return np.require(image, requirements=["C", "W"])


def observation_views(obs: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The three uint8 views for :func:`compose_views_tensor`, given or split from ``observation/image`` by
    :func:`views_from_composite`; raises unless they share one shape that composes to ``COMPOSITE_HW``."""
    if IMAGE_KEY in obs:
        return views_from_composite(observation_image(obs))
    if not all(key in obs for key in VIEW_KEYS):
        raise ValueError(f"observation needs {IMAGE_KEY!r} or all of {list(VIEW_KEYS)}")
    wrist, left, right = (_rgb_uint8(obs[key], key) for key in VIEW_KEYS)
    height, width = wrist.shape[:2]
    if (
        left.shape != wrist.shape
        or right.shape != wrist.shape
        or (height + height // 2, width) != COMPOSITE_HW
    ):
        raise ValueError(
            f"the three views must share one shape that composes to {COMPOSITE_HW}, got "
            f"{[view.shape for view in (wrist, left, right)]}"
        )
    return wrist, left, right


def views_from_composite(composite: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """uint8 ``COMPOSITE_HW`` composite -> its wrist view and its two exterior views pixel-repeated 2x2 to full size,
    so :func:`compose_views_tensor` rebuilds the composite exactly and both inputs share one VAE graph."""
    height = COMPOSITE_HW[0] * 2 // 3
    bottom = composite[height:]
    width = bottom.shape[1] // 2
    left, right = (
        np.repeat(np.repeat(bottom[:, i * width : (i + 1) * width], 2, axis=0), 2, axis=1)
        for i in range(2)
    )
    return np.ascontiguousarray(composite[:height]), left, right


def warmup_observation() -> dict[str, Any]:
    """All-zero DROID views and state with an empty prompt; its request compiles the graphs of every
    request whose prompt pads to the same text length."""
    view_hw = (COMPOSITE_HW[0] * 2 // 3, COMPOSITE_HW[1])
    obs: dict[str, Any] = {key: np.zeros((*view_hw, 3), dtype=np.uint8) for key in VIEW_KEYS}
    obs[JOINT_KEY] = np.zeros(ACTION_DIM - 1, dtype=np.float32)
    obs[GRIPPER_KEY] = np.zeros(1, dtype=np.float32)
    obs["prompt"] = ""
    return obs


def compose_views_tensor(wrist: Tensor, left: Tensor, right: Tensor) -> Tensor:
    """Wrist view on top, the two exterior views at half size below, from views holding 0..255 (bf16 is
    exact): the reference's bilinear 2x downscale has all weights 0.5, so it is the 2x2 mean truncated."""
    height, width, channels = left.shape

    def half(view: Tensor) -> Tensor:
        quads = view.float().reshape(height // 2, 2, width // 2, 2, channels).sum(dim=(1, 3))
        return torch.floor(quads * 0.25)

    bottom = torch.cat([half(left), half(right)], dim=1)
    return torch.cat([wrist.float(), bottom], dim=0)


def observation_image(obs: Mapping[str, Any]) -> np.ndarray:
    """uint8 ``(540, 640, 3)`` composite from ``observation/image``."""
    image = _rgb_uint8(obs[IMAGE_KEY], IMAGE_KEY)
    if image.shape[:2] != COMPOSITE_HW:
        raise ValueError(f"composite must be {COMPOSITE_HW}, got {image.shape[:2]}")
    return image


def observation_state(obs: Mapping[str, Any]) -> np.ndarray:
    """float32 ``(8,)`` state: 7 joint positions and the gripper position of the last history row."""
    joints = np.asarray(obs[JOINT_KEY], dtype=np.float32)
    if joints.ndim == 2:
        joints = joints[-1]
    gripper = np.asarray(obs[GRIPPER_KEY], dtype=np.float32).reshape(-1)
    if gripper.size == 0:
        raise ValueError(f"{GRIPPER_KEY} is empty")
    state = np.concatenate([joints.reshape(-1), gripper[-1:]])
    if state.shape != (ACTION_DIM,) or not np.isfinite(state).all():
        raise ValueError(f"state must be {ACTION_DIM} finite values, got {state.tolist()}")
    return state


def canvas_from_image(image: Tensor) -> Tensor:
    """HWC composite holding 0..255 (uint8, or bf16 / fp32 exactly) -> fp32 VAE canvas ``(1, 3, 544, 736)``
    in ``[-1, 1]``, reflect-padded right and below; also traced inside the VAE graph."""
    image = image.permute(2, 0, 1).float().div(255.0)[None]
    height, width = CANVAS_HW
    pad = (0, width - image.shape[-1], 0, height - image.shape[-2])
    return F.pad(image, pad, mode="reflect").mul(2.0).sub(1.0)


def flip_gripper(x: Tensor) -> Tensor:
    """Copy of ``x`` whose gripper dims are ``1 - x``."""
    dims = list(GRIPPER_FLIP_DIMS)
    x = x.clone()
    x[..., dims] = 1.0 - x[..., dims]
    return x


def pack_video(x: Tensor) -> Tensor:
    """``(B, C, T, H, W)`` -> tokens ``(B, T * H * W, C)`` in (t, h, w) order."""
    return x.permute(0, 2, 3, 4, 1).reshape(x.shape[0], -1, x.shape[1])


def latent_tokens(latent: Tensor) -> Tensor:
    """VAE latent ``(1, 96, 1, 17, 23)`` -> video-cond tokens ``(1, 340, 96)`` of its 17x20 crop."""
    return pack_video(latent[..., : LATENT_HW[0], : LATENT_HW[1]])


def state_tokens(state: np.ndarray) -> Tensor:
    """State ``(8,)`` in dataset units -> fp32 action-cond token ``(1, 1, 8)``, gripper flipped, scaled."""
    return flip_gripper(torch.from_numpy(state).float().reshape(1, -1))[:, None] * ACTION_SCALE


def initial_noise(seed: int) -> dict[str, Tensor]:
    """fp32 noise tokens from a CPU generator: video ``(1, 2720, 96)`` drawn first, then action ``(1, 32, 8)``."""
    generator = torch.Generator().manual_seed(seed)
    video = torch.randn(1, LATENT_CHANNELS, VIDEO_FRAMES, *LATENT_HW, generator=generator)
    action = torch.randn(1, ACTION_DIM, CHUNK, generator=generator)
    return {"video": pack_video(video).contiguous(), "action": action.transpose(1, 2).contiguous()}


def actions_from_tokens(action: Tensor) -> np.ndarray:
    """Final action tokens ``(1, 32, 8)`` -> float32 ``(32, 8)`` absolute actions in dataset units."""
    return flip_gripper(action[0].float() / ACTION_SCALE).float().numpy()
