# SPDX-License-Identifier: Apache-2.0
"""Read a LeRobot pi0.5 ``model.safetensors`` by canonical tensor name, one TP shard at a time.

LeRobot has exported pi0.5 under several key layouts. ``canonical_name`` maps each of them to the
layout of ``lerobot/pi05_base``, with the same rules as vLLM-Omni's
``Pi05ForActionPrediction.load_weights``, so this port accepts the checkpoints upstream accepts.
"""

import os

import torch
from safetensors import safe_open

PALIGEMMA = "paligemma_with_expert.paligemma."
VISION = PALIGEMMA + "model.vision_tower.vision_model."
PROJECTOR = PALIGEMMA + "model.multi_modal_projector.linear."
LANGUAGE = PALIGEMMA + "model.language_model."
EMBEDDING = PALIGEMMA + "lm_head.weight"
EXPERT = "paligemma_with_expert.gemma_expert.model."


def canonical_name(name: str) -> str:
    """The ``lerobot/pi05_base`` name of checkpoint tensor ``name``."""
    name = name.removeprefix("model.")
    for old, new in (
        ("action_time_mlp_in.", "time_mlp_in."),
        ("action_time_mlp_out.", "time_mlp_out."),
    ):
        if name.startswith(old):
            name = new + name[len(old) :]
    for sub in ("vision_tower.", "multi_modal_projector.", "language_model."):
        if name.startswith(PALIGEMMA + sub):
            name = PALIGEMMA + "model." + name[len(PALIGEMMA) :]
    if name == LANGUAGE + "embed_tokens.weight":
        return EMBEDDING
    tower = PALIGEMMA + "model.vision_tower."
    if name.startswith(tower) and not name.startswith(VISION):
        name = VISION + name[len(tower) :]
    return name


class Pi05Checkpoint:
    """The tensors of ``<model_dir>/model.safetensors`` under their canonical names."""

    def __init__(self, model_dir: str):
        self.path = os.path.join(model_dir, "model.safetensors")
        if not os.path.exists(self.path):
            raise FileNotFoundError(f"pi0.5 needs checkpoint weights at {self.path}")
        self._file = safe_open(self.path, "pt")
        self._names = {canonical_name(name): name for name in self._file.keys()}
        if "state_proj.weight" in self._names:
            raise ValueError(
                f"{self.path} has a state_proj weight, so it is a pi0 checkpoint, not a pi0.5 one"
            )

    def _name(self, name: str) -> str:
        if name not in self._names:
            raise KeyError(f"{self.path} has no tensor {name!r}; it is not a pi0.5 checkpoint")
        return self._names[name]

    def tensor(self, name: str) -> torch.Tensor:
        """The whole tensor."""
        return self._file.get_tensor(self._name(name))

    def shard(self, name: str, dim: int, rank: int, shards: int) -> torch.Tensor:
        """Shard ``rank`` of ``shards`` equal slices of the tensor along ``dim`` (0 or 1); only these
        bytes are read from the file."""
        rows = self._file.get_slice(self._name(name))
        size = rows.get_shape()[dim] // shards
        span = slice(rank * size, (rank + 1) * size)
        return rows[span] if dim == 0 else rows[:, span]
