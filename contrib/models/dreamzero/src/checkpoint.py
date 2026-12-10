# SPDX-License-Identifier: Apache-2.0
"""Read a DreamZero checkpoint (``*.safetensors`` shards) by tensor name, one TP shard at a time."""

import glob
import os

import torch
from safetensors import safe_open

TRANSFORMER = "action_head.model."
TEXT_ENCODER = "action_head.text_encoder."
IMAGE_ENCODER = "action_head.image_encoder."
VAE = "action_head.vae."


class DreamZeroCheckpoint:
    """The tensors of the safetensors files of ``model_dir``."""

    def __init__(self, model_dir: str):
        paths = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
        if not paths:
            raise FileNotFoundError(
                f"DreamZero needs checkpoint weights (*.safetensors) in {model_dir}"
            )
        self.model_dir = model_dir
        self._files = {}
        for path in paths:
            file = safe_open(path, "pt")
            self._files.update({name: file for name in file.keys()})

    def _file(self, name: str):
        if name not in self._files:
            raise KeyError(
                f"{self.model_dir} has no tensor {name!r}; it is not a DreamZero checkpoint"
            )
        return self._files[name]

    def names(self, prefix: str) -> list[str]:
        """The names of the tensors under ``prefix``."""
        return [name for name in self._files if name.startswith(prefix)]

    def tensor(self, name: str) -> torch.Tensor:
        """The whole tensor."""
        return self._file(name).get_tensor(name)

    def rows(self, name: str, start: int, stop: int) -> torch.Tensor:
        """Rows ``start:stop`` of the tensor; only these bytes are read from the file."""
        return self._file(name).get_slice(name)[start:stop]

    def shard(self, name: str, dim: int, rank: int, shards: int) -> torch.Tensor:
        """Shard ``rank`` of ``shards`` equal slices of the tensor along ``dim`` (0 or 1); only these
        bytes are read from the file."""
        rows = self._file(name).get_slice(name)
        size = rows.get_shape()[dim] // shards
        span = slice(rank * size, (rank + 1) * size)
        return rows[span] if dim == 0 else rows[:, span]


def assign(module: torch.nn.Module, state: dict) -> None:
    """Load ``state`` strictly, each tensor in the dtype of its parameter."""
    dtypes = {name: param.dtype for name, param in module.named_parameters()}
    state = {name: tensor.to(dtypes[name]) for name, tensor in state.items()}
    module.load_state_dict(state, strict=True, assign=True)
