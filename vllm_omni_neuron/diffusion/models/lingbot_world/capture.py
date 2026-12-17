# SPDX-License-Identifier: Apache-2.0
"""Test-only capture of the served LingBot-World chunks.

With ``model_config.lingbot_capture_dir`` set in the stage config, the output rank keeps the
host inputs and the committed latents of the first ``CAPTURE_CHUNKS`` chunks of each request.
When the last of those chunks is in (or when the session ends first), it saves them to
:func:`capture_path` (written to a temporary name, then renamed), so that a reference run on
the same inputs can be compared with them. Only host tensors are kept, never device-built
tensors such as the camera rays (the prep graph builds them from ``poses`` and ``intrinsics``).

Unset or empty (the default), the pipeline keeps ``None`` and each pipeline hook is one
attribute check.

The file holds one ``dict`` (``torch.load(path)`` reads it with ``weights_only=True``)::

    {
        "request_id": str,
        "prompt": str,  # as encoded (whitespace normalized)
        "seed": int | None,  # the request's sampling seed
        "max_sequence_length": int,
        "schedule": [(timestep, sigma), ...],
        "prompt_embeds": Tensor,  # [1, L, hidden], the dtype the DiT received
        "chunks": {
            index: {
                "start_frame": int,
                "poses": Tensor,  # [F, 4, 4] float64, prepared (before the ray build)
                "intrinsics": Tensor,  # [F, 4] float64, scaled to the request size
                "condition": Tensor,  # [1, 20, F, h, w] float32, given to launch_prep
                "noise": Tensor,  # [steps, 1, 16, F, h, w] float32, given to launch_prep
                "x0": Tensor,  # [1, 16, F, h, w] float32, the committed clean latent
                "vae_latents": Tensor | None,  # bf16, submitted for decode (None: no decode)
            },
        },
    }
"""

from __future__ import annotations

import logging
import os
import re
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from vllm_omni_neuron.diffusion.models.lingbot_world.dist import is_output_rank

logger = logging.getLogger(__name__)

_UNSAFE_NAME = re.compile(r"[^A-Za-z0-9._-]")
#: The chunks of each request to capture: chunk 0.
CAPTURE_CHUNKS = 1


def capture_path(directory: str | os.PathLike, request_id: str) -> str:
    """The capture file of ``request_id``: ``<directory>/<request_id>.pt``, with each character
    other than letters, digits, ``.``, ``_`` and ``-`` replaced by ``_``."""
    return os.path.join(os.fspath(directory), _UNSAFE_NAME.sub("_", request_id) + ".pt")


def _host(tensor: torch.Tensor) -> torch.Tensor:
    """A host copy that owns its storage (``torch.save`` of a view saves its whole base)."""
    return tensor.detach().cpu().clone()


@dataclass
class _Record:
    data: dict
    chunks: int  # the chunks to capture: the first min(capture chunks, request chunks)

    def complete(self) -> bool:
        chunks = self.data["chunks"]
        return len(chunks) == self.chunks and all("x0" in c for c in chunks.values())


class LingBotCapture:
    """The output rank's capture records, one per running request (see the module docstring)."""

    def __init__(self, directory: str | os.PathLike, chunks: int = CAPTURE_CHUNKS) -> None:
        if chunks < 1:
            raise ValueError(f"the capture needs at least 1 chunk, got {chunks}")
        self.directory = os.fspath(directory)
        self.chunks = int(chunks)
        self._records: dict[str, _Record] = {}

    def begin(
        self,
        request_id: str,
        *,
        prompt: str,
        seed: int | None,
        max_sequence_length: int,
        schedule: Sequence[Sequence[float]],
        prompt_embeds: torch.Tensor,
        total_chunks: int,
    ) -> None:
        """Start the record of a request (at session open, with the embeddings it uses)."""
        if not is_output_rank():
            return
        self._records[request_id] = _Record(
            data={
                "request_id": request_id,
                "prompt": prompt,
                "seed": None if seed is None else int(seed),
                "max_sequence_length": int(max_sequence_length),
                "schedule": [tuple(float(v) for v in step) for step in schedule],
                "prompt_embeds": _host(prompt_embeds),
                "chunks": {},
            },
            chunks=min(self.chunks, int(total_chunks)),
        )

    def chunk_inputs(
        self,
        request_id: str,
        chunk: int,
        *,
        poses: torch.Tensor,
        intrinsics: torch.Tensor,
        condition: torch.Tensor,
        noise: torch.Tensor,
        start_frame: int,
    ) -> None:
        """The host inputs of ``chunk``'s prep launch (a prefetched chunk's come early)."""
        record = self._records.get(request_id)
        if record is None or chunk >= record.chunks:
            return
        record.data["chunks"][int(chunk)] = {
            "start_frame": int(start_frame),
            "poses": _host(poses),
            "intrinsics": _host(intrinsics),
            "condition": _host(condition),
            "noise": _host(noise),
        }

    def chunk_outputs(
        self,
        request_id: str,
        chunk: int,
        *,
        x0: torch.Tensor,
        vae_latents: torch.Tensor | None,
    ) -> None:
        """``chunk``'s committed ``x0`` and decode latents; saves the file once complete."""
        record = self._records.get(request_id)
        if record is None or chunk >= record.chunks:
            return
        entry = record.data["chunks"].get(int(chunk))
        if entry is None:
            logger.warning("LingBot capture %s: chunk %d has no inputs", request_id, chunk)
            return
        entry["x0"] = _host(x0)
        entry["vae_latents"] = None if vae_latents is None else _host(vae_latents)
        if record.complete():
            self._save(self._records.pop(request_id))

    def finish(self, request_id: str) -> None:
        """At the session's end: save what an incomplete record has (no-op once saved)."""
        record = self._records.pop(request_id, None)
        if record is not None:
            self._save(record)

    def _save(self, record: _Record) -> None:
        # A failure is logged, not raised: only the output rank runs this, so a raise would
        # leave the other ranks waiting in their next collective. The test then finds no file.
        path = capture_path(self.directory, record.data["request_id"])
        tmp = None
        try:
            os.makedirs(self.directory, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=self.directory, prefix=".", suffix=".pt.tmp")
            with os.fdopen(fd, "wb") as f:
                torch.save(record.data, f)
            os.replace(tmp, path)
            tmp = None
            logger.info("LingBot capture: %s (%d chunks)", path, len(record.data["chunks"]))
        except Exception:
            logger.exception("LingBot capture: could not save %s", path)
        finally:
            if tmp is not None and os.path.exists(tmp):
                os.unlink(tmp)
