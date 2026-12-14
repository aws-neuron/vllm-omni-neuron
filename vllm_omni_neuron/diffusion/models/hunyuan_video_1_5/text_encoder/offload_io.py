# SPDX-License-Identifier: Apache-2.0
"""Low-level IO helpers for the offload subsystem.

Imports nothing from the rest of the package, to avoid circular imports.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import shutil

import torch


def load_state_dict(path: str) -> dict[str, torch.Tensor]:
    """Load a state dict from an HF model directory: indexed sharded safetensors, else loose
    safetensors.

    Raises:
        FileNotFoundError: ``path`` holds no recognised weight files.
    """
    index_file = os.path.join(path, "model.safetensors.index.json")
    if os.path.exists(index_file):
        with open(index_file) as f:
            index = json.load(f)
        from safetensors.torch import load_file

        state_dict = {}
        for shard in sorted(set(index["weight_map"].values())):
            state_dict.update(load_file(os.path.join(path, shard), device="cpu"))
        return state_dict
    safetensors_files = glob.glob(os.path.join(path, "*.safetensors"))
    if safetensors_files:
        from safetensors.torch import load_file

        state_dict = {}
        for f in sorted(safetensors_files):
            state_dict.update(load_file(f, device="cpu"))
        return state_dict
    raise FileNotFoundError(f"No model weights found in directory: {path}")


def write_shm(shm_path: str, nbytes: int, write) -> None:
    """Write a staging file atomically, failing up front when /dev/shm cannot hold it.

    Args:
        shm_path: destination path under /dev/shm.
        nbytes: size the written file will need.
        write: callable that writes the file to the path it is given.

    Raises:
        RuntimeError: /dev/shm has less than ``nbytes`` free.
    """
    shm_dir = os.path.dirname(shm_path)
    free = shutil.disk_usage(shm_dir).free
    if nbytes > free:
        raise RuntimeError(
            f"{shm_dir} has {free / 2**30:.1f} GiB free but staging {shm_path} needs "
            f"{nbytes / 2**30:.1f} GiB; raise the container's --shm-size."
        )
    # Readers mmap this path, so publish it by rename: an interrupted or failed write never leaves a
    # partial file under the final name. The temp name keeps the .pt suffix for the cleanup globs.
    root, ext = os.path.splitext(shm_path)
    tmp = f"{root}.tmp{os.getpid()}{ext}"
    try:
        write(tmp)
        os.replace(tmp, shm_path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def state_dict_nbytes(state_dict: dict[str, torch.Tensor]) -> int:
    """Bytes ``torch.save`` writes for ``state_dict``'s tensor storages."""
    # torch.save writes each distinct storage once and in full, so count storages, not tensors.
    storages = {
        t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
        for t in state_dict.values()
        if isinstance(t, torch.Tensor)
    }
    return sum(storages.values())


def read_shm(shm_path: str, device) -> dict[str, torch.Tensor]:
    """mmap a /dev/shm torch checkpoint (as written by ``write_shm``) onto ``device``."""
    return torch.load(shm_path, mmap=True, map_location=device, weights_only=True)


def derive_shm_path(path: str) -> str:
    """Return a deterministic /dev/shm staging path for checkpoint ``path``."""
    path_digest = hashlib.md5(os.path.abspath(path).encode(), usedforsecurity=False)
    return f"/dev/shm/vllm_omni_offload_{path_digest.hexdigest()[:12]}.pt"


def get_rank() -> int:
    import torch.distributed as dist

    if dist.is_initialized():
        return dist.get_rank()
    return int(os.environ.get("RANK", "0"))


def barrier(failed: bool = False) -> bool:
    """Rendezvous every rank; return whether any rank passed ``failed=True``."""
    import torch.distributed as dist

    if not dist.is_initialized():
        return failed
    # Not dist.barrier(): it first resolves the current accelerator, which Lite's PrivateUse1 backend does
    # not support (no isAvailable hook). All-reducing a host tensor is the same rendezvous
    # over the group's CPU backend, and carries the failure flag.
    flag = torch.tensor([1.0 if failed else 0.0])
    dist.all_reduce(flag)
    return bool(flag.item())
