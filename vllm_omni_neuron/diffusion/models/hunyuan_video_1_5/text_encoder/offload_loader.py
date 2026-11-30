# SPDX-License-Identifier: Apache-2.0
"""Base loader for the per-encode text-encoder offload.

``SharedMemoryModelLoader`` implements the load/offload lifecycle against a /dev/shm-staged
checkpoint; per-model subclasses implement staging (``stage_to_shm``) and materialisation
(``load_to_device``).
"""

from __future__ import annotations

import logging
import os
import time
from abc import ABC, abstractmethod
from contextlib import contextmanager

import torch
import torch.nn as nn

from .offload_io import barrier, derive_shm_path, get_rank

logger = logging.getLogger(__name__)


def _has_meta_non_persistent_buffers(module: nn.Module) -> bool:
    """True if ``module`` has a non-persistent buffer still on the meta device."""
    return any(
        (buf := module._buffers.get(name)) is not None and buf.device.type == "meta"
        for name in module._non_persistent_buffers_set
    )


def _log_step(name: str, t0: float) -> None:
    """Log an elapsed-time line for a lifecycle step, on rank 0 only."""
    if get_rank() == 0:
        logger.info("[offload] %s %.3fs", name, time.perf_counter() - t0)


class SharedMemoryModelLoader(ABC):
    """Load/offload lifecycle for one offloadable module.

    ``load()`` materialises onto the device, ``offload()`` frees device memory, ``device_session()``
    scopes both. Staging into /dev/shm happens on the first ``load()``, so a module that is never
    loaded is never staged.

    Args:
        model: The module to manage.
        path: Checkpoint file or directory.
        device: Device to materialise onto.
    """

    def __init__(self, model: nn.Module, path: str, device) -> None:
        self._model = model
        self._device = device
        self._path = path
        self._shm_path = derive_shm_path(path)
        self._staged = False
        # Contiguous CPU copy of this rank's shard per param, filled by ``_materialize_shards``.
        self._cpu_shard_cache: dict[str, torch.Tensor] = {}

    def stage_model(self) -> None:
        """Stage the checkpoint into /dev/shm (rank 0) and move the module to meta. Runs a barrier.

        Raises:
            Exception: staging failed. Rank 0 re-raises its own staging error; the other ranks raise
                ``RuntimeError`` pointing to it.
        """
        # Rank 0 reaches the barrier even when staging fails, and the barrier carries the failure, so
        # every rank raises: none waits on rank 0, and none finds a stale /dev/shm file and enters the
        # encoder's collectives without rank 0.
        error = None
        if get_rank() == 0:
            try:
                self.stage_to_shm(self._model, self._path, self._shm_path)
            except Exception as e:
                error = e
        failed = barrier(failed=error is not None)
        if error is not None:
            raise error
        if failed or not os.path.exists(self._shm_path):
            raise RuntimeError(f"{self._shm_path} was not staged; see rank 0's error")
        self._model.to("meta")
        self._staged = True

    @property
    def on_device(self) -> bool:
        """True if any parameter currently has real (non-meta) storage."""
        return any(p.device.type != "meta" for p in self._model.parameters())

    @contextmanager
    def device_session(self):
        """Load on enter, offload on exit."""
        self.load()
        try:
            yield
        finally:
            self.offload()

    def load(self) -> None:
        """Materialise the module onto the configured device; no-op if already loaded.

        The first call stages the checkpoint into /dev/shm.
        """
        if not self._staged:
            self.stage_model()
        if self.on_device:
            return
        t0 = time.perf_counter()
        # Non-persistent buffers are absent from the staged checkpoint and go to meta on offload.
        if any(_has_meta_non_persistent_buffers(m) for m in self._model.modules()):
            self.compute_non_persistent_buffers(self._model)
        self.load_to_device(self._model, self._shm_path, self._device)
        _log_step("load", t0)

    def offload(self) -> None:
        """Move the module to meta, freeing device memory; no-op if not loaded."""
        if not self.on_device:
            return
        t0 = time.perf_counter()
        # The TP layers keep their rank and size through .to("meta"); ``_materialize_shards``
        # reads the shard layout back from them.
        self._model.to("meta")
        _log_step("offload", t0)

    def __del__(self) -> None:
        try:
            os.unlink(self._shm_path)
        # AttributeError: __init__ failed before _shm_path was set.
        except (OSError, AttributeError):
            pass

    # -- staging and materialization (implemented by subclasses) --

    @abstractmethod
    def stage_to_shm(self, module: nn.Module, checkpoint_path: str, shm_path: str) -> None:
        """Stage ``checkpoint_path`` into ``shm_path`` (/dev/shm) as a torch checkpoint (rank 0)."""

    @abstractmethod
    def load_to_device(self, module: nn.Module, shm_path: str, device) -> None:
        """Load weights from ``shm_path`` onto ``device`` (all ranks)."""

    def compute_non_persistent_buffers(self, module: nn.Module) -> None:
        """Recompute buffers absent from the state dict.

        The base raises; subclasses whose modules carry non-persistent buffers must override.
        """
        raise NotImplementedError(
            f"{type(self).__name__} has non-persistent buffers but does not "
            f"implement compute_non_persistent_buffers"
        )

    # -- TP helpers (used by subclasses) --

    def _materialize_shards(
        self, module: nn.Module, state_dict: dict[str, torch.Tensor], device
    ) -> None:
        """Re-materialize a TP module on ``device``, moving only this rank's shard.

        A ``vllm_neuron.nn`` ``ColumnParallelLinear`` gets its rows of weight and bias, a
        ``RowParallelLinear`` its weight columns (bias replicated); everything else loads whole.

        Args:
            module: Module built with the ``vllm_neuron.nn`` TP layers (possibly on meta).
            state_dict: Full (unsharded) CPU state dict.
            device: Target device.
        """
        from vllm_neuron.nn.cpl import ColumnParallelLinear
        from vllm_neuron.nn.rpl import RowParallelLinear

        shard_layout: dict[str, tuple[int, int, int]] = {}
        for module_name, submodule in module.named_modules():
            if isinstance(submodule, ColumnParallelLinear):
                dim = 0
            elif isinstance(submodule, RowParallelLinear):
                dim = 1
            else:
                continue
            prefix = f"{module_name}." if module_name else ""
            shard_layout[f"{prefix}weight"] = (dim, submodule.tp_rank, submodule.tp_size)
            if dim == 0 and getattr(submodule, "bias", None) is not None:
                shard_layout[f"{prefix}bias"] = (0, submodule.tp_rank, submodule.tp_size)

        # Shards are identical across loads, so cache each contiguous CPU shard once: later loads
        # skip the strided narrow() over the mmap'd /dev/shm file and pay only the host->device
        # copy. This rank's shard stays in host RAM for the loader's lifetime.
        cache = self._cpu_shard_cache
        device_state_dict: dict[str, torch.Tensor] = {}
        for name, _ in module.named_parameters():
            if name in shard_layout:
                if name in cache:
                    shard_cpu = cache[name]
                else:
                    dim, rank, tp_size = shard_layout[name]
                    full = state_dict[name]
                    if full.size(dim) % tp_size:
                        raise ValueError(
                            f"{name}: dim {dim} of {tuple(full.shape)} not divisible by tp={tp_size}"
                        )
                    chunk = full.size(dim) // tp_size
                    shard_cpu = full.narrow(dim, rank * chunk, chunk).contiguous()
                    cache[name] = shard_cpu
                device_state_dict[name] = shard_cpu.to(device)
            else:
                device_state_dict[name] = state_dict[name].to(device)
        # Assigned directly, as load_state_dict(assign=True) would, but without the modules'
        # _load_from_state_dict, which in ColumnParallelLinear slices any bias it is handed by rank (it
        # compares the bias against the weight's shape) and so must not see an already-sharded bias.
        for name, tensor in device_state_dict.items():
            owner, _, attr = name.rpartition(".")
            submodule = module.get_submodule(owner)
            old_param = submodule._parameters[attr]
            submodule._parameters[attr] = nn.Parameter(
                tensor, requires_grad=old_param.requires_grad
            )
        module.to(device)
