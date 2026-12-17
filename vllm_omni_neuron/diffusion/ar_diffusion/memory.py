# SPDX-License-Identifier: Apache-2.0
"""KV sizing of the Neuron AR-Diffusion runtime.

Upstream's runner sizes the paged pool from ``current_omni_platform.get_free_memory()`` and turns
that whole budget into blocks. Neuron has no free-memory query, and the memory the compiled
graphs take is only known after the warm-up, which runs on the pool. So the Neuron runner sizes
the pool exactly from the pipeline's KV spec instead: upstream's own per-session requirement
(sink and window frames, the in-flight chunk, upstream's headroom frames and scratch blocks,
cross-attention and model-owned state) for the sessions that fit. The device bound is::

    core_hbm = stack_hbm // get_logical_cores_per_hbm_stack()     # half a stack at LNC 1
    kv_limit = max(core_hbm - resident_weights, 0)

Upstream's admission picks the sessions (up to the pipeline's ``session_capacity``) within
``ar_diffusion_kv_config.gpu_memory_fraction`` of ``kv_limit``; the pool is then exactly those
sessions' requirement (:func:`session_requirement_bytes`), and the rest of the core's HBM is left
for the graphs. A pool whose graphs do not fit fails the warm-up, which fails the load.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass
from inspect import signature

import torch
from vllm_neuron import envs

from vllm_omni_neuron.lite_compat import get_platform_family

logger = logging.getLogger(__name__)

_GIB = 1 << 30


def logical_cores_per_hbm_stack() -> int:
    """Logical NeuronCores sharing one HBM stack on the detected platform."""
    from vllm_neuron.utils.hardware_config import get_logical_cores_per_hbm_stack

    # Older dependency images expose the Trn2/Trn3-only, zero-argument API.
    if "platform_family" not in signature(get_logical_cores_per_hbm_stack).parameters:
        return get_logical_cores_per_hbm_stack()
    return get_logical_cores_per_hbm_stack(get_platform_family())


@dataclass(frozen=True)
class KVBudget:
    """One rank's KV sizing (bytes): the logical core's HBM, the resident weights, the bound they
    leave for the KV state, and (once sized) the pool's sessions and bytes."""

    core_hbm_bytes: int
    resident_bytes: int
    sessions: int = 0
    kv_bytes: int = 0

    @property
    def kv_limit_bytes(self) -> int:
        return max(self.core_hbm_bytes - self.resident_bytes, 0)

    @property
    def left_bytes(self) -> int:
        """HBM left for the graphs and the runtime once the KV state is allocated."""
        return self.core_hbm_bytes - self.resident_bytes - self.kv_bytes

    def formula(self) -> str:
        text = (
            f"{self.core_hbm_bytes / _GIB:.2f} GiB logical-core HBM - "
            f"{self.resident_bytes / _GIB:.2f} GiB resident weights"
        )
        if not self.sessions:
            return f"{text} = {self.kv_limit_bytes / _GIB:.2f} GiB for the KV state and the graphs"
        return (
            f"{text} - {self.kv_bytes / _GIB:.2f} GiB KV state ({self.sessions} session(s)) = "
            f"{self.left_bytes / _GIB:.2f} GiB left for the graphs"
        )


def kv_limit(stack_hbm_bytes: int, *, resident_bytes: int) -> KVBudget:
    """The rank's device bound for the KV state (module docstring)."""
    core_hbm = int(stack_hbm_bytes) // logical_cores_per_hbm_stack()
    return KVBudget(core_hbm, int(resident_bytes))


def _managed_blocks(cache, sessions: int) -> int:
    """Upstream's managed-block requirement of ``sessions`` resident sessions (non-segmented):
    every session's sink and window frames, one in-flight chunk, two headroom frames."""
    resident_frames = cache.config.sink_chunks + cache.config.window_chunks
    per_frame = cache.blocks_per_frame
    return (
        cache.num_local_kv_branches
        * (sessions * resident_frames * per_frame + cache.frames_per_block * per_frame)
        + 2 * per_frame
    )


def session_requirement_bytes(cache, sessions: int) -> tuple[int, int]:
    """``(bytes, managed_blocks)`` upstream's admission requires for ``sessions`` sessions of
    ``cache`` (an ``ARDiffusionKVCache`` built for the same spec): scratch and history staging,
    per-session cross-attention and model-owned state, and the managed blocks."""
    page = cache.spec.page_size_bytes * cache.num_layers
    blocks = _managed_blocks(cache, sessions)
    total = (
        cache.scratch_reserved_bytes
        + cache.history_staging_reserved_bytes
        + sessions * cache.cross_attention_bytes_per_session
        + sessions * cache.model_owned_state_bytes_per_session
        + blocks * page
    )
    return int(total), blocks


def _on_device(tensor: torch.Tensor) -> bool:
    """Whether ``tensor`` is on the device that the pipeline runs on (the host in CPU mode)."""
    if tensor.is_meta:
        return False
    return envs.VLLM_NEURON_CPU_MODE or tensor.device.type != "cpu"


def resident_tensor_bytes(modules: Iterable[torch.nn.Module]) -> int:
    """Bytes of the parameters and buffers of ``modules`` on the device, each storage once (a
    tied or shared weight is one storage)."""
    seen: set[int] = set()
    total = 0
    for module in modules:
        for tensor in (*module.parameters(), *module.buffers()):
            if not _on_device(tensor):
                continue
            storage = tensor.untyped_storage()
            key = storage.data_ptr()
            if key in seen:
                continue
            seen.add(key)
            total += storage.nbytes()
    return total


def log_device_hbm(stage: str) -> tuple[int, int] | None:
    """Print this process's device HBM (``[neuron-hbm] <stage> used=... free=...`` GiB, the
    Neuron runtime's ``get_vnc_memory_stats``: the memory this process holds on its core's HBM
    stack; ``free`` is the stack's size minus that, so at LNC 1 it does not see the sibling
    core). Printed, not logged, so it also reaches the output of spawned workers without a
    logging setup. Returns ``(used, free)`` bytes, or ``None`` where the runtime cannot report it.

    Called once the model is on the device, so the process's runtime is up: ``Runtime()``
    attaches to it (on every backend) and the query only reads.
    """
    try:
        used, free = torch.classes.neuron.Runtime().get_vnc_memory_stats()
    except Exception:  # noqa: BLE001 - CPU, or a runtime without the query
        logger.debug("No device HBM report for %s", stage, exc_info=True)
        return None
    print(
        f"[neuron-hbm] {stage} used={used / 2**30:.3f} GiB free={free / 2**30:.3f} GiB",
        flush=True,
    )
    return int(used), int(free)
