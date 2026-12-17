# SPDX-License-Identifier: Apache-2.0
"""The LingBot-World stage executor: upstream's multiprocess executor plus the role workers.

The stage config selects it with ``distributed_executor_backend``. vLLM-Omni's diffusion workers
are daemonic and cannot start processes, so the executor, in the stage process, starts the
role-worker world (:class:`.role_workers.RoleWorkerProcesses`) before the DiT workers and hands
DiT rank 0 the world's queues on ``od_config``. Upstream's worker monitor and shutdown cover the
role workers with the DiT workers: a dead role worker fails the executor. While the DiT workers
start (before that monitor runs), the executor reports a role worker's exit to DiT rank 0, which
is waiting for the role workers to be ready. When ``lingbot_aux.roles`` lists the DiT's own devices
(monolithic serving, :func:`.role_workers.monolithic_grid`) there are no role workers: ENCODE /
DECODE run in the pipeline on the DiT workers and the executor is upstream's.
"""

# TODO: drop this executor (upstream's default) once ENCODE / DECODE move to separate engine
# stages, when vLLM-Omni streams diffusion stages (per-chunk hand-off and session.interaction
# across stages).

from __future__ import annotations

import multiprocessing.connection
import os
import threading
import time

from vllm.logger import init_logger
from vllm_omni.diffusion.executor.multiproc_executor import MultiprocDiffusionExecutor

from vllm_omni_neuron import env_profiles
from vllm_omni_neuron.diffusion.models.lingbot_world.role_workers import (
    ROLE_CHANNELS_ATTR,
    RoleWorkerProcesses,
    serving_placement,
)

logger = init_logger(__name__)

_JOIN_GRACE_S = 30.0


def _model_dir(model: str) -> str:
    if os.path.isdir(model):
        return model
    from huggingface_hub import snapshot_download

    return snapshot_download(model)


_NEURON_SYSFS = "/sys/devices/virtual/neuron_device"


def _instance_logical_cores() -> int | None:
    """The instance's logical NeuronCores at the current LNC (the driver's per-device physical
    core counts), or ``None`` where the driver does not report them. A container's sysfs may
    list devices it was not given, so the count is an upper bound: the check is best effort."""
    import glob

    from vllm_neuron.utils.hardware_config import get_logical_nc_config

    physical = 0
    for device in glob.glob(os.path.join(_NEURON_SYSFS, "neuron*")):
        try:
            with open(os.path.join(device, "core_count")) as f:
                physical += int(f.read().strip())
        except (OSError, ValueError):
            return None
    return physical // get_logical_nc_config() if physical else None


def _check_placement(world, cores: int | None) -> None:
    """The role workers' cores must exist at the current LNC (cores 64-79 need LNC 1 on a
    trn2.48xlarge: 64 logical cores at LNC 2)."""
    if cores is None:
        logger.warning("LingBot role placement not checked: no core count from the Neuron driver")
        return
    beyond = [c for c in world.cores if c >= cores]
    if beyond:
        from vllm_neuron.utils.hardware_config import get_logical_nc_config

        raise ValueError(
            f"LingBot role workers on cores {list(world.cores)} need {max(world.cores) + 1} "
            f"logical cores; the instance has {cores} at NEURON_LOGICAL_NC_CONFIG="
            f"{get_logical_nc_config()}: place model_config.lingbot_aux.roles within them, or "
            "use LNC 1"
        )


def _watch_start(roles: RoleWorkerProcesses, done: threading.Event) -> threading.Thread:
    """Until ``done``: post an exited role worker's exit code to DiT rank 0 as a start error."""
    pending = {p.sentinel: (rank, p) for rank, p in enumerate(roles.processes)}

    def watch() -> None:
        while pending and not done.is_set():
            try:
                ready = multiprocessing.connection.wait(list(pending), timeout=1.0)
            except OSError:
                return
            for sentinel in ready:
                rank, proc = pending.pop(sentinel)
                # The sentinel fires at exit; the exit status can be collected a moment later.
                proc.join(timeout=5)
                code = "unknown" if proc.exitcode is None else proc.exitcode
                roles.channels.outbox.put(
                    ("error", -1, rank, f"role worker {proc.name} exited (code {code})")
                )

    thread = threading.Thread(target=watch, daemon=True, name="lingbot-role-start-watch")
    thread.start()
    return thread


def _stop(roles: RoleWorkerProcesses) -> None:
    """Ask the role workers to exit, then terminate the stragglers (one shared deadline)."""
    roles.request_shutdown()
    deadline = time.monotonic() + _JOIN_GRACE_S
    for proc in roles.processes:
        proc.join(timeout=max(0.0, deadline - time.monotonic()))
    for proc in roles.processes:
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=5)


class LingBotWorldExecutor(MultiprocDiffusionExecutor):
    """:class:`MultiprocDiffusionExecutor` that starts LingBot-World's role workers first."""

    def _launch_workers(self, broadcast_handle, wake_events):
        od_config = self.od_config
        # The serving defaults (LNC 1, the compiler settings and budgets),
        # before any worker starts; a caller's own values win.
        env_profiles.apply(env_profiles.lingbot_world_defaults())
        from vllm_omni.diffusion.models.utils import _load_json

        from vllm_omni_neuron.diffusion.models.lingbot_world.pipeline_lingbot_world import (
            LingBotNeuronConfig,
        )

        config = LingBotNeuronConfig.from_model_config(dict(od_config.model_config or {}))
        model = od_config.model
        try:
            vae_config = _load_json(model, "vae/config.json", local_files_only=os.path.isdir(model))
        except FileNotFoundError:
            raise ValueError(
                f"{model}: the checkpoint's vae/config.json is required for the LingBot "
                "placement check"
            ) from None
        geometry = config.placement_geometry(vae_config)
        grid, world = serving_placement(
            config.aux, geometry=geometry, world_size=int(od_config.parallel_config.world_size)
        )
        if grid is not None:
            # The roles on the DiT's own devices (monolithic serving): ENCODE / DECODE run in
            # the pipeline on the DiT workers.
            logger.info("LingBot ENCODE / DECODE run in the DiT's %d ranks", world.world_size)
            return super()._launch_workers(broadcast_handle, wake_events)
        _check_placement(world, _instance_logical_cores())
        roles = RoleWorkerProcesses(world, _model_dir(od_config.model))
        logger.info("LingBot role workers starting on cores %s", list(world.cores))
        started = threading.Event()
        watcher = _watch_start(roles, started)
        # Pickled into each DiT worker at its spawn (the queues are inherited there).
        setattr(od_config, ROLE_CHANNELS_ATTR, roles.channels)
        try:
            processes, result_handles = super()._launch_workers(broadcast_handle, wake_events)
        except BaseException:
            started.set()
            _stop(roles)
            raise
        finally:
            setattr(od_config, ROLE_CHANNELS_ATTR, None)
        started.set()
        watcher.join(timeout=5)
        self._role_workers = roles
        return processes + roles.processes, result_handles

    def shutdown(self) -> None:
        # Closed first: the worker monitor then reads the role workers' exits as a shutdown.
        self._closed = True
        roles = getattr(self, "_role_workers", None)
        if roles is not None:
            roles.request_shutdown()
        super().shutdown()
