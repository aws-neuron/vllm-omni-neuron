# SPDX-License-Identifier: Apache-2.0
"""The role workers of LingBot-World: its ENCODE and DECODE role instances beside the DiT.

One Neuron world on its own cores (``model_config.lingbot_aux.roles``; every role lists the
same devices), one process per core, hosts the pipeline's DECODE role (the streaming VAE
decode) and its ENCODE role (UMT5 and the condition encoder, on the decoder's VAE). The stage's
executor (:class:`.executor.LingBotWorldExecutor`) starts it beside the DiT workers
(:class:`RoleWorkerProcesses`); DiT rank 0 drives it through its queues
(:class:`LingBotRoleWorkers`). Chunk ``n``'s decode is submitted when the DiT finishes chunk
``n`` and collected after chunk ``n + 1`` is launched; a session's condition sequence is
encoded from session open, one chunk at a time between the decodes, up to the encoder's fixed
point.

Payloads (:mod:`.payload`, keyed ``{request}_{stage}_{chunk}``) travel through upstream's
``SharedMemoryConnector``, read and written by the world's rank 0, which shares inputs with the
other ranks. Per-rank queues carry the requests (with small inputs: tokens, the source image),
readiness, the payloads' connector handles and errors; every rank runs the requests in order.

When ``lingbot_aux.roles`` lists the DiT stage's own devices instead, no role-worker world
starts: ENCODE and DECODE run in the pipeline on the DiT's ranks (monolithic serving,
:func:`monolithic_grid`).

The top level is standard library only: the spawned children import it before they pin their
cores.
"""

from __future__ import annotations

import logging
import os
import queue
import threading
import time
import traceback
from collections.abc import Mapping
from dataclasses import dataclass, field

from vllm_omni_neuron.diffusion.models.lingbot_world import payload as P

logger = logging.getLogger(__name__)

_SHUTDOWN = "__shutdown__"
_DONE = object()
_ENV_LOCK = threading.Lock()

#: The upstream stage role (a ``DiffusionStageRole`` value) of each component.
COMPONENT_ROLES = {"text": "encode", "condition": "encode", "decode": "decode"}
_ROLE_STAGES = {"encode": P.ENCODE_STAGE, "decode": P.DECODE_STAGE}
#: The keys of a component's placement entry.
_ENTRY_KEYS = {
    "text": frozenset({"devices", "parallel_config", "model_config"}),
    "condition": frozenset({"devices", "model_config"}),
    "decode": frozenset({"devices", "model_config"}),
}

#: trn2.48xlarge at LNC 1 (the DiT owns cores 0-63): UMT5 TP16 and the VAE on a 2 x 8 grid.
DEFAULT_ROLES = {
    "text": {"devices": "64-79", "parallel_config": {"tensor_parallel_size": 16}},
    "condition": {"devices": "64-79", "model_config": {"lingbot_vae_grid": [2, 8]}},
    "decode": {"devices": "64-79", "model_config": {"lingbot_vae_grid": [2, 8]}},
}

#: The VAE grids the role workers serve on Neuron (``lingbot_vae_grid`` of the condition and
#: decode entries), the two with device runs: 2 x 8 (16 cores, UMT5 TP16) and 2 x 4 (8 cores,
#: UMT5 TP8). CPU mode serves any grid that covers the role workers.
SUPPORTED_VAE_GRIDS = ([2, 8], [2, 4])

DEFAULT_AUX = {
    "roles": DEFAULT_ROLES,
    "base_port": 47310,
    "root_comm_base_port": 63410,
}


@dataclass(frozen=True)
class RoleWorld:
    """The role workers' Neuron world (one rank per core at LNC 1) and its roles' config."""

    cores: tuple[int, ...]
    master_port: int
    root_comm_port: int
    model_config: dict = field(default_factory=dict)

    @property
    def world_size(self) -> int:
        return len(self.cores)


#: The ``od_config`` attribute that carries the role-worker queues to DiT rank 0.
ROLE_CHANNELS_ATTR = "lingbot_role_channels"


@dataclass
class RoleChannels:
    """The role-worker world's queues: one inbox per rank, the shared outbox, and the highest
    request seq the parent abandoned. Handed to DiT rank 0 on ``od_config`` at its spawn."""

    inboxes: list
    outbox: object
    cancelled: object


def parse_cores(value) -> tuple[int, ...]:
    """``"64,65"`` / ``"64-79"`` / ``[64, 65]`` -> ``(64, 65, ...)``."""
    if isinstance(value, (list, tuple)):
        return tuple(int(v) for v in value)
    cores: list[int] = []
    for part in str(value).split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = part.split("-")
            cores.extend(range(int(lo), int(hi) + 1))
        elif part:
            cores.append(int(part))
    return tuple(cores)


def _cpu_mode() -> bool:
    """Whether the plugin runs without Neuron hardware (``VLLM_NEURON_CPU_MODE``)."""
    from vllm_neuron import envs

    return bool(envs.VLLM_NEURON_CPU_MODE)


def role_world(aux_config: dict, *, geometry: dict) -> RoleWorld:
    """The role-worker world of a ``lingbot_aux`` config, validated.

    ``geometry`` (``ar_diffusion_height`` / ``ar_diffusion_width``) is the DiT stage's.
    """
    unknown = sorted(set(aux_config) - set(DEFAULT_AUX))
    if unknown:
        raise ValueError(f"unknown lingbot_aux keys {unknown} (known: {sorted(DEFAULT_AUX)})")
    roles = aux_config.get("roles") or DEFAULT_ROLES
    if not isinstance(roles, Mapping):
        raise ValueError("lingbot_aux.roles must map the components text, condition, decode")
    unknown = sorted(set(roles) - set(COMPONENT_ROLES))
    if unknown:
        raise ValueError(
            f"lingbot_aux.roles: unknown components {unknown} (known: {list(COMPONENT_ROLES)})"
        )
    missing = [name for name in COMPONENT_ROLES if name not in roles]
    if missing:
        raise ValueError(f"lingbot_aux.roles: missing components {missing}")
    entries = {name: dict(roles[name] or {}) for name in COMPONENT_ROLES}
    cores = None
    for name, entry in entries.items():
        bad = sorted(set(entry) - _ENTRY_KEYS[name])
        if bad:
            raise ValueError(f"lingbot_aux.roles.{name}: unknown keys {bad}")
        devices = parse_cores(entry.get("devices") or ())
        if not devices:
            raise ValueError(f"lingbot_aux.roles.{name} needs devices")
        if len(set(devices)) != len(devices):
            raise ValueError(f"lingbot_aux.roles.{name}: repeated devices {list(devices)}")
        if cores is not None and devices != cores:
            raise ValueError(
                f"lingbot_aux.roles: {name} lists devices {list(devices)}, not {list(cores)}: "
                "every role runs in the one role-worker world"
            )
        cores = devices
    world = len(cores)
    parallel = dict(entries["text"].get("parallel_config") or {})
    if set(parallel) - {"tensor_parallel_size"}:
        raise ValueError(f"lingbot_aux.roles.text.parallel_config: unknown keys {sorted(parallel)}")
    if int(parallel.get("tensor_parallel_size") or world) != world:
        raise ValueError(
            f"lingbot_aux.roles.text: tensor_parallel_size {parallel['tensor_parallel_size']} != "
            f"its {world} devices (UMT5 is tensor-parallel over the whole world)"
        )
    model_config = {
        k: geometry[k] for k in ("ar_diffusion_height", "ar_diffusion_width") if k in geometry
    }
    grids = []
    for name in COMPONENT_ROLES:
        own = dict(entries[name].get("model_config") or {})
        if name != "text":
            if not own.get("lingbot_vae_grid"):
                raise ValueError(
                    f"lingbot_aux.roles.{name}: give lingbot_vae_grid ([2, 8] on 16 devices or "
                    "[2, 4] on 8)"
                )
            grid = [int(v) for v in own["lingbot_vae_grid"]]
            if len(grid) != 2 or grid[0] * grid[1] != world:
                raise ValueError(
                    f"lingbot_aux.roles.{name}: lingbot_vae_grid {grid} does not cover its "
                    f"{world} devices"
                )
            own["lingbot_vae_grid"] = grid
            grids.append(grid)
        model_config.update(own)
    if grids[0] != grids[1]:
        raise ValueError(
            f"lingbot_aux.roles: condition grid {grids[0]} != decode grid {grids[1]} (one VAE)"
        )
    port = int(aux_config.get("base_port", DEFAULT_AUX["base_port"]))
    root = int(aux_config.get("root_comm_base_port", DEFAULT_AUX["root_comm_base_port"]))
    return RoleWorld(cores, port, root, model_config)


# --------------------------------------------------------------------------- monolithic serving

#: The VAE grids monolithic serving is validated with on device: what this gates is the grid
#: (8 x 8 over a 64-rank DiT, TP8 x CP8). Whether a frame size splits into it is the geometry
#: checks' of :func:`monolithic_grid` (and the model's own size support); a grid that passes them
#: but is not listed is refused as not validated.
VALIDATED_MONOLITHIC_VAE_GRIDS = frozenset({(8, 8)})


def _span(cores) -> str:
    """``(5, 0, 1, 2)`` -> ``"0-2,5"``."""
    runs: list[list[int]] = []
    for core in sorted(set(cores)):
        if runs and core == runs[-1][1] + 1:
            runs[-1][1] = core
        else:
            runs.append([core, core])
    return ",".join(str(lo) if lo == hi else f"{lo}-{hi}" for lo, hi in runs)


def dit_cores(world_size: int) -> tuple[int, ...]:
    """The DiT stage's cores, one per rank: ``NEURON_VISIBLE_DEVICES`` (set from the stage's
    ``devices``), else cores ``0`` to ``world_size - 1`` (vLLM Neuron's default). LingBot serves
    one replica, so the stage's devices are its ``world_size`` ranks' cores. Raises when they
    repeat a core or do not give each rank one core."""
    value = os.environ.get("NEURON_VISIBLE_DEVICES", "").strip()
    cores = parse_cores(value) if value else tuple(range(world_size))
    repeated = sorted({c for c in cores if cores.count(c) > 1})
    if repeated:
        raise ValueError(
            f"the DiT stage's devices repeat cores {_span(repeated)}: give the stage one device "
            "per rank"
        )
    if len(cores) != world_size:
        raise ValueError(
            f"the DiT stage's devices {_span(cores)} are {len(cores)} cores for its "
            f"{world_size} ranks: give the stage one device per rank"
        )
    return cores


def monolithic_grid(
    world: RoleWorld, *, dit_cores: tuple[int, ...], geometry: dict
) -> tuple[int, int] | None:
    """The serving placement of the roles' world (:func:`role_world`) beside the DiT stage's
    ``dit_cores``: ``None`` when the roles are on other cores (disaggregated serving), the VAE
    grid ``(n_h, n_w)`` when they are on exactly the DiT's cores (monolithic serving: UMT5
    tensor-parallel over the DiT's ranks, the grid one block per rank; :func:`role_world` has
    checked that it covers them). ``geometry``: ``ar_diffusion_height`` / ``ar_diffusion_width``
    and the VAE's ``vae_scale_factor_spatial``. Raises for a placement LingBot does not serve:

    * the roles' devices overlap the DiT's in part: UMT5 and the VAE on some of the DiT's cores
      do not fit in device memory beside the DiT's K/V pool;
    * the width does not split into whole latent cells per block, the height is not whole
      latent rows, or its padding (``SpatialShardContext.pad_to_grid``, the encoder's pixel rows
      and the decoder's latent rows) would reach past the last grid row;
    * a grid not in :data:`VALIDATED_MONOLITHIC_VAE_GRIDS`.

    The check runs before any core loads.
    """
    roles, dit = set(world.cores), set(dit_cores)
    if not roles & dit:
        return None
    if roles != dit:
        raise ValueError(
            f"lingbot_aux.roles: devices {_span(world.cores)} overlap the DiT's devices "
            f"{_span(dit_cores)} in part: list the DiT's devices (monolithic serving) or cores "
            "beside them (disaggregated serving); UMT5 and the VAE on some of the DiT's cores do "
            "not fit in device memory beside the DiT's K/V pool"
        )
    n_h, n_w = (int(v) for v in world.model_config["lingbot_vae_grid"])
    height, width = int(geometry["ar_diffusion_height"]), int(geometry["ar_diffusion_width"])
    cell = int(geometry["vae_scale_factor_spatial"])
    if width % (cell * n_w):
        raise ValueError(
            f"the {n_h} x {n_w} VAE grid splits width {width} into blocks whose sides do not "
            f"divide by {cell}"
        )
    if height % cell:
        raise ValueError(f"height {height} is not a whole number of {cell}-pixel latent rows")
    from vllm_omni_neuron.diffusion.distributed.autoencoders.wan_spatial_shard import (
        SpatialShardContext,
    )

    ctx = SpatialShardContext(n_h=n_h, n_w=n_w, rank=0, all_gather=None)
    try:
        ctx.pad_to_grid(height, cell)  # the encoder's pixel rows
        ctx.pad_to_grid(height // cell)  # the decoder's latent rows
    except ValueError:
        raise ValueError(
            f"the {n_h} x {n_w} VAE grid cannot pad height {height}: the pad rows would reach "
            "past the last grid row"
        ) from None
    if (n_h, n_w) not in VALIDATED_MONOLITHIC_VAE_GRIDS:
        validated = ", ".join(
            f"[{a}, {b}] on {a * b} devices" for a, b in sorted(VALIDATED_MONOLITHIC_VAE_GRIDS)
        )
        raise ValueError(
            f"lingbot_aux.roles: lingbot_vae_grid [{n_h}, {n_w}] on the DiT's {world.world_size} "
            f"devices is not device-validated for monolithic serving: give {validated}"
        )
    return n_h, n_w


def _check_disaggregated_grid(world: RoleWorld) -> None:
    """Disaggregated serving's VAE grid must be one of :data:`SUPPORTED_VAE_GRIDS` on Neuron
    (CPU mode builds any grid that covers the role workers)."""
    grid = list(world.model_config["lingbot_vae_grid"])
    if grid not in SUPPORTED_VAE_GRIDS and not _cpu_mode():
        raise ValueError(
            f"lingbot_aux.roles: lingbot_vae_grid {grid} is not supported: give [2, 8] on 16 "
            "devices or [2, 4] on 8"
        )


def serving_placement(
    aux_config: dict, *, geometry: dict, world_size: int
) -> tuple[tuple[int, int] | None, RoleWorld]:
    """The FULL stage's ENCODE / DECODE placement, validated before any core loads: the roles'
    world of ``aux_config`` (``lingbot_aux``, :func:`role_world`) and, when it is on the DiT
    stage's devices (:func:`dit_cores` of its ``world_size`` ranks), the monolithic VAE grid
    (:func:`monolithic_grid`; ``None``: disaggregated serving). Monolithic serving's DiT ranks
    are physical cores: it needs LNC 1."""
    world = role_world(aux_config, geometry=geometry)
    grid = monolithic_grid(world, dit_cores=dit_cores(world_size), geometry=geometry)
    if grid is None:
        _check_disaggregated_grid(world)
    if grid is not None:
        from vllm_neuron.utils.hardware_config import get_logical_nc_config

        lnc = get_logical_nc_config()
        if lnc != 1:
            raise ValueError(
                "LingBot monolithic serving needs one logical core per physical core; "
                f"NEURON_LOGICAL_NC_CONFIG is {lnc}: set NEURON_LOGICAL_NC_CONFIG=1"
            )
    return grid, world


# --------------------------------------------------------------------------- payloads


def _ms(metadata: dict) -> float:
    """A payload's own ``seconds`` in ms."""
    return round(float(metadata.get("seconds", 0.0)) * 1e3, 2)


def _connector():
    """Upstream's shared-memory connector."""
    from vllm_omni.distributed.omni_connectors.factory import OmniConnectorFactory
    from vllm_omni.distributed.omni_connectors.utils.config import ConnectorSpec

    return OmniConnectorFactory.create_connector(
        ConnectorSpec(name="SharedMemoryConnector", extra={})
    )


def _put(connector, stage: int, request_id: str, chunk, payload: dict) -> dict:
    """Publish a ``stage`` payload (E or D to the DiT, the DiT to D); returns its handle."""
    key = P.payload_key(request_id, stage, chunk)
    to = P.DECODE_STAGE if stage == P.DENOISE_STAGE else P.DENOISE_STAGE
    ok, _, meta = connector.put(str(stage), str(to), key, payload)
    if not ok:
        raise RuntimeError(f"connector rejected payload {key}")
    return {"key": key, "shm": meta}


def _take(connector, handle: dict) -> dict:
    """Read (and consume) the payload of ``handle``."""
    result = connector.get("", "", handle["key"], handle["shm"])
    if result is None:
        raise RuntimeError(f"payload {handle['key']} is not available")
    return result[0]


# ------------------------------------------------------------------------------ worker side


def _init_world(world: RoleWorld, rank: int):
    """Pin this child to its core and join the world."""
    # A diffusion worker's device mask (vLLM pins workers by NEURON_VISIBLE_DEVICES) would
    # override this child's own core.
    os.environ.pop("NEURON_VISIBLE_DEVICES", None)
    os.environ.update(
        {
            "NEURON_RT_VISIBLE_CORES": str(world.cores[rank]),
            "NEURON_RT_NUM_CORES": "1",
            "NEURON_RT_ROOT_COMM_ID": f"127.0.0.1:{world.root_comm_port}",
            "MASTER_ADDR": "127.0.0.1",
            "MASTER_PORT": str(world.master_port),
            "RANK": str(rank),
            "LOCAL_RANK": str(rank),
            "WORLD_SIZE": str(world.world_size),
            "LOCAL_WORLD_SIZE": str(world.world_size),
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }
    )
    import torch
    import torch.distributed as dist
    from vllm_neuron import envs
    from vllm_neuron.envs import get_dist_backend
    from vllm_neuron.parallel.neuron_parallel_state import (
        initialize_neuron_parallel_state,
        stamp_spmd_rank_tensors,
    )

    torch.set_num_threads(1)
    # Inference only: without this the first compiled VAE call traces an autograd graph, which
    # the Lite backend rejects around the halo collectives ("doesn't support events").
    torch.set_grad_enabled(False)
    dist.init_process_group(
        get_dist_backend(),
        init_method=f"tcp://127.0.0.1:{world.master_port}",
        rank=rank,
        world_size=world.world_size,
    )
    initialize_neuron_parallel_state(tp_global_ranks=list(range(world.world_size)), local_rank=rank)
    device = torch.device("cpu" if envs.VLLM_NEURON_CPU_MODE else "neuron:0")
    stamp_spmd_rank_tensors(device)
    import vllm_omni.diffusion.distributed.parallel_state as omni_ps

    if getattr(omni_ps, "_WORLD", None) is None:
        omni_ps.init_distributed_environment(
            world_size=world.world_size, rank=rank, local_rank=rank, backend=get_dist_backend()
        )
    return device


def build_role(
    stage_role: str, world: RoleWorld, model_path: str, device, shared_vae=None, shared_ctx=None
):
    """A role instance of the LingBot pipeline in the initialized world."""
    from types import SimpleNamespace

    import torch

    from vllm_omni_neuron.diffusion.models.lingbot_world.pipeline_lingbot_world import (
        NeuronLingBotWorldPipeline,
    )

    od_config = SimpleNamespace(
        model=model_path,
        stage_id=_ROLE_STAGES[stage_role],
        stage_role=stage_role,
        model_stage=stage_role,
        model_config=dict(world.model_config),
        dtype=torch.bfloat16,
        device=device,
    )
    return NeuronLingBotWorldPipeline(
        od_config=od_config, shared_vae=shared_vae, shared_ctx=shared_ctx
    )


class RoleHost:
    """One rank's DECODE and ENCODE instances behind the role workers' requests.

    ``build(stage_role, shared_vae=None, shared_ctx=None)`` makes a role instance (tests pass
    stand-ins).
    """

    def __init__(self, world: RoleWorld, rank: int, build) -> None:
        self.rank = rank
        self.world_size = world.world_size
        self.connector = _connector() if rank == 0 else None
        self.decode = build("decode")
        # The condition encoder runs on the decoder's VAE and context: one set of row / column
        # groups for both.
        decoder = getattr(self.decode, "decoder", None)
        self.encode = build(
            "encode", shared_vae=self.decode.vae, shared_ctx=getattr(decoder, "ctx", None)
        )

    def share(self, obj):
        """Rank 0's ``obj`` on every rank (one rank: ``obj`` itself)."""
        if self.world_size == 1:
            return obj
        import torch.distributed as dist

        box = [obj if self.rank == 0 else None]
        dist.broadcast_object_list(box, src=0)
        return box[0]

    def encode_steps(self, session_id, image, emit, stop=None, chunks=None):
        def publish(payload):
            chunk = payload[P.CONDITIONING_METADATA]["chunk_index"]
            emit(_put(self.connector, P.ENCODE_STAGE, session_id, chunk, payload))

        return self.encode.encode_condition_steps(session_id, image, publish, stop, chunks=chunks)

    def __call__(self, cmd, payload):
        if cmd == "decode":
            data = _take(self.connector, payload) if self.rank == 0 else None
            out = self.decode.decode_payload(self.share(data))
            if self.rank != 0:
                return None
            meta = out[P.VIDEO_METADATA]
            return _put(
                self.connector, P.DECODE_STAGE, meta["session_id"], meta["chunk_index"], out
            )
        if cmd == "release":
            self.decode.release_decode_session(payload)
            return None
        if cmd == "encode_prompt":
            request_id, input_ids, attention_mask = payload
            out = self.encode.encode_prompt_payload(request_id, input_ids, attention_mask)
            if self.rank != 0:
                return None
            return _put(self.connector, P.ENCODE_STAGE, request_id, P.PROMPT_CHUNK, out)
        raise ValueError(f"unknown role-worker command {cmd!r}")


def _rank0_choice(value: int) -> int:
    """Rank 0's ``value`` on every rank of the world."""
    import torch

    from vllm_omni_neuron.diffusion.models.lingbot_world import dist as lingbot_dist

    t = torch.tensor([value], dtype=torch.int32)
    return int(lingbot_dist.broadcast_cpu_from_rank0(t, (1,), torch.int32)[0])


def _serve(role, rank: int, inbox, outbox, cancelled) -> bool:
    """Serve requests in order; run session encodes one chunk at a time between them.

    Returns ``True`` after a shutdown request, ``False`` after a failure: a request or an encode
    chunk that raised is reported and ends the loop, since the world's ranks may then disagree
    on their collectives (the caller exits, and the executor's monitor fails the engine).

    With no encode active, every rank takes the next request (all inboxes get the same
    requests in the same order). While one is active, rank 0 chooses before each step -- the
    next queued request if one has arrived (a decode waits behind at most one encode chunk),
    else one more encode chunk -- and broadcasts the choice, so every rank issues the same
    collectives in the same order. An idle world never waits in a collective.
    """
    encodes: list = []  # [(seq, generator)], oldest first

    def handle(seq, cmd, payload) -> bool | None:
        """``True``: go on; ``False``: shut down; ``None``: failed."""
        if cmd == _SHUTDOWN:
            return False
        try:
            if cmd == "encode_session":
                session_id, image, chunks = payload

                def emit(chunk_handle, seq=seq):
                    outbox.put(("partial", seq, rank, chunk_handle))

                def stop(seq=seq):
                    return cancelled is not None and cancelled.value >= seq

                encodes.append((seq, role.encode_steps(session_id, image, emit, stop, chunks)))
                return True
            result = role(cmd, payload)
        except BaseException:  # noqa: BLE001 - surface the failure on the request
            outbox.put(("error", seq, rank, traceback.format_exc()))
            return None
        if rank == 0:
            outbox.put(("ok", seq, rank, result))
        return True

    while True:
        if not encodes or _rank0_choice(0 if rank != 0 or inbox.empty() else 1):
            go_on = handle(*inbox.get())
            if go_on is None:  # failed
                return False
            if go_on is False:  # shutdown
                return True
            continue
        seq, steps = encodes[0]
        try:
            done = next(steps, _DONE) is _DONE
        except BaseException:  # noqa: BLE001 - the encode ends with its error
            outbox.put(("error", seq, rank, traceback.format_exc()))
            return False
        if done:
            encodes.pop(0)
            if rank == 0:
                outbox.put(("ok", seq, rank, None))


def _worker_main(world: RoleWorld, rank: int, model_path: str, inbox, outbox, cancelled) -> None:
    """Child entry point: build the role instances, report readiness, then serve requests."""
    try:
        device = _init_world(world, rank)
        host = RoleHost(
            world,
            rank,
            lambda role, **kw: build_role(role, world, model_path, device, **kw),
        )
    except BaseException:  # noqa: BLE001 - report every start-up failure to the parent
        outbox.put(("error", -1, rank, traceback.format_exc()))
        return
    from vllm_omni_neuron.diffusion.ar_diffusion.memory import log_device_hbm

    log_device_hbm(f"role workers rank {rank} (core {world.cores[rank]}) after warm-up")
    outbox.put(("ready", -1, rank, None))
    if not _serve(host, rank, inbox, outbox, cancelled):
        # Fatal: deliver the error report, then exit (the other ranks' next collective fails,
        # and the executor's worker monitor fails the engine).
        outbox.close()
        flush = threading.Thread(target=outbox.join_thread, daemon=True)
        flush.start()
        flush.join(timeout=30)
        os._exit(1)
    import torch.distributed as dist

    if dist.is_initialized():
        dist.destroy_process_group()


# ------------------------------------------------------------------------------ parent side


class RoleWorkerProcesses:
    """The role-worker world's processes, started by the stage's executor.

    vLLM-Omni's diffusion workers are daemonic, and a daemonic process cannot start children,
    so the executor (in the stage process) starts the world beside the DiT workers, as vLLM and
    vLLM-Omni start their own workers: daemonic leaf processes, watched by the executor's
    worker monitor and stopped by its shutdown.
    """

    def __init__(self, world: RoleWorld, model_path: str) -> None:
        import multiprocessing as mp

        ctx = mp.get_context("spawn")
        self.world = world
        self.channels = RoleChannels(
            inboxes=[ctx.Queue() for _ in world.cores],
            outbox=ctx.Queue(),
            cancelled=ctx.Value("q", 0),
        )
        self.processes = []
        # The children read their environment at exec time: start them on the world's first
        # core (the rest is set in _init_world), not on the stage process's devices.
        with _ENV_LOCK:
            saved = os.environ.get("NEURON_RT_VISIBLE_CORES")
            os.environ["NEURON_RT_VISIBLE_CORES"] = str(world.cores[0])
            try:
                for rank, inbox in enumerate(self.channels.inboxes):
                    proc = ctx.Process(
                        target=_worker_main,
                        args=(
                            world,
                            rank,
                            model_path,
                            inbox,
                            self.channels.outbox,
                            self.channels.cancelled,
                        ),
                        name=f"lingbot-role-{rank}",
                        daemon=True,
                    )
                    proc.start()
                    self.processes.append(proc)
            except BaseException:
                # The ranks already started would wait in their world's rendezvous: stop them.
                for proc in self.processes:
                    proc.kill()
                    proc.join(timeout=5)
                raise
            finally:
                if saved is None:
                    os.environ.pop("NEURON_RT_VISIBLE_CORES", None)
                else:
                    os.environ["NEURON_RT_VISIBLE_CORES"] = saved

    def request_shutdown(self) -> None:
        """Ask every rank to exit after its current request (the executor joins them)."""
        request_shutdown(self.channels)


def request_shutdown(channels: RoleChannels) -> None:
    """Ask every rank to exit after its current request. Best effort and idempotent: a queue
    that is already closed means its rank is gone."""
    for inbox in channels.inboxes:
        try:
            inbox.put((0, _SHUTDOWN, None))
        except Exception:  # noqa: BLE001 - a closed queue: the rank is gone
            pass


class RoleWorkersError(RuntimeError):
    """A role-worker request failed, timed out, or the world did not start."""


@dataclass
class _ConditionStream:
    seq: int
    latents: dict[int, object] = field(default_factory=dict)
    fixed_chunk: int | None = None
    started: float = field(default_factory=time.perf_counter)
    #: Per encoded chunk: the encoder's own time and the arrival time since the start (s).
    encode_seconds: list[float] = field(default_factory=list)
    arrival_seconds: list[float] = field(default_factory=list)

    def has(self, chunk: int) -> bool:
        """Whether ``chunk``'s condition is known (encoded, or at / after the fixed point)."""
        return chunk in self.latents or (self.fixed_chunk is not None and chunk >= self.fixed_chunk)

    def get(self, chunk: int):
        if self.fixed_chunk is not None and chunk >= self.fixed_chunk:
            return self.latents[self.fixed_chunk]
        return self.latents[chunk]


class LingBotRoleWorkers:
    """DiT rank 0's :class:`.aux_backend.LingBotAuxBackend`: the ENCODE / DECODE role instances
    in the role-worker world (:func:`role_world`), through the queues the executor started it
    with (:class:`RoleChannels`).

    Requests run in submission order on every rank; an abandoned request stops at its next
    chunk and whatever it still sends is unlinked. One session at a time: the pipeline's KV
    spec admits one, so the runner releases a session before it opens the next.
    """

    def __init__(
        self,
        world: RoleWorld,
        channels: RoleChannels,
        *,
        start_timeout: float = 4 * 3600,
        request_timeout: float = 3600,
        connector=None,
    ) -> None:
        self.world = world
        self.start_timeout = start_timeout
        self.request_timeout = request_timeout
        self.connector = connector if connector is not None else _connector()
        self._seq = 0
        self._results: dict[int, tuple[str, object]] = {}
        self._partials: dict[int, list] = {}
        self._abandoned: set[int] = set()
        self._conditions: dict[str, _ConditionStream] = {}
        self._prompts: dict[str, int] = {}
        self._decodes: dict[tuple[str, int], int] = {}
        self._vae_sessions: set[str] = set()  # sessions with decode state in the world
        # The roles' own times (ms) not yet reported (role_timings).
        self._prompt_ms: dict[str, float] = {}
        self._decode_ms: dict[tuple[str, int], float] = {}
        # Readiness (load + compile + warm-up, possibly long) is awaited on first use, so DiT
        # rank 0 does not hold up the DiT's own load and warm-up collectives meanwhile.
        self._started = time.monotonic()
        self._num_ready = 0
        self._ready = False
        self._inboxes = channels.inboxes
        self._outbox = channels.outbox
        # Highest request seq the parent abandoned (checked between encode chunks).
        self._cancelled = channels.cancelled

    # -- the world -----------------------------------------------------------------------

    def poll_ready(self, timeout: float) -> bool:
        """True once every rank has loaded, compiled and warmed up (waits up to ``timeout``)."""
        if self._ready:
            return True
        deadline = time.monotonic() + timeout
        while self._num_ready < self.world.world_size:
            if time.monotonic() - self._started > self.start_timeout:
                self._fail("LingBot role workers did not start in time")
            try:
                kind, _, rank, payload = self._outbox.get(
                    timeout=max(0.01, min(5.0, deadline - time.monotonic()))
                )
            except queue.Empty:
                if time.monotonic() >= deadline:
                    return False
                continue
            if kind == "error":
                self.shutdown()
                raise RoleWorkersError(f"role workers rank {rank} failed to start:\n{payload}")
            self._num_ready += kind == "ready"
        self._ready = True
        logger.info("LingBot role workers ready on cores %s", list(self.world.cores))
        return True

    def _submit(self, cmd: str, payload) -> int:
        while not self.poll_ready(60.0):
            pass
        self._seq += 1
        for inbox in self._inboxes:
            inbox.put((self._seq, cmd, payload))
        return self._seq

    def _store(self, kind, seq, rank, payload) -> None:
        if seq in self._abandoned:
            if kind in ("partial", "ok") and payload is not None:
                self.connector.cleanup(payload["key"])
            if kind in ("ok", "error"):
                self._abandoned.discard(seq)  # its last message
            return
        if kind == "partial":
            self._partials.setdefault(seq, []).append(payload)
        elif kind == "error":
            self._results[seq] = ("error", f"rank {rank}:\n{payload}")
        elif kind == "ok":
            self._results.setdefault(seq, ("ok", payload))

    def _fail(self, message: str) -> None:
        """Stop the role world and raise: a failed or stalled world cannot be resynced, and its
        exit fails the engine through the executor's worker monitor."""
        self.shutdown()
        raise RoleWorkersError(message)

    def _pump(self, deadline: float) -> None:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self._fail("LingBot role workers timed out")
            try:
                self._store(*self._outbox.get(timeout=min(remaining, 5.0)))
                return
            except queue.Empty:
                pass

    def _raise_failed(self, seq: int) -> None:
        kind, payload = self._results.get(seq, ("", None))
        if kind == "error":
            del self._results[seq]
            self._fail(f"LingBot role workers: request {seq} failed: {payload}")

    def _result(self, seq: int):
        deadline = time.monotonic() + self.request_timeout
        while seq not in self._results:
            self._pump(deadline)
        self._raise_failed(seq)
        return self._results.pop(seq)[1]

    def _abandon(self, seq: int) -> None:
        """Stop request ``seq`` at its next chunk boundary and drop whatever it still sends."""
        with self._cancelled.get_lock():
            self._cancelled.value = max(self._cancelled.value, seq)
        self._abandoned.add(seq)
        for handle in self._partials.pop(seq, []):
            self.connector.cleanup(handle["key"])
        kind, handle = self._results.pop(seq, ("", None))
        if kind == "ok" and handle is not None:
            self.connector.cleanup(handle["key"])

    # -- ENCODE --------------------------------------------------------------------------

    def submit_encode(
        self, request_id: str, *, image=None, prompt_tokens=None, chunks: int | None = None
    ) -> None:
        if image is not None:
            seq = self._submit("encode_session", (request_id, image.float().cpu(), chunks))
            self._conditions[request_id] = _ConditionStream(seq)
        if prompt_tokens is not None:
            input_ids, attention_mask = prompt_tokens
            self._prompts[request_id] = self._submit(
                "encode_prompt", (request_id, input_ids, attention_mask)
            )

    def prompt_embeds(self, request_id: str):
        data = _take(self.connector, self._result(self._prompts.pop(request_id)))
        self._prompt_ms[request_id] = _ms(data[P.CONDITIONING_METADATA])
        return data[P.PROMPT_EMBEDS]

    def condition(self, request_id: str, chunk: int):
        """Chunk ``chunk``'s condition latent (CPU fp32), waiting for it if necessary."""
        stream = self._conditions[request_id]
        self._drain(stream)
        deadline = time.monotonic() + self.request_timeout
        while not stream.has(chunk):
            while not self._partials.get(stream.seq):
                self._raise_failed(stream.seq)
                self._pump(deadline)
            self._record_condition(stream, self._partials[stream.seq].pop(0))
        return stream.get(chunk)

    def _drain(self, stream) -> None:
        """Take the stream's arrived chunks without blocking."""
        while True:
            try:
                self._store(*self._outbox.get_nowait())
            except queue.Empty:
                break
        self._raise_failed(stream.seq)
        for handle in self._partials.pop(stream.seq, []):
            self._record_condition(stream, handle)

    def _record_condition(self, stream, handle) -> None:
        data = _take(self.connector, handle)
        meta = data[P.CONDITIONING_METADATA]
        chunk = int(meta["chunk_index"])
        stream.latents[chunk] = data[P.IMAGE_CONDITION]
        stream.encode_seconds.append(float(meta.get("seconds", 0.0)))
        stream.arrival_seconds.append(time.perf_counter() - stream.started)
        if meta.get("fixed"):
            stream.fixed_chunk = chunk

    # -- DECODE --------------------------------------------------------------------------

    def submit_latents(self, request_id: str, chunk: int, latents, *, last: bool = False) -> None:
        payload = {
            P.LATENTS: latents.cpu(),
            P.LATENTS_METADATA: P.chunk_metadata(request_id, chunk, last=last),
        }
        handle = _put(self.connector, P.DENOISE_STAGE, request_id, chunk, payload)
        self._decodes[(request_id, chunk)] = self._submit("decode", handle)
        self._vae_sessions.add(request_id)

    def collect_frames(self, request_id: str, chunk: int):
        """The decoded ``(F, H, W, 3)`` uint8 frames of a submitted chunk (waits if needed)."""
        out = _take(self.connector, self._result(self._decodes.pop((request_id, chunk))))
        self._decode_ms[(request_id, chunk)] = _ms(out[P.VIDEO_METADATA])
        return out[P.VIDEO]

    def role_timings(self, request_id: str, chunk: int) -> dict:
        """The roles' own ms for a session's chunk, each reported once: the prompt encode (the
        UMT5 call of the session's prompt, if it ran), the chunk's condition encode (until the
        fixed point) and its VAE decode (once collected)."""
        out = {}
        if request_id in self._prompt_ms:
            out["prompt_encode_ms"] = self._prompt_ms.pop(request_id)
        stream = self._conditions.get(request_id)
        if stream is not None and chunk < len(stream.encode_seconds):
            out["condition_encode_ms"] = round(stream.encode_seconds[chunk] * 1e3, 2)
        if (request_id, chunk) in self._decode_ms:
            out["vae_decode_ms"] = self._decode_ms.pop((request_id, chunk))
        return out

    def pending_chunks(self, request_id: str) -> list[int]:
        return sorted(c for s, c in self._decodes if s == request_id)

    # -- lifecycle -----------------------------------------------------------------------

    def release(self, request_id: str) -> None:
        """Drop a session's state; a role-worker failure on the way is raised after the cleanup
        (the world has been stopped)."""
        failure: RoleWorkersError | None = None
        try:
            for key in [k for k in self._decodes if k[0] == request_id]:
                try:
                    self.connector.cleanup(self._result(self._decodes.pop(key))["key"])
                except RoleWorkersError as error:
                    failure = failure or error
            # Only a session that decoded has decode state to drop. Never submit otherwise: a
            # submit waits for the world to be ready, and the runner resets the warm-up session
            # on DiT rank 0 while the role workers may still be compiling -- blocking rank 0
            # there while the other DiT ranks run the first DiT graph outlasts Gloo's timeout.
            if request_id in self._vae_sessions:
                self._vae_sessions.discard(request_id)
                self._submit("release", request_id)
        finally:
            # The session is gone whatever failed above (a later session must not see it live).
            prompt = self._prompts.pop(request_id, None)
            if prompt is not None:
                self._abandon(prompt)
            self._prompt_ms.pop(request_id, None)
            for key in [k for k in self._decode_ms if k[0] == request_id]:
                del self._decode_ms[key]
            stream = self._conditions.pop(request_id, None)
            if stream is not None:
                # A short session ends before the encoder's fixed point: stop the encode at its
                # next chunk instead of waiting for the rest of the sequence.
                self._abandon(stream.seq)
        if failure is not None:
            raise failure

    def shutdown(self) -> None:
        """Stop the world (the executor that started it joins the processes)."""
        request_shutdown(RoleChannels(self._inboxes, self._outbox, self._cancelled))
