# SPDX-License-Identifier: Apache-2.0
"""NeuronLTX2Pipeline: run LTX-2 audio-video on Neuron through the Omni entrypoint.

This class subclasses ``LTX2Pipeline`` and runs the upstream ``forward`` and denoise loop.
Its main overrides are:

  * __init__      - build the components from the single-file checkpoint.
  * load_weights  - load each component by its key prefix in the checkpoint.
  * compile       - torch.compile the transformer with Neuron compiler args.
  * forward       - give the ltx-core sigma schedule to the upstream ``forward``.
  * _denoise_step - run the guidance and the scheduler steps of this class.
  * the prompt, latent and decode hooks, for the Neuron text encoder, image-to-video
    and the Neuron decodes.

Why this class skips the upstream ``__init__``: upstream reads a diffusers directory
(eight ``from_pretrained(model, subfolder=...)`` loads and
``<model>/transformer/config.json``). The ``ltx-2.3-22b-dev.safetensors`` checkpoint is
one file. Its components have key prefixes (``model.diffusion_model.``, ``vae.``,
``audio_vae.``), its config is in ``__metadata__["config"]``, and Gemma is a separate
directory. Upstream fails on a file path before the transformer exists.

This ``__init__`` builds the DiT, the VAEs and the connectors from the checkpoint. With the
Neuron text encoder, the host connectors load at the first request that needs them (see
``_LazyHostConnectors``). It builds the scheduler in code, and it loads the tokenizer and
Gemma from the Gemma directory. The vocoder is a passthrough, because each audio decode returns the waveform.
This ``__init__`` must set every attribute that the upstream ``__init__`` sets, because
the inherited methods read them. ``_set_derived_attributes`` lists these attributes.

The Neuron compute changes are the attention kernels, the fused DiT kernels (see
``_maybe_install_fused_kernels``), and the RoPE and timestep caches. On a Neuron device,
the text encoder, the video decode, the audio decode and the image encode also run on
Neuron by default. Under sequence parallelism, this pipeline turns off the Ulysses
all-to-all and runs ring attention for the video self-attention (see ltx2_attention.py).
The transformer is the LTX-2.3 subclass in ltx2_transformer.py.

In this module, "the reference" is the Lightricks code (``ltx_core`` and
``ltx_pipelines``). Import this module only where vLLM-Omni is installed.
"""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import functools
import json
import logging
import math
import os
import time
import types
from collections.abc import Callable
from typing import Any

import torch
import torch.distributed as dist
from torch import nn
from vllm_omni.diffusion.distributed.utils import get_local_device
from vllm_omni.diffusion.models.ltx2 import LTX2Pipeline
from vllm_omni.diffusion.models.ltx2.pipeline_ltx2 import (
    get_ltx2_post_process_func as _upstream_get_ltx2_post_process_func,
)

from vllm_omni_neuron import envs
from vllm_omni_neuron.diffusion.distributed.cfg_parallel import NeuronCFGParallelMixin
from vllm_omni_neuron.diffusion.models.ltx2.ltx2_attention import install_neuron_ltx2_attention
from vllm_omni_neuron.diffusion.models.ltx2.ltx2_precision import dit_precision, set_pipeline_kind
from vllm_omni_neuron.diffusion.models.ltx2.ltx2_transformer import (
    LTX2AdaLayerNormSingle,
    NeuronLTX2VideoTransformer3DModel,
    install_fused_audio_cross,
    install_fused_feed_forward,
    install_fused_output_projections,
    install_fused_self_attention,
    install_global_qk_norm,
    install_host_coord_prep,
    install_rope_table_cache,
    install_savable_hook_refs,
    release_fused_module_weights,
    release_weights_default,
    rope_sp_dim,
    with_mixin,
)

logger = logging.getLogger(__name__)


#: The helpers that ``_compile_once`` compiled, by function name.
_COMPILED: dict[str, Any] = {}


def _compile_once(fn: Any, model_name: str | None = None) -> Any:
    """Return ``fn`` compiled with the Neuron backend. Compile it one time for each process.

    Example::

        _compile_once(_cast_latents, "ltx2_cast_latents")(tensor, torch.float32)
    """
    compiled = _COMPILED.get(fn.__name__)
    if compiled is None:
        from vllm_neuron.envs import get_compile_backend_name

        compiled = torch.compile(
            fn,
            backend=get_compile_backend_name(),
            fullgraph=True,
            dynamic=False,
            options=None if model_name is None else {"model_name": model_name},
        )
        _COMPILED[fn.__name__] = compiled
    return compiled


def _host_generator(generator: Any) -> Any:
    """Return a CPU generator with the same seed as ``generator`` (also for lists).

    A Neuron-device generator cannot drive a host ``randn``. ``None`` and CPU
    generators pass through.
    """
    if isinstance(generator, (list, tuple)):
        return type(generator)(_host_generator(g) for g in generator)
    if not isinstance(generator, torch.Generator) or generator.device.type == "cpu":
        return generator
    host = torch.Generator(device="cpu")
    try:
        host.manual_seed(generator.initial_seed())
    except Exception:  # some backends do not support initial_seed()
        logger.warning(
            "[NeuronLTX2] The pipeline cannot read the seed of the %s generator. The host "
            "noise uses the default CPU seed. Give a CPU generator to use the request seed.",
            generator.device,
        )
    return host


#: ``VLLM_OMNI_NEURON_LTX2_TIME_DIT_STEPS=1`` waits for the device at the phase marks and
#: logs the phase times of each step. Use it for a measurement only, because the waits
#: serialize the pipeline.
_TIME_DIT_STEPS = envs.VLLM_OMNI_NEURON_LTX2_TIME_DIT_STEPS
_DIT_STEP_STATE: dict[str, Any] = {"n": 0}


#: The guided velocities of the fused step tail, by ``id``, each with the next latent that
#: the tail computed. The scheduler step returns that latent and does not do its own update.
_FUSED_NEXT: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}


def _branch_predictions(parts: tuple, n_branches: int, world: int, n_elems: int) -> list[tuple]:
    """Return the ``n_elems`` tensors of each branch from the flat CFG gather.

    Branch ``b`` ran on CFG rank ``b % world`` in slot ``b // world``. Input ``i`` of rank
    ``r`` is at ``parts[i * world + r]`` (see ``_cfg_gather_many``).

    Example::

        preds = _branch_predictions(parts, 4, 4, 2)  # one (video, audio) tuple for each branch
    """
    return [
        tuple(parts[((b // world) * n_elems + e) * world + b % world] for e in range(n_elems))
        for b in range(n_branches)
    ]


def _fused_guided_step(
    meta: tuple,
    x_video: torch.Tensor,
    x_audio: torch.Tensor,
    sigma: torch.Tensor,
    dt: torch.Tensor,
    keep: torch.Tensor | None,
    step_index: torch.Tensor | None,
    *own: torch.Tensor,
) -> tuple:
    """Gather the guidance branches, combine them and do the Euler update, in one graph.

    ``own`` holds the bf16 DiT outputs of this CFG rank, ``(video, audio)`` for each
    branch slot. ``meta`` is ``(n_branches, world, n_elems, names, (cfg_video,
    cfg_audio), stg, mod, rescale)``. The math is ``_cfg_gather_many``, then
    ``_x0_guided_velocity`` in fp32, then ``_euler_update``. One graph replaces about ten
    small graphs, so the host can prepare the next step. ``keep`` (image-to-video) is the
    ``[B, Tv, 1]`` video token selector of ``_x0_guided_velocity``, or None.

    With ``step_index`` (see ``_StableDitIO``), the next latents go into ``x_video`` and
    ``x_audio`` in place, and ``step_index`` increments in place. The next DiT step then
    reads the same buffers and the next row of the timestep tables.

    Returns ``(velocity_video, velocity_audio, next_video, next_audio)``.

    Example::

        v_v, v_a, x_v, x_a = _compiled_fused_guided_step()(meta, xv, xa, sigma, dt, None, None, pv, pa)
    """
    n_branches, world, n_elems, names, cfgs, stg, mod, rescale = meta
    parts = _cfg_gather_many(*own)
    by_name = dict(zip(names, _branch_predictions(parts, n_branches, world, n_elems)))
    out_v, out_x = [], []
    for idx, x in ((0, x_video), (1, x_audio)):

        def branch(name):
            pred = by_name.get(name)
            return pred[idx].to(torch.float32) if pred is not None else None

        xf = x.to(torch.float32)
        v = _x0_guided_velocity(
            xf,
            sigma,
            branch("cond"),
            branch("uncond"),
            branch("ptb"),
            branch("mod"),
            cfgs[idx],
            stg,
            mod,
            rescale,
            keep=keep if idx == 0 else None,
        )
        out_v.append(v)
        out_x.append((xf + dt * v).to(x.dtype))
    if step_index is not None:
        x_video.copy_(out_x[0])
        x_audio.copy_(out_x[1])
        step_index.add_(1)
        out_x = [x_video, x_audio]
    return out_v[0], out_v[1], out_x[0], out_x[1]


def _compiled_fused_guided_step():
    """Return the compiled ``_fused_guided_step``."""
    return _compile_once(_fused_guided_step, "ltx2_fused_step_tail")


def _fused_plain_step(
    x_video: torch.Tensor,
    x_audio: torch.Tensor,
    dt: torch.Tensor,
    keep: torch.Tensor | None,
    step_index: torch.Tensor | None,
    video: torch.Tensor,
    audio: torch.Tensor,
) -> tuple:
    """Cast the DiT outputs of a step with no guidance and do the Euler update, in one graph.

    ``video`` and ``audio`` are the bf16 velocities of the one DiT call of the step. The
    math is ``_upcast_fp32``, the ``keep`` product of ``_denoise_step`` (image-to-video)
    and ``_euler_update``. ``step_index`` acts as in ``_fused_guided_step``: the next
    latents go into ``x_video`` and ``x_audio`` in place.

    Returns ``(velocity_video, velocity_audio, next_video, next_audio)``.

    Example::

        v_v, v_a, x_v, x_a = _compiled_fused_plain_step()(xv, xa, dt, None, None, pv, pa)
    """
    v_video, v_audio = video.to(torch.float32), audio.to(torch.float32)
    if keep is not None:
        v_video = v_video * keep.to(v_video.dtype)
    next_video = _euler_update(x_video, v_video, dt)
    next_audio = _euler_update(x_audio, v_audio, dt)
    if step_index is not None:
        x_video.copy_(next_video)
        x_audio.copy_(next_audio)
        step_index.add_(1)
        next_video, next_audio = x_video, x_audio
    return v_video, v_audio, next_video, next_audio


def _compiled_fused_plain_step():
    """Return the compiled ``_fused_plain_step``."""
    return _compile_once(_fused_plain_step, "ltx2_plain_step_tail")


_PROFILE_STATE: dict[str, Any] = {"calls": 0, "runtime": None}


def _profile_dit_call(stage: str, result: Any = None) -> None:
    """Capture a Neuron runtime profile of a window of DiT calls. A diagnostic only.

    Set ``VLLM_OMNI_NEURON_LTX2_PROFILE_DIR`` to enable it. The capture covers
    ``VLLM_OMNI_NEURON_LTX2_PROFILE_NUM_CALLS`` calls (default 2), from the 0-based call
    ``VLLM_OMNI_NEURON_LTX2_PROFILE_FROM_CALL`` (default 6, after the compile calls).
    ``VLLM_OMNI_NEURON_LTX2_PROFILE_RANKS`` is a comma-separated rank set. Unset captures
    all ranks. The Lite runtime ignores ``NEURON_RT_INSPECT_*``, so this function uses the
    runtime class directly. Call it with ``"start"`` before the DiT call. Call it with
    ``"stop"`` after the DiT call, with a DiT output as ``result``. The stop waits for that
    output, so the capture holds the whole execution.

    Example::

        VLLM_OMNI_NEURON_LTX2_PROFILE_DIR=/path/to/profile_dir python examples/ltx2/run.py ...
    """
    out_dir = envs.VLLM_OMNI_NEURON_LTX2_PROFILE_DIR
    if not out_dir:
        return
    state = _PROFILE_STATE
    first = envs.VLLM_OMNI_NEURON_LTX2_PROFILE_FROM_CALL
    last = first + envs.VLLM_OMNI_NEURON_LTX2_PROFILE_NUM_CALLS - 1
    if stage == "start":
        if state["calls"] != first:
            return
        rank = dist.get_rank() if dist.is_initialized() else 0
        ranks = envs.VLLM_OMNI_NEURON_LTX2_PROFILE_RANKS
        if ranks and str(rank) not in {r.strip() for r in ranks.split(",")}:
            return
        os.makedirs(out_dir, exist_ok=True)
        state["runtime"] = torch.classes.neuron.Runtime()
        state["runtime"].start_profiling(
            out_dir, ["device_profile", "system_profile"], None, None, None
        )
        logger.info(
            "[NeuronLTX2][profile] rank %d start at DiT call %d -> %s", rank, first, out_dir
        )
        return
    if state["runtime"] is not None and state["calls"] == last:
        if isinstance(result, torch.Tensor):
            result.flatten()[0].cpu()  # the capture must cover the whole execution
        state["runtime"].stop_profiling()
        state["runtime"] = None
        logger.info("[NeuronLTX2][profile] stop after DiT call %d", last)
    state["calls"] += 1


def _log_steady_step_time(
    marks: list[float], loop_end: float, wait: float = 0.0, first: int = 2
) -> None:
    """Log the steady wall time for each denoise step.

    The window starts at step ``first``, with a device barrier (see ``_denoise_step``).
    This is step 2, because steps 0 and 1 include the compile, or step 3 when step 2 had no
    device barrier. Later steps wait only to keep the runtime queue short (see
    ``predict_noise``), so the time includes the overlap of the host dispatch.

    Example::

        _log_steady_step_time(self._step_marks, loop_end, self._inflight_wait, self._steady_first)
    """
    if len(marks) <= first or (dist.is_initialized() and dist.get_rank() != 0):
        return
    steps = len(marks) - first
    steady = (loop_end - marks[first]) / steps
    logger.info(
        "[NeuronLTX2] steady step time %.2f ms (steps %d..%d), host wait %.2f ms for each step",
        steady * 1e3,
        first,
        len(marks) - 1,
        wait / steps * 1e3,
    )
    _write_step_metrics(steady, first, len(marks) - 1)


#: The file of the step metrics under ``$WORKLOAD_OUTPUT_RW`` (see ``_write_step_metrics``).
STEP_METRICS_FILE = os.path.join("metrics", "ltx2_pipeline_metrics.json")


def _write_step_metrics(steady: float, first: int, last: int) -> None:
    """Write the steady step time of the last denoise loop for the benchmark of the e2e test.

    CI sets ``WORKLOAD_OUTPUT_RW``. Then rank 0 writes the time to ``STEP_METRICS_FILE`` under
    it, where the e2e test reads it. Without the variable, the function does nothing. A failed write only logs a warning.

    Example::

        _write_step_metrics(1.118, 2, 39)
    """
    base = os.environ.get("WORKLOAD_OUTPUT_RW")
    if not base:
        return
    path = os.path.join(base, STEP_METRICS_FILE)
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump({"steady_step_seconds": steady, "first_step": first, "last_step": last}, f)
    except OSError as exc:
        logger.warning("[NeuronLTX2] The step metrics were not written to %s: %s", path, exc)


def _defer_steady_barrier(pipe: Any, io: Any) -> bool:
    """True when step 2 can start the steady time without a host wait (see ``_denoise_step``).

    Only a fused step tail takes the deferred step-1 barrier. Thus defer only with the
    stable DiT I/O, and only when steps 0 and 1 of this phase used a fused step tail.
    With sequential guidance, or with no guidance and no ``plain_step_tail``, the host
    waits before step 2.

    Example::

        if _defer_steady_barrier(self, io): ...
    """
    return io is not None and getattr(pipe, "_fused_tail_steps", 0) >= 2


_ROPE_MODULES = ("rope", "audio_rope", "cross_attn_rope", "cross_attn_audio_rope")
#: The RoPE modules of the video stream. Their tables are this SP rank's shard (see
#: ``NeuronLTX2VideoTransformer3DModel._build_sp_plan``).
_SP_ROPE_MODULES = ("rope", "cross_attn_rope")


#: The sequence dim of a RoPE table (see ``rope_sp_dim``).
_rope_sp_dim = rope_sp_dim


def _install_rope_cache(transformer) -> None:
    """Let each RoPE module return a cached ``(cos, sin)`` for a known coordinate shape.

    The tables depend only on the coordinates, which do not change between steps. The cache
    holds device tensors, so the compiled DiT takes them as inputs and computes no RoPE. The
    video tables hold only this SP rank's shard, so the DiT graph has no rank offset in it.
    For another shape, the module computes the tables and a video module takes the shard.
    The cache comes from a module-level class (see ``install_rope_table_cache``), so the
    Dynamo caching precompile can save the guards of the DiT graph.
    """
    for name in _ROPE_MODULES:
        mod = getattr(transformer, name, None)
        if mod is not None:
            install_rope_table_cache(mod, sharded=name in _SP_ROPE_MODULES)


def _same_as_last(holder: Any, attr: str, tensors: tuple, extra: Any) -> bool:
    """True if ``tensors`` and ``extra`` equal the values of the previous call (then the
    host tables of the previous request still apply). Else keep the new values.

    Thus a request with the same values reuses the host tables. A comparison costs much
    less than a new table build.

    Example::

        if _same_as_last(transformer, "_ltx2_rope_key", (vc, ac), (4, 0, 4, 0)): return
    """
    last = getattr(holder, attr, None)
    same = (
        last is not None
        and last[1] == extra
        and len(last[0]) == len(tensors)
        and all(
            a.shape == b.shape and a.dtype == b.dtype and torch.equal(a, b)
            for a, b in zip(last[0], tensors)
        )
    )
    if not same:
        setattr(holder, attr, (tuple(t.clone() for t in tensors), extra))
    return same


def _fill_rope_cache(transformer, video_coords, audio_coords) -> None:
    """Compute the RoPE tables of this request once, on the host, and keep them on the device.

    The tables keep only the heads of this TP rank, and the video tables keep only the
    sequence shard of this rank in the active CP layout (see ``fold_cfg_into_cp``). The host
    takes both slices, so the DiT graph holds no rank offset and one compiled graph serves
    all ranks.
    """
    from vllm_omni_neuron.diffusion.distributed.parallel_state import get_active_cp_group

    if not isinstance(video_coords, torch.Tensor) or not isinstance(audio_coords, torch.Tensor):
        return
    from vllm.distributed import (
        get_tensor_model_parallel_rank,
        get_tensor_model_parallel_world_size,
    )

    sp_group = get_active_cp_group()
    world = sp_group.world_size
    rank = sp_group.rank_in_group if world > 1 else 0
    tp = get_tensor_model_parallel_world_size()
    tp_rank = get_tensor_model_parallel_rank() if tp > 1 else 0
    device = video_coords.device
    vc, ac = video_coords.cpu(), audio_coords.cpu()
    inputs = {
        "rope": vc,
        "audio_rope": ac,
        "cross_attn_rope": vc[:, 0:1, :],
        "cross_attn_audio_rope": ac[:, 0:1, :],
    }
    mods = [getattr(transformer, name, None) for name in inputs]
    if _same_as_last(transformer, "_ltx2_rope_key", (vc, ac), (world, rank, tp, tp_rank)) and all(
        m is None or getattr(m, "_ltx2_rope_cache", None) is not None for m in mods
    ):
        return  # the positions of the previous request: its tables are still on the device
    for name, coords in inputs.items():
        mod = getattr(transformer, name, None)
        if mod is None:
            continue
        old = getattr(mod, "_ltx2_rope_cache", None)
        mod._ltx2_rope_cache = None
        full = getattr(mod, "_ltx2_full_tables", mod.forward)  # the full tables, with no shard
        cos, sin = full(coords.contiguous(), device="cpu")
        if world > 1 and name in _SP_ROPE_MODULES:
            cos, sin = (t.chunk(world, dim=_rope_sp_dim(t))[rank] for t in (cos, sin))
        if tp > 1 and cos.dim() == 4:
            # Keep the heads of this TP rank. The attention then skips its own head slice
            # (``_slice_rope_for_tp`` passes local tables through).
            cos, sin = (t.chunk(tp, dim=1)[tp_rank] for t in (cos, sin))
        cos, sin = cos.contiguous(), sin.contiguous()
        if (
            old is not None
            and old[0] == tuple(coords.shape)
            and old[1][0].shape == cos.shape
            and old[1][0].dtype == cos.dtype
        ):
            # Same shape: refill the same device tensors, so the compiled graph keeps its inputs.
            old[1][0].copy_(cos)
            old[1][1].copy_(sin)
            mod._ltx2_rope_cache = old
        else:
            mod._ltx2_rope_cache = (tuple(coords.shape), (cos.to(device), sin.to(device)))


#: (world_size, device) -> the one-hot SP rank vector of this rank, made before the trace.
_SP_RANK_ONEHOT: dict[tuple[int, str], torch.Tensor] = {}
_sp_shard_installed = False
_sp_split_hook_installed = False


def _masked_sp_shard(tensor: torch.Tensor, dim: int, onehot: torch.Tensor) -> torch.Tensor:
    """This rank's block of ``tensor`` along ``dim``, as a 0/1 mask and a sum. Exact.

    The rank is in the graph input ``onehot``, so every SP rank traces the same graph.
    Do not use ``index_select`` here. In another LTX-2 implementation on trn2, a gather with
    a device index read a wrong RoPE slice on one rank, in 1 of 3 runs.
    """
    world = onehot.numel()
    shape = list(tensor.shape)
    blocks = tensor.reshape(shape[:dim] + [world, shape[dim] // world] + shape[dim + 1 :])
    mask = onehot.reshape([1] * dim + [world, 1] + [1] * (len(shape) - dim - 1))
    return (blocks * mask.to(tensor.dtype)).sum(dim=dim)


def _install_rank_free_sp_shard() -> None:
    """Make the SP shard of the DiT input a masked sum with the rank as a graph input.

    Upstream ``sp_shard`` slices at ``rank * chunk``, a Python int. Each SP rank then traces
    and compiles its own DiT graph. With the rank in a device tensor, one graph serves all
    ranks. A shape that does not divide by the SP size keeps the upstream slice.

    The shard and the gather also follow the active CP layout. While the CFG replicas are
    folded into the SP ring (see ``fold_cfg_into_cp``), a rank takes the block of its merged
    ring index, and the gather runs over the merged ring.

    This patch applies to the full process. It replaces ``sp_shard`` and ``sp_gather`` in the
    upstream SP hook module. The masked sum acts only for a device that has an entry in
    ``_SP_RANK_ONEHOT``, and only the LTX-2 denoise loop fills it. The first LTX-2 denoise
    step on Neuron, or the first phase that folds, installs the patch. A second call does
    nothing.
    """
    global _sp_shard_installed
    if _sp_shard_installed:
        return
    _sp_shard_installed = True
    from vllm_omni.diffusion.distributed import sp_sharding
    from vllm_omni.diffusion.hooks import sequence_parallel as sp_hooks

    from vllm_omni_neuron.diffusion.distributed.parallel_state import (
        cfg_folded_into_cp,
        get_active_cp_group,
    )

    upstream = sp_sharding.sp_shard
    upstream_gather = sp_sharding.sp_gather

    def sp_shard(tensor, dim, validate=True):
        group = get_active_cp_group()
        world = group.world_size
        onehot = _SP_RANK_ONEHOT.get((world, str(tensor.device)))
        if world > 1 and onehot is not None and tensor.size(dim) % world == 0:
            return _masked_sp_shard(tensor, dim, onehot)
        if cfg_folded_into_cp():
            # Upstream reads the SP group. Take the block of the merged ring index.
            return tensor.chunk(world, dim=dim)[group.rank_in_group]
        return upstream(tensor, dim, validate=validate)

    def sp_gather(tensor, dim, validate=True):
        if cfg_folded_into_cp():
            return get_active_cp_group().all_gather(tensor, dim=dim)
        return upstream_gather(tensor, dim, validate=validate)

    sp_hooks.sp_shard = sp_shard
    sp_hooks.sp_gather = sp_gather


def _install_sp_split_hook_without_tensor_stash() -> None:
    """Keep no tensor in the argument stash of the upstream SP split hook.

    ``SequenceParallelSplitHook.pre_forward`` keeps its sharded arguments for
    ``post_forward``. In the compiled DiT, the kept latent shard becomes one more graph
    output, with a new device address in each step. ``post_forward`` reads the stash only
    for the text length of a ``SequenceParallelPartialInput``. The LTX-2 plan has none,
    and a hook that has one keeps its stash.

    This patch applies to the full process. It replaces the class method
    ``SequenceParallelSplitHook.pre_forward``. Only the first LTX-2 denoise step installs
    it, and a worker process hosts one pipeline. A second call does nothing.
    """
    global _sp_split_hook_installed
    if _sp_split_hook_installed:
        return
    _sp_split_hook_installed = True
    from vllm_omni.diffusion.hooks import sequence_parallel as sp_hooks

    hook_cls = sp_hooks.SequenceParallelSplitHook
    upstream = hook_cls.pre_forward
    partial = sp_hooks.SequenceParallelPartialInput

    def _drop_tensors(value: Any) -> Any:
        if isinstance(value, torch.Tensor):
            return None
        if isinstance(value, (list, tuple)):
            return [_drop_tensors(v) for v in value]
        return value

    def pre_forward(self, module, *args, **kwargs):
        out = upstream(self, module, *args, **kwargs)
        specs = [
            s for v in self.metadata.values() for s in (v if isinstance(v, (list, tuple)) else (v,))
        ]
        if not any(isinstance(spec, partial) for spec in specs):
            stash = getattr(self, "_last_kwargs", None)
            if isinstance(stash, dict):
                self._last_kwargs = {k: _drop_tensors(v) for k, v in stash.items()}
            stashed_args = getattr(self, "_last_args", None)
            if isinstance(stashed_args, tuple):
                self._last_args = tuple(_drop_tensors(a) for a in stashed_args)
        return out

    hook_cls.pre_forward = pre_forward


class _StableDitIO:
    """Device buffers that keep each DiT input and output at one address in each step.

    The runtime builds the DMA rings of a NEFF for the device addresses of its inputs and
    outputs. It keeps one ring set for each queue set (``NEURON_RT_IO_RING_CACHE_SIZE``,
    default 1). With the native backend, the DiT weights are NEFF inputs. Thus a new
    address makes the runtime build all rings again. This can take more host time than the
    device time of the step (see the model card). With fixed addresses, each step uses the
    rings again:

    - the latents: one buffer each, which the fused step tail updates in place;
    - the timestep index: one tensor for all timestep tables, which the step tail (or
      ``advance``) increments in place;
    - the DiT outputs: one buffer pair for each DiT call of a step.

    The buffers stay for the next request with the same shapes. Thus the first step of
    that request also uses the rings again. The prompt contexts use ``_persistent_input``
    for the same reason. Only the denoise loop (``_denoise_step``) turns the buffers on.
    The latents keep their address only in steps that use a fused step tail:
    ``_fused_guided_step``, or ``_fused_plain_step`` for a step with no guidance when
    ``model_config['plain_step_tail']`` is set. The other steps with no guidance (by
    default the two-stage refine phase) and the steps of sequential CFG get new latents.

    Example::

        io = _StableDitIO()
        video = io.latent("video", video)
    """

    #: Each latent name and the outputs keep this many shapes (two for the two-stage pipeline).
    MAX_SHAPES = 2

    def __init__(self) -> None:
        self.latents: dict[str, dict[tuple, torch.Tensor]] = {}
        self.outputs: dict[tuple, dict[int, tuple[torch.Tensor, torch.Tensor]]] = {}
        self.current: dict[str, torch.Tensor] = {}
        self.step_index: torch.Tensor | None = None
        #: The step index that the device tensor holds after the queued work.
        self.host_step = 0
        #: The DiT call of the current step.
        self.slot = 0
        self.active = False

    @staticmethod
    def _buffer(like: torch.Tensor) -> torch.Tensor:
        # Contiguous strides, as the compiled DiT expects (see _canonical_layout).
        return torch.empty(tuple(like.shape), dtype=like.dtype).to(like.device)

    @classmethod
    def _keep_recent(cls, table: dict, key: tuple) -> None:
        # Move ``key`` to the end, and drop the oldest entries above MAX_SHAPES.
        table[key] = table.pop(key)
        while len(table) > cls.MAX_SHAPES:
            del table[next(iter(table))]

    def latent(self, name: str, x: torch.Tensor) -> torch.Tensor:
        """``x`` in the buffer of ``name`` for its shape. Copy through the host: the first
        step of a request has nothing in flight."""
        table = self.latents.setdefault(name, {})
        key = (tuple(x.shape), x.dtype)
        buf = table.get(key)
        if buf is None:
            buf = table[key] = self._buffer(x)
        self._keep_recent(table, key)
        if buf is not x:
            buf.copy_(x.detach().cpu())
        self.current[name] = buf
        return buf

    def owns(self, video: Any, audio: Any) -> bool:
        """True when ``video`` and ``audio`` are the latent buffers of this request."""
        v, a = self.current.get("video"), self.current.get("audio")
        return v is not None and a is not None and video is v and audio is a

    def outputs_for(
        self, video: torch.Tensor, audio: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The output buffers of the next DiT call of this step, for inputs of these shapes."""
        key = (tuple(video.shape), video.dtype, tuple(audio.shape), audio.dtype)
        slots = self.outputs.setdefault(key, {})
        self._keep_recent(self.outputs, key)
        out = slots.get(self.slot)
        if out is None:
            out = slots[self.slot] = (self._buffer(video), self._buffer(audio))
        self.slot += 1
        return out

    def index_for_step(self, index: int, device: torch.device) -> torch.Tensor:
        """Return the shared timestep index. It holds ``index`` for the DiT calls of this step.

        Each step ends with ``advance``, so the device tensor holds ``index`` here. At
        step 0, nothing is in flight, so the host writes 0. Another mismatch waits for
        the device first, because a queued DiT call can still read the old value.
        """
        if self.step_index is None:
            self.step_index = torch.zeros(1, dtype=torch.int64).to(device)
            self.host_step = 0
        if index != self.host_step:
            if index != 0:
                _ = self.step_index.cpu()
            self.step_index.copy_(torch.tensor([index], dtype=torch.int64))
            self.host_step = index
        return self.step_index

    def advance(self, index: int) -> None:
        """At the end of step ``index``: increment the index on the device, in the queue,
        if the fused step tail did not do it."""
        if self.step_index is not None and self.host_step == index:
            if self.step_index.device.type == "neuron":
                _compiled_index_increment()(self.step_index)
            else:
                self.step_index.add_(1)
            self.host_step += 1


def _increment_index(index: torch.Tensor) -> None:
    """``index += 1`` in place, in a graph, so that it runs in the device queue."""
    index.add_(1)


def _compiled_index_increment():
    """Return the compiled ``_increment_index``."""
    return _compile_once(_increment_index, "ltx2_step_index")


def _cfg_world_size() -> int:
    """Return the CFG world size, or 1 when no CFG group exists (for example in unit tests).

    Example::

        one_branch_each = _cfg_world_size() >= 4
    """
    from vllm_omni.diffusion.distributed.parallel_state import (
        get_classifier_free_guidance_world_size,
        is_cfg_group_initialized,
    )

    if not is_cfg_group_initialized():
        return 1
    return int(get_classifier_free_guidance_world_size())


def _stable_io_for(pipe: Any, x: Any, start: bool = False) -> _StableDitIO | None:
    """The stable DiT I/O buffers of ``pipe`` (see ``_StableDitIO``), or None.

    The result is None when ``x`` is not on Neuron, or before ``_denoise_step`` turns the
    buffers on (``start=True``).

    Example::

        io = _stable_io_for(self, state.video, start=True)
    """
    if not isinstance(x, torch.Tensor) or x.device.type != "neuron":
        return None
    io = vars(pipe).get("_stable_dit_io")
    if io is None:
        if not start:
            return None
        io = _StableDitIO()
        setattr(pipe, "_stable_dit_io", io)
    if start:
        io.active = True
    return io if io.active else None


def _prepare_sp_rank_onehot(device) -> None:
    """Make the one-hot SP rank vector of this rank on ``device`` (eager, once).

    The vector has the size of the active CP layout (see ``fold_cfg_into_cp``), and the
    rank is the index of this rank in it.
    """
    from vllm_omni_neuron.diffusion.distributed.parallel_state import get_active_cp_group

    sp_group = get_active_cp_group()
    world = sp_group.world_size
    key = (world, str(device))
    if world == 1 or key in _SP_RANK_ONEHOT:
        return
    onehot = torch.zeros(world, dtype=torch.float32)
    onehot[sp_group.rank_in_group] = 1.0
    _SP_RANK_ONEHOT[key] = onehot.to(device)


#: The timestep-modulation modules of the DiT, as ``(name, gated)``. A gated module takes
#: the timestep times the gate scale (see ``_fill_timestep_cache``).
_TS_MODULES = (
    ("time_embed", False),
    ("audio_time_embed", False),
    ("prompt_time_embed", False),
    ("audio_prompt_time_embed", False),
    ("av_cross_attn_video_scale_shift", False),
    ("av_cross_attn_video_a2v_gate", True),
    ("av_cross_attn_audio_scale_shift", False),
    ("av_cross_attn_audio_v2a_gate", True),
)


class _TimestepTableMixin:
    """A mixin for a timestep-modulation module: the row of a table for a batch of 1.

    For a batch of 1, ``forward`` returns the row of the timestep table that
    ``_set_timestep_index`` selects.

    ``_ltx2_ts_cache`` is ``(index, tables)``. A larger batch calls the upstream forward, so
    the DiT graph computes the MLP.
    """

    _ltx2_ts_cache = None

    def forward(self, timestep, *args, **kwargs):
        """Return the cached row for a batch of 1, else run the upstream forward."""
        cache = self._ltx2_ts_cache
        # The table rows have batch 1. A larger batch computes the MLP in the graph.
        if cache is not None and kwargs.get("batch_size", 1) == 1:
            idx = cache[0]
            return tuple(t.index_select(0, idx) for t in cache[1])
        return super().forward(timestep, *args, **kwargs)


class _TimestepTableAdaLayerNormSingle(_TimestepTableMixin, LTX2AdaLayerNormSingle):
    """The upstream timestep-modulation module, with the timestep table."""


#: The module-level class for each known class (see ``with_mixin``).
_TS_CACHE_CLASSES: dict[type, type] = {LTX2AdaLayerNormSingle: _TimestepTableAdaLayerNormSingle}


def _install_timestep_cache(transformer) -> None:
    """Let each timestep-modulation module return its row of a table for all steps.

    These MLPs depend only on the timestep of the step. In each step they read about 0.6 GB
    of weights for 1-row products. ``_fill_timestep_cache`` builds the tables one time for
    each request. The compiled DiT then selects one row with
    a device index.

    For a batch of 1, the wrapper ignores its ``timestep`` argument and returns the row
    that ``_set_timestep_index`` selects. For a larger batch, it calls the original
    forward, so the DiT graph computes the MLP.
    """
    for name, _ in _TS_MODULES:
        mod = getattr(transformer, name, None)
        if mod is None or isinstance(mod, _TimestepTableMixin):
            continue
        mod.__class__ = with_mixin(_TimestepTableMixin, type(mod), _TS_CACHE_CLASSES)


def _fill_timestep_cache(transformer, timesteps: torch.Tensor, dtype: torch.dtype) -> None:
    """Build the per-step tables on the host (fp32 weights) and put them on the device."""
    gate_scale = (
        transformer.config.cross_attn_timestep_scale_multiplier
        / transformer.config.timestep_scale_multiplier
    )
    ts = timesteps.detach().cpu().float()
    steps = ts.shape[0]
    mods = [getattr(transformer, name, None) for name, _ in _TS_MODULES]
    if _same_as_last(transformer, "_ltx2_ts_key", (ts,), (dtype, gate_scale)) and all(
        m is None
        or (
            getattr(m, "_ltx2_ts_cache", None) is not None
            and len(getattr(m, "_ltx2_ts_index", ())) == steps
        )
        for m in mods
    ):
        return  # the schedule of the previous request: its tables are still on the device
    for name, gated in _TS_MODULES:
        mod = getattr(transformer, name, None)
        if mod is None:
            continue
        device = next(mod.parameters()).device
        old = getattr(mod, "_ltx2_ts_cache", None)
        mod._ltx2_ts_cache = None
        host = getattr(mod, "_ltx2_host_params", None)
        if host is None:
            host = {k: v.detach().cpu().float() for k, v in mod.state_dict().items()}
            mod._ltx2_host_params = host
        with torch.no_grad():
            outs = torch.func.functional_call(
                mod,
                host,
                (ts * gate_scale if gated else ts,),
                {"batch_size": steps, "hidden_dtype": torch.float32},
            )
        outs = tuple(o.to(dtype).contiguous() for o in outs)
        if old is not None and all(
            a.shape == b.shape and a.dtype == b.dtype for a, b in zip(old[1], outs)
        ):
            for a, b in zip(old[1], outs):
                a.copy_(b)
            mod._ltx2_ts_cache = old
        else:
            mod._ltx2_ts_cache = (None, tuple(o.to(device) for o in outs))
        # One index tensor for each step: a queued step reads its own index.
        mod._ltx2_ts_index = [torch.tensor([i], dtype=torch.int64).to(device) for i in range(steps)]


def _video_keep_for(pipe: Any, x: Any) -> torch.Tensor | None:
    """The image-to-video token selector ``[B, Tv, 1]`` (fp32) for the video latent
    ``x``, or None for text-to-video (see ``_i2v_dit_kwargs``).

    Example::

        keep = _video_keep_for(pipe, x_video)
    """
    keep = getattr(pipe, "_video_keep", None)
    if keep is None or not isinstance(x, torch.Tensor):
        return None
    if keep.shape[1] != x.shape[1]:
        raise ValueError(
            f"The image-to-video token selector has {keep.shape[1]} tokens, but the video "
            f"latent has {x.shape[1]} tokens. Make sure that the selector and the latent come "
            "from the same denoise phase."
        )
    return keep


def _i2v_dit_kwargs(pipe: Any, denoise_ctx: Any, dtype: torch.dtype, device: torch.device) -> dict:
    """The DiT inputs of image-to-video, or ``{}`` for text-to-video.

    ``conditioning_mask`` is 1 for the conditioned tokens (the first latent frame).
    These tokens use timestep 0 for the video AdaLN and the output modulation, as
    upstream ``timestep * (1 - mask)`` and the reference do. The prompt AdaLN and the
    AV-cross AdaLN keep the step sigma. The rows at timestep 0 are the same in each
    step, so the host computes them one time. The step keeps the conditioned tokens
    fixed (see ``_video_keep_for``).

    Example::

        kwargs = _i2v_dit_kwargs(pipe, denoise_ctx, torch.bfloat16, latents.device)
    """
    mask = getattr(denoise_ctx, "conditioning_mask", None)
    if mask is None:
        pipe._video_keep = None
        return {}
    cached = getattr(denoise_ctx, "_neuron_i2v_kwargs", None)
    if cached is not None:
        return cached
    host_mask = mask.detach().cpu().float()
    levels = torch.unique(host_mask)
    if not bool(((levels == 0) | (levels == 1)).all()):
        raise NotImplementedError(
            f"The conditioning mask has the levels {levels.tolist()}. The Neuron LTX-2 pipeline "
            "supports a mask of 0 and 1 only (first-frame image-to-video)."
        )
    keep = (1.0 - host_mask).reshape(host_mask.shape[0], -1, 1)  # 1 = denoise this token
    temb_c, embedded_c = _timestep_zero_rows(pipe.transformer.time_embed, keep.shape[0])
    kwargs = {
        "video_token_keep": keep.to(dtype).to(device),
        "video_cond_temb": temb_c.to(dtype).to(device),
        "video_cond_embedded": embedded_c.to(dtype).to(device),
    }
    pipe._video_keep = keep.to(device)
    denoise_ctx._neuron_i2v_kwargs = kwargs
    if not dist.is_initialized() or dist.get_rank() == 0:
        logger.info(
            "[NeuronLTX2] image-to-video: %d of %d video tokens are conditioned (timestep 0)",
            int(host_mask.sum()),
            host_mask.numel(),
        )
    return kwargs


def _timestep_zero_rows(
    time_embed: nn.Module, batch_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """``time_embed`` at timestep 0 on the host in fp32: ``(temb, embedded)``, each
    ``[batch_size, 1, dim]``. The timestep cache does not apply.

    Example::

        temb_c, embedded_c = _timestep_zero_rows(transformer.time_embed, 1)
    """
    host = getattr(time_embed, "_ltx2_host_params", None)
    if host is None:
        host = {k: v.detach().cpu().float() for k, v in time_embed.state_dict().items()}
        time_embed._ltx2_host_params = host
    # The cache wrapper returns the table row while a cache is set. Clear it for this call.
    cache = getattr(time_embed, "_ltx2_ts_cache", None)
    time_embed._ltx2_ts_cache = None
    try:
        with torch.no_grad():
            temb, embedded = torch.func.functional_call(
                time_embed,
                host,
                (torch.zeros(batch_size),),
                {"batch_size": batch_size, "hidden_dtype": torch.float32},
            )
    finally:
        time_embed._ltx2_ts_cache = cache
    return temb.reshape(batch_size, 1, -1), embedded.reshape(batch_size, 1, -1)


def _set_timestep_index(transformer, index: int, shared: torch.Tensor | None = None) -> None:
    """Point every timestep table at the row of step ``index``.

    ``shared`` (see ``_StableDitIO``) is one device index for all tables, which holds
    ``index``. Without it, each table uses its index tensor of step ``index``.
    """
    for name, _ in _TS_MODULES:
        mod = getattr(transformer, name, None)
        cache = getattr(mod, "_ltx2_ts_cache", None)
        if cache is not None:
            idx = shared if shared is not None else mod._ltx2_ts_index[index]
            mod._ltx2_ts_cache = (idx, cache[1])


def _mark_phase(label: str, end_of_step: bool = False, result: Any = None) -> None:
    """Add the time since the previous mark to ``label``. A diagnostic only.

    Neuron execution is asynchronous, and ``synchronize()`` does not wait on the Lite
    runtime. Thus each mark first reads one element of ``result`` to the host. At the
    end of a step, log the split and start again.

    Example::

        _mark_phase("dit")  # after the transformer call
    """
    if not _TIME_DIT_STEPS:
        return

    first = result
    while isinstance(first, (tuple, list)) and first:
        first = first[0]
    if isinstance(first, torch.Tensor):
        first.flatten()[0].cpu()
    now = time.perf_counter()
    state = _DIT_STEP_STATE
    previous = state.get("t")
    state["t"] = now
    if previous is not None:
        acc = state.setdefault("acc", {})
        acc[label] = acc.get(label, 0.0) + (now - previous)
    if end_of_step:
        acc = state.pop("acc", {})
        state["n"] += 1
        total = sum(acc.values())
        logger.info(
            "[NeuronLTX2][phase] step %d: total %.3f s | %s",
            state["n"],
            total,
            " ".join("%s=%.3f" % (k, v) for k, v in acc.items()),
        )


def _decodes_output() -> bool:
    """True on the rank whose output the engine returns (rank 0).

    The engine discards the other outputs. A host fp32 decode on every rank can use all of
    the host RAM, so only rank 0 decodes.

    Example::

        if not _decodes_output(): return placeholder
    """
    return not (dist.is_initialized() and dist.get_world_size() > 1) or dist.get_rank() == 0


def video_tile_ranks(vae: Any, latents: torch.Tensor | None) -> set[int]:
    """The ranks that decode a tile of the video latent ``latents`` ``[B, C, F, H, W]``.

    The set is empty when ``vae`` does not use the tiled Neuron video decode
    (``ltx2_neuron_vae.install_neuron_tiled_video_decode``). All ranks get the same set.

    Example::

        # On trn2 at 64 ranks and 1920x1088, the result is {1, ..., 31, 48, ..., 61}.
        busy = video_tile_ranks(pipe.vae, latents)
    """
    tile_ranks = getattr(getattr(vae, "decode", None), "tile_ranks", None)
    if tile_ranks is None or latents is None or latents.dim() != 5:
        return set()
    return tile_ranks(latents.shape)


#: What a rank that does not decode returns. The engine discards it.
_PLACEHOLDER_VIDEO_SHAPE = (1, 3, 1, 32, 32)
_PLACEHOLDER_AUDIO_SHAPE = (1, 2, 64)
_cuda_stubs_installed = False


def _stub_cuda_for_ltx_pipelines() -> None:
    """Make the CUDA calls of the ltx_pipelines decoders no-ops on the Neuron host.

    ``ltx_pipelines`` calls ``torch.cuda.synchronize()`` and ``empty_cache()`` after a
    decode, and these raise on a host without CUDA. This function also makes
    ``torch.cuda.is_available()`` return False. Each decoder that builds an
    ``ltx_pipelines`` block calls this function: the host video decode, the host audio
    decode and the Neuron audio decode (``ltx2_neuron_audio``).

    The stubs apply to the full process. Only these LTX-2 decoders call this function. The
    first call installs the stubs, and a second call does nothing.

    Example::

        _stub_cuda_for_ltx_pipelines()
    """
    global _cuda_stubs_installed
    if _cuda_stubs_installed:
        return
    _cuda_stubs_installed = True
    torch.cuda.synchronize = lambda *a, **k: None
    torch.cuda.empty_cache = lambda *a, **k: None
    torch.cuda.is_available = lambda: False


def _install_ref_video_decode(module: nn.Module, checkpoint: str) -> None:
    """Replace the diffusers video VAE decode with the ``ltx_pipelines`` ``VideoDecoder``.

    The diffusers ``AutoencoderKLLTX2Video`` cannot load the weights of this checkpoint.
    Its block layout differs, so only 8 of 170 params load and the video decodes to
    noise. The ``ltx_pipelines`` ``VideoDecoder`` loads the checkpoint directly, on the host CPU.

    ``VideoDecoder`` yields ``(T, H, W, C)`` frames in [0, 1]. Upstream ``forward``
    expects ``(B, C, T, H, W)`` in [-1, 1], so the wrapper concatenates, permutes and
    rescales. The first decode creates the ``VideoDecoder`` block and installs the CUDA
    stubs (see ``_stub_cuda_for_ltx_pipelines``).
    """
    state: dict[str, Any] = {}

    def decode(*args: Any, **kwargs: Any):
        if not _decodes_output():
            return (torch.zeros(_PLACEHOLDER_VIDEO_SHAPE),)
        latents = args[0] if args else kwargs.get("latents")
        dec = state.get("decoder")
        if dec is None:
            _stub_cuda_for_ltx_pipelines()
            from ltx_pipelines.utils.blocks import VideoDecoder

            dec = VideoDecoder(
                checkpoint_path=resolve_checkpoint_file(checkpoint),
                dtype=torch.float32,
                device="cpu",
            )
            state["decoder"] = dec
            logger.info(
                "[NeuronLTX2] The video decode uses the reference VideoDecoder (ltx_pipelines)."
            )

        # Neuron rejects a combined cross-device and cross-dtype copy. Copy to the host
        # first, then cast to fp32.
        latent_host = latents.detach().cpu().float()

        # Normalize the latent again. Upstream forward denormalizes it before decode,
        # and the ltx_core decoder also denormalizes it internally. Without this step,
        # the video decodes to a flat field.
        mean = state.get("mean")
        if mean is None:
            m = module.latents_mean.detach().cpu().float().view(1, -1, 1, 1, 1)
            s = module.latents_std.detach().cpu().float().view(1, -1, 1, 1, 1)
            state["mean"], state["std"] = m, s
            mean = m
        latent_host = (latent_host - mean) / state["std"]
        with _host_decode_threads():
            chunks = list(dec(latent_host, output_dtype=torch.float32))
        frames = torch.cat(chunks, dim=0)  # (T, H, W, C) in [0, 1]
        video = frames.permute(3, 0, 1, 2).unsqueeze(0).contiguous()  # (1, C, T, H, W)
        video = video * 2.0 - 1.0  # [0,1] -> [-1,1] for postprocess_video
        return (video,)  # CPU fp32; postprocess_video runs on the host

    module.decode = decode


@contextlib.contextmanager
def _host_decode_threads():
    """Let the host decode use every CPU in the affinity mask of the worker.

    ``_limit_lite_worker_threads`` sets one torch thread for each Lite worker. Only the
    output rank decodes, so it can use all CPUs during the decode.

    Example::

        with _host_decode_threads():
            frames = list(decoder(latent))
    """
    before = torch.get_num_threads()
    try:
        cpus = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cpus = os.cpu_count() or 1
    torch.set_num_threads(max(before, cpus))
    try:
        yield
    finally:
        torch.set_num_threads(before)


#: The sample rate of the reference audio decoder, which ends in the band-width extension
#: (16 kHz -> 48 kHz). The Neuron audio decode gives the same rate.
REFERENCE_AUDIO_SAMPLE_RATE = 48000


def get_ltx2_post_process_func(od_config: Any):
    """Return the upstream LTX-2 post-process, with the ``audio_sample_rate`` of the output.

    Without the rate, a consumer of the output can use a wrong rate for the 48 kHz audio.
    The registry finds this function by name, so keep the upstream name.

    Example::

        post = get_ltx2_post_process_func(od_config)
        post((video, audio))["audio_sample_rate"]  # 48000
    """
    upstream = _upstream_get_ltx2_post_process_func(od_config)

    def post_process_func(output: Any):
        result = upstream(output)
        if isinstance(result, dict) and "audio" in result:
            result.setdefault("audio_sample_rate", REFERENCE_AUDIO_SAMPLE_RATE)
        return result

    return post_process_func


def batch_first_waveform(wave: torch.Tensor) -> torch.Tensor:
    """Return the waveform as ``[B, C, T]``, with a batch dimension of 1 for ``[C, T]``.

    The audio output must have the batch dimension first. Upstream splits the output of
    each request along dim 0, so a ``[C, T]`` stereo waveform loses its second channel.
    The upstream vocoder also gives ``[B, C, T]``.

    Example::

        batch_first_waveform(torch.zeros(2, 480)).shape  # torch.Size([1, 2, 480])
    """
    return wave.unsqueeze(0) if wave.dim() == 2 else wave


class _LazyHostConnectors(nn.Module):
    """The host text connectors, built and loaded at the first call.

    With the Neuron text encoder, the Neuron embeddings processor gives the prompt contexts.
    Upstream calls these connectors only for a request that gives prompt embeddings
    (``_run_text_connectors`` of vLLM-Omni). In fp32, the connectors hold about 12 GiB of
    host RAM on each rank. Thus ``build`` runs only when such a request comes.

    ``video_connector.num_learnable_registers`` and ``audio_connector.num_learnable_registers``
    come from the connector config, because ``_install_fused_kernels`` reads them before the
    first request.

    Example::

        connectors = _LazyHostConnectors(pipe._load_host_connectors, connector_config)
        video, audio, mask = connectors(prompt_embeds, prompt_mask, padding_side="left")
    """

    def __init__(self, build: Callable[[], nn.Module], config: dict) -> None:
        super().__init__()
        self._build = build
        self._connectors: nn.Module | None = None
        for name in ("video_connector", "audio_connector"):
            registers = config.get(f"{name}_num_learnable_registers")
            setattr(self, name, types.SimpleNamespace(num_learnable_registers=registers))

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        if self._connectors is None:
            self._connectors = self._build()
        return self._connectors(*args, **kwargs)


class _PassthroughVocoder(nn.Module):
    """Returns its input. The reference audio decoder already produces the waveform."""

    def forward(self, waveform: Any, *args: Any, **kwargs: Any) -> Any:
        return waveform


def _normalize_audio_latent(module: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Normalize the denormalized upstream audio latent ``[B, C, T, F]`` (host fp32) again
    for the ltx_core audio decoder. The stats are for the packed ``C * F`` channels.

    Example::

        latent = _normalize_audio_latent(pipe.audio_vae, latents.cpu().float())
    """
    b, c, t, f = x.shape
    packed = x.permute(0, 2, 1, 3).reshape(b, t, c * f)
    mean = module.latents_mean.detach().cpu().float().reshape(1, 1, -1)
    std = module.latents_std.detach().cpu().float().reshape(1, 1, -1)
    packed = (packed - mean) / std
    return packed.reshape(b, t, c, f).permute(0, 2, 1, 3).contiguous()


def _install_ref_audio_decode(module: nn.Module, checkpoint: str) -> None:
    """Decode audio with the Lightricks reference ``AudioDecoder``.

    Upstream gives a 16 kHz waveform from a mel spectrogram, and its spectrum is
    incorrect. ``AudioDecoder`` runs the audio VAE, the vocoder and the band-width
    extension, and returns 48 kHz. The new ``module.decode`` returns the waveform, so
    the vocoder becomes a passthrough. Upstream gives a denormalized ``[B, C, T, F]``
    latent, so the wrapper normalizes it again, as the video decode does.

    Example::

        _install_ref_audio_decode(pipe.audio_vae, checkpoint)
        pipe.vocoder = _PassthroughVocoder()
    """
    state: dict[str, Any] = {}

    def decode(latents: torch.Tensor, *args: Any, **kwargs: Any):
        if not _decodes_output():
            return (torch.zeros(_PLACEHOLDER_AUDIO_SHAPE),)
        dec = state.get("decoder")
        if dec is None:
            _stub_cuda_for_ltx_pipelines()
            from ltx_pipelines.utils.blocks import AudioDecoder

            dec = AudioDecoder(
                checkpoint_path=resolve_checkpoint_file(checkpoint),
                dtype=torch.float32,
                device=torch.device("cpu"),
            )
            state["decoder"] = dec
            logger.info(
                "[NeuronLTX2] The audio decode uses the reference AudioDecoder (ltx_pipelines)."
            )
        normalized = _normalize_audio_latent(module, latents.detach().cpu().float())
        with _host_decode_threads():
            audio = dec(normalized)
        return (batch_first_waveform(audio.waveform.detach().cpu().float()),)

    module.decode = decode


def _cast_latents(tensor: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Cast ``tensor`` to ``dtype``. A separate function lets torch.compile compile the cast."""
    return tensor.to(dtype=dtype)


def _compiled_cast():
    """Return the compiled ``_cast_latents``."""
    return _compile_once(_cast_latents, "ltx2_cast_latents")


#: The (source, target) dtype pairs whose in-graph cast failed. They use a host round-trip.
_HOST_CAST_PAIRS: set[tuple[torch.dtype, torch.dtype]] = set()


def _cast_device_dtype(tensor: Any, dtype: torch.dtype) -> Any:
    """Cast a device tensor in a compiled graph, so it stays on the device.

    Neuron rejects an eager cross-dtype copy::

        RuntimeError: Expected self.dtype() == dst.dtype() to be true, but got false

    A compiled cast works. A host round-trip costs two transfers for each call. Off Neuron, use the eager cast.
    """
    if not isinstance(tensor, torch.Tensor) or tensor.dtype == dtype:
        return tensor
    if tensor.device.type != "neuron":
        return tensor.to(dtype=dtype)
    pair = (tensor.dtype, dtype)
    if pair not in _HOST_CAST_PAIRS:
        try:
            return _compiled_cast()(tensor, dtype)
        except Exception:
            # Do not fail a generation because of a cast. Use the host round-trip.
            _HOST_CAST_PAIRS.add(pair)
            logger.warning(
                "[NeuronLTX2] The in-graph cast from %s to %s failed. This cast and the later "
                "casts of this pair use a host round-trip, with two transfers for each cast.",
                tensor.dtype,
                dtype,
                exc_info=True,
            )
    return tensor.cpu().to(dtype).to(tensor.device)


def _upcast_fp32(tensor: Any) -> Any:
    """Cast ``tensor`` to fp32 with ``_cast_device_dtype``.

    On Neuron, the cast runs in a compiled graph on the device. Non-tensors and fp32
    tensors pass through.
    """
    return _cast_device_dtype(tensor, torch.float32)


#: The request inputs that the prompt cache key does not hold. A request that gives one of
#: them encodes its prompts (see ``NeuronLTX2Pipeline._prompt_cache_key``).
_PROMPT_CACHE_BYPASS_INPUTS = (
    "prompt_embeds",
    "negative_prompt_embeds",
    "prompt_attention_mask",
    "negative_prompt_attention_mask",
)


def _shares_prompt_encode() -> bool:
    """True when one rank encodes the prompt and the others receive it by broadcast.

    This applies to the host text encoder only. The Neuron text encoder runs on every rank
    (see ``encode_prompt``). Set VLLM_OMNI_NEURON_LTX2_ENCODE_ON_EVERY_RANK=1 to load Gemma
    and encode the prompt on every rank.

    Example::

        if _shares_prompt_encode(): ...
    """
    if envs.VLLM_OMNI_NEURON_LTX2_ENCODE_ON_EVERY_RANK:
        return False
    return dist.is_initialized() and dist.get_world_size() > 1


def _encodes_prompt_locally() -> bool:
    """True on the rank that loads Gemma and encodes the prompt.

    Example::

        if _encodes_prompt_locally(): load_gemma()
    """
    return not _shares_prompt_encode() or dist.get_rank() == 0


def _broadcast_prompt_encoding(out: Any) -> Any:
    """Send rank 0's prompt encoding to every rank, over the host (gloo) world group.

    The encoding is a tuple of host tensors, so it uses ``broadcast_object_list`` on the
    CPU group. Every rank calls ``encode_prompt`` at the same point, so the collectives
    match.

    Example::

        out = _broadcast_prompt_encoding(out if rank == 0 else None)
    """
    if not _shares_prompt_encode():
        return out
    # vLLM-Omni keeps its own world group; vLLM's is not initialized in these workers.
    from vllm_omni.diffusion.distributed.parallel_state import get_world_group

    box = [out]
    dist.broadcast_object_list(box, src=0, group=get_world_group().cpu_group)
    return box[0]


def _move_to(value: Any, device: Any) -> Any:
    """``value`` with each tensor (also in a tuple or a list) moved to ``device``."""
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, (list, tuple)):
        return type(value)(_move_to(v, device) for v in value)
    return value


def _cfg_gather_many(*tensors: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """All-gather each tensor across the CFG group, inside a compiled graph.

    Returns the gathered parts flat: for input ``i`` and CFG rank ``r`` the part is at
    ``i * world + r``.

    Upstream gathers with an eager ``all_gather``. On Neuron, that gives partly stale
    data to the combine. A ``fullgraph`` compile lowers it to a Neuron collective op, as
    ``NeuronCFGParallelMixin`` does for two branches.

    Example::

        parts = _compiled_cfg_gather()(video_pred, audio_pred)
    """
    from vllm_omni.diffusion.distributed.parallel_state import get_cfg_group

    group = get_cfg_group()
    out: list[torch.Tensor] = []
    for tensor in tensors:
        out.extend(group.all_gather(tensor, separate_tensors=True))
    return tuple(out)


def _x0_guided_velocity(
    x: torch.Tensor,
    sigma: torch.Tensor,
    cond: torch.Tensor,
    uncond: torch.Tensor | None,
    ptb: torch.Tensor | None,
    modality: torch.Tensor | None,
    cfg: float,
    stg: float,
    mod: float,
    rescale: float,
    keep: torch.Tensor | None = None,
) -> torch.Tensor:
    """Combine the guidance branches on denoised predictions and return the velocity.

    Convert each velocity to ``x0 = x - sigma * v``, combine, rescale toward
    ``std(cond)``, and return ``(x - x0) / sigma``. ``sigma`` is a 0-d tensor, so a new
    sigma does not cause a recompile.

    Image-to-video: ``keep`` ``[B, T, 1]`` is 0 for the conditioned tokens. They use the
    per-token sigma ``sigma * keep``, as upstream ``_video_guidance_model_sigma`` does,
    and their velocity is 0, so the first frame stays fixed (upstream
    ``_step_video_latents_i2v``).

    Example::

        v = _x0_guided_velocity(x, sigma, cond, uncond, ptb, mod_pred, 3.0, 1.0, 3.0, 0.7)
    """
    token_sigma = sigma if keep is None else sigma * keep.to(x.dtype)
    to_x0 = lambda v: x - token_sigma * v  # noqa: E731
    c = to_x0(cond)
    pred = c
    if uncond is not None:
        pred = pred + (cfg - 1.0) * (c - to_x0(uncond))
    if ptb is not None:
        pred = pred + stg * (c - to_x0(ptb))
    if modality is not None:
        pred = pred + (mod - 1.0) * (c - to_x0(modality))
    if rescale > 0:
        factor = c.std() / (pred.std() + 1e-12)
        pred = pred * (rescale * factor + (1 - rescale))
    velocity = (x - pred) / sigma
    return velocity if keep is None else velocity * keep.to(velocity.dtype)


def _compiled_x0_guided_velocity():
    """Return the compiled ``_x0_guided_velocity``."""
    return _compile_once(_x0_guided_velocity)


def _compiled_cfg_gather():
    """Return the compiled ``_cfg_gather_many``."""
    return _compile_once(_cfg_gather_many)


# The reference guidance parameters, from ltx_pipelines LTX_2_3_PARAMS. They are constants
# of the model.
#: Audio uses its own, much stronger, CFG scale.
REFERENCE_AUDIO_CFG_SCALE = 7.0
#: Spatio-temporal guidance: the scale, and the blocks whose self-attention it skips.
REFERENCE_STG_SCALE = 1.0
REFERENCE_STG_BLOCKS = (28,)
#: Cross-modal (modality) guidance scale.
REFERENCE_MODALITY_SCALE = 3.0


def _guidance_scales(pipe: Any, true_cfg_scale: Any) -> tuple[float, float, float, float, float]:
    """Return ``(video_cfg, audio_cfg, stg, modality, rescale)`` of the current step.

    Example::

        cfg, audio_cfg, stg, mod, rescale = _guidance_scales(self, 3.0)
    """
    cfg = (
        true_cfg_scale
        if isinstance(true_cfg_scale, (int, float))
        else (pipe._guidance_scale or 1.0)
    )
    return (
        float(cfg),
        float(pipe._audio_cfg_scale),
        float(pipe._stg_scale or 0.0),
        float(pipe._modality_scale if pipe._modality_scale is not None else 1.0),
        float(pipe._guidance_rescale or 0.0),
    )


class _VideoAudioStep:
    """Step the video scheduler and the audio scheduler as one scheduler.

    It replaces upstream ``LTXVideoAudioStepAdapter`` (``per_request_scheduler``). The scheduler
    subclass holds the compiled Euler step and the fused step tail, so use ``scheduler.step``.

    Example::

        step = _VideoAudioStep(pipeline.scheduler, audio_scheduler)
        ((video, audio),) = step.step((v_video, v_audio), (t, t), (video, audio))
    """

    def __init__(self, video_scheduler: Any, audio_scheduler: Any) -> None:
        self.video_scheduler = video_scheduler
        self.audio_scheduler = audio_scheduler

    def step(self, noise_pred, t, latents, return_dict=False, generator=None):
        del return_dict
        video = self.video_scheduler.step(
            noise_pred[0], t[0], latents[0], return_dict=False, generator=generator
        )[0]
        audio = self.audio_scheduler.step(
            noise_pred[1], t[1], latents[1], return_dict=False, generator=generator
        )[0]
        return ((video, audio),)


def _contiguous_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    """Return the strides of a contiguous tensor of ``shape``, size-1 dims included.

    Example::

        _contiguous_strides((1, 126, 128))  # (16128, 128, 1)
    """
    strides, step = [], 1
    for size in reversed(shape):
        strides.append(step)
        step *= max(size, 1)
    return tuple(reversed(strides))


def _canonical_layout(t: Any) -> Any:
    """Return ``t`` with contiguous strides in each dim. Copy through the host when necessary.

    ``is_contiguous()`` ignores the stride of a size-1 dim, but the compiled DiT guards
    on it. A different batch stride (for example a slice of the padded audio buffer)
    compiles the DiT again. Neuron eager mode cannot make a view contiguous, so the copy
    goes through the host.

    Example::

        x = _canonical_layout(x)  # x.stride() == _contiguous_strides(x.shape)
    """
    if not isinstance(t, torch.Tensor) or t.stride() == _contiguous_strides(tuple(t.shape)):
        return t
    host = t.detach().cpu()
    return torch.empty(host.shape, dtype=host.dtype).copy_(host).to(t.device)


def _drop_audio_pad(latents: torch.Tensor, length: int) -> torch.Tensor:
    """Keep the first ``length`` audio tokens of a packed ``[B, S, C]`` latent.

    Example::

        latents = _drop_audio_pad(latents, 126)  # [1, 128, 128] -> [1, 126, 128]
    """
    return _canonical_layout(latents.detach()[:, :length])


def _inject_initial_latent(upstream_name: str, out: Any) -> Any:
    """Replace the drawn initial noise with a saved tensor. A diagnostic only.

    Two implementations can draw the initial noise through different RNG paths, so one seed
    gives different noise. Set VLLM_OMNI_NEURON_LTX2_INIT_LATENTS_DIR to a directory with
    ``init_v_lat.pt`` and ``init_a_lat.pt`` from the other run (``torch.save``). See
    Accuracy Evaluation in the model card. The pipeline ignores a tensor with a different
    shape, so the warmup draws keep their own noise.

    Example::

        VLLM_OMNI_NEURON_LTX2_INIT_LATENTS_DIR=/path/to/ref_dump python examples/ltx2/run.py ...
    """
    directory = envs.VLLM_OMNI_NEURON_LTX2_INIT_LATENTS_DIR
    if not directory:
        return out
    name = {"prepare_latents": "init_v_lat.pt", "prepare_audio_latents": "init_a_lat.pt"}.get(
        upstream_name
    )
    if name is None:
        return out
    path = os.path.join(directory, name)
    drawn = out[0] if isinstance(out, tuple) else out
    if not os.path.exists(path) or not isinstance(drawn, torch.Tensor):
        return out
    # Cast on the host first. Neuron cannot change the dtype during a copy.
    saved = torch.load(path, map_location="cpu").to(drawn.dtype).to(drawn.device)
    if tuple(saved.shape) != tuple(drawn.shape):
        logger.info(
            "[NeuronLTX2] %s: The saved shape %s is not the drawn shape %s. The pipeline keeps "
            "the drawn noise.",
            name,
            tuple(saved.shape),
            tuple(drawn.shape),
        )
        return out
    logger.info(
        "[NeuronLTX2] %s: The pipeline uses the saved initial latent %s.", upstream_name, path
    )
    return (saved,) + tuple(out[1:]) if isinstance(out, tuple) else saved


#: The state of the trajectory dump: the last latent of each stream and the dump counters.
_LATENT_TRAJECTORY: dict[Any, Any] = {}


def _dump_trajectory(latent: Any, tag: str) -> None:
    """Save each new latent of one stream in VLLM_OMNI_NEURON_LTX2_TRAJ_DUMP_DIR.

    ``tag`` is ``in`` (video) or ``ain`` (audio). The file name is
    ``port_<tag><k>_S<len>.pt``. The guidance branches of one step share the latent, so the
    dump skips a repeat.

    Example::

        VLLM_OMNI_NEURON_LTX2_TRAJ_DUMP_DIR=/path/to/dump python examples/ltx2/run.py ...
    """
    dump_dir = envs.VLLM_OMNI_NEURON_LTX2_TRAJ_DUMP_DIR
    if (
        not dump_dir
        or not _decodes_output()
        or not isinstance(latent, torch.Tensor)
        or latent.dim() != 3
    ):
        return
    full = latent.detach().cpu().float()
    prev = _LATENT_TRAJECTORY.get(("last", tag))
    _LATENT_TRAJECTORY[("last", tag)] = full
    if prev is not None and prev.shape == full.shape and torch.equal(prev, full):
        return
    os.makedirs(dump_dir, exist_ok=True)
    key = (tag, full.shape[1])
    k = _LATENT_TRAJECTORY.get(key, 0)
    _LATENT_TRAJECTORY[key] = k + 1
    torch.save(full, os.path.join(dump_dir, f"port_{tag}{k:02d}_S{full.shape[1]}.pt"))


def _reset_sp_shard_depth() -> None:
    """Set the sequence-parallel shard depth back to 0 before a transformer forward.

    The LTX-2 SP plan has more shard hooks than gather hooks, so ``_sp_shard_depth``
    grows on each forward. Dynamo guards on it, so each step recompiles and finally hits
    the recompile limit. Dynamo also guards on ``_sp_equal_pad_stack``, so clear it too.
    Call this from eager code before each transformer forward.
    """
    from vllm_omni.diffusion.forward_context import (
        get_forward_context,
        is_forward_context_available,
    )

    if is_forward_context_available():
        ctx = get_forward_context()
        ctx._sp_shard_depth = 0
        pad_stack = getattr(ctx, "_sp_equal_pad_stack", None)
        if pad_stack:
            pad_stack.clear()


def _euler_update(
    sample: torch.Tensor, model_output: torch.Tensor, dt: torch.Tensor
) -> torch.Tensor:
    """Return ``sample + dt * model_output`` in fp32, cast back to the dtype of ``sample``.

    This is the Euler update of ``FlowMatchEulerDiscreteScheduler.step``, as a separate
    function so that it can be compiled.

    Example::

        prev = _euler_update(sample_bf16, velocity_fp32, dt)  # dt: [1] fp32
    """
    return (sample.to(torch.float32) + dt * model_output.to(torch.float32)).to(sample.dtype)


def _compiled_euler():
    """Return the compiled ``_euler_update``."""
    return _compile_once(_euler_update, "ltx2_euler_update")


def _host_sigma_table(sched: Any) -> torch.Tensor:
    """Return an fp32 host copy of ``sched.sigmas``. Copy again only after the sigmas change.

    Example::

        sigmas = _host_sigma_table(scheduler)
    """
    host = getattr(sched, "_host_sigmas", None)
    if host is None or host[0] is not sched.sigmas:
        host = (sched.sigmas, sched.sigmas.detach().cpu().to(torch.float32))
        sched._host_sigmas = host
    return host[1]


def _neuron_scheduler_cls():
    """Return a ``FlowMatchEulerDiscreteScheduler`` subclass that is safe on Neuron.

    ``step`` uses one of three paths:

    - When the fused step tail already computed the next latent (see
      ``_fused_guided_step``), ``step`` returns that latent.
    - Else, for a Neuron sample, one compiled graph does the Euler update
      (``_compiled_step``).
    - Else, ``step`` gives the diffusers ``step`` an fp32 sample and casts the result back.
      The diffusers ``step`` starts with ``sample.to(torch.float32)``, and Neuron rejects
      this eager cross-dtype copy::

          RuntimeError: Expected self.dtype() == dst.dtype() to be true, but got false

    It is a subclass, not an instance patch, because upstream copies the video scheduler
    to make the audio scheduler.
    """
    from diffusers import FlowMatchEulerDiscreteScheduler

    class _NeuronFlowMatchScheduler(FlowMatchEulerDiscreteScheduler):
        def __deepcopy__(self, memo):
            """Copy the scheduler without a deepcopy of device tensor storage.

            Upstream forward calls ``copy.deepcopy(self.scheduler)``. After a run, the
            scheduler holds device ``sigmas`` and ``timesteps``, and a deepcopy of a
            Neuron storage crashes the worker::

                !!!!!!! Segfault encountered !!!!!!!

            Copy each tensor through the host instead. The copy is still independent.
            The copy also applies to each tensor in a tuple, a list or a dict, for example
            the device sigmas in the ``_host_sigmas`` cache. The two-stage recipe copies
            the scheduler again for its second phase.
            """
            import copy as _copy

            def _copy_value(value):
                if isinstance(value, torch.Tensor):
                    return value.cpu().clone().to(value.device)
                if type(value) in (tuple, list):
                    return type(value)(_copy_value(v) for v in value)
                if type(value) is dict:
                    return {k: _copy_value(v) for k, v in value.items()}
                return _copy.deepcopy(value, memo)

            cls = type(self)
            clone = cls.__new__(cls)
            memo[id(self)] = clone
            for key, value in self.__dict__.items():
                clone.__dict__[key] = _copy_value(value)
            return clone

        def _compiled_step(self, model_output, timestep, sample, return_dict: bool):
            """Do the Euler update as one compiled graph on the device.

            The eager diffusers update on Lite copies the latent through the host many
            times. ``dt`` comes from a host copy of the sigmas as a ``[1]`` tensor, so the
            graph does not recompile at each step.
            """
            if self.step_index is None:
                self._init_step_index(timestep)
            host = _host_sigma_table(self)
            i = self.step_index
            dt = (host[i + 1] - host[i]).reshape(1).to(sample.device)
            # Wait for the guided velocity first. The runtime execution queue is shorter
            # than the graphs of one step. Without a wait, the run fails with "Execution
            # Queue Full".
            model_output.flatten()[0].cpu()
            prev = _compiled_euler()(sample, model_output, dt)
            self._step_index += 1
            if not return_dict:
                return (prev,)
            from diffusers.schedulers.scheduling_flow_match_euler_discrete import (
                FlowMatchEulerDiscreteSchedulerOutput,
            )

            return FlowMatchEulerDiscreteSchedulerOutput(prev_sample=prev)

        def step(self, model_output, timestep, sample, *args: Any, **kwargs: Any):
            target_dtype = sample.dtype if isinstance(sample, torch.Tensor) else None
            fused = (
                _FUSED_NEXT.pop(id(model_output), None)
                if isinstance(model_output, torch.Tensor)
                else None
            )
            if fused is not None and fused[0] is model_output:
                # The fused step tail already did this update (see _fused_guided_step).
                if self.step_index is None:
                    self._init_step_index(timestep)
                self._step_index += 1
                _mark_phase("scheduler", end_of_step=True, result=fused[1])
                if not kwargs.get("return_dict", True):
                    return (fused[1],)
                from diffusers.schedulers.scheduling_flow_match_euler_discrete import (
                    FlowMatchEulerDiscreteSchedulerOutput,
                )

                return FlowMatchEulerDiscreteSchedulerOutput(prev_sample=fused[1])
            if (
                not args
                and set(kwargs) <= {"return_dict", "generator"}
                and isinstance(sample, torch.Tensor)
                and isinstance(model_output, torch.Tensor)
                and sample.device.type == "neuron"
                and not self.config.stochastic_sampling
            ):
                result = self._compiled_step(
                    model_output, timestep, sample, kwargs.get("return_dict", True)
                )
                _mark_phase("scheduler", end_of_step=True, result=result)
                return result
            result = super().step(model_output, timestep, _upcast_fp32(sample), *args, **kwargs)
            _mark_phase("scheduler", end_of_step=True, result=result)
            if target_dtype is None or target_dtype == torch.float32:
                return result

            def _back(value):
                return _cast_device_dtype(value, target_dtype)

            # return_dict=False -> tuple; return_dict=True -> SchedulerOutput.
            if isinstance(result, tuple):
                return tuple(_back(v) for v in result)
            prev = getattr(result, "prev_sample", None)
            if prev is not None:
                result.prev_sample = _back(prev)
            return result

    return _NeuronFlowMatchScheduler


_IR_TORCH_WRAP_DISABLED = {"done": False}


def _disable_vllm_ir_torch_wrap() -> None:
    """Make vLLM IR ops dispatch directly instead of through a torch custom op.

    The DiT norms use the vLLM ``RMSNorm``, which calls ``ir.ops.rms_norm``. The torch
    custom-op wrap gets to the Neuron compiler as a ``torch.operator`` with no lowering::

        error: failed to legalize operation 'torch.operator' that was explicitly marked
        illegal

    The wrap is for Inductor only. Direct dispatch gives plain torch ops with the same
    result. This applies to the full process, because all ``ir.ops`` calls in the DiT
    have the same problem.
    """
    if _IR_TORCH_WRAP_DISABLED["done"]:
        return
    try:
        from vllm.ir.op import set_default_torch_wrap
    except ImportError:  # older vLLM without the IR op layer
        _IR_TORCH_WRAP_DISABLED["done"] = True
        return

    # The module global is not sufficient. vLLM-Omni enters
    # ``vllm.ir.enable_torch_wrap(compilation_config.ir_enable_torch_wrap)`` around each
    # forward, so also clear the config field (as vllm/platforms/cpu.py does). The field
    # can be True when the platform changes the backend after the config is built.
    set_default_torch_wrap(False)
    observed = "unavailable"
    try:
        from vllm.config import get_current_vllm_config

        compilation_config = get_current_vllm_config().compilation_config
        observed = repr(compilation_config.ir_enable_torch_wrap)
        compilation_config.ir_enable_torch_wrap = False
    except Exception as exc:  # no active config context, or field absent
        logger.warning(
            "[NeuronLTX2] The pipeline could not clear compilation_config.ir_enable_torch_wrap "
            "(%s). The pipeline also patches vllm.ir.enable_torch_wrap to keep the wrap off.",
            exc,
        )

    # The model runner can give a different config object to set_forward_context. Thus
    # also force the context manager to keep the wrap off.
    try:
        import vllm.ir as _vllm_ir

        _unpatched = _vllm_ir.enable_torch_wrap
        if getattr(_unpatched, "_neuron_forced_off", False) is False:

            def _forced_off(enable: bool = True, _inner=_unpatched):
                return _inner(False)

            _forced_off._neuron_forced_off = True
            _vllm_ir.enable_torch_wrap = _forced_off
    except Exception as exc:
        logger.warning(
            "[NeuronLTX2] The pipeline could not patch vllm.ir.enable_torch_wrap (%s). A forward "
            "context can turn the wrap on again, and the DiT compile can then fail.",
            exc,
        )

    _IR_TORCH_WRAP_DISABLED["done"] = True
    logger.info(
        "[NeuronLTX2] The vLLM IR torch custom-op wrap is off, so that RMSNorm and the other "
        "IR ops lower to StableHLO. compilation_config.ir_enable_torch_wrap was %s.",
        observed,
    )


_SPLIT_ROPE_PATCHED = {"done": False}


def _patch_split_rope_out_of_place() -> None:
    """Replace the split-RoPE apply function with an out-of-place equivalent.

    Upstream ``apply_split_rotary_emb`` calls ``addcmul_`` on slice views of ``out``.
    Neuron eager mode can lose an in-place write through a slice view. The rotation is
    then incomplete, and the video is spatially incoherent. The out-of-place form computes
    the rotation in fp32 and returns the input dtype.
    The checkpoint sets ``rope_type=split``, so video and audio self-attention use this
    path.
    """
    if _SPLIT_ROPE_PATCHED["done"]:
        return
    from vllm_omni.diffusion.models.ltx2 import ltx2_transformer as _mod

    def apply_split_rotary_emb(x, freqs, *, head_dim):
        cos, sin = freqs
        x_dtype = x.dtype
        needs_reshape = False
        if x.ndim != 4 and cos.ndim == 4:
            b = x.shape[0]
            _, h, t, _ = cos.shape
            x = x.reshape(b, t, h, head_dim).swapaxes(1, 2)
            needs_reshape = True
        last = x.shape[-1]
        if last % 2 != 0:
            raise ValueError(
                f"x.shape[-1] must be even for split rotary. The value is {last}. "
                "Check the head dimension."
            )
        r = last // 2
        split_x = x.reshape(*x.shape[:-1], 2, r).float()
        first_x = split_x[..., :1, :]
        second_x = split_x[..., 1:, :]
        cos_u = cos.unsqueeze(-2)
        sin_u = sin.unsqueeze(-2)
        base = split_x * cos_u
        first_out = base[..., :1, :] - sin_u * second_x
        second_out = base[..., 1:, :] + sin_u * first_x
        out = torch.cat([first_out, second_out], dim=-2).reshape(*base.shape[:-2], last)
        if needs_reshape:
            out = out.swapaxes(1, 2).reshape(b, t, h * head_dim)
        return out.to(dtype=x_dtype)

    _mod.apply_split_rotary_emb = apply_split_rotary_emb
    _SPLIT_ROPE_PATCHED["done"] = True
    logger.info(
        "[NeuronLTX2] apply_split_rotary_emb is out of place. Neuron eager mode can lose the "
        "in-place write through a slice view in the upstream version."
    )


#: Component key prefixes in the single-file checkpoint.
CKPT_PREFIXES = {
    "transformer": "model.diffusion_model.",
    "vae": "vae.",
    "audio_vae": "audio_vae.",
    # The audio decodes read the vocoder weights from the checkpoint file. This entry
    # gives the vocoder keys an owner in the prefix table.
    "vocoder": "vocoder.",
}

#: The key prefixes of the text connectors. ``_load_connector_weights`` loads them into the
#: diffusers ``LTX2TextConnectors``. The video and audio connector keys are inside the DiT
#: prefix, and the transformer ``load_weights`` ignores them. The feature extractor keys
#: are outside the DiT prefix.
CONNECTOR_PREFIXES = {
    "video_connector": "model.diffusion_model.video_embeddings_connector.",
    "audio_connector": "model.diffusion_model.audio_embeddings_connector.",
    "feature_extractor": "text_embedding_projection.",
}


# --- single-file checkpoint readers -----------------------------------------------
# See the module docstring for why this file reads the checkpoint directly.


def resolve_checkpoint_file(checkpoint: str) -> str:
    """Return the .safetensors file of ``checkpoint``, a file or a directory.

    For a directory, return the first ``*.safetensors`` file in sorted order. Skip the
    two-stage files, whose names contain ``lora``, ``upscaler`` or ``merged``. These files
    are not the checkpoint.
    """
    import glob

    if os.path.isfile(checkpoint):
        return checkpoint
    if os.path.isdir(checkpoint):
        # The two-stage files (the distilled LoRA, the spatial upsampler and the merged
        # refine checkpoint) can be in the same directory. They are not the checkpoint.
        matches = sorted(
            m
            for m in glob.glob(os.path.join(checkpoint, "*.safetensors"))
            if not any(t in os.path.basename(m) for t in ("lora", "upscaler", "merged"))
        )
        if not matches:
            raise ValueError(
                f"The directory {checkpoint!r} has no LTX-2 .safetensors checkpoint. Put the "
                "checkpoint in this directory."
            )
        return matches[0]
    raise ValueError(
        f"The checkpoint path {checkpoint!r} does not exist. Set the model path to the "
        "directory of the LTX-2 checkpoint."
    )


def read_checkpoint_config(checkpoint: str) -> dict:
    """Return the ltx-core config in the safetensors ``__metadata__["config"]``.

    Its top-level keys are the components (see ``read_component_config``).
    ``LTX2Config.from_safetensors`` reads the same source. There is no ``config.json``.
    """
    import json

    from safetensors import safe_open

    path = resolve_checkpoint_file(checkpoint)
    with safe_open(path, framework="pt", device="cpu") as f:
        raw = (f.metadata() or {}).get("config")
    if raw is None:
        raise ValueError(
            f"{path!r} has no __metadata__['config']. The pipeline reads the model config "
            "from this metadata, and model_config can only override its keys. Use an LTX-2 "
            "single-file checkpoint that has the config in its metadata."
        )
    return json.loads(raw)


def read_checkpoint_model_version(checkpoint: str) -> str:
    """Return the LTX release of the checkpoint, ``"2"``, ``"2.3"`` or ``"2.5"``.

    The safetensors ``__metadata__["model_version"]`` holds it (for example ``"2.3.0"``).
    Without the key, return ``"2.3"``, the release that this pipeline supports.

    Example::

        read_checkpoint_model_version("/ckpt")  # "2.3"
    """
    from safetensors import safe_open

    with safe_open(resolve_checkpoint_file(checkpoint), framework="pt", device="cpu") as f:
        version = str((f.metadata() or {}).get("model_version", ""))
    for release in ("2.5", "2.3"):
        if version.startswith(release):
            return release
    return "2" if version.startswith("2") else "2.3"


def read_component_config(checkpoint: str, component: str) -> dict:
    """Return the config subtree of a non-DiT component (``vae`` or ``audio_vae``).

    The top-level keys are ``{audio_vae, scheduler, transformer, vae, vocoder}``. The
    subtrees use the ltx-core format, not the diffusers format. Use the
    ``translate_*_config`` functions before a diffusers constructor, or it raises on
    unexpected keys.
    """
    config = read_checkpoint_config(checkpoint)
    sub = config.get(component)
    if isinstance(sub, dict):
        return sub
    logger.warning(
        "[NeuronLTX2] The checkpoint config has no %r subtree, so the pipeline uses the "
        "diffusers defaults. Use a checkpoint whose config has this subtree.",
        component,
    )
    return {}


#: ltx-core's shift anchors (``ltx_core.components.schedulers``).
_BASE_SHIFT_ANCHOR = 1024
_MAX_SHIFT_ANCHOR = 4096


def ltx2_sigma_schedule(
    steps: int,
    num_tokens: int | None = None,
    max_shift: float = 2.05,
    base_shift: float = 0.95,
    stretch: bool = True,
    terminal: float = 0.1,
):
    """Return the ltx-core ``LTX2Scheduler.execute`` sigmas as a ``[steps + 1]`` tensor.

    Two transforms on ``linspace(1, 0, steps + 1)``:

      1. a shift ``exp(m) / (exp(m) + (1/s - 1))``. ``m`` is linear in the token count,
         from ``base_shift`` at 1024 tokens to ``max_shift`` at 4096 tokens;
      2. an optional stretch, so that the last non-zero sigma is ``terminal``.

    With no ``num_tokens``, the shift is ``max_shift``, as in the ltx_pipelines one-stage
    pipeline. The upstream default schedule is different (see ``NeuronLTX2Pipeline.forward``).

    ``steps < 2`` raises, because ltx-core gives NaN there (the stretch divides by zero).
    A single-step test must supply its sigmas.
    """
    if steps < 2:
        raise ValueError(
            f"ltx2_sigma_schedule needs steps >= 2, and the value is {steps}. The ltx-core "
            "LTX2Scheduler gives NaN for one step, because the stretch divides by zero. "
            "Supply the sigmas for a single-step test."
        )

    tokens = _MAX_SHIFT_ANCHOR if num_tokens is None else num_tokens
    sigmas = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float32)

    slope = (max_shift - base_shift) / (_MAX_SHIFT_ANCHOR - _BASE_SHIFT_ANCHOR)
    intercept = base_shift - slope * _BASE_SHIFT_ANCHOR
    shift = tokens * slope + intercept

    shift_exp = math.exp(shift)
    nonzero = sigmas != 0
    # Transform only the non-zero entries, so 1/s at s == 0 has no effect.
    sigmas = torch.where(
        nonzero,
        shift_exp / (shift_exp + (1.0 / sigmas.clamp(min=torch.finfo(torch.float32).tiny) - 1.0)),
        torch.zeros_like(sigmas),
    )

    if stretch:
        one_minus = 1.0 - sigmas[nonzero]
        scale = one_minus[-1] / (1.0 - terminal)
        sigmas[nonzero] = 1.0 - (one_minus / scale)

    return sigmas.to(torch.float32)


#: ltx-core compress-block name -> diffusers ``downsample_type``. ``_res`` is the residual
#: encoder variant.
_COMPRESS_KINDS = {
    "compress_space": "spatial",
    "compress_space_res": "spatial",
    "compress_time": "temporal",
    "compress_time_res": "temporal",
    "compress_all": "spatiotemporal",
    "compress_all_res": "spatiotemporal",
}


def _walk_ltx_core_blocks(blocks: list) -> tuple[list[int], list[str], list[int]]:
    """Split an ltx-core ``encoder_blocks`` / ``decoder_blocks`` list into three lists.

    The list alternates ``res_x`` groups with ``compress_*`` stages, e.g.::

        [["res_x", {"num_layers": 4}], ["compress_space_res", {"multiplier": 2}], ...]

    Returns ``(layers_per_group, downsample_types, multipliers)``. There is one layer
    count for each ``res_x`` group (one more than the compress stages), and one type
    and multiplier for each compress stage.
    """
    layers: list[int] = []
    kinds: list[str] = []
    mults: list[int] = []
    pending = 0
    for name, params in blocks:
        if name == "res_x":
            pending += int(params.get("num_layers", 1))
        elif name in _COMPRESS_KINDS:
            layers.append(pending)
            pending = 0
            kinds.append(_COMPRESS_KINDS[name])
            mults.append(int(params.get("multiplier", 1)))
        else:
            raise ValueError(
                f"Unknown ltx-core VAE block {name!r}. Add the block to _COMPRESS_KINDS."
            )
    layers.append(pending)
    return layers, kinds, mults


def translate_video_vae_config(cfg: dict) -> dict:
    """Translate an ltx-core ``CausalVideoAutoencoder`` config for ``AutoencoderKLLTX2Video``.

    ltx-core gives base channels and ``encoder_blocks`` / ``decoder_blocks`` lists.
    diffusers needs flat tuples for each stage. The result builds 170 parameters, the
    same as the 170 ``vae.`` tensors. For
    ltx-2.3::

        block_out_channels         (256, 512, 1024, 1024)   layers_per_block (4, 6, 4, 2, 2)
        decoder_block_out_channels (256, 256, 512, 1024)    upsample_factor  (2, 1, 2, 2)

    The last encoder compress stage has ``multiplier: 1``, so the top width stays 1024.

    The parameter names differ from the checkpoint, so most checkpoint weights do not load
    into this VAE (see ``_install_ref_video_decode``). The pipeline uses only its config and
    its latent statistics.
    """
    enc_layers, enc_kinds, enc_mults = _walk_ltx_core_blocks(cfg["encoder_blocks"])
    dec_layers, _dec_kinds, dec_mults = _walk_ltx_core_blocks(cfg["decoder_blocks"])

    # Encoder channels: base, multiplied by each compress stage in turn.
    ch = int(cfg.get("encoder_base_channels", 128))
    block_out: list[int] = []
    for m in enc_mults:
        ch *= m
        block_out.append(ch)

    # Decoder channels, from low to high, in the diffusers order.
    ch = int(cfg.get("decoder_base_channels", 128))
    dec_out: list[int] = []
    for m in reversed(dec_mults):
        ch *= m
        dec_out.append(ch)

    # The pipeline sizes the latents from the compression ratios. The diffusers value
    # ignores downsample_type and gives 64x/16x. The real VAE is 32x spatial and 8x
    # temporal, so count the stages for each axis.
    patch_size = int(cfg.get("patch_size", 4))
    patch_size_t = int(cfg.get("patch_size_t", 1))
    n_spatial = sum(1 for k in enc_kinds if k in ("spatial", "spatiotemporal"))
    n_temporal = sum(1 for k in enc_kinds if k in ("temporal", "spatiotemporal"))

    return {
        "spatial_compression_ratio": patch_size * (2**n_spatial),
        "temporal_compression_ratio": patch_size_t * (2**n_temporal),
        "patch_size_t": patch_size_t,
        "in_channels": cfg.get("in_channels", 3),
        "out_channels": cfg.get("out_channels", 3),
        "latent_channels": cfg.get("latent_channels", 128),
        "patch_size": cfg.get("patch_size", 4),
        "scaling_factor": cfg.get("scaling_factor", 1.0),
        "timestep_conditioning": cfg.get("timestep_conditioning", False),
        "encoder_spatial_padding_mode": cfg.get("spatial_padding_mode", "zeros"),
        "decoder_spatial_padding_mode": cfg.get("spatial_padding_mode", "zeros"),
        "block_out_channels": tuple(block_out),
        "layers_per_block": tuple(enc_layers),
        "spatio_temporal_scaling": tuple(True for _ in enc_mults),
        "downsample_type": tuple(enc_kinds),
        "decoder_block_out_channels": tuple(dec_out),
        "decoder_layers_per_block": tuple(dec_layers),
        "decoder_spatio_temporal_scaling": tuple(True for _ in dec_mults),
        "upsample_type": tuple("spatiotemporal" for _ in dec_mults),
        "upsample_residual": tuple(True for _ in dec_mults),
        # Reversed to match decoder_block_out_channels (low -> high). The other order
        # builds 186 parameters instead of 170, with no shape error.
        "upsample_factor": tuple(reversed(dec_mults)),
        "decoder_inject_noise": tuple(False for _ in dec_layers),
    }


def translate_audio_vae_config(cfg: dict) -> dict:
    """Translate an ltx-core audio-VAE config for ``AutoencoderKLLTX2Audio``.

    The parameters are under ``model.params.ddconfig``. The hop length is in
    ``preprocessing.stft``. Some names change, for example ``ch`` -> ``base_channels``.
    """
    params = (cfg.get("model") or {}).get("params") or {}
    dd = params.get("ddconfig") or {}
    stft = ((cfg.get("preprocessing") or {}).get("stft")) or {}

    out = {
        "base_channels": dd.get("ch", 128),
        "output_channels": dd.get("out_ch", 2),
        "in_channels": dd.get("in_channels", 2),
        "latent_channels": dd.get("z_channels", 8),
        "resolution": dd.get("resolution", 256),
        "mel_bins": dd.get("mel_bins", 64),
        "double_z": dd.get("double_z", True),
        "dropout": dd.get("dropout", 0.0),
        "norm_type": dd.get("norm_type", "pixel"),
        "causality_axis": dd.get("causality_axis", "height"),
        "num_res_blocks": dd.get("num_res_blocks", 2),
        "mid_block_add_attention": dd.get("mid_block_add_attention", False),
        "sample_rate": params.get("sampling_rate", 16000),
        "mel_hop_length": stft.get("hop_length", 160),
    }
    if dd.get("ch_mult") is not None:
        out["ch_mult"] = tuple(dd["ch_mult"])
    if dd.get("attn_resolutions"):
        out["attn_resolutions"] = tuple(dd["attn_resolutions"])
    return out


#: ltx-core connector key -> diffusers ``LTX2TextConnectors`` key. Only these differ.
_CONNECTOR_RENAMES: tuple[tuple[str, str], ...] = (
    ("transformer_1d_blocks.", "transformer_blocks."),
    (".attn1.q_norm.", ".attn1.norm_q."),
    (".attn1.k_norm.", ".attn1.norm_k."),
)


def rename_connector_key(name: str) -> str:
    """Map one ltx-core connector key onto its ``LTX2TextConnectors`` name."""
    for src, dst in _CONNECTOR_RENAMES:
        name = name.replace(src, dst)
    return name


def translate_connectors_config(transformer_cfg: dict) -> dict:
    """Translate the DiT config to ``LTX2TextConnectors`` kwargs.

    The connector parameters are in the transformer subtree (``connector_num_layers``,
    ...). The kwargs build 262 parameters, the same as the 262 connector tensors. The
    audio side uses ``connector_num_layers`` too. ``text_proj_in_factor=49`` is
    188160 / caption_channels 3840.
    """
    heads = transformer_cfg.get("connector_num_attention_heads", 32)
    layers = transformer_cfg.get("connector_num_layers", 8)
    gated = transformer_cfg.get("connector_apply_gated_attention", False)
    registers = transformer_cfg.get("connector_num_learnable_registers", 128)
    max_pos = transformer_cfg.get("connector_positional_embedding_max_pos") or [4096]
    caption_channels = transformer_cfg.get("caption_channels", 3840)

    video_dim = transformer_cfg["num_attention_heads"] * transformer_cfg["attention_head_dim"]
    audio_dim = (
        transformer_cfg["audio_num_attention_heads"] * transformer_cfg["audio_attention_head_dim"]
    )

    return {
        "caption_channels": caption_channels,
        # 49 Gemma hidden states (the embeddings and the 48 layers). The extractor weight
        # is [dim, 49 * caption_channels].
        "text_proj_in_factor": 49,
        "video_connector_num_attention_heads": heads,
        "video_connector_attention_head_dim": transformer_cfg.get(
            "connector_attention_head_dim", 128
        ),
        "video_connector_num_layers": layers,
        "video_connector_num_learnable_registers": registers,
        "video_gated_attn": gated,
        "audio_connector_num_attention_heads": transformer_cfg.get(
            "audio_connector_num_attention_heads", heads
        ),
        "audio_connector_attention_head_dim": transformer_cfg.get(
            "audio_connector_attention_head_dim", 64
        ),
        "audio_connector_num_layers": layers,
        "audio_connector_num_learnable_registers": registers,
        "audio_gated_attn": gated,
        "connector_rope_base_seq_len": int(max_pos[0]),
        "rope_theta": transformer_cfg.get("positional_embedding_theta", 10000.0),
        # Read the RoPE type and precision from the checkpoint, as ltx_core does.
        # ltx-2.3 uses "split". The diffusers default "interleaved" rotates the wrong
        # channel pairs and gives an incorrect text context.
        # causal_temporal_positioning stays False, as in ltx_core.
        "rope_type": transformer_cfg.get("rope_type", "interleaved"),
        "rope_double_precision": transformer_cfg.get("frequencies_precision") == "float64",
        "video_hidden_dim": video_dim,
        "audio_hidden_dim": audio_dim,
        # Two separate aggregate_embed Linears (video + audio), both with bias.
        "per_modality_projections": True,
        "proj_bias": True,
    }


def iter_prefixed_tensors(path: str, prefix: str):
    """Yield ``(name_without_prefix, tensor)`` for every key under ``prefix``.

    Read one tensor at a time, because the checkpoint holds all components.
    """
    from safetensors import safe_open

    with safe_open(path, framework="pt", device="cpu") as f:
        for key in f.keys():
            if key.startswith(prefix):
                yield key[len(prefix) :], f.get_tensor(key)


#: The model_config keys that the pipeline reads. They are not DiT parameters.
_PIPELINE_MODEL_CONFIG_KEYS = frozenset(
    {
        "gemma_root",
        "text_encoder_device",
        "vae_on_host",
        "video_decoder",
        "audio_decoder",
        "image_conditioner",
        "video_decode_tile",
        "scheduler",
        "sigma_schedule",
        "refine_checkpoint",
        "latent_upsampler",
        "plain_step_tail",
        "fold_cfg_replicas",
    }
)


def _accepted_init_params(cls: type) -> set[str]:
    """Return the explicit ``__init__`` parameter names of ``cls`` and of each class in its MRO.

    A subclass ``__init__`` can take the other parameters through ``**kwargs``, so its own
    signature does not name them.

    Example::

        "num_layers" in _accepted_init_params(NeuronLTX2VideoTransformer3DModel)  # True
    """
    import inspect

    accepted: set[str] = set()
    for klass in cls.__mro__:
        init = klass.__dict__.get("__init__")
        if init is None:
            continue
        for name, p in inspect.signature(init).parameters.items():
            if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD) and name != "self":
                accepted.add(name)
    return accepted


def _moves_device(args: tuple, kwargs: dict) -> bool:
    """Return True when the ``to`` arguments name a device.

    Example::

        _moves_device(("neuron:0",), {})  # True
    """
    return any(isinstance(a, (str, torch.device)) for a in args) or kwargs.get("device") is not None


def _to_without_device(module: nn.Module, args: tuple, kwargs: dict) -> None:
    """Apply the ``to`` arguments to ``module``, but not the device.

    Example::

        _to_without_device(pipe.latent_upsampler, (torch.bfloat16,), {})
    """
    module.to(
        *(a for a in args if not isinstance(a, (str, torch.device))),
        **{k: v for k, v in kwargs.items() if k != "device"},
    )


# --- Registry entry ---------------------------------------------------------------
# vllm_omni_neuron._register_pipelines() finds this entry. Discovery is one level deep,
# so ltx2/__init__.py must export this registry and each name that it gives as a string.
# model_arch is the arch key of model_class_name in the stage YAML.
PIPELINE_REGISTRY = [
    {
        "model_arch": "LTX2Pipeline",
        "class_name": "NeuronLTX2Pipeline",
        "post_process_func_name": "get_ltx2_post_process_func",
    },
]


class NeuronLTX2Pipeline(NeuronCFGParallelMixin, LTX2Pipeline):
    """Neuron LTX-2 pipeline. It keeps the upstream forward and builds its own components.

    ``predict_noise_maybe_with_cfg`` runs the multi-modal guidance (CFG, STG and modality)
    with up to four DiT branches. With ``cfg_parallel_size > 1``, each CFG rank runs a part
    of the branches, and a compiled graph gathers them (see
    ``_predict_multi_branch_parallel``). Without CFG, the upstream path runs the cond branch.
    """

    #: The vllm-omni output formatter uses this value when the post-process function gives
    #: no rate. The audio decode of this pipeline ends in the band-width extension, which
    #: returns 48 kHz.
    audio_sample_rate = REFERENCE_AUDIO_SAMPLE_RATE
    #: The forward argument that takes the ltx-core sigma schedule. A two-stage recipe takes
    #: it for its first phase only.
    _SIGMAS_ARG = "sigmas"

    def __init__(self, *, od_config: Any, prefix: str = "") -> None:
        # Skip LTX2Pipeline.__init__ (see the module docstring).
        # Lite turns on the Dynamo caching precompile by default. The DiT patches use
        # module-level classes (see install_host_coord_prep, install_neuron_ltx2_attention, the
        # step caches and install_savable_hook_refs), so Dynamo can save the guards of the DiT
        # graph. Only the audio decode stages compile with the precompile off (see
        # NeuronAudioDecode._run).
        nn.Module.__init__(self)

        self.od_config = od_config
        self.prefix = prefix
        self.device = get_local_device()
        self.dtype = getattr(od_config, "dtype", torch.bfloat16)

        checkpoint = od_config.model
        gemma_root = self._resolve_gemma_root(od_config)
        if gemma_root is None:
            raise ValueError(
                "The Gemma text encoder directory is not set. LTX-2 reads Gemma-3-12B from a "
                "directory that is separate from the checkpoint. Set "
                "model_config={'gemma_root': '/path/to/gemma-3-12b-it'}, or pass --gemma-root "
                "to examples/ltx2/run.py."
            )

        # LTXRuntime.__init__ selects the recipe and the components from the model release.
        # This class skips that __init__, so select them here. The upstream class defaults are
        # the LTX-2 values (for example STG on block 29). LTX-2.3 uses block 28 and 30 steps.
        self.model_version = read_checkpoint_model_version(checkpoint)
        # The "auto" DiT precision depends on the pipeline kind (see ltx2_precision).
        pipeline_kind = getattr(self, "pipeline_kind", "one_stage")
        set_pipeline_kind(pipeline_kind)
        logger.info("[NeuronLTX2] %s pipeline, DiT precision %s", pipeline_kind, dit_precision())
        from vllm_omni.diffusion.models.ltx2.ltx2_components import resolve_ltx_component_profile
        from vllm_omni.diffusion.models.ltx2.ltx2_recipes import resolve_ltx_pipeline_recipe

        self.component_profile = resolve_ltx_component_profile(pipeline_kind, self.model_version)
        self.pipeline_recipe = resolve_ltx_pipeline_recipe(pipeline_kind, self.model_version)

        # On a Neuron device, the text encoder, the video decoder, the audio decoder and the
        # image conditioner run on Neuron by default. Off a Neuron device (for example CPU
        # mode), the default is the host. Set each one in model_config to override it.
        model_config = od_config.model_config or {}
        on_neuron = self.device.type != "cpu"
        # "neuron" runs Gemma and the embeddings processor on Neuron on all ranks (see
        # ltx2_neuron_text_encoder). "cpu" runs Gemma on rank 0 and the connectors on the
        # host (see _build_text_stack).
        te_device = str(model_config.get("text_encoder_device", "neuron" if on_neuron else "cpu"))
        self._te_on_neuron = te_device == "neuron"
        self.text_encoder_device = torch.device("cpu" if self._te_on_neuron else te_device)

        # The diffusers VAEs cannot load the weights of this checkpoint (see
        # _install_ref_video_decode), so they stay on the host, and _build_vaes replaces
        # their decode.
        if not model_config.get("vae_on_host", True):
            raise ValueError(
                "The pipeline does not support model_config['vae_on_host']=False. The diffusers "
                "VAE cannot load the weights of this checkpoint. Remove vae_on_host from "
                "model_config."
            )
        # The video decoder: "neuron" (the ltx2_video_vae decoder on Neuron, in spatial
        # tiles on the decode ranks; see ltx2_neuron_vae) or "host" (ltx_core on rank 0).
        # The audio decoder: "neuron" (the ltx_core decoder, vocoder and band-width extension
        # on one Neuron rank, by default the last rank; see ltx2_neuron_audio) or "host"
        # (ltx_core on rank 0).
        default_decoder = "neuron" if on_neuron else "host"
        self._video_decoder = str(model_config.get("video_decoder", default_decoder))
        self._audio_decoder = str(model_config.get("audio_decoder", default_decoder))
        # The VAE encoder of the image-to-video first frame: "neuron" (windows on all ranks;
        # see ltx2_neuron_vae.NeuronImageEncoder) or "host" (fp32 on rank 0).
        self._image_conditioner = str(model_config.get("image_conditioner", default_decoder))
        self._image_encoder = None
        for key, value in (
            ("video_decoder", self._video_decoder),
            ("audio_decoder", self._audio_decoder),
            ("image_conditioner", self._image_conditioner),
        ):
            if value not in ("host", "neuron"):
                raise ValueError(
                    f"model_config['{key}']={value!r} is not valid. Use 'neuron' or 'host'."
                )
        logger.info(
            "[NeuronLTX2] stages: text encoder %s, video decoder %s, audio decoder %s, "
            "image conditioner %s",
            "neuron" if self._te_on_neuron else te_device,
            self._video_decoder,
            self._audio_decoder,
            self._image_conditioner,
        )
        # A step with no guidance uses the fused step tail (see _predict_with_plain_tail).
        # The default is off: the step runs on the base path.
        self._plain_step_tail = bool(model_config.get("plain_step_tail", False))

        self.transformer = self._build_transformer(checkpoint, od_config)
        self._build_text_stack(gemma_root)
        # Read the prompt cache switch one time. Each rank of the text encode must have the
        # same value (see _read_prompt_cache_switch).
        self._prompt_cache_on = self._read_prompt_cache_switch()
        self._build_vaes(checkpoint)
        self.scheduler = self._build_scheduler(od_config)

        self._set_derived_attributes()
        # The fused self-attentions keep the STG path on these blocks only (see
        # _install_fused_kernels). The first trace comes before _sync_guidance_from_plan, so
        # take the blocks from the recipe here.
        self._stg_blocks = list(self.pipeline_recipe.request_guidance.video.stg_blocks)

        self._install_dit_patches(self.transformer)

    # --- construction helpers -----------------------------------------------------

    def _install_dit_patches(self, transformer: nn.Module) -> None:
        """Install the NKI attention, the host coordinate prep and the global Q/K norm.

        Example::

            self._install_dit_patches(self.transformer)
        """
        install_neuron_ltx2_attention(transformer)
        # RoPE coord grids use meshgrid+stack, which the Neuron backend rejects.
        install_host_coord_prep(transformer)
        # Q/K RMSNorm must use the global RMS of all heads (see install_global_qk_norm).
        install_global_qk_norm(transformer)

    @staticmethod
    def _resolve_gemma_root(od_config: Any) -> str | None:
        """Return ``model_config["gemma_root"]``, the directory of the Gemma text encoder.

        This directory is separate from the checkpoint. It also holds the tokenizer.
        """
        return (od_config.model_config or {}).get("gemma_root")

    def _build_transformer(self, checkpoint: str, od_config: Any):
        """Build the ltx-2.3 DiT from the config in the checkpoint metadata.

        Drop the keys that the DiT ``__init__`` does not accept, as upstream
        ``create_transformer_from_config`` does. The ltx-2.3 subclass accepts the
        ltx-core keys (``cross_attention_adaln``, ``apply_gated_attention``,
        ``av_ca_timestep_scale_multiplier``).
        """
        _disable_vllm_ir_torch_wrap()
        _patch_split_rope_out_of_place()

        # The DiT parameters are in the ``transformer`` subtree. The top level has one
        # entry for each component. The outer dict has no DiT parameter, and the check
        # below rejects it.
        full = read_checkpoint_config(checkpoint)
        config = dict(full.get("transformer") or full)
        # The connector parameters are in this subtree too. _build_text_stack uses them.
        self._transformer_config = dict(config)
        config.update(
            {
                k: v
                for k, v in (od_config.model_config or {}).items()
                if k not in _PIPELINE_MODEL_CONFIG_KEYS
            }
        )

        # `use_prompt_embeddings` selects the location of the caption projection:
        #   True  (LTX-2)   -> in the transformer, input is raw Gemma (3840)
        #   False (LTX-2.3) -> in the connectors, input is inner_dim (4096)
        # The config has only the ltx-core key `use_embeddings_connector`. The default
        # True gives "a and b must have same reduction dim", and the checkpoint has no
        # caption_projection tensors. Thus derive the flag.
        if "use_prompt_embeddings" not in config:
            uses_connector = bool(
                config.get("use_embeddings_connector")
                or config.get("caption_proj_before_connector")
            )
            config["use_prompt_embeddings"] = not uses_connector
            logger.debug(
                "[NeuronLTX2] use_prompt_embeddings=%s (caption projection lives in the %s)",
                config["use_prompt_embeddings"],
                "transformer" if config["use_prompt_embeddings"] else "connectors",
            )

        # The subclass __init__ gives the other parameters through **kwargs, so its
        # signature alone drops them. Collect the accepted names from the full MRO.
        accepted = _accepted_init_params(NeuronLTX2VideoTransformer3DModel)

        kwargs = {k: v for k, v in config.items() if k in accepted}
        dropped = sorted(set(config) - set(kwargs))
        logger.debug(
            "[NeuronLTX2] transformer config: %d key(s) accepted (num_layers=%s, "
            "cross_attention_adaln=%s, apply_gated_attention=%s, rope_type=%s)",
            len(kwargs),
            kwargs.get("num_layers"),
            kwargs.get("cross_attention_adaln"),
            kwargs.get("apply_gated_attention"),
            kwargs.get("rope_type"),
        )
        if dropped:
            logger.debug(
                "[NeuronLTX2] transformer config: dropped %d unaccepted key(s): %s",
                len(dropped),
                ", ".join(dropped),
            )
        if not set(self._transformer_config) & set(kwargs):
            raise ValueError(
                "The DiT accepts no key of the transformer config of the checkpoint. With the "
                "upstream defaults, the DiT does not match the checkpoint. Make sure that the "
                "checkpoint config has a 'transformer' subtree."
            )
        return NeuronLTX2VideoTransformer3DModel(**kwargs)

    def _build_text_stack(self, gemma_root: str | None) -> None:
        """Build the tokenizer, the Gemma text encoder and the text connectors.

        The tokenizer is in the Gemma directory. The connector weights are in the
        checkpoint (see CONNECTOR_PREFIXES).

        On a Neuron device, the encoder runs on Neuron by default: Gemma is split over
        all ranks (see ltx2_neuron_text_encoder). With
        ``model_config={'text_encoder_device': 'cpu'}``, Gemma-3-12B runs on rank 0 on the
        host. The full model on one core fails with ``nrt_tensor_allocate status=4``.
        """
        from transformers import AutoConfig, AutoTokenizer, Gemma3ForConditionalGeneration

        self.tokenizer = AutoTokenizer.from_pretrained(gemma_root, local_files_only=True)
        # Each rank reads the Gemma config. _set_derived_attributes reads the maximum
        # sequence length from it, also on a rank that holds no Gemma.
        self._text_encoder_config = AutoConfig.from_pretrained(gemma_root, local_files_only=True)
        # On the host, run the connectors in fp32, as the ltx_pipelines PromptEncoder does.
        # bf16 connectors give a larger audio error, and audio CFG 7 makes it larger.
        # Gemma stays in the pipeline dtype, because fp32 uses 24 GiB more host RAM.
        self._text_dtype = torch.float32 if self.text_encoder_device.type == "cpu" else self.dtype
        if self._te_on_neuron:
            from vllm_omni_neuron.diffusion.models.ltx2.ltx2_neuron_text_encoder import (
                NeuronGemmaTextEncoder,
            )

            # Use bf16 weights on every target, as upstream LTX-2.3 does.
            # Gemma computes RMSNorm, the Q.K scores and the softmax in fp32. The embeddings
            # processor runs on Neuron in the same dtype as Gemma (see
            # _prepare_prompt_context). On trn2, fp32 weights do not fit next to the DiT.
            # VLLM_OMNI_NEURON_LTX2_GEMMA_FP32=1 gives fp32 weights.
            self.text_encoder = NeuronGemmaTextEncoder(
                gemma_root,
                dtype=torch.float32 if envs.VLLM_OMNI_NEURON_LTX2_GEMMA_FP32 else torch.bfloat16,
                checkpoint=resolve_checkpoint_file(self.od_config.model),
            )
        elif _encodes_prompt_locally():
            # The host path: only the encoding rank holds Gemma. The other ranks get the
            # prompt embeddings by broadcast (see encode_prompt), because a copy on each rank
            # uses too much host RAM.
            # VLLM_OMNI_NEURON_LTX2_GEMMA_FP32=1 runs Gemma in fp32 on the host. Use it for
            # experiments only.
            gemma_dtype = (
                torch.float32
                if envs.VLLM_OMNI_NEURON_LTX2_GEMMA_FP32 and self.text_encoder_device.type == "cpu"
                else self.dtype
            )
            self.text_encoder = Gemma3ForConditionalGeneration.from_pretrained(
                gemma_root, torch_dtype=gemma_dtype, local_files_only=True
            ).to(self.text_encoder_device)
            logger.info(
                "[NeuronLTX2] Gemma text encoder on %s (%s)",
                self.text_encoder_device,
                "host RAM. The prompt encode runs one time for each generation"
                if str(self.text_encoder_device) == "cpu"
                else "device",
            )
        else:
            self.text_encoder = None
            logger.debug(
                "[NeuronLTX2] Gemma text encoder not loaded on this rank; the prompt "
                "embeddings arrive by broadcast from rank 0"
            )

        if self._te_on_neuron:
            # The Neuron embeddings processor gives the contexts. Build the host connectors
            # only for a request with prompt embeddings (see _LazyHostConnectors).
            self.connectors = _LazyHostConnectors(
                self._load_host_connectors, translate_connectors_config(self._transformer_config)
            )
        else:
            self.connectors = self._new_host_connectors()
            self._bridge_connector_devices()

    def _new_host_connectors(self) -> nn.Module:
        """Build the host text connectors on the text-encoder device, with no weights.

        Use the diffusers LTX2TextConnectors. Its forward matches the upstream call and
        returns (video_embeds, audio_embeds, attention_mask). Its modules match the
        checkpoint::

            video_text_proj_in  (2)   <- text_embedding_projection.video_aggregate_embed.*
            audio_text_proj_in  (2)   <- text_embedding_projection.audio_aggregate_embed.*
            video_connector   (129)   <- model.diffusion_model.video_embeddings_connector.*
            audio_connector   (129)   <- model.diffusion_model.audio_embeddings_connector.*

        Example::

            connectors = self._new_host_connectors()
        """
        from diffusers.pipelines.ltx2.connectors import LTX2TextConnectors

        return (
            LTX2TextConnectors(**translate_connectors_config(self._transformer_config))
            .to(self._text_dtype)
            .to(self.text_encoder_device)
        )

    def _load_host_connectors(self) -> nn.Module:
        """Build the host text connectors, load their weights and bridge their devices.

        ``_LazyHostConnectors`` calls this at the first request with prompt embeddings.

        Example::

            connectors = self._load_host_connectors()
        """
        connectors = self._new_host_connectors()
        self._load_connector_weights(resolve_checkpoint_file(self.od_config.model), connectors)
        self._bridge_connector_devices(connectors)
        logger.info("[NeuronLTX2] Built the host text connectors for prompt embeddings.")
        return connectors

    @staticmethod
    def _load_vae_latent_stats(vae: nn.Module, checkpoint: str, prefix: str) -> None:
        """Copy the per-channel latent stats of the checkpoint to the VAE buffers.

        ``mean-of-means`` -> ``latents_mean`` and ``std-of-means`` -> ``latents_std``.
        Without this, the buffers keep mean 0 and std 1, and normalization is incorrect.
        """
        from safetensors import safe_open

        path = resolve_checkpoint_file(checkpoint)
        key_prefix = CKPT_PREFIXES[prefix]
        want = {
            "per_channel_statistics.mean-of-means": "latents_mean",
            "per_channel_statistics.std-of-means": "latents_std",
        }
        found = {}
        with safe_open(path, framework="pt", device="cpu") as f:
            keys = set(f.keys())
            for name, attr in want.items():
                if key_prefix + name in keys:
                    found[attr] = f.get_tensor(key_prefix + name)
        for attr, tensor in found.items():
            buf = getattr(vae, attr, None)
            if isinstance(buf, torch.Tensor):
                with torch.no_grad():
                    buf.copy_(tensor.to(buf.dtype).reshape(buf.shape))
        logger.debug(
            "[NeuronLTX2] %s latent stats loaded: %s (std mean=%.4f)",
            prefix,
            sorted(found),
            float(found.get("latents_std", torch.zeros(1)).float().mean()),
        )

    def _build_vaes(self, checkpoint: str) -> None:
        """Build the video VAE, the audio VAE and the vocoder.

        The diffusers classes build the VAEs, and ``load_weights`` loads the ``vae.`` and
        ``audio_vae.`` prefixes. The decodes do not use the diffusers decoders. On a Neuron
        device they run on Neuron, else the ltx_core decoders run on the host. The vocoder
        is a passthrough, because each audio decode returns the waveform.
        """
        # Import from diffusers. vLLM-Omni does not export these classes.
        from diffusers import AutoencoderKLLTX2Audio, AutoencoderKLLTX2Video

        video_cfg = translate_video_vae_config(read_component_config(checkpoint, "vae"))
        audio_cfg = translate_audio_vae_config(read_component_config(checkpoint, "audio_vae"))

        # Build the objects on each rank, because _set_derived_attributes reads the
        # compression ratios, sample_rate and mel_hop_length from them.
        self.vae = self._construct_filtered(AutoencoderKLLTX2Video, video_cfg, "vae")
        self.audio_vae = self._construct_filtered(AutoencoderKLLTX2Audio, audio_cfg, "audio_vae")
        # Load the per-channel latent stats. The prefix weight load does not load them,
        # because the diffusers names are different. Upstream denormalizes the video latent
        # with these buffers, and the spatial upsampler of the two-stage pipeline takes the
        # denormalized latent. The decoders normalize the latent again with the same buffers.
        self._load_vae_latent_stats(self.vae, checkpoint, "vae")
        self.vae = self.vae.to(self.dtype)
        self.audio_vae = self.audio_vae.to(self.dtype)
        # Replace the diffusers decodes on each rank, because the inherited forward calls
        # self.vae.decode on each rank. The diffusers VAE uses ops that Neuron eager mode
        # rejects, for example ``repeat`` on a slice view::
        #
        #   RuntimeError: Expected self.is_contiguous() to be true, but got false
        #
        # video_decoder and audio_decoder select Neuron or the ltx_core host decoder.
        if self._video_decoder == "neuron":
            from vllm_omni_neuron.diffusion.models.ltx2.ltx2_neuron_audio import (
                audio_split_ranks,
            )
            from vllm_omni_neuron.diffusion.models.ltx2.ltx2_neuron_vae import (
                install_neuron_tiled_video_decode,
            )

            # model_config["video_decode_tile"] = N decodes N x N latent-pixel tiles in
            # rounds. A smaller tile needs less device memory (trn2 at 1280x704 fp8).
            tile = (self.od_config.model_config or {}).get("video_decode_tile")
            overlap = (
                self._audio_decoder == "neuron"
                and envs.VLLM_OMNI_NEURON_LTX2_AUDIO_OVERLAP
                and envs.VLLM_OMNI_NEURON_LTX2_AUDIO_PARALLEL_COMPILE
            )
            install_neuron_tiled_video_decode(
                self.vae,
                resolve_checkpoint_file(checkpoint),
                self.dtype,
                self.device,
                **({"tile": int(tile), "rounds": True} if tile else {}),
                # The last rank decodes the audio during the video decode, and the helper
                # ranks run audio chains for it (see install_neuron_audio_decode).
                reserve_last_rank=overlap,
                reserve_ranks=audio_split_ranks if overlap else None,
            )
        else:
            _install_ref_video_decode(self.vae, checkpoint)
        if self._audio_decoder == "neuron":
            from vllm_omni_neuron.diffusion.models.ltx2.ltx2_neuron_audio import (
                install_neuron_audio_decode,
            )

            install_neuron_audio_decode(
                self.audio_vae,
                resolve_checkpoint_file(checkpoint),
                self.device,
                functools.partial(_normalize_audio_latent, self.audio_vae),
            )
            logger.debug(
                "[NeuronLTX2] video decode -> %s; audio decode -> neuron", self._video_decoder
            )
        else:
            _install_ref_audio_decode(self.audio_vae, checkpoint)
            logger.debug(
                "[NeuronLTX2] video decode -> %s; audio decode -> ltx_core reference",
                self._video_decoder,
            )
        # Each audio decode returns the 48 kHz waveform, so the pipeline needs no vocoder.
        self.vocoder = _PassthroughVocoder()

    def _construct_filtered(self, klass, config: dict, label: str):
        """Build ``klass`` from a config, and drop the keys that it does not accept.

        A dropped key uses the diffusers default, so the VAE can be different from the
        checkpoint with no error. Thus a dropped key gives a warning. Translate the
        config first (``translate_*_config``).
        """
        accepted = _accepted_init_params(klass)

        kwargs = {k: v for k, v in config.items() if k in accepted}
        dropped = sorted(set(config) - set(kwargs))
        if dropped:
            logger.warning(
                "[NeuronLTX2] %s: %s does not accept the config keys %s. It accepts %d of %d "
                "keys. The parameters of these keys keep the diffusers defaults, which can "
                "differ from the checkpoint. Translate these keys in the translate_*_config "
                "function.",
                label,
                klass.__name__,
                ", ".join(dropped),
                len(kwargs),
                len(config),
            )
        else:
            logger.debug("[NeuronLTX2] %s: all %d config key(s) accepted", label, len(kwargs))
        return klass(**kwargs)

    def _build_scheduler(self, od_config: Any):
        """Build the flow-matching scheduler with the diffusers defaults.

        The checkpoint config has a scheduler subtree for the ltx-core
        ``RectifiedFlowScheduler``. This pipeline does not read it. Use
        ``model_config['scheduler']`` to override the defaults. Use
        ``model_config['sigma_schedule']`` to set the arguments of ``ltx2_sigma_schedule``.
        ``forward`` supplies the sigmas, which already have the ltx-core shift and stretch.
        """
        model_config = od_config.model_config or {}
        overrides = model_config.get("scheduler", {})
        self._sigma_schedule_kwargs = dict(model_config.get("sigma_schedule", {}))
        # See _neuron_scheduler_cls.
        return _neuron_scheduler_cls()(**overrides)

    def forward(self, *args: Any, sigmas: Any = None, **kwargs: Any):
        """Run the inherited ``forward`` with the ltx-core sigma schedule as the default.

        The upstream default schedule is not the ltx-core schedule, and it gives a different
        video with no error. The pinned vLLM-Omni uses the shift of the diffusers scheduler
        defaults, with no stretch. A ``sigmas`` from the caller has priority.

        The engine warmup request gets a placeholder. A real request does not use the graph
        shapes of the warmup, so the warmup only adds compile time.
        """
        req = args[0] if args else kwargs.get("req")
        if req is not None and getattr(req, "is_dummy_run", lambda: False)():
            import numpy as np
            from vllm_omni.diffusion.data import DiffusionOutput

            logger.info("[NeuronLTX2] The engine warmup request gets a placeholder output.")
            return DiffusionOutput(output=(np.zeros((1, 1, 8, 8, 3), dtype=np.float32), None))
        # Upstream forward calls `latents.to(prompt_embeds.dtype)`, and Neuron cannot
        # copy across dtypes on the device. Cast the inputs to one dtype on the host.
        for name in ("latents", "audio_latents", "prompt_embeds", "negative_prompt_embeds"):
            value = kwargs.get(name)
            if isinstance(value, torch.Tensor) and value.dtype != self.dtype:
                logger.info(
                    "[NeuronLTX2] The pipeline casts %s from %s to %s on the host before the "
                    "forward.",
                    name,
                    value.dtype,
                    self.dtype,
                )
                kwargs[name] = value.cpu().to(self.dtype).to(value.device)

        self._maybe_install_fused_kernels()
        if sigmas is None:
            # The two-stage subclass takes the schedule of the caller as ``stage_1_sigmas``.
            sigmas = kwargs.pop(self._SIGMAS_ARG, None)
        if sigmas is None:
            steps = self._resolve_num_inference_steps(args, kwargs)
            schedule = ltx2_sigma_schedule(
                steps=steps, **getattr(self, "_sigma_schedule_kwargs", {})
            )
            sigmas = schedule.tolist()
            logger.debug(
                "[NeuronLTX2] ltx-core sigma schedule, %d steps (sigma[1]=%.5f, terminal=%.5f)",
                steps,
                schedule[1].item(),
                schedule[-2].item(),
            )
        return super().forward(*args, **{self._SIGMAS_ARG: sigmas}, **kwargs)

    def _prepare_denoise_context_for_guidance(self, forward_ctx: Any, denoise_ctx: Any) -> Any:
        """Keep the RoPE coordinates at batch 1.

        Upstream repeats the coordinates for each guidance pass in one batch. This class
        runs one pass in each DiT call.

        Example::

            denoise_ctx = self._prepare_denoise_context_for_guidance(forward_ctx, denoise_ctx)
        """
        del forward_ctx
        return denoise_ctx

    def _sync_guidance_from_plan(self) -> None:
        """Copy the recipe guidance into the attributes that the guidance code of this class reads.

        ``self._guidance_plan.spec`` holds the guidance. The branch builder and the combine
        read the scale attributes.

        Example::

            self._sync_guidance_from_plan()
        """
        spec = self._guidance_plan.spec
        video, audio = spec.video, spec.audio
        if (
            audio.stg_scale != video.stg_scale
            or audio.modality_scale != video.modality_scale
            or audio.rescale_scale != video.rescale_scale
            or tuple(audio.stg_blocks) != tuple(video.stg_blocks)
        ):
            raise ValueError(
                "The recipe sets different per-modality STG, modality or rescale values: "
                f"{spec}. The Neuron LTX-2 pipeline supports a different value for each modality "
                "for the CFG scale only. Use the same values for video and audio."
            )
        self._guidance_scale = float(video.cfg_scale)
        self._audio_cfg_scale = float(audio.cfg_scale)
        self._guidance_rescale = float(video.rescale_scale)
        self._stg_scale = float(video.stg_scale)
        self._modality_scale = float(video.modality_scale)
        self._stg_blocks = list(video.stg_blocks)

    def _prepare_video_output_for_transport(self, video: torch.Tensor) -> torch.Tensor:
        """Run the uint8 conversion of upstream with up to 32 host threads.

        The worker runs torch with one thread, so the conversion of a large fp32 video is
        slow on rank 0. The math does not change. The tile blend of ltx2_neuron_vae uses
        the same thread limit. A uint8 ``[B, F, H, W, 3]`` video is already converted (the
        fused output of the Neuron tile decode, see ``_decode_output``), so it passes
        through with no change.

        Example::

            frames = self._prepare_video_output_for_transport(video)
        """
        if (
            video.dtype == torch.uint8
            and video.dim() == 5
            and video.shape[-1] == 3
            and video.is_contiguous()
        ):
            return video
        parent = super()._prepare_video_output_for_transport
        threads = torch.get_num_threads()
        torch.set_num_threads(max(threads, min(32, os.cpu_count() or 1)))
        try:
            return parent(video)
        finally:
            torch.set_num_threads(threads)

    def _decode_output(self, *args: Any, **kwargs: Any) -> Any:
        """Compile the Neuron audio decode stages on all ranks, then decode as upstream.

        Upstream decodes the audio on rank 0 only, after the other ranks return. So all
        ranks compile a part of the audio stages here, where each rank still runs. With the
        audio overlap, the last rank then decodes the audio during the video decode and
        sends it to rank 0 (see ``install_neuron_audio_decode``).

        For ``output_type="np"``, upstream gives the decoded video to
        ``_prepare_video_output_for_transport`` and to no other step. Thus the Neuron tile
        decode gives the uint8 video of that step directly (``video_transport_output``).
        For each other output type, the decode gives the fp32 video. Before the audio
        decode starts, the Neuron tile decode gets the names of its shared-memory segments
        (``prepare``, one broadcast on all ranks at the first decode).
        """
        from vllm_omni_neuron.diffusion.models.ltx2.ltx2_neuron_vae import (
            video_transport_output,
        )

        audio_decode = self.audio_vae.decode
        audio_latents = kwargs.get("audio_latents")
        decodes = audio_latents is not None and kwargs.get("output_type") != "latent"
        if decodes and hasattr(audio_decode, "precompile"):
            audio_decode.precompile(audio_latents.shape)
        video_prepare = getattr(getattr(self.vae, "decode", None), "prepare", None)
        if kwargs.get("output_type") != "latent" and video_prepare is not None:
            # The first call has a broadcast on all ranks. Make it here, before the audio
            # rank starts its audio decode, and not in the video decode.
            video_prepare()
        if decodes and hasattr(audio_decode, "prelaunch"):
            # The audio rank decodes the audio here, while the other ranks decode the video.
            # A helper rank of the audio chain split with a video tile runs no chain.
            busy = video_tile_ranks(self.vae, kwargs.get("latents"))
            audio_decode.prelaunch(audio_latents, busy_ranks=busy)
        transport = kwargs.get("output_type") == "np"
        try:
            with (
                video_transport_output(
                    self.vae, do_normalize=bool(self.video_processor.config.do_normalize)
                )
                if transport
                else contextlib.nullcontext()
            ):
                out = super()._decode_output(*args, **kwargs)
        except Exception:
            # Complete the audio exchange, so that the next request does not wait for it.
            if decodes and hasattr(audio_decode, "finish"):
                try:
                    audio_decode.finish()
                except Exception:  # noqa: BLE001 - the first error is the one to raise
                    logger.exception(
                        "[NeuronLTX2] The audio exchange failed after a decode "
                        "error. Examine the log of the last rank."
                    )
            raise
        if decodes and hasattr(audio_decode, "finish"):
            audio_decode.finish()
        return out

    def _denoise_step(
        self,
        index: int,
        timestep: torch.Tensor,
        state: Any,
        forward_ctx: Any,
        denoise_ctx: Any,
    ) -> Any:
        """Run one denoise step with the guidance path of this class.

        The upstream denoise loop calls this hook for each step. At step 0, the hook installs
        the SP shard hooks, fills the RoPE and timestep caches, and copies the latents into the
        stable DiT buffers (see ``_StableDitIO``). In each step, it builds the positive and
        negative DiT arguments, runs ``predict_noise_maybe_with_cfg``, and steps the video
        and audio schedulers. ``prepare_audio_latents`` drops the SP pad of the audio, so
        the step does not clear a pad.

        Example::

            state = self._denoise_step(i, t, state, forward_ctx, denoise_ctx)
        """
        from vllm_omni.diffusion.models.ltx2.ltx2_latents import LTXAVState

        if index == 0:
            self._step_marks = []
            self._steady_barrier_pending = None
            self._steady_first = 2
            self._fused_tail_steps = 0
        io = _stable_io_for(self, state.video, start=True)
        shared_index = None
        if io is not None:
            io.slot = 0
            shared_index = io.index_for_step(index, state.video.device)
            if index == 0:
                # The DiT and the step tail then use the same latent buffers in each step.
                state = LTXAVState(
                    video=io.latent("video", state.video), audio=io.latent("audio", state.audio)
                )
        transformer = getattr(self, "transformer", None)
        if transformer is not None:
            if index == 0:
                if isinstance(state.video, torch.Tensor) and state.video.device.type == "neuron":
                    _install_rank_free_sp_shard()
                    _prepare_sp_rank_onehot(state.video.device)
                    if io is not None:
                        _install_sp_split_hook_without_tensor_stash()
                # The SP hooks of vLLM-Omni exist now. Make their guards savable before the
                # first DiT trace (see install_savable_hook_refs).
                install_savable_hook_refs(transformer)
                _install_rope_cache(transformer)
                _fill_rope_cache(transformer, denoise_ctx.video_coords, denoise_ctx.audio_coords)
                _install_timestep_cache(transformer)
                _fill_timestep_cache(
                    transformer,
                    self.scheduler.timesteps,
                    forward_ctx.prompt_context.positive_connector_prompt_embeds.dtype,
                )
            _set_timestep_index(transformer, index, shared_index)
        if index == 2:
            # The steady step time starts when step 1 completes.
            # The fused step tail can wait for step 1 after it queues step 2. Then the device
            # does not wait for the host here (see _defer_steady_barrier). Else wait now.
            if _defer_steady_barrier(self, io):
                self._steady_barrier_pending = len(self._step_marks)
            elif isinstance(state.video, torch.Tensor):
                state.video.flatten()[0].cpu()
            self._inflight_wait = 0.0
        elif index == 3 and getattr(self, "_steady_barrier_pending", None) is not None:
            # Step 2 did not use the fused step tail, so the step-1 barrier did not occur.
            # Wait for step 2 now, and start the steady window at step 3.
            logger.debug(
                "[NeuronLTX2] Step 2 did not use the fused step tail. The steady step time "
                "starts at step 3."
            )
            if isinstance(state.video, torch.Tensor):
                state.video.flatten()[0].cpu()
            self._steady_barrier_pending = None
            self._steady_first = 3
            self._inflight_wait = 0.0
        # Mark the step start with no device sync, for the steady step time.
        self._step_marks.append(time.perf_counter())
        self._sync_guidance_from_plan()
        prompt = forward_ctx.prompt_context
        self._current_timestep = timestep
        latents, audio_latents = state.video, state.audio
        dtype = prompt.positive_connector_prompt_embeds.dtype
        latent_input = _cast_device_dtype(latents, dtype)
        audio_input = _cast_device_dtype(audio_latents, dtype)
        do_true_cfg = self.do_classifier_free_guidance
        i2v_kwargs = _i2v_dit_kwargs(self, denoise_ctx, dtype, latent_input.device)
        positive_kwargs = {
            **i2v_kwargs,
            "hidden_states": latent_input,
            "audio_hidden_states": audio_input,
            "encoder_hidden_states": prompt.positive_connector_prompt_embeds,
            "audio_encoder_hidden_states": prompt.positive_connector_audio_prompt_embeds,
            "timestep": timestep.expand(latent_input.shape[0]),
            "encoder_attention_mask": prompt.positive_connector_attention_mask,
            "audio_encoder_attention_mask": prompt.positive_connector_attention_mask,
            "num_frames": forward_ctx.latent_num_frames,
            "height": forward_ctx.latent_height,
            "width": forward_ctx.latent_width,
            "fps": forward_ctx.request_inputs.frame_rate,
            "audio_num_frames": forward_ctx.padded_audio_num_frames,
            "video_coords": denoise_ctx.video_coords,
            "audio_coords": denoise_ctx.audio_coords,
            "attention_kwargs": forward_ctx.attention_kwargs,
            "return_dict": False,
        }
        negative_kwargs = (
            {
                **positive_kwargs,
                "encoder_hidden_states": prompt.negative_connector_prompt_embeds,
                "audio_encoder_hidden_states": prompt.negative_connector_audio_prompt_embeds,
                "encoder_attention_mask": prompt.negative_connector_attention_mask,
                "audio_encoder_attention_mask": prompt.negative_connector_attention_mask,
            }
            if do_true_cfg
            else None
        )
        noise_pred_video, noise_pred_audio = self.predict_noise_maybe_with_cfg(
            do_true_cfg=do_true_cfg,
            true_cfg_scale=self._guidance_scale,
            positive_kwargs=positive_kwargs,
            negative_kwargs=negative_kwargs,
            cfg_normalize=False,
        )
        keep = _video_keep_for(self, noise_pred_video)
        if keep is not None and id(noise_pred_video) not in _FUSED_NEXT:
            # No fused step tail ran, for example in the refine phase of the two-stage
            # pipeline without ``plain_step_tail``. Keep the conditioned tokens of
            # image-to-video fixed here. The fused step tails and the x0 combine already
            # give these tokens a zero velocity.
            noise_pred_video = noise_pred_video * keep.to(noise_pred_video.dtype)
        latents, audio_latents = self.scheduler_step_maybe_with_cfg(
            (noise_pred_video, noise_pred_audio),
            (timestep, timestep),
            (latents, audio_latents),
            do_true_cfg=do_true_cfg,
            per_request_scheduler=_VideoAudioStep(self.scheduler, forward_ctx.audio_scheduler),
        )
        if io is not None:
            io.advance(index)  # the next step reads the next row of the timestep tables
        return LTXAVState(video=latents, audio=audio_latents)

    def _unpack_and_denormalize_stage(
        self, forward_ctx: Any, latents: torch.Tensor, audio_latents: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run upstream's unpack and denormalize on the host.

        Neuron eager mode cannot flatten permuted views or cast the latent stats. The
        results go back to the input device. It also logs the steady step time on rank 0,
        after a read of one element waits for the last step.

        Example::

            video, audio = self._unpack_and_denormalize_stage(forward_ctx, video, audio)
        """
        device = latents.device
        # Wait for the last step with a read of one element.
        # Thus the steady step time does not include the copy of the latents.
        latents[(0,) * latents.dim()].cpu()
        loop_end = time.perf_counter()
        latents_host = latents.cpu()
        _log_steady_step_time(
            getattr(self, "_step_marks", []),
            loop_end,
            getattr(self, "_inflight_wait", 0.0),
            getattr(self, "_steady_first", 2),
        )
        video, audio = super()._unpack_and_denormalize_stage(
            forward_ctx, latents_host, audio_latents.cpu()
        )
        return video.contiguous().to(device), audio.contiguous().to(device)

    def _maybe_install_fused_kernels(self) -> None:
        """Install the fused NKI kernels into each DiT one time, before the first trace.

        * ``attention_ltx2`` for the video self-attention.
        * ``audio_cross_attention_ltx2`` for the audio self-attention, the audio
          cross-attentions and the video text cross-attention.
        * ``output_projection_cte`` for the attention output projections.
        * ``hf_ffn`` for the FeedForward.

        The two self-attention kernels also go into the STG blocks (see
        ``predict_noise_maybe_with_cfg``). Each kernel gate reports through
        ``record_kernel_choice``. A module that a gate refuses keeps the unfused path, where the
        attention core still runs the NKI ``attention_cte`` kernel, or the ring kernel under SP.
        VLLM_NEURON_DISABLE_NKI_KERNELS=1 turns off all NKI kernels.
        """
        if getattr(self, "_fused_installed", False):
            return
        for transformer, stg_blocks in self._fused_install_targets():
            self._install_fused_kernels(transformer, stg_blocks)
        self._fused_installed = True

    def _fused_install_targets(self) -> list[tuple[nn.Module, tuple[int, ...]]]:
        """Return each DiT that gets the fused kernels, with the blocks that keep the STG path.

        Example::

            for transformer, stg_blocks in self._fused_install_targets(): ...
        """
        return [(self.transformer, tuple(self._stg_blocks or ()))]

    def _install_fused_kernels(self, transformer: nn.Module, stg_blocks: tuple[int, ...]) -> None:
        """Install the fused kernels into one DiT. See ``_maybe_install_fused_kernels``.

        When ``release_weights_default`` returns True, free the module weights that the kernels
        replace. With the RoPE cache (the default), also install the RoPE wrapper.

        Example::

            self._install_fused_kernels(self.transformer, (28,))
        """
        install_fused_self_attention(transformer, stg_blocks=stg_blocks)
        install_fused_feed_forward(transformer)

        # With learnable registers, the additive text mask is zero for each token. Thus the
        # kernel needs no mask.
        def _mask_is_zero(name: str) -> bool:
            connector = getattr(self.connectors, name, None)
            return getattr(connector, "num_learnable_registers", None) is not None

        install_fused_audio_cross(transformer, text_mask_is_zero=_mask_is_zero("audio_connector"))
        install_fused_audio_cross(
            transformer,
            text_mask_is_zero=False,
            names=("audio_attn1",),
            stg_blocks=stg_blocks,
        )
        install_fused_audio_cross(
            transformer,
            text_mask_is_zero=_mask_is_zero("video_connector"),
            names=("attn2",),
        )
        install_fused_output_projections(transformer)
        if release_weights_default(getattr(self, "pipeline_kind", "") == "two_stage"):
            # The kernels use packed copies of the weights. Free the module copies (see
            # release_fused_module_weights).
            release_fused_module_weights(transformer)
        # Install the RoPE cache before the first trace. With the RoPE cache, the SP plan has
        # no RoPE hooks, so the cache takes the video shard (see _install_rope_cache).
        _install_rope_cache(transformer)

    @staticmethod
    def _resolve_num_inference_steps(args: tuple, kwargs: dict) -> int:
        """Return the step count of the request, or 40 when the request gives none.

        The logic is ``max(int(num_inference_steps or 40), 2)``. The upstream default is
        ``pipeline_recipe.num_inference_steps`` (30 for LTX-2.3). This method gives 40,
        because ``forward`` gives the sigmas. The clamp to 2 also prevents the ``steps < 2``
        error of ``ltx2_sigma_schedule``.
        """
        req = args[0] if args else kwargs.get("req")
        steps = getattr(getattr(req, "sampling_params", None), "num_inference_steps", None)
        steps = steps or kwargs.get("num_inference_steps") or 40
        return max(int(steps), 2)

    def _set_derived_attributes(self) -> None:
        """Set each attribute that the upstream ``__init__`` sets after the components.

        The inherited methods read these attributes. After a vLLM-Omni update, compare this
        list with ``ltx2_components.initialize_pipeline_components`` and
        ``LTXI2VConditioningMixin.__init__``.
        """
        from diffusers.video_processor import VideoProcessor

        self.vae_spatial_compression_ratio = self.vae.spatial_compression_ratio
        self.vae_temporal_compression_ratio = self.vae.temporal_compression_ratio
        self.audio_vae_mel_compression_ratio = self.audio_vae.mel_compression_ratio
        self.audio_vae_temporal_compression_ratio = self.audio_vae.temporal_compression_ratio

        self.transformer_spatial_patch_size = self.transformer.config.patch_size
        self.transformer_temporal_patch_size = self.transformer.config.patch_size_t

        # Use the audio VAE rate (16 kHz), also for the 48 kHz reference decoder. Upstream
        # gets the audio latent length from this value, so 48000 gives a 3x longer audio
        # sequence. get_ltx2_post_process_func gives the output rate.
        self.audio_sampling_rate = self.audio_vae.config.sample_rate
        self.audio_hop_length = self.audio_vae.config.mel_hop_length

        self.video_processor = VideoProcessor(vae_scale_factor=self.vae_spatial_compression_ratio)

        # Upstream's guard: some tokenizers report a sentinel model_max_length.
        tokenizer_max_length = getattr(self.tokenizer, "model_max_length", None)
        if tokenizer_max_length is None or tokenizer_max_length > 100000:
            encoder_config = getattr(self, "_text_encoder_config", None) or getattr(
                self.text_encoder, "config", None
            )
            tokenizer_max_length = (
                getattr(encoder_config, "max_position_embeddings", None)
                or getattr(encoder_config, "max_seq_len", None)
                or 1024
            )
        self.tokenizer_max_length = int(tokenizer_max_length)

        # Private state that the inherited forward() and the guidance code of this class read
        # and set.
        self._guidance_scale = None
        self._guidance_rescale = None
        self._interrupt = False
        self._current_timestep = None

        # The reference multi-modal guidance (CFG + STG + modality), from ltx_pipelines
        # MultiModalGuiderParams. _sync_guidance_from_plan sets all of these values in each
        # step, from the guidance plan of the phase. stg_scale=0 and modality_scale=1 give
        # plain CFG.
        self._audio_cfg_scale = REFERENCE_AUDIO_CFG_SCALE
        self._stg_scale = REFERENCE_STG_SCALE
        self._modality_scale = REFERENCE_MODALITY_SCALE
        self._stg_blocks = list(REFERENCE_STG_BLOCKS)

    def prepare_latents(self, *args: Any, **kwargs: Any):
        """Draw the video latents on the host in fp32. Return them in the pipeline dtype.

        For image-to-video, upstream returns ``(latents, conditioning_mask)``. The mask is
        1 for the tokens of the first latent frame.
        """
        image = kwargs.get("image")
        if isinstance(image, torch.Tensor):
            kwargs["image"] = image.cpu()
        return self._prepare_latents_on_host(LTX2Pipeline.prepare_latents, args, kwargs)

    def _prepare_video_latents_stage(
        self,
        request_inputs: Any,
        prompt_context: Any,
        *,
        device: torch.device,
        noise_scale: float,
        image: Any | None = None,
    ):
        """Prepare the video latents. Preprocess an image on the host.

        Upstream resizes and crops the image on ``device``, and Neuron eager mode cannot
        run these ops. The image stays on the host until the encoder.

        Example::

            latents, mask = self._prepare_video_latents_stage(inputs, ctx, device=dev,
                                                              noise_scale=0.0, image=img)
        """
        if image is None:
            return super()._prepare_video_latents_stage(
                request_inputs, prompt_context, device=device, noise_scale=noise_scale, image=None
            )
        import PIL.Image
        from vllm_omni.diffusion.models.ltx2.ltx2_conditioning import _preprocess_i2v_pil_images

        images = image if isinstance(image, list) else [image]
        if all(isinstance(item, PIL.Image.Image) for item in images):
            default_crf = 18 if getattr(self, "model_version", "2") == "2.5" else 0
            crf = getattr(request_inputs, "image_crf", None)
            image = _preprocess_i2v_pil_images(
                image,
                height=request_inputs.height,
                width=request_inputs.width,
                crf=default_crf if crf is None else int(crf),
                device=torch.device("cpu"),
                dtype=torch.float32,
            )
        elif isinstance(image, torch.Tensor):
            image = image.detach().cpu().float()
            if image.ndim == 3:
                image = image.unsqueeze(0)
        else:
            raise ValueError(
                f"The Neuron LTX-2 image-to-video input must be a PIL image or a tensor, not "
                f"{type(image).__name__}. Pass a PIL image, or a [3, H, W] or [B, 3, H, W] tensor in "
                "[-1, 1]."
            )
        return self.prepare_latents(
            image=image,
            batch_size=prompt_context.batch_size * request_inputs.num_videos_per_prompt,
            num_channels_latents=self.transformer.config.in_channels,
            height=request_inputs.height,
            width=request_inputs.width,
            num_frames=request_inputs.num_frames,
            noise_scale=noise_scale,
            dtype=prompt_context.positive_connector_prompt_embeds.dtype,
            device=device,
            generator=request_inputs.generator,
            latents=request_inputs.latents,
        )

    def _encode_i2v_image_latents(
        self,
        image: torch.Tensor,
        *,
        batch_size: int,
        generator: Any,
        dtype: torch.dtype | None,
    ) -> torch.Tensor:
        """Encode the first frame with the ltx_core VAE encoder.

        Return the normalized latent. The diffusers video VAE does not load the encoder
        weights of this checkpoint (see _install_ref_video_decode), so this method does not
        use upstream ``vae.encode``.

        Example::

            latent = self._encode_i2v_image_latents(img, batch_size=1, generator=None,
                                                    dtype=torch.float32)
        """
        del generator
        if self._image_encoder is None:
            from vllm_omni_neuron.diffusion.models.ltx2 import ltx2_neuron_vae as nvae

            checkpoint = resolve_checkpoint_file(self.od_config.model)
            if self._image_conditioner == "neuron":
                self._image_encoder = nvae.NeuronImageEncoder(checkpoint, self.dtype, self.device)
            else:
                self._image_encoder = nvae.HostImageEncoder(checkpoint)
        image = image.detach().cpu().float()
        if image.shape[0] == 0 or batch_size % image.shape[0]:
            raise ValueError(
                f"The image batch size ({image.shape[0]}) does not divide the batch size "
                f"({batch_size}). Give one image for each prompt."
            )
        latent = self._image_encoder(image.unsqueeze(2))  # [B, 3, 1, H, W] -> [B, 128, 1, h, w]
        repeats = batch_size // image.shape[0]
        if repeats > 1:
            latent = latent.repeat_interleave(repeats, dim=0)
        return latent.to(dtype or torch.float32)

    def prepare_audio_latents(self, *args: Any, **kwargs: Any):
        """Draw the audio latents as ``prepare_latents`` does. Return ``(latents, int, int)``.

        With SP, upstream pads the audio to a multiple of the SP degree. The SP plan of
        this class shards the video only (see ``_build_sp_plan``), and the DiT inputs of
        this class have no audio mask. Thus the pad tokens corrupt the audio and the video.
        Drop the pad, and return the original length as the padded length.
        """
        out = self._prepare_latents_on_host(LTX2Pipeline.prepare_audio_latents, args, kwargs)
        if not isinstance(out, tuple):
            return out
        latents, original, padded = out
        if isinstance(latents, torch.Tensor) and padded > original:
            logger.debug(
                "[NeuronLTX2] The SP plan does not shard the audio, so the pipeline drops the "
                "audio SP pad (%d -> %d tokens).",
                padded,
                original,
            )
            latents = _drop_audio_pad(latents, original)
            padded = original
            # _prepare_latents_on_host skipped the injection, because of the padded shape.
            return _inject_initial_latent("prepare_audio_latents", (latents, original, padded))
        return latents, original, padded

    def predict_noise(self, **kwargs):
        """Run the DiT as upstream ``predict_noise`` does, with a Neuron-safe fp32 upcast.

        Upstream ends with ``.float()`` on the bf16 DiT outputs. Neuron rejects this
        eager cross-dtype copy::

            RuntimeError: Expected self.dtype() == dst.dtype() to be true, but got false

        The combine and the scheduler step need fp32, so ``_upcast_fp32`` casts the
        outputs in a compiled graph. Before the DiT call, this method limits the device
        queue to one step ahead. It makes the strides of ``hidden_states`` and
        ``audio_hidden_states`` contiguous (see ``_canonical_layout``). It also gives the DiT
        the stable output buffers (``dit_out``, see ``_StableDitIO``). When
        ``self._raw_dit_output`` is True, it returns the bf16 outputs for the fused step tail.
        """
        _reset_sp_shard_depth()
        _dump_trajectory(kwargs.get("hidden_states"), "in")
        _dump_trajectory(kwargs.get("audio_hidden_states"), "ain")
        _mark_phase("loop")
        # Give each step the same stride layout, so that the compiled DiT does not recompile.
        for name in ("hidden_states", "audio_hidden_states"):
            if name in kwargs:
                kwargs[name] = _canonical_layout(kwargs[name])
        inflight = getattr(self, "_inflight_latents", None)
        wait_start = time.perf_counter()
        while inflight and len(inflight) > 1:
            # Queue a maximum of one step ahead. The runtime queue holds about eight
            # executions.
            inflight.popleft().flatten()[0].cpu()
        # The host time in this wait. Near zero means that the host dispatch sets the pace.
        self._inflight_wait = (
            getattr(self, "_inflight_wait", 0.0) + time.perf_counter() - wait_start
        )
        io = _stable_io_for(self, kwargs.get("hidden_states"))
        if io is not None and isinstance(kwargs.get("audio_hidden_states"), torch.Tensor):
            kwargs["dit_out"] = io.outputs_for(
                kwargs["hidden_states"], kwargs["audio_hidden_states"]
            )
        _profile_dit_call("start")
        # Keep the upstream cache context. Cache-DiT uses it for the cond/uncond buckets.
        with self._transformer_cache_context("cond_uncond"):
            video, audio = self.transformer(**kwargs)
        _mark_phase("dit", result=(video, audio))
        if getattr(self, "_raw_dit_output", False):
            # The fused step tail casts inside its graph (see _fused_guided_step).
            _profile_dit_call("stop", result=video)
            return (video, audio)
        video_f = _upcast_fp32(video)
        audio_f = _upcast_fp32(audio)
        _profile_dit_call("stop", result=video_f)
        _mark_phase("upcast", result=(video_f, audio_f))
        return (video_f, audio_f)

    def predict_noise_maybe_with_cfg(
        self,
        do_true_cfg: bool,
        true_cfg_scale: float,
        positive_kwargs: dict,
        negative_kwargs: dict | None,
        cfg_normalize: bool = True,
        output_slice: int | None = None,
        kwargs: dict | None = None,
    ):
        """Run the reference multi-modal guidance: CFG + STG + modality, with GP support.

        Build up to four branches: ``cond``, ``uncond``, ``ptb`` and ``mod``. The ``uncond``
        branch uses the negative prompt. The ``ptb`` and ``mod`` branches differ from ``cond``
        only in the perturbation masks. ``predict_noise_with_multi_branch_cfg`` runs the
        branches in sequence, or spreads them over the CFG ranks when
        ``cfg_parallel_size > 1``. ``combine_multi_branch_cfg_noise`` applies the formula of
        ``ltx_core/components/guiders.py``.

        * ``ptb`` (STG): skip the self-attention on ``stg_blocks``
          (``v_stg_perturbation_mask`` = 0).
        * ``mod`` (modality): skip the a2v and v2a cross-attention (``xmod_skip_mask`` = 0).

        Plain CFG (STG and modality off) uses the ``cond`` and ``uncond`` branches only.
        Without CFG, run the ``cond`` branch only: on the base path, or with
        ``model_config['plain_step_tail']`` and the fused step tail of
        ``_predict_with_plain_tail`` when it applies.

        With STG and one branch for each CFG rank, the branches get no STG masks. The
        ``ptb`` branch gets ``stg_skip_blocks``, so its
        STG blocks use the V projection only. The other branches use the fused kernels in
        all blocks. Else the STG masks keep one DiT graph for all branches.
        """
        _, _, stg, mod, _ = _guidance_scales(self, true_cfg_scale)
        do_stg = do_true_cfg and abs(stg) > 1e-6 and bool(self._stg_blocks)
        do_mod = do_true_cfg and abs(mod - 1.0) > 1e-6
        if do_stg:
            # The fused self-attention kernels apply no STG mask. A block with a fused attn1
            # or audio_attn1 can run the STG branch only when the installer knew that it is
            # an STG block. Such a block keeps its module path (see _use_fused_self_attention).
            blocks = getattr(self.transformer, "transformer_blocks", ())
            fused = sorted(
                b
                for b in self._stg_blocks
                if 0 <= b < len(blocks)
                and not getattr(blocks[b], "_ltx2_stg_block", False)
                and (
                    getattr(blocks[b], "_fused_attn1", None) is not None
                    or getattr(blocks[b], "_fused_audio_attn1", None) is not None
                )
            )
            if fused:
                raise ValueError(
                    f"The STG blocks {fused} use the fused self-attention kernels, which apply "
                    "no STG mask. Use the STG blocks of the recipe, or set "
                    "VLLM_NEURON_DISABLE_NKI_KERNELS=1."
                )
        if not do_true_cfg:
            if self._plain_step_tail and output_slice is None:
                fused = self._predict_with_plain_tail(positive_kwargs, true_cfg_scale)
                if fused is not None:
                    return fused
            # The mixin's signature has no ``kwargs`` parameter, so do not forward it.
            return super().predict_noise_maybe_with_cfg(
                do_true_cfg,
                true_cfg_scale,
                positive_kwargs,
                negative_kwargs,
                cfg_normalize,
                output_slice,
            )

        hs = positive_kwargs["hidden_states"]
        batch_size, device, dtype = hs.shape[0], hs.device, hs.dtype

        n_layers = int(self.transformer.config.num_layers)

        # Build the masks on the host in the final dtype, then move them. Neuron rejects a
        # cross-device and cross-dtype copy. Build them one time and keep them.
        mask_key = (n_layers, batch_size, dtype, str(device), tuple(self._stg_blocks))
        masks = getattr(self, "_guidance_masks", None)
        if masks is None or masks[0] != mask_key:

            def _stg_mask(perturb: bool) -> torch.Tensor:
                m = torch.ones(n_layers, batch_size, 1, 1, dtype=dtype)
                if perturb:
                    for b in self._stg_blocks:
                        if 0 <= b < n_layers:
                            m[b] = 0.0
                return m.to(device)

            masks = (
                mask_key,
                _stg_mask(False),
                _stg_mask(True),
                torch.ones(batch_size, 1, 1, dtype=dtype).to(device),
                torch.zeros(batch_size, 1, 1, dtype=dtype).to(device),
            )
            self._guidance_masks = masks
        _, ones_stg, ptb_stg, ones_xmod, zero_xmod = masks

        n_branches = 1 + (negative_kwargs is not None) + do_stg + do_mod
        # With one branch for each CFG rank, the STG branch gets a Python flag and no masks.
        # Each rank then compiles one graph. Without STG, the all-ones masks change nothing.
        static_stg = not do_stg or _cfg_world_size() >= n_branches
        if static_stg:
            ones_stg = ptb_stg = None
        skip_blocks = tuple(self._stg_blocks) if do_stg and static_stg else ()

        def _with(
            base_kwargs: dict,
            stg_mask: torch.Tensor | None,
            xmod_mask: torch.Tensor,
            stg_skip_blocks: tuple[int, ...] = (),
        ) -> dict:
            kwargs = {
                **base_kwargs,
                "v_stg_perturbation_mask": stg_mask,
                "a_stg_perturbation_mask": stg_mask,
                "xmod_skip_mask": xmod_mask,
            }
            if stg_skip_blocks:
                kwargs["stg_skip_blocks"] = stg_skip_blocks
            return kwargs

        # The multi-branch API needs the cond pass as branch 0. Keep the branch names for
        # combine_multi_branch_cfg_noise.
        names = ["cond"]
        branches = [_with(positive_kwargs, ones_stg, ones_xmod)]
        if negative_kwargs is not None:
            names.append("uncond")
            branches.append(_with(negative_kwargs, ones_stg, ones_xmod))
        if do_stg:
            names.append("ptb")
            branches.append(_with(positive_kwargs, ptb_stg, ones_xmod, skip_blocks))
        if do_mod:
            names.append("mod")
            branches.append(_with(positive_kwargs, ones_stg, zero_xmod))
        self._guidance_branch_names = names
        # The combine uses denoised predictions, so it needs the latents and the sigma.
        timestep = positive_kwargs.get("timestep")
        self._guidance_state = (
            positive_kwargs.get("hidden_states"),
            positive_kwargs.get("audio_hidden_states"),
            self._step_sigma(timestep) if isinstance(timestep, torch.Tensor) else None,
        )

        return self.predict_noise_with_multi_branch_cfg(
            do_true_cfg,
            true_cfg_scale,
            branches,
            cfg_normalize=False,
            output_slice=output_slice,
        )

    def _predict_with_plain_tail(self, positive_kwargs: dict, true_cfg_scale: Any) -> tuple | None:
        """Run the one DiT call of a step with no guidance, then ``_fused_plain_step``.

        ``model_config['plain_step_tail']`` turns this path on. Return None when
        ``_fused_tail_meta`` gives no step inputs. The base path then runs the step. The
        tail updates the latent buffers and the timestep index in place, so the steps of a
        phase with no guidance (the two-stage refine phase) keep their device addresses
        (see ``_StableDitIO``).

        Example::

            out = self._predict_with_plain_tail(positive_kwargs, 1.0)
        """
        timestep = positive_kwargs.get("timestep")
        self._guidance_branch_names = ["cond"]
        self._guidance_state = (
            positive_kwargs.get("hidden_states"),
            positive_kwargs.get("audio_hidden_states"),
            self._step_sigma(timestep) if isinstance(timestep, torch.Tensor) else None,
        )
        fused_meta = self._fused_tail_meta(1, true_cfg_scale)
        if fused_meta is None:
            return None
        _, x_video, x_audio, _, dt = fused_meta
        self._set_transformer_do_true_cfg(False)
        self._raw_dit_output = True
        try:
            # The base path stamps the DiT call as the positive branch. Keep the stamp.
            video, audio = self._predict_noise_for_cfg_branch("positive", positive_kwargs)
        finally:
            self._raw_dit_output = False
        if video.shape != x_video.shape or audio.shape != x_audio.shape:
            # The fused tail does not apply. Give fp32 predictions to the separate graphs.
            return (_upcast_fp32(video), _upcast_fp32(audio))
        _FUSED_NEXT.clear()
        io = _stable_io_for(self, x_video)
        step_index = io.step_index if io is not None and io.owns(x_video, x_audio) else None
        tail = _compiled_fused_plain_step()(
            x_video, x_audio, dt, _video_keep_for(self, x_video), step_index, video, audio
        )
        return self._queue_fused_tail(tail, step_index, io)

    def _fused_tail_meta(self, n_branches: int, true_cfg_scale: Any) -> tuple | None:
        """Return the inputs of the fused step tail, or None when the step must not use it.

        ``_fused_guided_step`` needs the x0 combine, a deterministic Euler scheduler on the
        device, and the sigma and step size on the host.

        Example::

            meta = self._fused_tail_meta(4, 3.0)
        """
        names = getattr(self, "_guidance_branch_names", None)
        x_video, x_audio, sigma = getattr(self, "_guidance_state", (None, None, None))
        sched = getattr(self, "scheduler", None)
        if (
            not names
            or len(names) != n_branches
            or "cond" not in names
            or not isinstance(x_video, torch.Tensor)
            or not isinstance(x_audio, torch.Tensor)
            or x_video.device.type != "neuron"
            or sigma is None
            or not sigma > 0.0
            or sched is None
            or getattr(sched.config, "stochastic_sampling", False)
            or not isinstance(getattr(sched, "sigmas", None), torch.Tensor)
        ):
            return None
        host = _host_sigma_table(sched)
        index = sched.step_index if sched.step_index is not None else 0
        if not 0 <= index < len(host) - 1:
            return None
        cfg, audio_cfg, stg, mod, rescale = _guidance_scales(self, true_cfg_scale)
        meta = (tuple(names), (cfg, audio_cfg), stg, mod, rescale)
        sigma_t = torch.tensor(float(sigma), dtype=torch.float32).to(x_video.device)
        dt = (host[index + 1] - host[index]).reshape(1).to(x_video.device)
        return meta, x_video, x_audio, sigma_t, dt

    def _step_sigma(self, timestep: torch.Tensor) -> float:
        """Return ``timestep / 1000`` for the current step, without a device read.

        A device read waits for all queued work. The loop iterates over
        ``self.scheduler.timesteps``, so read a host copy at the step index instead.

        Example::

            sigma = self._step_sigma(positive_kwargs["timestep"])
        """
        sched = getattr(self, "scheduler", None)
        steps = getattr(sched, "timesteps", None)
        if isinstance(steps, torch.Tensor) and steps.dim() == 1 and len(steps) > 0:
            host = getattr(self, "_host_timesteps", None)
            if host is None or host[0] is not steps:
                host = (steps, steps.detach().cpu().float())
                self._host_timesteps = host
            index = sched.step_index if sched.step_index is not None else 0
            if 0 <= index < len(host[1]):
                return float(host[1][index]) / 1000.0
        return float(timestep.detach().cpu().float().reshape(-1)[0]) / 1000.0

    def _predict_multi_branch_parallel(
        self,
        branches_kwargs: list[dict[str, Any]],
        n_branches: int,
        cfg_world_size: int,
        true_cfg_scale: Any,
        cfg_normalize: bool,
        output_slice: int | None,
        combine_fn: Callable[[list[Any]], Any] | None = None,
    ):
        """Run the upstream round-robin branch dispatch, with a compiled gather.

        Each CFG rank runs the branches ``i`` with ``i % world == rank``. A CFG rank with no
        branch runs branch 0, and the gather ignores that result. When ``_fused_tail_meta``
        gives the step inputs, one compiled graph gathers the branches, combines them and
        does the Euler update (see ``_fused_guided_step``). The scheduler step then takes
        the next latents from ``_FUSED_NEXT``. In the other steps, a compiled gather (see
        ``_cfg_gather_many``) gives the branches to ``combine_multi_branch_cfg_noise``.
        A call with ``output_slice`` or with ``combine_fn`` (the combiner of a request) runs
        the upstream dispatch.
        """
        if output_slice is not None or combine_fn is not None:
            return super()._predict_multi_branch_parallel(
                branches_kwargs,
                n_branches,
                cfg_world_size,
                true_cfg_scale,
                cfg_normalize,
                output_slice,
                combine_fn,
            )
        from vllm_omni.diffusion.distributed.parallel_state import (
            get_classifier_free_guidance_rank,
        )

        rank = get_classifier_free_guidance_rank()
        mine = [b for b in range(n_branches) if b % cfg_world_size == rank]
        per_rank = -(-n_branches // cfg_world_size)  # ceil

        fused_meta = self._fused_tail_meta(n_branches, true_cfg_scale)
        preds: list[tuple[torch.Tensor, ...]] = []
        self._raw_dit_output = fused_meta is not None
        try:
            for bid in mine or [0]:
                out = self.predict_noise(**branches_kwargs[bid])
                preds.append(out if isinstance(out, tuple) else (out,))
        finally:
            self._raw_dit_output = False
        while len(preds) < per_rank:
            preds.append(tuple(torch.zeros_like(t) for t in preds[0]))
        n_elems = len(preds[0])

        flat = [t for slot in preds for t in slot]  # [slot][elem] -> flat
        if fused_meta is not None and not (
            n_elems == 2
            and flat[0].shape == fused_meta[1].shape
            and flat[1].shape == fused_meta[2].shape
        ):
            # The fused tail does not apply. Give fp32 predictions to the separate graphs.
            flat = [_upcast_fp32(t) for t in flat]
            fused_meta = None
        if fused_meta is not None:
            meta, x_video, x_audio, sigma_t, dt = fused_meta
            _FUSED_NEXT.clear()
            io = _stable_io_for(self, x_video)
            # Update the latent buffers and the timestep index in place (see _StableDitIO).
            step_index = io.step_index if io is not None and io.owns(x_video, x_audio) else None
            tail = _compiled_fused_guided_step()(
                (n_branches, cfg_world_size, n_elems) + meta,
                x_video,
                x_audio,
                sigma_t,
                dt,
                _video_keep_for(self, x_video),
                step_index,
                *flat,
            )
            return self._queue_fused_tail(tail, step_index, io)
        parts = _compiled_cfg_gather()(*flat)
        _mark_phase("gather", result=parts)
        final = [
            p if n_elems > 1 else p[0]
            for p in _branch_predictions(parts, n_branches, cfg_world_size, n_elems)
        ]
        combined = self.combine_multi_branch_cfg_noise(final, true_cfg_scale, cfg_normalize)
        _mark_phase("combine", result=combined)
        return combined

    def _queue_fused_tail(self, tail: tuple, step_index: torch.Tensor | None, io: Any) -> tuple:
        """Record the result of a fused step tail for the scheduler step and the step timing.

        ``tail`` is ``(velocity_video, velocity_audio, next_video, next_audio)``. The
        scheduler step takes the next latents from ``_FUSED_NEXT``. Return the velocities.

        Example::

            return self._queue_fused_tail(tail, step_index, io)
        """
        v_video, v_audio, next_video, next_audio = tail
        if step_index is not None:
            io.host_step += 1
        # _defer_steady_barrier reads this count at step 2.
        self._fused_tail_steps = getattr(self, "_fused_tail_steps", 0) + 1
        _FUSED_NEXT[id(v_video)] = (v_video, next_video)
        _FUSED_NEXT[id(v_audio)] = (v_audio, next_audio)
        if getattr(self, "_inflight_latents", None) is None:
            self._inflight_latents = collections.deque()
        # Wait on a new tensor of this step. A wait on the latent buffer waits for the
        # last step in the queue.
        self._inflight_latents.append(v_audio if step_index is not None else next_video)
        pending = getattr(self, "_steady_barrier_pending", None)
        if pending is not None and len(self._inflight_latents) > 1:
            # Step 2 is in the queue now. Wait for step 1 and start the steady step time
            # (see _denoise_step). The device runs step 2 directly after step 1.
            self._inflight_latents[-2].flatten()[0].cpu()
            self._step_marks[pending] = time.perf_counter()
            self._inflight_wait = 0.0
            self._steady_barrier_pending = None
        _mark_phase("combine", result=(v_video, v_audio))
        return (v_video, v_audio)

    def combine_multi_branch_cfg_noise(self, predictions, true_cfg_scale, cfg_normalize=False):
        """Combine the guidance branches with the reference guider formula.

        ``predictions`` has one ``(video, audio)`` tuple for each branch, in the order of
        ``self._guidance_branch_names``. For each modality::

            pred = cond + (cfg-1)(cond-uncond) + stg(cond-ptb) + (mod-1)(cond-uncond_modality)

        Then ``guidance_rescale`` rescales ``pred`` toward ``cond.std()``. By default, the
        formula applies to the denoised predictions ``x0 = x - sigma * v``, and the result is
        the velocity ``(x - x0) / sigma`` (see ``_x0_guided_velocity``).
        Without a positive sigma, the formula applies to the velocities.
        Without the guidance branch names, use the base two-branch combine.
        """
        names = getattr(self, "_guidance_branch_names", None)
        if not names or len(names) != len(predictions):
            return super().combine_multi_branch_cfg_noise(
                predictions, true_cfg_scale, cfg_normalize
            )

        by_name = {name: predictions[i] for i, name in enumerate(names)}
        cfg, audio_cfg, stg, mod, rescale = _guidance_scales(self, true_cfg_scale)

        def _elem(name, idx):
            pred = by_name.get(name)
            return pred[idx] if pred is not None else None

        latents_video, latents_audio, sigma = getattr(self, "_guidance_state", (None, None, None))
        use_x0 = sigma is not None and sigma > 0.0

        def _combine(idx):
            cond = by_name["cond"][idx]
            uncond, ptb_pred, mod_pred = _elem("uncond", idx), _elem("ptb", idx), _elem("mod", idx)
            x = latents_video if idx == 0 else latents_audio
            if use_x0 and isinstance(x, torch.Tensor) and x.shape == cond.shape:
                # Combine and rescale the denoised predictions, as the reference does. With
                # rescale, the std ratio is different in x0 space and velocity space.
                x = _cast_device_dtype(x, torch.float32) if x.dtype != cond.dtype else x
                branch_cfg = audio_cfg if idx == 1 else cfg
                on_device = cond.device.type != "cpu"
                sigma_t = torch.tensor(float(sigma), dtype=cond.dtype).to(cond.device)
                fn = _compiled_x0_guided_velocity() if on_device else _x0_guided_velocity
                return fn(
                    x,
                    sigma_t,
                    cond,
                    uncond,
                    ptb_pred,
                    mod_pred,
                    float(branch_cfg),
                    float(stg),
                    float(mod),
                    float(rescale),
                    keep=_video_keep_for(self, x) if idx == 0 else None,
                )
            if idx == 0 and _video_keep_for(self, cond) is not None:
                raise NotImplementedError(
                    "Image-to-video needs the x0 guidance. This step has no positive sigma, or "
                    "its latent does not have the shape of the prediction. Report this problem."
                )
            return _guided(cond, uncond, ptb_pred, mod_pred, idx)

        def _guided(cond, uncond, ptb_pred, mod_pred, idx):
            # Each modality has its own CFG scale: cfg for the video (idx 0) and audio_cfg for
            # the audio (idx 1).
            branch_cfg = audio_cfg if idx == 1 else cfg
            pred = cond
            if uncond is not None:
                pred = pred + (branch_cfg - 1.0) * (cond - uncond)
            if ptb_pred is not None:
                pred = pred + stg * (cond - ptb_pred)
            if mod_pred is not None:
                pred = pred + (mod - 1.0) * (cond - mod_pred)
            if rescale > 0:
                factor = cond.std() / (pred.std() + 1e-12)
                factor = rescale * factor + (1 - rescale)
                pred = pred * factor
            return pred

        return (_combine(0), _combine(1))

    def _prepare_latents_on_host(self, upstream, args: tuple, kwargs: dict):
        """Draw the noise on the host in fp32. Return it on the device in the pipeline dtype.

        Upstream casts the latents to ``prompt_embeds.dtype``, and Neuron cannot copy
        across dtypes on the device::

            RuntimeError: Expected self.dtype() == dst.dtype() to be true, but got false

        fp32 noise on the CPU keeps the seed reproducible. Callers give ``dtype`` and
        ``device`` as positional arguments, so bind the upstream signature. Return a
        tensor (video), ``(latents, conditioning_mask)`` (image-to-video) or
        ``(tensor, int, int)`` (audio).
        """
        import inspect

        bound = inspect.signature(upstream).bind_partial(self, *args, **kwargs)
        call = dict(bound.arguments)
        call.pop("self", None)

        target_device = call.get("device") or self.device
        existing = call.get("latents")
        if isinstance(existing, torch.Tensor):
            call["latents"] = existing.cpu()

        # Use a host generator too. A host draw with a device generator can crash the
        # worker with "Segfault encountered".
        call["generator"] = _host_generator(call.get("generator"))

        def deliver(out):
            def fix(t):
                return t.to(self.dtype).to(target_device) if isinstance(t, torch.Tensor) else t

            return tuple(fix(v) for v in out) if isinstance(out, tuple) else fix(out)

        out = upstream(self, **dict(call, dtype=torch.float32, device=torch.device("cpu")))
        return deliver(_inject_initial_latent(upstream.__name__, out))

    def _bridge_connector_devices(self, connectors: nn.Module | None = None) -> None:
        """Let the host connectors (default: ``self.connectors``) accept device tensors and
        return device tensors.

        Upstream gives device tensors to the connectors, which first call
        ``attention_mask.bool()``. Neuron rejects this cast on a device tensor::

            RuntimeError: Expected self.dtype() == dst.dtype() to be true, but got false

        This rebinds ``forward`` on the instance, so the upstream body runs with host
        tensors.
        """
        if str(self.text_encoder_device) == str(self.device):
            return

        connectors = self.connectors if connectors is None else connectors
        host = self.text_encoder_device
        target = self.device
        inner = connectors.forward
        compute_dtype = getattr(self, "_text_dtype", self.dtype)
        out_dtype = self.dtype

        def _to(value, device, dtype):
            # Cast on the host only. Neuron cannot cast a device tensor.
            if isinstance(value, torch.Tensor):
                value = value.to(device)
                return value.to(dtype) if value.is_floating_point() else value
            if isinstance(value, (list, tuple)):
                return type(value)(_to(v, device, dtype) for v in value)
            return value

        def bridged(_self, *args: Any, **kwargs: Any):
            # Compute in compute_dtype (fp32 on the host). Give out_dtype to the DiT.
            out = inner(
                *_to(args, host, compute_dtype),
                **{k: _to(v, host, compute_dtype) for k, v in kwargs.items()},
            )
            return _to(_to(out, host, out_dtype), target, out_dtype)

        connectors.forward = types.MethodType(bridged, connectors)
        logger.debug(
            "[NeuronLTX2] The connectors run on %s and give their outputs on %s.", host, target
        )

    def _load_connector_weights(self, path: str, connectors: nn.Module | None = None) -> None:
        """Load ``LTX2TextConnectors`` (default: ``self.connectors``) from four checkpoint key
        prefixes::

            model.diffusion_model.video_embeddings_connector.  -> video_connector.   (129)
            model.diffusion_model.audio_embeddings_connector.  -> audio_connector.   (129)
            text_embedding_projection.video_aggregate_embed.   -> video_text_proj_in. (2)
            text_embedding_projection.audio_aggregate_embed.   -> audio_text_proj_in. (2)

        See ``rename_connector_key`` for the renames. A missing or unexpected key raises,
        so the connectors cannot keep random weights.
        """
        state: dict[str, torch.Tensor] = {}
        pairs = (
            (CONNECTOR_PREFIXES["video_connector"], "video_connector."),
            (CONNECTOR_PREFIXES["audio_connector"], "audio_connector."),
            (
                CONNECTOR_PREFIXES["feature_extractor"] + "video_aggregate_embed.",
                "video_text_proj_in.",
            ),
            (
                CONNECTOR_PREFIXES["feature_extractor"] + "audio_aggregate_embed.",
                "audio_text_proj_in.",
            ),
        )
        for ckpt_prefix, module_prefix in pairs:
            for name, tensor in iter_prefixed_tensors(path, ckpt_prefix):
                state[module_prefix + rename_connector_key(name)] = tensor

        connectors = self.connectors if connectors is None else connectors
        missing, unexpected = connectors.load_state_dict(state, strict=False)
        logger.info(
            "[NeuronLTX2] connectors: %d tensors -> %d params (%d missing, %d unexpected)",
            len(state),
            len(connectors.state_dict()),
            len(missing),
            len(unexpected),
        )
        if missing or unexpected:
            raise ValueError(
                f"The connector weight load is incomplete: {len(missing)} missing keys (for "
                f"example {list(missing)[:3]}) and {len(unexpected)} unexpected keys (for "
                f"example {list(unexpected)[:3]}). Use an LTX-2.3 checkpoint that has the "
                "text connector weights."
            )

    def load_weights(self, weights: Any = None) -> None:
        """Load the connectors, the DiT and the two VAEs from the single-file checkpoint.

        Load each component by its key prefix. The upstream ``AutoWeightsLoader`` needs a
        diffusers directory, so this method ignores ``weights``. Each component gets the keys of its prefix, with the prefix removed.
        ``NeuronLTX2VideoTransformer3DModel.load_weights`` does the DiT renames.
        """
        checkpoint = self.od_config.model
        path = resolve_checkpoint_file(checkpoint)

        if not isinstance(self.connectors, _LazyHostConnectors):
            self._load_connector_weights(path)

        # The vocoder is a passthrough: the audio decode returns the waveform.
        for component in ("transformer", "vae", "audio_vae"):
            module = getattr(self, component, None)
            if module is None:
                continue
            prefix = CKPT_PREFIXES[component]
            stream = iter_prefixed_tensors(path, prefix)
            if component == "transformer":
                # The subclass load_weights does the ltx-core renames and the gate expansion.
                loaded = module.load_weights(stream)
                logger.info("[NeuronLTX2] transformer: loaded %d tensors", len(loaded or ()))
            else:
                missing, unexpected = module.load_state_dict(dict(stream), strict=False)
                logger.info(
                    "[NeuronLTX2] %s: %d missing, %d unexpected",
                    component,
                    len(missing),
                    len(unexpected),
                )
                if missing:
                    logger.warning(
                        "[NeuronLTX2] %s missing %d parameter(s), e.g. %s",
                        component,
                        len(missing),
                        ", ".join(sorted(missing)[:3]),
                    )

    @staticmethod
    def _allow_logging_in_graph() -> None:
        """Let Dynamo ignore logging calls, so that a log call does not break fullgraph.

        The upstream SP hook logs in the traced region::

            torch._dynamo.exc.Unsupported: logging.Logger method not supported

        ``ignore_logging_functions`` removes the call from the graph. Fullgraph stays on.
        Note: that SP warning ("Skipping split") means that SP does not apply to that
        input.
        """
        import torch._dynamo

        # ``warning_once`` comes from the vLLM _VllmLogger, not logging.Logger. Register the
        # methods of each logger class in use, including the class of the SP hook logger.
        classes = [logging.Logger]
        try:
            from vllm.logger import _VllmLogger

            classes.append(_VllmLogger)
        except ImportError as exc:  # a vLLM without _VllmLogger has no warning_once
            logger.debug(
                "[NeuronLTX2] vllm.logger has no _VllmLogger (%s). Dynamo ignores the methods "
                "of the other logger classes only.",
                exc,
            )
        try:
            from vllm_omni.diffusion.hooks import sequence_parallel as _sp

            classes.append(type(_sp.logger))
        except (ImportError, AttributeError) as exc:  # no SP hook module, or no logger in it
            logger.debug(
                "[NeuronLTX2] The vLLM-Omni SP hook has no logger (%s). Dynamo ignores the "
                "methods of the other logger classes only.",
                exc,
            )

        added = 0
        for klass in classes:
            for name in ("warning_once", "warning", "info", "info_once", "debug", "error"):
                fn = getattr(klass, name, None)
                if callable(fn):
                    torch._dynamo.config.ignore_logging_functions.add(fn)
                    added += 1
        logger.debug(
            "[NeuronLTX2] Dynamo ignores %d logging methods of %d logger classes.",
            added,
            len(classes),
        )

    def compile_transformer(self, t, *args: Any, **kwargs: Any):
        """Compile the DiT with the Neuron compiler args (fullgraph by default)."""
        options = {**kwargs.pop("options", {}), "model_name": "ltx2_transformer"}
        options["compiler_args"] = [
            "--model-type=transformer",
            "--auto-cast=none",
            "-O1",
            "--hbm-scratchpad-page-size=2048",
        ]
        if dit_precision() == "bf16":
            # Add two flags for the bf16 DiT. With the first, the backend
            # schedules compute under a collective in flight. With the second, the
            # post-scheduler selects the engine that triggers each DMA. On trn2, they make the
            # bf16 step faster, and the output does not change. They make the fp8 step slower,
            # so the fp8 DiT does not use them.
            options["compiler_args"] += [
                "--tensorizer-options=--enable-ccop-compute-overlap",
                "--internal-backend-options=--enable-postsched-hwdge-trigger-engine-selection",
            ]
        kwargs.setdefault("fullgraph", True)
        t.compile(*args, options=options, **kwargs)

    def _prepare_prompt_context(self, **kwargs: Any) -> Any:
        """Run Gemma and the embeddings processor on Neuron.

        This path needs the Neuron text encoder. Upstream gives the Gemma hidden states
        ``[B, 1024, 49 * 3840]`` to the host connectors. Here the hidden states stay on the
        device. The processor gives the connector outputs. The connectors give a value to
        each of the 1024 positions, so the mask is all ones, as in the reference. A request
        with prompt embeddings, and the host encoder, use the upstream path.

        A request with the same key as the previous request uses its contexts again
        (VLLM_OMNI_NEURON_LTX2_PROMPT_CACHE, on by default). Thus the encode and the
        host-to-device copies do not run. The contexts are still in the device buffers of
        ``_persistent_input``. ``_prompt_cache_key`` gives the inputs in the key.
        ``_cached_prompt_context`` makes sure that all ranks take the same decision.

        Example::

            ctx = self._prepare_prompt_context(prompt="a dog", negative_prompt="", ...)
        """
        te = getattr(self, "text_encoder", None)
        if (
            not getattr(self, "_te_on_neuron", False)
            or getattr(te, "processor", None) is None
            or kwargs.get("prompt_embeds") is not None
            or kwargs.get("prompt") is None
        ):
            # The cache keeps the contexts of the previous request only.
            vars(self).pop("_prompt_cache", None)
            return super()._prepare_prompt_context(**kwargs)
        from vllm_omni.diffusion.models.ltx2.ltx2_conditioning import LTXPromptContext

        prompt = kwargs["prompt"]
        prompts = [prompt] if isinstance(prompt, str) else list(prompt)
        repeat = kwargs.get("num_videos_per_prompt") or 1
        max_len = kwargs.get("max_sequence_length") or 1024
        # Only CFG uses the negative contexts.
        negatives = None
        if self.do_classifier_free_guidance:
            negative = kwargs.get("negative_prompt") or ""
            negatives = [negative] * len(prompts) if isinstance(negative, str) else list(negative)

        start = time.perf_counter()
        key = self._prompt_cache_key(kwargs, prompts, negatives, repeat, max_len)
        cached = self._cached_prompt_context(key)
        # The lookup time includes the vote of the ranks. A rank that arrives late makes it
        # longer.
        lookup_ms = (time.perf_counter() - start) * 1e3
        log = not dist.is_initialized() or dist.get_rank() == 0
        if cached is not None:
            if log:
                logger.info(
                    "[NeuronLTX2] Prompt cache hit in %.1f ms, with the vote of the ranks. The "
                    "request uses the prompt contexts of the previous request. The text encode "
                    "does not run.",
                    lookup_ms,
                )
            return cached

        def contexts(texts: list[str], tag: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            videos, audios = [], []
            for text in texts:
                video, audio = te.encode_contexts(self._real_token_ids(text, max_len))
                videos.append(video)
                audios.append(audio)
            video = torch.cat(videos).repeat_interleave(repeat, dim=0)
            audio = torch.cat(audios).repeat_interleave(repeat, dim=0)
            mask = torch.ones(video.shape[0], video.shape[1], dtype=torch.int64)
            # Cast on the host: Neuron cannot cast a device tensor.
            return (
                self._persistent_input(tag + "video", video.to(self.dtype)),
                self._persistent_input(tag + "audio", audio.to(self.dtype)),
                self._persistent_input(tag + "mask", mask),
            )

        video, audio, mask = contexts(prompts, "positive_")
        neg_video = neg_audio = neg_mask = None
        if negatives is not None:
            neg_video, neg_audio, neg_mask = contexts(negatives, "negative_")
        ctx = LTXPromptContext(
            batch_size=len(prompts),
            connector_prompt_embeds=video,
            connector_audio_prompt_embeds=audio,
            connector_attention_mask=mask,
            positive_connector_prompt_embeds=video,
            positive_connector_audio_prompt_embeds=audio,
            positive_connector_attention_mask=mask,
            negative_connector_prompt_embeds=neg_video,
            negative_connector_audio_prompt_embeds=neg_audio,
            negative_connector_attention_mask=neg_mask,
        )
        if key is not None:
            # Keep a copy, so that a change to the fields of ``ctx`` does not change the entry.
            self._prompt_cache = (key, te, self.tokenizer, dataclasses.replace(ctx))
        if log:
            logger.info(
                "[NeuronLTX2] Neuron prompt encode: %d prompt(s), %.2f s (%s)",
                len(prompts) + len(negatives or ()),
                time.perf_counter() - start,
                "the prompt cache does not apply"
                if key is None
                else "prompt cache miss, %.1f ms for the vote of the ranks" % lookup_ms,
            )
        return ctx

    def _prompt_cache_key(
        self,
        kwargs: dict[str, Any],
        prompts: list[Any],
        negatives: list[Any] | None,
        repeat: Any,
        max_len: Any,
    ) -> tuple | None:
        """Return the prompt cache key of a request, or None when the cache does not apply.

        The key holds each input that changes the contexts:

        - the prompts and the negative prompts. ``negatives`` is None without CFG, because
          then no negative context exists;
        - the number of videos for each prompt and the maximum sequence length;
        - the pipeline dtype, the dtype of the text encoder and the device.

        ``_cached_prompt_context`` also compares the text encoder and the tokenizer objects.
        The result is None when VLLM_OMNI_NEURON_LTX2_PROMPT_CACHE was 0 at load (see
        ``_read_prompt_cache_switch``). It is also None when the request gives embeddings or
        attention masks, because the key does not hold them, and when a prompt is not a
        string.

        Example::

            key = self._prompt_cache_key(kwargs, ["a dog"], ["blurry"], 1, 1024)
        """
        if not self._prompt_cache_on:
            return None
        if any(kwargs.get(name) is not None for name in _PROMPT_CACHE_BYPASS_INPUTS):
            return None
        if not all(isinstance(text, str) for text in [*prompts, *(negatives or ())]):
            return None
        return (
            tuple(prompts),
            None if negatives is None else tuple(negatives),
            repeat,
            max_len,
            self.dtype,
            getattr(self.text_encoder, "dtype", None),
            str(self.device),
        )

    def _cached_prompt_context(self, key: tuple | None) -> Any:
        """Return the prompt contexts of the previous request if ``key`` is its key, else None.

        The method removes the cache entry first, and keeps it again only on a hit. A miss
        changes the context buffers. Thus after an error in that encode, no entry can
        point to buffers with other values. With ``key`` None, the method only removes the
        entry.

        All ranks of the encode get the same request, and thus the same key. But a rank can
        lose its entry, for example after an error. The encode has collectives, so if only
        some ranks skip it, the other ranks cannot continue. Thus the ranks decide together
        (``encoder_ranks_all_true``): the hit applies only when it applies on each rank.

        Example::

            cached = self._cached_prompt_context(key)
        """
        entry = vars(self).pop("_prompt_cache", None)
        if key is None:
            return None
        from vllm_omni_neuron.diffusion.models.ltx2.ltx2_neuron_text_encoder import (
            encoder_ranks_all_true,
        )

        hit = (
            entry is not None
            and entry[0] == key
            and entry[1] is self.text_encoder
            and entry[2] is self.tokenizer
        )
        if not encoder_ranks_all_true(hit):
            return None
        self._prompt_cache = entry
        # A new object, so that a change to its fields does not change the entry.
        return dataclasses.replace(entry[3])

    def _read_prompt_cache_switch(self) -> bool:
        """Return VLLM_OMNI_NEURON_LTX2_PROMPT_CACHE, after a check that all ranks agree.

        ``__init__`` calls this method one time, and ``_prompt_cache_key`` uses the result.
        Only a rank with the switch on votes before the encode (see
        ``_cached_prompt_context``). If the value is not the same on each rank of the
        encode, some ranks wait in the vote and the other ranks wait in the encode. Thus
        each rank compares its value with the other ranks of the encode here, and a
        different value gives an error at load time. Only the Neuron text encoder with the
        embeddings processor uses the cache, so only that path runs the check.

        Example::

            self._prompt_cache_on = self._read_prompt_cache_switch()
        """
        on = bool(envs.VLLM_OMNI_NEURON_LTX2_PROMPT_CACHE)
        te = getattr(self, "text_encoder", None)
        if not getattr(self, "_te_on_neuron", False) or getattr(te, "processor", None) is None:
            return on
        from vllm_omni_neuron.diffusion.models.ltx2.ltx2_neuron_text_encoder import (
            encoder_ranks_agree,
        )

        if not encoder_ranks_agree(on):
            raise RuntimeError(
                "VLLM_OMNI_NEURON_LTX2_PROMPT_CACHE does not have the same value on all ranks "
                f"of the text encode (the value on this rank is {int(on)}). With different "
                "values, the ranks stop in the first encode. Set the same value on each node."
            )
        return on

    def _persistent_input(self, name: str, host: torch.Tensor) -> torch.Tensor:
        """Return ``host`` on the device, in the buffer of the previous request if possible.

        The method uses the buffer again when the name, the shape and the dtype are the
        same. Each DiT layer reads the prompt contexts. A new device address of a DiT input
        makes the runtime build the DMA rings of the DiT again (see ``_StableDitIO``). The
        values are the same as in a new tensor.

        Example::

            video = self._persistent_input("positive_video", video_host)
        """
        bufs = self.__dict__.setdefault("_persistent_inputs", {})
        key = (name, tuple(host.shape), host.dtype)
        buf = bufs.get(key)
        if buf is None:
            # Keep one buffer for each name: drop the buffer of an old shape.
            for old in [k for k in bufs if k[0] == name]:
                del bufs[old]
            buf = bufs[key] = host.to(self.device)
        else:
            buf.copy_(host)
        return buf

    def _real_token_ids(self, text: str, max_len: int) -> torch.Tensor:
        """Return the token ids of ``text``, as upstream ``_get_gemma_prompt_embeds`` makes them.

        The ids have no padding. They start with BOS, and their maximum count is ``max_len``.

        Example::

            ids = self._real_token_ids("a dog", 1024)
        """
        ids = self.tokenizer(
            text.strip(),
            padding=False,
            truncation=True,
            max_length=max_len,
            return_tensors=None,
        ).input_ids
        bos = self.tokenizer.bos_token_id
        if not ids or ids[0] != bos:
            ids = [bos, *ids][:max_len]
        return torch.tensor(ids, dtype=torch.int64)

    def encode_prompt(self, *args: Any, **kwargs: Any):
        """Run the upstream ``encode_prompt`` on the device of the text encoder.

        Upstream builds the mask on ``self.device``, and Gemma on the host then does a
        Neuron -> CPU copy with a dtype change::

            RuntimeError: Expected self.dtype() == dst.dtype() to be true, but got false

        Thus encode on the encoder device, and move the results to the target device.
        """
        target = kwargs.get("device") or self.device
        # Return the pipeline dtype. Upstream casts the latents to ``prompt_embeds.dtype``.
        kwargs.setdefault("dtype", self.dtype)
        if getattr(self, "_te_on_neuron", False):
            # Each rank runs the Neuron encoder (it has collectives), and each rank gets
            # the same embeddings, so no broadcast is necessary.
            kwargs["device"] = self.text_encoder_device
            return _move_to(super().encode_prompt(*args, **kwargs), target)
        if str(self.text_encoder_device) == str(target) and not _shares_prompt_encode():
            return super().encode_prompt(*args, **kwargs)

        # Upstream uses `device or self.device`, so set the kwarg.
        kwargs["device"] = self.text_encoder_device
        out = super().encode_prompt(*args, **kwargs) if _encodes_prompt_locally() else None
        out = _broadcast_prompt_encoding(out)
        return _move_to(out, target)

    def to(self, *args: Any, **kwargs: Any):
        """Move only some components to the device. This override is necessary.

        The model runner calls ``pipeline.to(self.device)``. The default ``nn.Module.to``
        moves the host Gemma and the host VAEs into HBM, and fails::

            nrt_tensor_allocate status=4        (NRT_RESOURCE)

        The transformer goes to the requested device. The VAEs and the vocoder stay on the
        host. The Neuron or host decodes replace the VAE ``decode``, and the vocoder is a
        passthrough. The host text encoder and the connectors stay on
        ``text_encoder_device``. The Neuron text encoder goes to the requested device and
        keeps the dtype of its weights. A dtype move applies to the other components.
        """
        move_device = _moves_device(args, kwargs)

        if getattr(self, "transformer", None) is not None:
            self.transformer.to(*args, **kwargs)

        # The connectors stay with the text encoder on the host.
        connectors = getattr(self, "connectors", None)
        if connectors is not None:
            if move_device:
                _to_without_device(connectors, args, kwargs)
                connectors.to(self.text_encoder_device)
            else:
                connectors.to(*args, **kwargs)

        for name in ("vae", "audio_vae", "vocoder"):
            module = getattr(self, name, None)
            if module is None:
                continue
            # Keep the VAEs and the vocoder on the host. Apply only the dtype.
            if move_device:
                _to_without_device(module, args, kwargs)
            else:
                module.to(*args, **kwargs)

        encoder = getattr(self, "text_encoder", None)
        if encoder is not None and getattr(self, "_te_on_neuron", False):
            # The Neuron encoder goes to the device, and keeps the dtype of its weights.
            devices = [a for a in args if isinstance(a, (str, torch.device))]
            if kwargs.get("device") is not None:
                devices.append(kwargs["device"])
            if devices:
                encoder.to(devices[0])
        elif encoder is not None:
            if move_device:
                # Keep the encoder on its own device.
                _to_without_device(encoder, args, kwargs)
                encoder.to(self.text_encoder_device)
            else:
                encoder.to(*args, **kwargs)

        return self

    def compile(self, *args: Any, **kwargs: Any):
        """Compile the transformer. Return ``self``.

        The Omni runner keeps the return value as the pipeline, so do not return None.
        The host Gemma text encoder stays in eager mode, because it runs one time for each
        request. The Neuron text encoder and the Neuron video and audio decodes compile
        their own graphs (see ltx2_neuron_text_encoder, ltx2_neuron_vae and
        ltx2_neuron_audio).
        """
        self._allow_logging_in_graph()
        if getattr(self, "transformer", None) is not None:
            self.compile_transformer(self.transformer, *args, **kwargs)
        return self
