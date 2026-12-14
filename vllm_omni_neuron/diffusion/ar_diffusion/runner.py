# SPDX-License-Identifier: Apache-2.0
"""NeuronARDiffusionModelRunner: upstream's AR-Diffusion runner on the Neuron runner.

Composition by MRO, so neither side is forked:

    NeuronARDiffusionModelRunner
      -> ARDiffusionModelRunner      (sessions, LRU eviction, tick/stepwise binding, warm-up)
      -> NeuronDiffusionModelRunner  (CPU-first load, device transfer, Neuron compile)
      -> DiffusionModelRunner

Four Neuron changes, each an override of one upstream hook:

* ``_available_memory_bytes`` -- Neuron has no free-memory query and the platform reports one
  HBM stack, so the bound is the logical core's HBM minus the resident weights; the pool is then
  sized exactly to the admitted sessions' requirement (``memory.py``);
* ``_preallocate_kv_cache`` -- upstream's validation and config resolution, the pipeline's
  :class:`SupportsNeuronARDiffusionKV` check, then :meth:`initialize_kv_cache`:
  :class:`NeuronARDiffusionKVCache` (upstream's manager and admission over the Neuron paged pool,
  one block per latent frame), bound into the pipeline (``bind_neuron_kv_cache``) and published
  only when both succeeded;
* ``_new_session_state`` -- sessions get :class:`NeuronARDiffusionKVState`,
  whose ``get_kv_caches`` contexts carry the per-pass Neuron paged inputs;
* ``_warmup_ar_rollout`` -- a failed warm-up fails the load (upstream falls back to lazy
  capture, which on Neuron only moves a compile or commit failure to the first request).

``NeuronDiffusionWorker.init_device`` selects this runner whenever the worker would build
upstream's AR runner.
"""

from __future__ import annotations

import dataclasses
import math

import torch
from vllm.logger import init_logger
from vllm_omni.diffusion.models.interface import supports_step_execution
from vllm_omni.experimental.ar_diffusion.capability import (
    ARDiffusionKVCacheSpec,
    SupportsARDiffusionCellPipeline,
    SupportsARDiffusionWarmup,
)
from vllm_omni.experimental.ar_diffusion.kv_cache.manager import ARDiffusionKVCache
from vllm_omni.experimental.ar_diffusion.runner import ARDiffusionModelRunner

from vllm_omni_neuron.diffusion.ar_diffusion.capability import (
    SupportsNeuronARDiffusionKV,
    require_neuron_kv_capability,
)
from vllm_omni_neuron.diffusion.ar_diffusion.kv_cache import (
    NeuronARDiffusionKVCache,
    NeuronARDiffusionKVState,
)
from vllm_omni_neuron.diffusion.ar_diffusion.memory import (
    KVBudget,
    kv_limit,
    log_device_hbm,
    resident_tensor_bytes,
    session_requirement_bytes,
)
from vllm_omni_neuron.diffusion.worker.diffusion_model_runner import NeuronDiffusionModelRunner

logger = init_logger(__name__)


class NeuronARDiffusionModelRunner(ARDiffusionModelRunner, NeuronDiffusionModelRunner):
    """Upstream AR-Diffusion sessions and paged-KV bookkeeping over the Neuron paged pool."""

    kv_cache: NeuronARDiffusionKVCache | None
    #: The last KV sizing (``None`` until :meth:`_available_memory_bytes` ran).
    _neuron_kv_budget: KVBudget | None = None

    # -- memory sizing ------------------------------------------------------

    def _available_memory_bytes(self) -> int:
        from vllm_omni_neuron.platform import NeuronOmniPlatform

        pipeline = getattr(self, "pipeline", None)
        resident = resident_tensor_bytes([pipeline]) if isinstance(pipeline, torch.nn.Module) else 0
        if resident <= 0:
            raise RuntimeError(
                "Cannot size the AR-Diffusion KV cache: no resident device weights found on the "
                f"pipeline ({type(pipeline).__name__}); it must be an nn.Module with its weights "
                "on the device"
            )
        budget = kv_limit(NeuronOmniPlatform.get_device_total_memory(0), resident_bytes=resident)
        self._neuron_kv_budget = budget
        return budget.kv_limit_bytes

    # -- pool construction --------------------------------------------------

    def _preallocate_kv_cache(self, *, available_bytes: int | None = None) -> None:
        """Upstream's validation and config resolution, then :meth:`initialize_kv_cache`."""
        if bool(getattr(self.od_config, "step_execution", False)) and not supports_step_execution(
            self.pipeline
        ):
            raise ValueError(
                "ARDiffusionModelRunner currently supports request-mode execution only; "
                "step_execution=True would bypass per-request AR session binding."
            )
        if isinstance(self.pipeline, SupportsARDiffusionCellPipeline):
            raise NotImplementedError(
                "Noisy-KV (cell) AR-Diffusion pipelines are not supported on Neuron yet"
            )
        max_num_seqs = int(getattr(self.od_config, "max_num_seqs", 1) or 1)
        if max_num_seqs > 1:
            raise ValueError(
                f"AR-Diffusion paged KV supports max_num_seqs=1; got max_num_seqs={max_num_seqs}."
            )
        capability = self._require_capability(self.pipeline)
        if bool(getattr(self.pipeline, "supports_request_batch", False)):
            raise ValueError("ARDiffusionModelRunner currently supports one request at a time.")
        spec = capability.ar_diffusion_kv_cache_spec()
        if not isinstance(spec, ARDiffusionKVCacheSpec):
            raise TypeError(
                f"ar_diffusion_kv_cache_spec() must return ARDiffusionKVCacheSpec, got {type(spec).__name__}"
            )
        if spec.segmented is not None:
            raise NotImplementedError("Segmented AR-Diffusion KV is not supported on Neuron yet")
        if spec.max_scratch_tokens_per_branch:
            raise NotImplementedError(
                "Action/state scratch K/V is not supported on the Neuron paged pool yet"
            )
        require_neuron_kv_capability(self.pipeline)
        user_chunk = self.ar_diffusion_kv_config.chunk_size
        if user_chunk and user_chunk != spec.tokens_per_frame:
            raise ValueError(
                f"ar_diffusion_kv_config.chunk_size={user_chunk} differs from the pipeline's "
                f"tokens_per_frame={spec.tokens_per_frame}: the Neuron paged pool pages one latent "
                "frame per block; leave chunk_size unset"
            )
        config = dataclasses.replace(
            self.ar_diffusion_kv_config,
            chunk_size=spec.tokens_per_frame,
            window_chunks=self.ar_diffusion_kv_config.window_chunks or spec.window_frames,
            sink_chunks=self.ar_diffusion_kv_config.sink_chunks or spec.sink_frames,
            reset_at_boundary=self.ar_diffusion_kv_config.reset_at_boundary
            or spec.reset_at_boundary,
        )
        memory_bytes = (
            self._available_memory_bytes() if available_bytes is None else available_bytes
        )
        self.initialize_kv_cache(spec, config, available_bytes=memory_bytes)

    def initialize_kv_cache(
        self,
        spec: ARDiffusionKVCacheSpec,
        config,
        *,
        available_bytes: int,
    ) -> None:
        """Allocate the paged pool, bind it into the pipeline, then publish it (once).

        The geometry is checked on the host, the pool allocated (:class:`NeuronARDiffusionKVCache`,
        one latent frame per block: ``block_size = tokens_per_frame``, so the sink and window
        bounds and the commit fall on block boundaries), its views bound into the DiT through the
        pipeline's ``bind_neuron_kv_cache``, and only then the cache and its spec are published on
        the runner. A failure publishes nothing (the call can be retried); a second call after
        success raises.
        """
        if self.kv_cache is not None:
            raise RuntimeError("the AR-Diffusion KV cache is already initialized")
        pipeline: SupportsNeuronARDiffusionKV = require_neuron_kv_capability(self.pipeline)
        if min(spec.num_layers, spec.num_kv_heads, spec.head_size) <= 0:
            raise ValueError(f"invalid KV geometry in {spec!r}")
        block_size = spec.tokens_per_frame
        kwargs = dict(
            num_layers=spec.num_layers,
            num_kv_heads=spec.num_kv_heads,
            head_size=spec.head_size,
            dtype=self.od_config.dtype,
            block_size=block_size,
            max_model_len=spec.max_model_len,
            kv_branches=spec.kv_branches,
            session_capacity=spec.session_capacity,
            cross_attention_lengths=spec.cross_attention_lengths,
            cross_attention_kv_heads=spec.cross_attention_kv_heads,
            frames_per_block=spec.frames_per_block,
            model_owned_state_bytes_per_session=spec.model_owned_state_bytes_per_session,
        )
        try:
            # Upstream's admission (host bookkeeping only, no device tensors) picks the sessions
            # that fit the bound; the pool is then exactly their requirement.
            probe = ARDiffusionKVCache(config, available_bytes=available_bytes, **kwargs)
        except ValueError as error:
            raise ValueError(self._budget_error_message(available_bytes, error)) from error
        sessions = probe.session_capacity
        kv_bytes, managed_blocks = session_requirement_bytes(probe, sessions)
        page = probe.spec.page_size_bytes * probe.num_layers
        fraction = float(config.gpu_memory_fraction)
        # Upstream budgets ``fraction`` of what it is given and turns the budget into blocks:
        # give it the requirement (plus less than a block, against rounding) over that fraction.
        sized = math.ceil((kv_bytes + page // 2) / fraction)
        kv_cache = NeuronARDiffusionKVCache(
            config, available_bytes=sized, device=self.device, **kwargs
        )
        if kv_cache.session_capacity != sessions or kv_cache.managed_num_blocks != managed_blocks:
            raise RuntimeError(
                "Neuron AR-Diffusion KV sizing disagrees with upstream's admission: expected "
                f"{sessions} session(s) / {managed_blocks} managed blocks, got "
                f"{kv_cache.session_capacity} / {kv_cache.managed_num_blocks}"
            )
        if self._neuron_kv_budget is not None:
            self._neuron_kv_budget = dataclasses.replace(
                self._neuron_kv_budget, sessions=sessions, kv_bytes=kv_bytes
            )
            logger.info("Neuron AR-Diffusion KV per rank: %s", self._neuron_kv_budget.formula())
        pipeline.bind_neuron_kv_cache(kv_cache)
        self.ar_diffusion_kv_config = config
        self._ar_diffusion_capability = self._require_capability(self.pipeline)
        self._ar_diffusion_kv_cache_spec = spec
        self._session_capacity = kv_cache.session_capacity
        self.kv_cache = kv_cache
        logger.info(
            "Neuron AR-Diffusion KV cache: sessions=%d layers=%d kv_heads=%d head=%d "
            "block=%d tokens (tokens/frame=%d) blocks=%d pool=%.1f MiB/rank",
            self._session_capacity,
            spec.num_layers,
            spec.num_kv_heads,
            spec.head_size,
            block_size,
            spec.tokens_per_frame,
            kv_cache.num_blocks_total,
            kv_cache.pool.nbytes / 2**20,
        )
        log_device_hbm("after load (weights + KV pool)")

    def _budget_error_message(self, available_bytes: int, error: ValueError) -> str:
        budget = self._neuron_kv_budget
        terms = ""
        if budget is not None and budget.kv_limit_bytes == available_bytes:
            terms = f" ({budget.formula()})"
        return (
            f"{str(error).rstrip('.')}. The resident weights leave "
            f"{available_bytes / 2**20:.1f} MiB per rank for the KV state{terms}; the pipeline's "
            "sink / window frames, its session state and the TP degree set what one session "
            "needs."
        )

    def load_model(self, *args, **kwargs):
        """Upstream's load (Neuron weights, KV pool, warm-up rollout), then the HBM report."""
        result = super().load_model(*args, **kwargs)
        log_device_hbm("after warm-up")
        return result

    def _warmup_ar_rollout(self) -> None:
        """Upstream's warm-up rollout, failing the load if a warm-up step fails.

        Upstream logs a warm-up failure and serves with lazy capture; a Neuron failure there (a
        graph that does not compile, a commit pass that does not write, the graphs not fitting
        beside the pool) would only move to the first request. Upstream's cleanup of the warm-up
        session still runs first.
        """
        failures: list[BaseException] = []
        steps = 0
        execute = self.execute_model

        def recording(*args, **kwargs):
            nonlocal steps
            steps += 1
            try:
                return execute(*args, **kwargs)
            except Exception as error:
                failures.append(error)
                raise

        self.execute_model = recording
        try:
            super()._warmup_ar_rollout()
        finally:
            del self.execute_model
        provides = self.kv_cache is not None and isinstance(
            self.pipeline, SupportsARDiffusionWarmup
        )
        if provides and not steps and not failures:
            # Upstream runs each warm-up request through execute_model; if it stops doing so a
            # failure there would no longer be seen here.
            raise RuntimeError(
                "AR-Diffusion warm-up ran no step through execute_model although the pipeline "
                "provides warm-up requests"
            )
        if failures:
            budget = self._neuron_kv_budget
            terms = f" (KV per rank: {budget.formula()})" if budget is not None else ""
            raise RuntimeError(f"AR-Diffusion warm-up failed{terms}: {failures[0]}") from failures[
                0
            ]

    def _new_session_state(self, session_id: str) -> NeuronARDiffusionKVState:
        if self.kv_cache is None or self._ar_diffusion_kv_cache_spec is None:
            raise RuntimeError("AR-Diffusion session requested before KV cache initialization")
        adapters = {
            branch.name: self.kv_cache.begin_request(f"ar::{session_id}::{branch.name}")
            for branch in self._ar_diffusion_kv_cache_spec.kv_branches
        }
        return NeuronARDiffusionKVState(
            self.kv_cache,
            session_id,
            adapters,
            num_layers=self._ar_diffusion_kv_cache_spec.num_layers,
        )
