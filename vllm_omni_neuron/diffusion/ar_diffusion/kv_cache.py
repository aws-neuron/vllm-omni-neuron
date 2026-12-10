# SPDX-License-Identifier: Apache-2.0
"""Neuron storage behind upstream's AR-Diffusion paged KV cache: one pre-registered paged pool.

Upstream's ``ARDiffusionKVCache`` owns the vLLM ``KVCacheManager`` + ``ChunkWindowManager``
(block allocation, sink/window eviction, session admission) and turns the byte budget into
blocks and sessions; Neuron supplies the physical pool and the budget. The Neuron subclass
replaces only upstream's storage hook, ``_allocate_storage``:

* **Pool** (:class:`NeuronPagedKVPool`): allocated once at load from one zeroed backing buffer,
  sliced into per-layer views -- K in the DiT's pool layout (``paged_attention.key_pool_shape``:
  d-major ``[num_blocks, N, D, block]``) and V ``[num_blocks, N, block, D]``. Block 0 is the manager's null block (the padding target).
  The runner binds the views into the DiT once (``NeuronARDiffusionModelRunner.initialize_kv_cache``
  -> the pipeline's ``bind_neuron_kv_cache``) and every compiled graph takes them as persistent
  inputs that the commit pass writes in place.
* **Block size**: the runner pages one latent frame per block (``block_size =
  tokens_per_frame``), so the sink and window bounds and the commit fall on block boundaries.

Model-facing objects: upstream's ``get_kv_caches`` returns per-layer contexts over a
:class:`NeuronPagedForwardContext` (upstream's ``ARDiffusionPagedForwardContext`` plus the Neuron
inputs). :func:`paged_inputs_from_contexts` turns them into :class:`NeuronPagedInputs`, built on
the host per pass, fixed width:

* ``block_table`` ``[N, W]`` int32: the per-head block table (vllm-neuron's
  ``build_per_head_block_table``, ``block * N + head``) of the listed history -- ``S`` sink slots
  then ``R`` recent slots, null-padded -- followed by the current chunk's blocks;
* ``bounds`` ``[1, 3]`` int32 ``(sink_end, window_start, kv_len)`` over the listed history
  positions: position ``p`` is visible iff ``p < sink_end`` or ``window_start <= p < kv_len``
  (exactly LingBot's dense window);
* on the commit pass, ``kv_cache_update_idx`` ``[N, S]`` int32 (vllm-neuron's
  ``build_per_head_slot_mapping`` of upstream's slot mapping): one K and one V pool slot per
  token and head.

Probes (``commit_current=False``) write nothing (upstream's scratch blocks are listed but never
read). The commit kernel writes in place and the pipeline calls
:meth:`NeuronPagedForwardContext.mark_written_in_kernel`; ``commit_paged_context`` then runs
upstream's commit (advance, evict) and fails closed if the commit pass did not write.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from vllm.logger import init_logger
from vllm_omni.experimental.ar_diffusion.kv_cache.manager import (
    ARDiffusionKVCache,
    ARDiffusionRequestAdapter,
)
from vllm_omni.experimental.ar_diffusion.kv_cache.paged_attention import (
    ARDiffusionPagedForwardContext,
    ARDiffusionPagedLayerContext,
)
from vllm_omni.experimental.ar_diffusion.kv_cache.state import ARDiffusionKVState

logger = init_logger(__name__)

NULL_BLOCK_ID = 0


# ── Physical pool ───────────────────────────────────────────────────────────


class NeuronPagedKVPool:
    """The paged K/V pool of every layer: one zeroed backing buffer sliced into per-layer views.

    ``layers[i] = (key, value)``: K ``paged_attention.key_pool_shape(...)`` (the DiT's K layout)
    and V ``[num_blocks, N, block, D]`` (token-major).
    Block 0 is the null block (zero, never written).

    ``key_maxsq[i]`` ``[num_blocks, N]`` fp32, zeroed with the pool: layer ``i``'s key-norm
    sidecar, per (block, head) the largest squared norm of the block's keys. A layer that
    attends with the bound-shifted softmax binds it (``paged_attention.ConstMaxHistory``) and
    its commits write it beside the K blocks; no other layer reads or writes it.
    """

    def __init__(
        self,
        *,
        num_blocks: int,
        block_size: int,
        num_layers: int,
        num_kv_heads: int,
        head_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        self.num_blocks = int(num_blocks)
        self.block_size = int(block_size)
        self.num_layers = int(num_layers)
        self.num_kv_heads = int(num_kv_heads)
        self.head_size = int(head_size)
        self.dtype = dtype
        self.device = torch.device(device)
        n, d, b = self.num_kv_heads, self.head_size, self.block_size
        from vllm_omni_neuron.diffusion.attention.paged_attention import key_pool_shape

        self.key_shape = key_pool_shape(self.num_blocks, n, b, d)
        self.value_shape = (self.num_blocks, n, b, d)
        per_tensor = self.num_blocks * n * d * b
        self.backing = torch.zeros(
            (self.num_layers, 2, per_tensor), dtype=dtype, device=self.device
        )
        self.layers: list[tuple[torch.Tensor, torch.Tensor]] = [
            (
                self.backing[i, 0].view(self.key_shape),
                self.backing[i, 1].view(self.value_shape),
            )
            for i in range(self.num_layers)
        ]
        self.key_maxsq_backing = torch.zeros(
            (self.num_layers, self.num_blocks, n), dtype=torch.float32, device=self.device
        )
        self.key_maxsq: list[torch.Tensor] = [
            self.key_maxsq_backing[i] for i in range(self.num_layers)
        ]

    @property
    def block_bytes(self) -> int:
        """Bytes of one block (K and V, every layer)."""
        itemsize = torch.empty((), dtype=self.dtype).element_size()
        return 2 * self.num_layers * self.num_kv_heads * self.head_size * self.block_size * itemsize

    @property
    def nbytes(self) -> int:
        return self.num_blocks * self.block_bytes

    def flat(self) -> tuple[torch.Tensor, ...]:
        """``(k_0, v_0, k_1, v_1, ...)``: the views the DiT binds."""
        out: list[torch.Tensor] = []
        for key, value in self.layers:
            out.extend((key, value))
        return tuple(out)


# ── Host-side read plan and the model-facing inputs ──────────────────────────


@dataclass(frozen=True)
class PagedReadPlan:
    """Host form of one pass's paged inputs (pure ints; what the device tensors are built from).

    ``listed`` are the ``num_history_blocks`` history entries (physical block ids, null-padded),
    ``current`` the current chunk's blocks (``max_current_blocks`` wide, null-padded), ``bounds``
    ``(sink_end, window_start, kv_len)`` over the listed history positions.
    """

    listed: tuple[int, ...]
    current: tuple[int, ...]
    bounds: tuple[int, int, int]
    block_size: int

    @property
    def table(self) -> tuple[int, ...]:
        return (*self.listed, *self.current)

    def visible_positions(self) -> list[int]:
        """Listed history positions the mask keeps, ascending."""
        sink_end, start, kv_len = self.bounds
        total = len(self.listed) * self.block_size
        return [p for p in range(total) if p < sink_end or start <= p < kv_len]

    def visible_slots(self) -> list[int]:
        """Physical slots (``block * block_size + offset``) of the visible history, in order."""
        b = self.block_size
        return [self.listed[p // b] * b + p % b for p in self.visible_positions()]


def paged_geometry(
    *, sink_tokens: int, window_tokens: int, seq_len: int, chunk_size: int, block_size: int
):
    """``(sink_slots, recent_slots, max_current_blocks)``: the fixed widths of the block table.

    ``window_tokens`` is upstream's recent window, the current chunk included.
    """
    sink_slots = -(-sink_tokens // block_size)
    worst_offset = block_size - math.gcd(chunk_size, block_size)
    recent_slots = -(-(max(window_tokens - seq_len, 0) + worst_offset) // block_size)
    max_current = -(-(seq_len + worst_offset) // block_size)
    return sink_slots, recent_slots, max_current


def plan_paged_read(ctx: ARDiffusionPagedForwardContext) -> PagedReadPlan:
    """The listed history, the current blocks and the mask bounds of one forward (host only).

    Visible history = upstream's window: the sink ``[0, sink_end)`` and the recent tokens
    ``[end - window_tokens, history)`` (``end`` = history + this chunk), in storage positions.
    With no gap between the two (the window has not slid past the sink yet) the history is
    listed contiguously from block 0 and is visible up to its end. With a gap, the sink's blocks
    take the sink slots and the blocks from the recent window's first one take the recent slots
    (a block holding both a sink tail and the window's start is listed in both).
    """
    ctx.ensure_video_slots(torch.device("cpu"))
    cache = ctx.kv_cache
    adapter = ctx.adapter
    block = ctx.block_size
    history = int(ctx._history_tokens)
    end = history + ctx.seq_len
    sink_end = ctx.sink_tokens
    window_start = end - ctx.window_tokens
    sink_slots, recent_slots, max_current = paged_geometry(
        sink_tokens=sink_end,
        window_tokens=ctx.window_tokens,
        seq_len=ctx.seq_len,
        chunk_size=ctx.chunk_size,
        block_size=block,
    )
    num_listed = sink_slots + recent_slots
    history_blocks = -(-history // block)
    null = cache.null_block_id
    if window_start <= sink_end:
        indices = list(range(history_blocks))
        if len(indices) > num_listed:
            raise RuntimeError(
                f"{len(indices)} history blocks do not fit the {num_listed}-entry listed history"
            )
        listed = cache.block_ids_at(adapter, indices)
        bounds = (history, history, history)
    else:
        sink_indices = list(range(min(sink_slots, history_blocks)))
        first_recent = window_start // block
        recent_indices = list(range(first_recent, history_blocks))
        if len(recent_indices) > recent_slots:
            raise RuntimeError(
                f"{len(recent_indices)} recent blocks do not fit the {recent_slots} recent slots"
            )
        sink_ids = cache.block_ids_at(adapter, sink_indices)
        recent_ids = cache.block_ids_at(adapter, recent_indices)
        listed = sink_ids + [null] * (sink_slots - len(sink_ids)) + recent_ids
        base = sink_slots * block - first_recent * block
        bounds = (min(sink_end, history), base + window_start, base + history)
    if _listed_visible_null(listed, bounds, block, null):
        raise RuntimeError("a visible history block was evicted (null in the listed history)")
    listed = [int(b) for b in listed] + [null] * (num_listed - len(listed))
    current = [int(b) for b in ctx.current_video_block_ids]
    if len(current) > max_current:
        raise RuntimeError(f"{len(current)} current blocks exceed the {max_current}-entry width")
    current = current + [null] * (max_current - len(current))
    return PagedReadPlan(tuple(listed), tuple(current), tuple(int(x) for x in bounds), block)


def _listed_visible_null(listed, bounds, block, null) -> bool:
    sink_end, start, kv_len = bounds
    for j, b in enumerate(listed):
        if int(b) != null:
            continue
        lo, hi = j * block, (j + 1) * block
        if lo < sink_end or (hi > start and lo < kv_len):
            return True
    return False


def per_head_block_table(table: Sequence[int], kv_heads: int) -> torch.Tensor:
    """``[N, W]`` int32 per-head table (vllm-neuron's ``build_per_head_block_table``)."""
    from vllm_neuron.model.kv_cache import build_per_head_block_table

    base = torch.tensor([list(table)], dtype=torch.int64)
    return build_per_head_block_table(base, kv_heads)[0].to(torch.int32).contiguous()


def per_head_update_indices(
    slot_mapping: torch.Tensor, *, block_size: int, kv_heads: int
) -> torch.Tensor:
    """``kv_cache_update_idx`` ``[N, S]`` int32: vllm-neuron's ``build_per_head_slot_mapping``.

    The per-head slot ``(block * N + head) * block_size + offset`` of every token of upstream's
    flat slot mapping: a row of the V pool and a column of the d-major K pool's plane. Upstream maps every token
    through the request's block table, so no slot is negative (the in-graph scatter has no
    skip for one): a negative slot is refused.
    """
    from vllm_neuron.model.kv_cache import build_per_head_slot_mapping

    slots = slot_mapping.to(torch.int64).reshape(-1)
    if slots.numel() and int(slots.min()) < 0:
        raise ValueError(f"negative KV slot in the commit slot mapping: {int(slots.min())}")
    kv = build_per_head_slot_mapping(slots, block_size, kv_heads, 1)
    return kv.reshape(kv_heads, -1).to(torch.int32).contiguous()


@dataclass(frozen=True)
class NeuronPagedInputs:
    """What one DiT pass takes besides the bound pool views (all device tensors, fixed shapes)."""

    block_table: torch.Tensor  # [N, W] int32
    bounds: torch.Tensor  # [1, 3] int32
    kv_cache_update_idx: torch.Tensor | None  # [N, S] int32, commit pass only
    num_history_blocks: int
    plan: PagedReadPlan
    #: The commit's update index passes ``paged_attention.commit_blocks_valid`` (checked on the
    #: host before the index moves to the device); ``None`` on a probe.
    commit_blocks_valid: bool | None = None

    @property
    def commit(self) -> bool:
        return self.kv_cache_update_idx is not None

    @property
    def host_bounds(self) -> tuple[int, int, int]:
        """``(sink_end, window_start, kv_len)`` as host ints (the DiT runtime's plan check)."""
        return tuple(int(b) for b in self.plan.bounds)

    @property
    def history_full(self) -> bool:
        """Every listed history position is visible (steady state; logging only)."""
        sink_end, start, kv_len = self.plan.bounds
        total = self.num_history_blocks * self.plan.block_size
        return sink_end >= total or (start <= sink_end and kv_len >= total)


@dataclass
class NeuronPagedForwardContext(ARDiffusionPagedForwardContext):
    """Upstream's forward context plus the Neuron inputs and the in-kernel write check."""

    _written: bool = False
    _neuron_inputs: NeuronPagedInputs | None = None

    def paged_inputs(self, device: torch.device | str | None = None) -> NeuronPagedInputs:
        """Build (once per forward) the per-head block table, bounds and update indices."""
        if self._neuron_inputs is not None:
            return self._neuron_inputs
        cache = self.kv_cache
        device = torch.device(device) if device is not None else cache.device
        plan = plan_paged_read(self)
        heads = cache.num_kv_heads
        table = per_head_block_table(plan.table, heads)
        bounds = torch.tensor([plan.bounds], dtype=torch.int32)
        kv_idx = None
        valid = None
        if self.commit_current:
            from vllm_omni_neuron.diffusion.attention.paged_attention import commit_blocks_valid

            kv_idx = per_head_update_indices(
                self.current_video_slot_mapping, block_size=cache.block_size, kv_heads=heads
            )
            num_slots = cache.pool.num_blocks * heads * cache.block_size
            valid = commit_blocks_valid(
                kv_idx, cache.block_size, num_slots, heads, cache.null_block_id
            )
            kv_idx = kv_idx.to(device)
        self._neuron_inputs = NeuronPagedInputs(
            block_table=table.to(device),
            bounds=bounds.to(device),
            kv_cache_update_idx=kv_idx,
            num_history_blocks=len(plan.listed),
            plan=plan,
            commit_blocks_valid=valid,
        )
        return self._neuron_inputs

    def mark_written_in_kernel(self) -> None:
        """The commit pass's kernel wrote the chunk's K/V through ``kv_cache_update_idx``."""
        if not self.commit_current:
            raise RuntimeError("mark_written_in_kernel on a non-committing forward")
        if self._neuron_inputs is None:
            raise RuntimeError("mark_written_in_kernel before the commit pass's inputs were built")
        self._written = True


def is_neuron_paged_context(value: object) -> bool:
    return isinstance(value, ARDiffusionPagedLayerContext) and isinstance(
        value.forward_ctx, NeuronPagedForwardContext
    )


def paged_inputs_from_contexts(
    contexts: Sequence[object], device: torch.device | str | None = None
) -> NeuronPagedInputs | None:
    """The DiT adapter's entry point: per-layer contexts (as the pipeline passes them) -> inputs."""
    if not contexts or not is_neuron_paged_context(contexts[0]):
        return None
    return contexts[0].forward_ctx.paged_inputs(device)  # type: ignore[union-attr]


# ── Cache (upstream manager + Neuron pool) ──────────────────────────────────


class NeuronARDiffusionKVCache(ARDiffusionKVCache):
    """Upstream's KV cache (manager, budget, sessions) over the Neuron paged pool.

    Upstream's ``__init__`` does the validation, the budget, admission and the vLLM manager; its
    storage hook :meth:`_allocate_storage` allocates the Neuron pool instead of upstream's
    FlashAttention pools. Upstream's other device state (cross-attention caches, history staging)
    is allocated by upstream's own code on the same device.
    """

    pool: NeuronPagedKVPool

    def _allocate_storage(self) -> None:
        """The Neuron paged pool (:class:`NeuronPagedKVPool`) plus upstream's staging buffers."""
        self.pool = NeuronPagedKVPool(
            num_blocks=self.num_blocks_total,
            block_size=self.block_size,
            num_layers=self.num_layers,
            num_kv_heads=self.num_kv_heads,
            head_size=self.head_size,
            dtype=self.dtype,
            device=self.device,
        )
        if self.history_staging_tokens and self.segmented_spec is None:
            self.history_staging = self._allocate_staging_layers(self.history_staging_tokens)
        logger.info(
            "Neuron AR-Diffusion paged KV: %d blocks (%d managed + %d scratch) of %d tokens, "
            "%.1f MiB/block, pool %.1f MiB/rank; sessions=%d; budget %.1f MiB of %.1f MiB",
            self.num_blocks_total,
            self.managed_num_blocks,
            self.scratch_num_blocks,
            self.block_size,
            self.pool.block_bytes / 2**20,
            self.pool.nbytes / 2**20,
            self.session_capacity,
            self.memory_budget_bytes / 2**20,
            self.available_memory_bytes / 2**20,
        )

    def begin_request(
        self, request_id: str, *, prefill_prefix_tokens: int = 0
    ) -> ARDiffusionRequestAdapter:
        if prefill_prefix_tokens:
            raise ValueError("The Neuron paged KV does not support a prefill prefix")
        return super().begin_request(request_id)

    # -- upstream entry points the Neuron pool replaces ------------------------

    def key_cache(self, layer_idx: int) -> torch.Tensor:
        raise NotImplementedError(
            "The Neuron paged pool is read by the DiT's paged attention; see NeuronPagedKVPool"
        )

    value_cache = key_cache

    def write_chunk_kv(self, layer_index, new_k, new_v, adapter) -> None:
        raise NotImplementedError(
            "The Neuron paged pool is written in the commit kernel (kv_cache_update_idx)"
        )


class NeuronARDiffusionKVState(ARDiffusionKVState):
    """Upstream session state whose forward contexts carry the Neuron paged inputs."""

    kv_cache: NeuronARDiffusionKVCache

    def prepare_paged_context(self, kv_branch: str, seq_len: int, commit_current: bool):
        cache = self.kv_cache
        cs = cache.spec.chunk_size
        if int(seq_len) % cs != 0:
            raise AssertionError(
                f"AR-Diffusion expects frame-aligned seq_len (multiple of chunk_size={cs}), got {seq_len}"
            )
        pending = self._paged_pending.get(kv_branch)
        if (
            pending is not None
            and pending.commit_current
            and pending._allocated_video
            and not pending._committed
        ):
            raise RuntimeError(
                "AR-Diffusion paged context replaced before its managed current chunk was committed"
            )
        adapter = self.adapter(kv_branch)
        ctx = NeuronPagedForwardContext(
            kv_cache=cache,
            adapter=adapter,
            kv_branch=kv_branch,
            history_block_ids=cache.window_block_ids(adapter),
            seq_len=int(seq_len),
            commit_current=bool(commit_current),
            max_video_tokens=int(cache.spec.sliding_window + cache.spec.sink_chunks * cs),
        )
        self._paged_pending[kv_branch] = ctx
        return [
            ARDiffusionPagedLayerContext(layer_idx=i, forward_ctx=ctx)
            for i in range(self.num_layers)
        ]

    def commit_paged_context(self, kv_branch: str) -> None:
        self.adapter(kv_branch)
        ctx = self._paged_pending.get(kv_branch)
        if (
            isinstance(ctx, NeuronPagedForwardContext)
            and ctx.commit_current
            and ctx._allocated_video
            and not ctx._written
        ):
            raise RuntimeError(
                "commit_paged_context before the chunk's K/V were written: the commit pass must "
                "write through kv_cache_update_idx and call mark_written_in_kernel()"
            )
        super().commit_paged_context(kv_branch)

    def snapshot_first_block(self, kv_branch, token_count):
        raise NotImplementedError("first-block K/V sharing is not supported on the Neuron pool")

    def restore_first_block(self, kv_branch, snapshot):
        raise NotImplementedError("first-block K/V sharing is not supported on the Neuron pool")
