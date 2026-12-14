# SPDX-License-Identifier: Apache-2.0
"""Neuron distributed VAE executor, decoder tile geometry and the VAE attention kernel."""

import math
from dataclasses import dataclass

import nki
import nki.language as nl
import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as funcol
import torch.nn.functional as F
from nkilib.core.attention.attention_cte import attention_cte
from vllm_neuron.envs import get_compile_backend_name
from vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor import (
    DistributedVaeExecutor,
)

from vllm_omni_neuron.diffusion.device import await_device_tensor
from vllm_omni_neuron.lite_compat import (
    is_lite_runtime,
    register_process_group_replica_groups,
    wrap_nki_kernel,
)


@dataclass(frozen=True)
class DecoderTileLayout:
    sample_height: int
    sample_width: int
    tile_latent_height: int
    tile_latent_width: int
    tile_latent_stride_height: int
    tile_latent_stride_width: int
    tile_sample_stride_height: int
    tile_sample_stride_width: int
    output_scale: int
    blend_height: int
    blend_width: int
    row_geometry: tuple[tuple[int, int, int, int], ...]
    column_geometry: tuple[tuple[int, int, int, int], ...]


def decoder_tile_geometry(
    dimension: int, tile_size: int, stride: int
) -> tuple[tuple[int, int, int, int], ...]:
    """Map logical tiles to full-size input windows and output crops.

    Each entry is ``(logical_start, input_start, crop_offset, valid_size)``.
    Duplicate terminal windows are omitted.
    """
    if tile_size <= 0 or stride <= 0:
        raise ValueError("tile_size and stride must be positive")
    if stride > tile_size:
        raise ValueError("stride cannot exceed tile_size without leaving gaps")
    if dimension <= 0:
        raise ValueError("dimension must be positive")

    padded_dimension = max(dimension, tile_size)
    geometry = []
    seen_input_starts = set()
    for logical_start in range(0, dimension, stride):
        input_start = min(logical_start, padded_dimension - tile_size)
        if input_start in seen_input_starts:
            continue
        seen_input_starts.add(input_start)
        geometry.append(
            (
                logical_start,
                input_start,
                logical_start - input_start,
                min(tile_size, dimension - logical_start),
            )
        )
    return tuple(geometry)


@nki.jit
def _vae_attention_kernel(q, k, v):
    return attention_cte(
        q=q,
        k=k,
        v=v,
        scale=1.0,  # or pass scale=C**-0.5, see below
        causal_mask=False,
        tp_q=True,
        tp_k=True,
        tp_out=False,
        cache_softmax=False,
        softmax_dtype=nl.float32,
        mm_out_dtype=nl.float32,
    )


def vae_nki_attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Run the VAE attention kernel through ``wrap_nki``, the traceable NKI HOP.

    Registering the kernel as a Lite ``nki_op`` custom op instead installs the raw
    ``@nki.jit`` kernel as its own fake impl, so Dynamo executes it during
    fake-tensor tracing and imports ``torch_neuronx``, which the Lite image lacks.
    ``wrap_nki`` shape-infers in its meta impl, and every NKI kernel here uses it.
    """
    # LNC2 only: at LNC1 the VAE attention uses the compiler path
    # (autoencoder_kl_wan._use_vae_nki_attention); the kernel is validated at LNC2 only.
    return wrap_nki_kernel(_vae_attention_kernel, supported_lnc=(2,))(q, k, v)


class NeuronDistributedVaeExecutor(DistributedVaeExecutor):
    """Route control metadata over CPU/Gloo and payload collectives over the device."""

    MAX_DEVICE_GATHER_BYTES = 512 * 1024 * 1024

    def bind_group(self, group: dist.ProcessGroup) -> None:
        """Run every collective over the VAE-parallel subgroup only.

        vllm-omni 0.32 syncs executor errors with an all-reduce over the whole worker world.
        Only the subgroup's ranks run the executor, so that all-reduce would wait on ranks
        that never join it. Neuron process groups are Gloo (collectives are traced into the
        NEFF), so the subgroup also carries the error status on CPU, as it already does the
        executor's other CPU control traffic.
        """
        self.group = group
        self.world_size = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self._error_group = group

    def _compile_device_graph(self, name, key, fn):
        """Compile and cache a fixed-shape VAE payload graph."""
        graphs = getattr(self, "_device_graphs", None)
        if graphs is None:
            graphs = {}
            self._device_graphs = graphs
        graph = graphs.get((name, key))
        if graph is None:
            graph = torch.compile(
                fn,
                backend=get_compile_backend_name(),
                fullgraph=True,
                dynamic=False,
                options={"model_name": f"wan_vae_{name}"},
            )
            graphs[(name, key)] = graph
        return graph

    def concat_tile_frames(self, frames):
        """Concatenate temporal tile outputs on the Neuron device."""

        def concat(*frame_outputs):
            return torch.cat(frame_outputs, dim=2)

        graph = self._compile_device_graph("tile_concat", len(frames), concat)
        result = graph(*frames)
        await_device_tensor(result)
        return result

    def _build_coord_index(self, meta_gather, grid_spec, tid_coord_map):
        """Map each grid coordinate to the ``(rank, slot)`` holding its tile."""
        coord_index = {}
        for rank in range(self.world_size):
            meta_src = meta_gather[rank]
            for idx in range(meta_src.shape[0]):
                tid = int(meta_src[idx, 0])
                if tid < 0:
                    continue
                coord_index[tid_coord_map[tid]] = (rank, idx)
        return coord_index

    def _compiled_blend_graph(
        self,
        slot_shapes,
        grid_height,
        grid_width,
        heights,
        widths,
        crop_tops,
        crop_lefts,
        full_height,
        full_width,
        stride_height,
        stride_width,
        blend_height,
        blend_width,
        clamp,
    ):
        """Compile (cached) the tile blend for one plane chunk. Slots arrive
        pre-sliced to ``[chunk_planes, H, W]``; keyed on shapes + geometry."""

        def blend_vertical(above, tile):
            weights = (
                torch.arange(blend_height, device=tile.device, dtype=tile.dtype) / blend_height
            ).reshape(blend_height, 1)
            blended = (
                above[..., -blend_height:, :] * (1.0 - weights)
                + tile[..., :blend_height, :] * weights
            )
            return torch.cat((blended, tile[..., blend_height:, :]), dim=-2)

        def blend_horizontal(left, tile):
            weights = (
                torch.arange(blend_width, device=tile.device, dtype=tile.dtype) / blend_width
            ).reshape(1, blend_width)
            blended = left[..., -blend_width:] * (1.0 - weights) + tile[..., :blend_width] * weights
            return torch.cat((blended, tile[..., blend_width:]), dim=-1)

        def merge(*slots):
            blended_tiles = []
            rows = []
            for row in range(grid_height):
                row_tiles = []
                for column in range(grid_width):
                    index = row * grid_width + column
                    crop_top = crop_tops[row]
                    crop_left = crop_lefts[column]
                    tile = slots[index][
                        ...,
                        crop_top : crop_top + heights[row],
                        crop_left : crop_left + widths[column],
                    ]
                    if row > 0:
                        tile = blend_vertical(blended_tiles[index - grid_width], tile)
                        if column > 0:
                            tile = tile.clone(memory_format=torch.contiguous_format)
                    if column > 0:
                        tile = blend_horizontal(blended_tiles[index - 1], tile)
                    blended_tiles.append(tile)
                    output_height = heights[row] if row == grid_height - 1 else stride_height
                    output_width = widths[column] if column == grid_width - 1 else stride_width
                    row_tiles.append(tile[..., :output_height, :output_width])
                rows.append(torch.cat(row_tiles, dim=-1))
            merged = torch.cat(rows, dim=-2)[..., :full_height, :full_width]
            return torch.clamp(merged, min=-1.0, max=1.0) if clamp else merged

        key = (
            slot_shapes,
            (grid_height, grid_width),
            heights,
            widths,
            crop_tops,
            crop_lefts,
            (
                full_height,
                full_width,
                stride_height,
                stride_width,
                blend_height,
                blend_width,
                clamp,
            ),
        )
        # Name stays "merge" so its compilation remains observable to tests.
        return self._compile_device_graph("merge", key, merge)

    def _gather_chunk(self, compiled_gather, chunk, chunk_index):
        """Run one device all-gather with its post-gather barrier; returns the
        gathered ``[world, *chunk.shape]`` tensor on rank 0, ``None`` elsewhere."""
        gathered = compiled_gather(chunk)
        post_gather_error = None
        result = None
        try:
            await_device_tensor(gathered)
            if self.rank == 0:
                result = gathered
        except Exception as error:
            post_gather_error = error
        finally:
            if self.rank != 0:
                del gathered
        self._raise_if_device_gather_failed(post_gather_error, f"post-gather chunk {chunk_index}")
        return result

    def _plane_chunk(self, local_planes, start, size):
        """``local_planes[:, start:start + size]`` as a contiguous device tensor.

        With one tile slot per rank the slice is already contiguous. With more (as at 1080p)
        it is strided, and the Lite runtime's eager ``.contiguous()`` rejects a strided device
        source ("Expected self.is_contiguous() to be true"), so the copy goes through a
        fixed-shape compiled graph instead. The plane indices are a graph input, so chunks of
        one size share a graph: a graph per ``start`` fails past Dynamo's recompile limit (8).
        """
        chunk = local_planes.narrow(1, start, size)
        if chunk.is_contiguous():
            return chunk

        def take(planes_tensor, plane_indices):
            return planes_tensor.index_select(1, plane_indices)

        graph = self._compile_device_graph(
            "plane_chunk", (tuple(local_planes.shape), local_planes.dtype, size), take
        )
        return graph(local_planes, torch.arange(start, start + size, device=local_planes.device))

    def _stream_gather_planes(self, local_planes, chunk_planes, planes):
        """Yield the plane-chunk gathers, hoisting the Lite setup/precompile
        barriers out of the per-chunk loop (only post-gather stays per chunk)."""
        starts = list(range(0, planes, chunk_planes))

        if local_planes.device.type == "cpu" or not is_lite_runtime():
            for start in starts:
                size = min(chunk_planes, planes - start)
                yield self.gather_tensors(local_planes.narrow(1, start, size).contiguous())
            return

        setup_error = None
        try:
            compiled_gather = self._get_compiled_device_gather()
        except Exception as error:
            setup_error = error
        self._raise_if_device_gather_failed(setup_error, "setup")

        # Every chunk is chunk_planes wide except a possible shorter tail, so only
        # the full shape and (when it differs) the tail shape need precompiling.
        sizes = [min(chunk_planes, planes)]
        tail = planes - starts[-1]
        if tail != sizes[0]:
            sizes.append(tail)
        preflight = []
        for size in sizes:
            source = self._plane_chunk(local_planes, 0, size).reshape(-1)
            preflight.append((0, source.numel(), source))
        self._precompile_lite_device_gather(compiled_gather, preflight, local_planes)
        del preflight

        for chunk_index, start in enumerate(starts):
            size = min(chunk_planes, planes - start)
            local_chunk = self._plane_chunk(local_planes, start, size)
            gathered = self._gather_chunk(compiled_gather, local_chunk.reshape(-1), chunk_index)
            if gathered is None:
                yield None
                continue
            chunk_views = list(gathered.reshape(self.world_size, *local_chunk.shape).unbind(0))
            del gathered  # drop the alias; chunk_views still pins the storage
            yield chunk_views
            del chunk_views  # on resume, free the buffer before the next gather

    def gather_tiles(self, local_tile_tensor, meta_gather, grid_spec, tid_coord_map):
        """All-gather the padded tiles to rank 0's host in plane chunks, for merges the uniform
        blend of :meth:`gather_and_blend_tiles` cannot express.

        Returns upstream's ``{grid_coord: tile}`` map on rank 0 and ``None`` elsewhere.
        """
        slots = local_tile_tensor.shape[0]
        slot_shape = tuple(local_tile_tensor.shape[1:])
        slot_height, slot_width = slot_shape[-2], slot_shape[-1]
        planes = math.prod(slot_shape[:-2])
        local_planes = local_tile_tensor.reshape(slots, planes, slot_height, slot_width)
        plane_bytes = (
            self.world_size * slots * slot_height * slot_width * local_tile_tensor.element_size()
        )
        budget_planes = (
            max(1, self.MAX_DEVICE_GATHER_BYTES // plane_bytes) if plane_bytes else planes
        )
        chunk_planes = max(1, min(planes, budget_planes))

        # Filled chunk by chunk: concatenating the host chunks would hold the gathered tiles twice.
        tile_gather = None
        if self.rank == 0:
            tile_gather = torch.empty(
                (self.world_size, slots, planes, slot_height, slot_width),
                dtype=local_tile_tensor.dtype,
            )
        start = 0
        for gathered in self._stream_gather_planes(local_planes, chunk_planes, planes):
            if self.rank != 0:
                continue
            stack = self._compile_device_graph(
                "stack",
                tuple(tuple(chunk.shape) for chunk in gathered),
                lambda *chunks: torch.stack(chunks),
            )
            stacked = stack(*gathered)
            await_device_tensor(stacked)
            size = stacked.shape[2]
            tile_gather[:, :, start : start + size] = stacked.to("cpu")
            start += size
            del gathered, stacked  # free the device buffers before the next chunk

        if self.rank != 0:
            return None
        tile_gather = tile_gather.reshape(self.world_size, slots, *slot_shape)
        return self._unpack_tiles(meta_gather, tile_gather, grid_spec, tid_coord_map)

    def gather_and_blend_tiles(
        self,
        local_tile_tensor,
        meta_gather,
        grid_spec,
        tid_coord_map,
        *,
        full_height,
        full_width,
        stride_height,
        stride_width,
        blend_height,
        blend_width,
        clamp,
        crop_tops=None,
        crop_lefts=None,
    ):
        """All-gather and blend the padded tiles, streamed over plane chunks.

        Instead of gathering the whole ``[world, slots, C, T, H, W]`` payload to
        rank 0 (~972 MiB at 720p, which OOMed the rank) then merging, this gathers
        only one channel*frame ("planes") slice at a time, blends it on rank 0, and
        frees it before the next. Peak is one plane chunk plus the full output.
        Every rank drives the per-chunk gather (collective); only rank 0 blends and
        returns a tensor, others return ``None``.
        """
        slots = local_tile_tensor.shape[0]
        slot_shape = tuple(local_tile_tensor.shape[1:])
        slot_height, slot_width = slot_shape[-2], slot_shape[-1]
        frame_shape = slot_shape[:-2]
        planes = math.prod(frame_shape)
        local_planes = local_tile_tensor.reshape(slots, planes, slot_height, slot_width)

        # Take the largest plane chunk whose gathered form
        # ([world, slots, chunk_planes, H, W]) still fits the collective budget, so
        # each per-chunk gather is single-shot (no internal element-chunk join) and
        # the chunk count matches what the old full-payload gather already used --
        # no extra collectives. Smaller payloads gather whole in one chunk as before.
        plane_bytes = (
            self.world_size * slots * slot_height * slot_width * local_tile_tensor.element_size()
        )
        budget_planes = (
            max(1, self.MAX_DEVICE_GATHER_BYTES // plane_bytes) if plane_bytes else planes
        )
        chunk_planes = max(1, min(planes, budget_planes))

        grid_height, grid_width = grid_spec.grid_shape
        coord_index = (
            self._build_coord_index(meta_gather, grid_spec, tid_coord_map)
            if self.rank == 0
            else None
        )
        heights = tuple(
            min(slot_height, full_height - row * stride_height) for row in range(grid_height)
        )
        widths = tuple(
            min(slot_width, full_width - column * stride_width) for column in range(grid_width)
        )
        crop_tops = tuple(0 for _ in range(grid_height)) if crop_tops is None else tuple(crop_tops)
        crop_lefts = (
            tuple(0 for _ in range(grid_width)) if crop_lefts is None else tuple(crop_lefts)
        )
        if len(crop_tops) != grid_height or len(crop_lefts) != grid_width:
            raise ValueError("Tile crop offsets must match the tile grid")

        # With several plane chunks, joining the merged chunks on device needs a second buffer of
        # the full output (1 GB at 1080p), which rank 0 cannot afford next to the resident DiT. The
        # decoded frames go to the host anyway, so copy each chunk there as soon as it is blended
        # and join on the host; a single chunk stays on device as before.
        chunks_to_host = chunk_planes < planes
        merged_chunks = []
        for gathered in self._stream_gather_planes(local_planes, chunk_planes, planes):
            if self.rank != 0:
                continue
            ordered = [
                gathered[coord_index[(row, column)][0]][coord_index[(row, column)][1]]
                for row in range(grid_height)
                for column in range(grid_width)
            ]
            blend = self._compiled_blend_graph(
                tuple(tuple(tile.shape) for tile in ordered),
                grid_height,
                grid_width,
                heights,
                widths,
                crop_tops,
                crop_lefts,
                full_height,
                full_width,
                stride_height,
                stride_width,
                blend_height,
                blend_width,
                clamp,
            )
            merged = blend(*ordered)
            await_device_tensor(merged)
            merged_chunks.append(merged.to("cpu") if chunks_to_host else merged)
            del gathered, ordered, merged  # free the device buffers before the next chunk

        if self.rank != 0:
            return None
        if len(merged_chunks) == 1:
            result = merged_chunks[0]
        else:
            result = torch.cat(merged_chunks, dim=0)
        return result.reshape(*frame_shape, full_height, full_width)

    def execute(self, z, operator, broadcast_result=True):
        """Tiled VAE decode/encode with a streamed gather+blend.

        Mirrors ``DistributedVaeExecutor.execute`` but only gathers the small tile
        metadata up front; ``operator.merge`` receives this rank's local padded
        tiles plus that metadata and streams the payload gather itself (see
        :meth:`gather_and_blend_tiles`), avoiding the full-payload gather buffer
        that OOMed a rank at 720p. Keep in lockstep with the base method.
        """
        pp_size = min(self.parallel_size, self.world_size)

        tiletask_list, grid_spec = operator.split(z)
        tid_coord_map = {task.tile_id: task.grid_coord for task in tiletask_list}

        assigned = self._balance_tasks(tiletask_list, pp_size)
        local_tasks = assigned[self.rank] if pp_size <= self.world_size else []
        local_results = [(t.tile_id, operator.exec(t)) for t in local_tasks]

        global_padding_shape = self._compute_global_padding_shape(local_results, z.ndim, z.device)
        output_dtype = grid_spec.output_dtype if grid_spec.output_dtype is not None else z.dtype
        local_tile_tensor, local_meta_tensor = self._pack_local_tiles(
            local_results, global_padding_shape, grid_spec, z.device, output_dtype
        )

        meta_gather = self.gather_tensors(local_meta_tensor)

        result = operator.merge(local_tile_tensor, meta_gather, grid_spec, tid_coord_map)
        if self.rank != 0:
            result = torch.empty(0, device=z.device)  # Dummy return for non-zero ranks.

        if broadcast_result:
            result = self._sync_final_result(result, z.ndim, z.device, output_dtype)
        return result

    def _get_compiled_device_gather(self):
        compiled_gather = getattr(self, "_compiled_device_gather", None)
        if compiled_gather is None:
            group = self.group
            world_size = self.world_size

            if is_lite_runtime():
                group_name = getattr(group, "group_name", None)
                if group_name is None:
                    raise RuntimeError("VAE process group has no group_name for Lite compilation")
                group_ranks = torch.distributed.get_process_group_ranks(group)
                global_world_size = torch.distributed.get_world_size()
                if group_ranks != list(range(world_size)) or global_world_size % world_size != 0:
                    raise RuntimeError(
                        "VAE process group must be a contiguous rank-0 group whose size "
                        "evenly divides the global world for Lite compilation"
                    )
                register_process_group_replica_groups(
                    group_name,
                    [
                        list(range(start, start + world_size))
                        for start in range(0, global_world_size, world_size)
                    ],
                )

            def device_gather(tensor):
                gathered = funcol.all_gather_tensor(tensor, gather_dim=0, group=group)
                return gathered.reshape(world_size, *tensor.shape)

            compiled_gather = torch.compile(
                device_gather,
                backend=get_compile_backend_name(),
                fullgraph=True,
                dynamic=False,
                options={"model_name": "wan_vae_gather"},
            )
            self._compiled_device_gather = compiled_gather
        return compiled_gather

    @staticmethod
    def _get_lite_gather_precompile_contexts():
        try:
            from libtorch_neuronx_lite.compile.lite_compile_only import (
                lite_compile_only,
            )
            from libtorch_neuronx_lite.compile.native_backend import (
                native_precompile,
            )
        except ImportError as error:
            raise RuntimeError(
                "Lite VAE gather precompile requires native_precompile() and "
                "lite_compile_only() from the pinned libtorch-neuronx-lite build"
            ) from error

        if not callable(native_precompile) or not callable(lite_compile_only):
            raise RuntimeError(
                "Lite VAE gather precompile requires callable native_precompile() and "
                "lite_compile_only() contexts from the pinned libtorch-neuronx-lite build"
            )
        return native_precompile, lite_compile_only

    def _raise_if_device_gather_failed(self, local_error, phase):
        failure = torch.tensor(
            [int(local_error is not None)],
            device="cpu",
            dtype=torch.int32,
        )
        torch.distributed.all_reduce(
            failure,
            op=torch.distributed.ReduceOp.MAX,
            group=self.group,
        )
        if not failure.item():
            return

        message = f"Lite VAE device gather failed during {phase}"
        if local_error is not None:
            raise RuntimeError(message) from local_error
        raise RuntimeError(message)

    def _precompile_lite_device_gather(self, compiled_gather, chunks, tensor):
        precompiled_signatures = getattr(self, "_lite_gather_preflight_signatures", None)
        signature_chunks = {}
        for _, _, chunk in chunks:
            signature = (
                id(compiled_gather),
                tuple(chunk.shape),
                tensor.dtype,
                str(tensor.device),
                self.world_size,
                getattr(self.group, "group_name", None),
            )
            signature_chunks.setdefault(signature, chunk)

        needs_precompile = torch.tensor(
            [
                int(
                    precompiled_signatures is None
                    or any(
                        signature not in precompiled_signatures for signature in signature_chunks
                    )
                )
            ],
            device="cpu",
            dtype=torch.int32,
        )
        torch.distributed.all_reduce(
            needs_precompile,
            op=torch.distributed.ReduceOp.MAX,
            group=self.group,
        )
        if not needs_precompile.item():
            return

        precompile_error = None
        try:
            native_precompile, lite_compile_only = self._get_lite_gather_precompile_contexts()
            with torch.no_grad(), lite_compile_only(), native_precompile():
                for chunk in signature_chunks.values():
                    placeholder = compiled_gather(chunk)
                    del placeholder
        except Exception as error:
            precompile_error = error
        self._raise_if_device_gather_failed(
            precompile_error,
            "compiled gather precompile",
        )

        if precompiled_signatures is None:
            precompiled_signatures = set()
            self._lite_gather_preflight_signatures = precompiled_signatures
        precompiled_signatures.update(signature_chunks)

    def _compute_global_padding_shape(self, local_results, output_ndim: int, device):
        global_padding_shape = super()._compute_global_padding_shape(
            local_results,
            output_ndim,
            device="cpu",
        )
        global_padding_shape[0] = max(global_padding_shape[0], 1)
        return global_padding_shape

    def _sync_final_result(self, rank0_result, output_ndim, output_device, output_dtype):
        """Broadcast rank 0's result to every VAE rank through the host.

        Both the shape and the payload go over Gloo on CPU. An *eager* collective
        on a device tensor raises ``No backend type associated with device type
        neuron``: this process group carries a CPU backend only, and the device
        collectives on this class all run inside a compiled graph instead (see
        :meth:`_get_compiled_device_gather`). Only the I2V encode path broadcasts
        — decode passes ``broadcast_result=False`` — so the payload is one
        conditioning latent and the host round-trip is cheap.

        The bytes move as ``uint8``: Gloo's dtype coverage does not include every
        float type the VAE emits, and a byte view is exact for all of them.
        """
        if self.rank == 0:
            shape_tensor = torch.tensor(tuple(rank0_result.shape), device="cpu", dtype=torch.int64)
        else:
            shape_tensor = torch.empty((output_ndim,), device="cpu", dtype=torch.int64)
        torch.distributed.broadcast(shape_tensor, src=0, group=self.group)

        shape = tuple(shape_tensor.tolist())
        if self.rank == 0:
            await_device_tensor(rank0_result)
            flat_bytes = rank0_result.to("cpu").contiguous().reshape(-1).view(torch.uint8)
        else:
            itemsize = torch.empty(0, dtype=output_dtype).element_size()
            flat_bytes = torch.empty(math.prod(shape) * itemsize, device="cpu", dtype=torch.uint8)
        torch.distributed.broadcast(flat_bytes, src=0, group=self.group)

        if self.rank == 0:
            return rank0_result
        sync_result = flat_bytes.view(output_dtype).reshape(shape).to(output_device)
        await_device_tensor(sync_result)
        return sync_result

    def _pack_local_tiles(self, local_results, global_padding_shape, grid_spec, device, dtype):
        """Pad this rank's tiles to the slot shape and stack them, on device.

        Upstream writes each tile into a preallocated tensor by strided
        assignment, which the device kernels cannot do, so the pad-and-stack runs
        as a compiled graph instead. The metadata tensor stays on CPU: rank 0
        reads tile ids out of it as host ints.
        """
        slots = global_padding_shape[0]
        meta_tensor = torch.full(
            (slots, len(grid_spec.split_dims) + 1),
            -1,
            device="cpu",
            dtype=torch.int64,
        )
        for idx, (tid, t_tensor) in enumerate(local_results):
            meta_tensor[idx, 0] = tid
            for i, dim in enumerate(grid_spec.split_dims):
                meta_tensor[idx, i + 1] = t_tensor.shape[dim]

        if not local_results:
            return torch.zeros(global_padding_shape, device=device, dtype=dtype), meta_tensor

        slot_shape = tuple(global_padding_shape[1:])
        tiles = [tile for _, tile in local_results]
        key = (slot_shape, tuple(tuple(tile.shape) for tile in tiles), slots)

        def pack(*tile_tensors):
            padded = []
            for tile in tile_tensors:
                pad = []
                for axis in range(len(slot_shape) - 1, -1, -1):
                    pad.extend((0, slot_shape[axis] - tile.shape[axis]))
                padded.append(F.pad(tile, pad) if any(pad) else tile)
            stacked = torch.stack(padded, dim=0)
            if stacked.shape[0] < slots:
                empty = torch.zeros(
                    (slots - stacked.shape[0], *slot_shape),
                    dtype=stacked.dtype,
                    device=stacked.device,
                )
                stacked = torch.cat((stacked, empty), dim=0)
            return stacked

        payload = self._compile_device_graph("pack", key, pack)(*tiles)
        await_device_tensor(payload)
        return payload, meta_tensor

    # The column merge: each rank stitches its columns of the tile groups on its device, with
    # their left neighbours' edges from an all-gather, and the columns reach rank 0 through
    # another. ``tile_ranks`` take the columns first when that costs no rank an extra column
    # (None: every rank).
    tile_ranks: list[int] | None = None

    def column_layout(self, num_groups: int, num_columns: int) -> list[tuple[int, int]]:
        """The ``(rank, slot)`` of column ``group * num_columns + column``: round-robin over
        ``tile_ranks``, or over every rank when they would hold more columns each."""
        num_rank = min(self.parallel_size, self.world_size)
        num_runs = num_groups * num_columns
        ranks = list(range(num_rank))
        if self.tile_ranks is not None:
            preferred = [rank for rank in self.tile_ranks if rank < num_rank]
            if preferred and -(-num_runs // len(preferred)) <= -(-num_runs // num_rank):
                ranks = preferred
        return [(ranks[run % len(ranks)], run // len(ranks)) for run in range(num_runs)]

    def balance_columns(self, task_list, num_rank):
        """Tiles at ``(*group, row, column)``, by ``column_layout``: a rank's columns in slot
        order, each one's rows in order."""
        groups = sorted({task.grid_coord[:-2] for task in task_list})
        num_columns = 1 + max(task.grid_coord[-1] for task in task_list)
        layout = self.column_layout(len(groups), num_columns)
        group_index = {group: index for index, group in enumerate(groups)}
        assigned = [[] for _ in range(num_rank)]

        def place(task):
            rank, slot = layout[
                group_index[task.grid_coord[:-2]] * num_columns + task.grid_coord[-1]
            ]
            return rank, slot, task.grid_coord[-2]

        for task in sorted(task_list, key=place):
            assigned[place(task)[0]].append(task)
        return assigned

    def run_graph(self, name, key, fn, *args):
        """``fn(*args)`` as a cached compiled graph on the device, eagerly on the host."""
        if args[0].device.type == "cpu":
            return fn(*args)
        outputs = self._compile_device_graph(name, key, fn)(*args)
        for output in outputs if isinstance(outputs, tuple) else (outputs,):
            await_device_tensor(output)
        return outputs

    def all_gather_pieces(self, tensor: torch.Tensor):
        """Every rank's ``tensor`` on every rank, in pieces of its leading dim within
        ``MAX_DEVICE_GATHER_BYTES``: yields ``(start, [world, piece, *tensor.shape[1:]])`` in
        order. Collective.

        The pieces share one length, so the last one may start inside the one before: each
        length is a recompile of the shared gather graph."""
        length = tensor.shape[0]
        piece_bytes = math.prod(tensor.shape[1:]) * tensor.element_size() * self.world_size
        size = max(1, min(length, self.MAX_DEVICE_GATHER_BYTES // piece_bytes))
        starts = [min(start, length - size) for start in range(0, length, size)]
        if tensor.device.type == "cpu" or not is_lite_runtime():
            for start in starts:
                piece = tensor[start : start + size].contiguous()
                gathered = [torch.empty_like(piece) for _ in range(self.world_size)]
                torch.distributed.all_gather(gathered, piece, group=self.group)
                yield start, torch.stack(gathered)
            return

        setup_error = None
        try:
            compiled_gather = self._get_compiled_device_gather()
        except Exception as error:
            setup_error = error
        self._raise_if_device_gather_failed(setup_error, "setup")
        first = tensor[:size].reshape(-1)
        self._precompile_lite_device_gather(compiled_gather, [(0, first.numel(), first)], tensor)
        # One failure check per call: a rank whose piece fails stops yielding but runs the
        # remaining gathers, so every rank raises at the end together.
        error = None
        for start in starts:
            piece = tensor[start : start + size]
            gathered = compiled_gather(piece.reshape(-1))
            try:
                await_device_tensor(gathered)
            except Exception as caught:
                error = error or caught
            if error is None:
                yield start, gathered.reshape(self.world_size, *piece.shape)
            del gathered  # free the buffer before the next gather
        self._raise_if_device_gather_failed(error, "pieces")

    def gather_slots(self, tensor: torch.Tensor, sources: list[tuple[int, int]]) -> torch.Tensor:
        """``tensor[:, slot]`` of rank ``rank`` for each ``(rank, slot)`` in ``sources``, stacked on
        dim 1: every rank holds ``tensor`` in one ``(length, slots, ...)`` shape and names its own
        ``sources``. Collective."""
        slots = tensor.shape[1]
        index = torch.tensor([rank * slots + slot for rank, slot in sources], device=tensor.device)
        pieces, starts = [], []
        for start, gathered in self.all_gather_pieces(tensor):
            key = (tuple(gathered.shape), gathered.dtype, len(sources))
            pieces.append(self.run_graph("pick_slots", key, _pick_slots, gathered, index))
            starts.append(start)
        if len(pieces) == 1:
            return pieces[0]
        # The last piece may start inside the one before.
        skip = starts[-2] + pieces[0].shape[0] - starts[-1]

        def join(*pieces):
            return torch.cat([*pieces[:-1], pieces[-1][skip:]])

        key = (tuple(tensor.shape), tensor.dtype, len(sources), len(pieces))
        return self.run_graph("join_slots", key, join, *pieces)

    def stitch_columns(
        self,
        tiles: torch.Tensor,
        layout: list[tuple[int, int]],
        num_columns: int,
        height_overlaps: list[int],
        width_overlaps: list[int],
        blend,
        select: list[int] | None = None,
        epilogue=None,
        key=(),
    ):
        """This rank's columns from ``column_layout``, stitched on its device: ``(columns,
        *epilogue(columns))`` on a rank that holds any, with ``columns`` in slot order, and None
        elsewhere. Collective.

        ``tiles`` are this rank's ``(slots * rows, B, C, F, H, W)`` tiles, ``select`` the frames
        they keep, and ``blend(a, b, extent, dim)`` the model's overlap blend. Each tile blends
        the original tile above it, then the original tile to its left, and keeps the rows and
        columns before the next tile's overlap; the left columns' edges come from an all-gather.
        ``epilogue`` adds outputs to the same graph; ``key`` names what it reads."""
        rank = self.rank
        runs = [run for run, (owner, _) in enumerate(layout) if owner == rank]
        num_slots = 1 + max(slot for _, slot in layout)
        num_rows = len(height_overlaps) + 1
        _, batch, channels, num_frames, tile_h, tile_w = tiles.shape
        tiles = tiles.reshape(-1, num_rows, *tiles.shape[1:])
        keep_h = [tile_h - overlap for overlap in height_overlaps] + [tile_h]
        keep_w = [tile_w - overlap for overlap in width_overlaps] + [tile_w]
        tops = [sum(keep_h[:row]) for row in range(num_rows)]
        select = list(range(num_frames)) if select is None else list(select)
        index = torch.tensor(select, device=tiles.device)
        columns = [run % num_columns for run in runs]
        # The epilogue is a new closure per call; ``key`` names what it reads.
        key = (
            tuple(tiles.shape),
            tiles.dtype,
            tuple(select),
            tuple(height_overlaps),
            tuple(width_overlaps),
            tuple(columns),
            num_slots,
            blend,
            epilogue is not None,
            key,
        )

        halo = max(width_overlaps, default=0)
        left = ()
        if num_columns > 1:
            edge_shape = (len(select), num_slots, batch, channels, sum(keep_h), halo)
            if runs:

                def right_edges(tiles, index):
                    tiles = tiles.index_select(4, index)
                    edges = [
                        torch.cat(
                            [
                                tiles[slot, row, ..., : keep_h[row], tile_w - halo :]
                                for row in range(num_rows)
                            ],
                            dim=-2,
                        )
                        for slot in range(len(runs))
                    ]
                    edges = torch.stack(edges, dim=0).permute(3, 0, 1, 2, 4, 5)
                    return F.pad(edges, (0, 0, 0, 0, 0, 0, 0, 0, 0, num_slots - len(runs)))

                edges = self.run_graph("right_edges", key, right_edges, tiles, index)
            else:
                edges = torch.zeros(edge_shape, dtype=tiles.dtype, device=tiles.device)
            # A run in the first column reads its own slot, unused.
            sources = [layout[run - 1] if run % num_columns else (rank, 0) for run in runs]
            received = self.gather_slots(edges, sources or [(rank, 0)])
            left = (received,)
        if not runs:
            return None

        def stitch(tiles, index, *left):
            tiles = tiles.index_select(4, index)
            stitched = []
            for slot, column in enumerate(columns):
                rows = []
                for row in range(num_rows):
                    tile = tiles[slot, row]
                    if row > 0:
                        tile = blend(tiles[slot, row - 1], tile, height_overlaps[row - 1], dim=-2)
                    tile = tile[..., : keep_h[row], :]
                    if column > 0:
                        edge = left[0][:, slot, :, :, tops[row] : tops[row] + keep_h[row]]
                        tile = blend(
                            edge.permute(1, 2, 0, 3, 4), tile, width_overlaps[column - 1], dim=-1
                        )
                    rows.append(tile[..., : keep_w[column]])
                stitched.append(torch.cat(rows, dim=-2))
            return (*stitched, *(epilogue(stitched) if epilogue is not None else ()))

        outputs = self.run_graph("stitch", key, stitch, tiles, index, *left)
        return (outputs[: len(runs)], *outputs[len(runs) :])

    def gather_columns(
        self, blocks: torch.Tensor, layout: list[tuple[int, int]], num_columns, widths
    ):
        """Every column's block on rank 0's device, joined across each group's columns: yields
        ``(start, [groups, piece, ...])`` per piece of the leading dim on rank 0, ``(start, None)``
        elsewhere. Collective.

        ``blocks`` is each rank's ``(pieces, slots, ..., width, C)``, padded to the widest
        column; column ``j`` keeps ``widths[j]``."""
        num_groups = len(layout) // num_columns

        def join(gathered):
            return torch.stack(
                [
                    torch.cat(
                        [
                            gathered[rank, :, slot, ..., : widths[j], :]
                            for j in range(num_columns)
                            for rank, slot in (layout[group * num_columns + j],)
                        ],
                        dim=-2,
                    )
                    for group in range(num_groups)
                ]
            )

        for start, gathered in self.all_gather_pieces(blocks):
            if self.rank != 0:
                yield start, None
                continue
            key = (tuple(gathered.shape), gathered.dtype, tuple(widths), tuple(layout))
            yield start, self.run_graph("join_columns", key, join, gathered)


def _pick_slots(gathered: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """``[world, piece, slots, ...]`` to ``[piece, len(index), ...]``, picking flat
    ``rank * slots + slot`` entries.

    The pick runs on the outermost dim, before the transpose: picking dim 1 of
    ``[piece, world * slots, ...]`` fails to compile for an odd ``piece`` of 9 or more
    (neuronx-cc NCC_EBIR026), the 11 frames of a 480x832 VAE patch-parallel decode."""
    world, piece, slots = gathered.shape[:3]
    flat = gathered.transpose(1, 2).reshape(world * slots, piece, *gathered.shape[3:])
    return flat.index_select(0, index).transpose(0, 1)
