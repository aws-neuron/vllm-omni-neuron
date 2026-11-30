# SPDX-License-Identifier: Apache-2.0
"""HunyuanVideo-1.5 VAE with adaptive spatial tiling and cross-rank tile-parallel decode for Neuron.

``NeuronAutoencoderKLHunyuan.decode`` (called from the inherited ``forward``, or ``_decode_latents``
under Lite) distributes the spatial tiles across ranks; rank 0 assembles the frames.

The pipeline may set two optional hooks after construction:

* ``_record_seconds_hook`` — ``callable(seconds)`` recording decode wall time.
* ``_dump_hook`` — ``callable(latents)`` capturing the denoised latents for the accuracy harness.
"""

from __future__ import annotations

import logging
import os
import time

import torch
import torch.distributed as dist
import torch.nn as nn
from diffusers import AutoencoderKLHunyuanVideo15
from diffusers.models.autoencoders.autoencoder_kl_hunyuanvideo15 import HunyuanVideo15AttnBlock
from diffusers.models.autoencoders.vae import DecoderOutput
from vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor import (
    DistributedOperator,
    DistributedVaeMixin,
    GridSpec,
    TileTask,
)

from vllm_omni_neuron.diffusion.distributed.autoencoders.vae_executor import (
    NeuronDistributedVaeExecutor as _NeuronDistributedVaeExecutor,
)
from vllm_omni_neuron.diffusion.distributed.autoencoders.vae_executor import decoder_tile_geometry
from vllm_omni_neuron.diffusion.models.hunyuan_video_1_5.compile_utils import (
    await_on_host,
    compile_graph,
    compile_options,
)
from vllm_omni_neuron.lite_compat import is_lite_runtime

logger = logging.getLogger(__name__)


# Per-tile latent-voxel cap (latent_tile**2 * latent_frames). It bounds each tile's decode memory, which
# shares HBM with the resident DiT shard.
_VAE_TILE_VOXEL_BUDGET = 4 * 4 * 61

# Latent volume (latent_height * latent_width * latent_frames) above which the tile steps down one
# more rung, so a larger video decodes in smaller tiles.
_VAE_DECODE_VOLUME_CAP = 150_000

# Supported (latent tile, overlap) ladder, largest-first. tile * overlap must be a whole latent cell
# for the stride/blend geometry, and positive: with a 0-pixel blend the shared blend slices
# ``[..., -0:, :]`` (the whole tile) against ``arange(0) / 0`` weights, a shape mismatch (eager or
# compiled) on any multi-tile grid.
_VAE_TILE_LADDER = ((5, 0.2), (4, 0.25), (2, 0.5))

# Ceiling latent tile and its overlap; select_vae_tile_config picks the effective tile.
_VAE_TILE_LATENT, _VAE_TILE_OVERLAP = _VAE_TILE_LADDER[0]


def select_vae_tile_config(
    latent_frames: int,
    max_latent_tile: int = _VAE_TILE_LATENT,
    latent_height: int | None = None,
    latent_width: int | None = None,
) -> tuple[int, float]:
    """Return ``(latent_tile, overlap_factor)`` for a tile-parallel decode ``latent_frames`` deep.

    Picks the largest ladder tile within the voxel budget that does not exceed ``max_latent_tile``.
    When both ``latent_height`` and ``latent_width`` are given, steps down one more ladder entry if
    the latent volume exceeds the decode volume cap.

    Args:
        latent_frames: Latent temporal depth.
        max_latent_tile: Upper bound on the chosen tile.
        latent_height: Latent height; with ``latent_width``, enables the volume-cap step-down.
        latent_width: Latent width; with ``latent_height``, enables the volume-cap step-down.

    Returns:
        ``(latent_tile, overlap_factor)``.

    Raises:
        ValueError: no ladder tile fits the voxel budget at this depth (``latent_frames`` above
            ``_VAE_TILE_VOXEL_BUDGET / 4`` = 244), or ``max_latent_tile`` is
            below the smallest rung.
    """
    # The device decode and the accuracy test's CPU reference both tile through here: tiling is not
    # reconstruction-invariant across tile sizes, so different tiles would mask the device error.
    latent_tile, overlap = next(
        (
            (n, o)
            for n, o in _VAE_TILE_LADDER
            if n <= max_latent_tile and n * n * latent_frames <= _VAE_TILE_VOXEL_BUDGET
        ),
        (None, None),
    )
    if latent_tile is None:
        raise ValueError(
            f"no VAE tile in {_VAE_TILE_LADDER} fits {latent_frames} latent frames within the "
            "per-tile budget of "
            f"{_VAE_TILE_VOXEL_BUDGET} latent voxels (configured tile {max_latent_tile})"
        )

    if (
        latent_height
        and latent_width
        and latent_height * latent_width * latent_frames > _VAE_DECODE_VOLUME_CAP
    ):
        step_idx = next((i for i, (n, _) in enumerate(_VAE_TILE_LADDER) if n == latent_tile), 0)
        if step_idx + 1 < len(_VAE_TILE_LADDER):
            latent_tile, overlap = _VAE_TILE_LADDER[step_idx + 1]

    return latent_tile, overlap


class NeuronHunyuanVideo15AttnBlock(HunyuanVideo15AttnBlock):
    """diffusers' VAE attention block with a vectorised causal mask."""

    @staticmethod
    def prepare_causal_attention_mask(
        n_frame: int, n_hw: int, dtype, device, batch_size: int = None
    ):
        """Return the frame-causal mask: token i attends to every token of frames <= frame(i)."""
        # Upstream builds it with a per-token Python loop, which torch.compile unrolls into one
        # slice-assignment op per token; frame indices give the identical mask in a handful of ops.
        frame = torch.arange(n_frame * n_hw, device=device) // n_hw
        mask = torch.zeros((n_frame * n_hw, n_frame * n_hw), dtype=dtype, device=device)
        mask = mask.masked_fill(frame[None, :] > frame[:, None], float("-inf"))
        if batch_size is not None:
            mask = mask.unsqueeze(0).expand(batch_size, -1, -1)
        return mask


def _vae_compiler_args() -> tuple[str, ...]:
    """Return the neuronx-cc flags every Hunyuan VAE graph compiles with.

    No VAE graph is flagless: see the first-compile-flags note in ``vllm_omni_neuron.diffusion.models.hunyuan_video_1_5.compile_utils``.
    """
    # The instruction limit is for the one-graph decoder, which exceeds the default (no regional stage
    # needs it); the page size matches the runtime's. -O1 and --hierarchy-splitter=false make the
    # one-graph decoder inaccurate, and --model-type=unet-inference does not compile it.
    page_size = os.environ.get("NEURON_SCRATCHPAD_PAGE_SIZE") or "2048"
    return (
        "--auto-cast=none",
        "--internal-max-instruction-limit=15000000",
        f"--hbm-scratchpad-page-size={page_size}",
    )


class _DecoderStem(nn.Module):
    """``conv_in`` plus its channel-repeat residual: the decoder's input stage, before the mid block."""

    def __init__(self, decoder):
        super().__init__()
        self.decoder = decoder

    def forward(self, x):
        d = self.decoder
        return d.conv_in(x) + x.repeat_interleave(repeats=d.repeat, dim=1)


class _DecoderHead(nn.Module):
    """The decoder's output norm, activation and ``conv_out``."""

    def __init__(self, decoder):
        super().__init__()
        self.decoder = decoder

    def forward(self, x):
        d = self.decoder
        return d.conv_out(d.conv_act(d.norm_out(x)))


class RegionalDecoder(nn.Module):
    """``HunyuanVideo15Decoder3D.forward`` as a chain of separately compiled stages.

    Args:
        decoder: The diffusers decoder whose modules form the stages.
        compile_stage: ``callable(module)`` returning the compiled stage.
    """

    def __init__(self, decoder, compile_stage):
        super().__init__()
        self.decoder = decoder
        # Stages: stem, mid block, each up-block resnet and upsampler, head. At 480p/121 frames the
        # one-graph decoder (or its full-resolution up block) does not fit a core's HBM, and the stem
        # and mid block must compile as separate stages.
        stages = [_DecoderStem(decoder), decoder.mid_block]
        # Each up block as its resnets then its upsampler (HunyuanVideo15UpBlock3D.forward's order).
        for block in decoder.up_blocks:
            stages += [*block.resnets, *(block.upsamplers or ())]
        stages += [_DecoderHead(decoder)]
        # The 15 up-block resnets share one code object (the 4 upsamplers another). One decode geometry
        # (tile shape x latent frames) gives each code object at most 5 cache entries, within Dynamo's
        # default recompile limit of 8; decoding several geometries in one process relies on the higher
        # limit the DiT sets.
        # A plain list: the stages wrap modules the decoder already owns.
        self._stages = [compile_stage(module) for module in stages]

    def forward(self, x):
        for stage in self._stages:
            x = stage(x)
            if x.device.type != "cpu":
                # Wait per stage: one tile alone is 22 stage launches, beyond Lite's 8-deep launch
                # queue (see await_on_host).
                await_on_host(x)
        return x


# A subclass, so ``vae_executor.py`` stays unchanged: its source lines key the compile cache of the VAE
# graphs it traces for the other pipelines.
class NeuronDistributedVaeExecutor(_NeuronDistributedVaeExecutor):
    """``vae_executor.py``'s Lite VAE executor with ``hunyuan_vae_*`` device graphs that carry the
    decoder's flags."""

    def _compile_device_graph(self, name, key, fn):
        """Return the cached fixed-shape payload graph ``hunyuan_vae_{name}`` for ``key``, compiling
        ``fn`` with :func:`_vae_compiler_args` on first use."""
        graphs = self.__dict__.setdefault("_device_graphs", {})
        graph = graphs.get((name, key))
        if graph is None:
            graph = compile_graph(fn, f"hunyuan_vae_{name}", compiler_args=_vae_compiler_args())
            graphs[(name, key)] = graph
        return graph

    def _get_compiled_device_gather(self):
        """Return the compiled device all-gather over the VAE group, named ``hunyuan_vae_gather``."""
        # Copied, not inherited: the base method compiles its own flagless gather graph (see
        # _vae_compiler_args). The base's replica-group registration is dropped: the VAE group is
        # the whole world (upstream's get_world_group().device_group), whose replica groups Lite derives by
        # itself (mesh_registry.get_all_replica_groups; its new_group hook also records it).
        compiled_gather = getattr(self, "_compiled_device_gather", None)
        if compiled_gather is not None:
            return compiled_gather
        import torch.distributed._functional_collectives as funcol

        group, world_size = self.group, self.world_size

        def device_gather(tensor):
            gathered = funcol.all_gather_tensor(tensor, gather_dim=0, group=group)
            return gathered.reshape(world_size, *tensor.shape)

        self._compiled_device_gather = self._compile_device_graph("gather", (), device_gather)
        return self._compiled_device_gather

    def _pack_local_tiles(self, local_results, global_padding_shape, grid_spec, device, dtype):
        """The base pack, except that under Lite a rank with no tiles sends an uninitialised payload."""
        # Its meta rows are all -1, so the merge skips its slots; the base's torch.zeros would fill through
        # Lite's CPU fallback. Only geometries with fewer tiles than ranks reach it.
        if local_results or not is_lite_runtime() or torch.device(device).type == "cpu":
            return super()._pack_local_tiles(
                local_results, global_padding_shape, grid_spec, device, dtype
            )
        meta_tensor = torch.full(
            (global_padding_shape[0], len(grid_spec.split_dims) + 1),
            -1,
            device="cpu",
            dtype=torch.int64,
        )
        payload = torch.empty(tuple(global_padding_shape), device=device, dtype=dtype)
        return payload, meta_tensor


class NeuronAutoencoderKLHunyuan(AutoencoderKLHunyuanVideo15, DistributedVaeMixin):
    """Diffusers ``AutoencoderKLHunyuanVideo15`` with adaptive spatial tiling and cross-rank
    tile-parallel decode.

    Supplies ``decode`` and the ``tile_split`` / ``tile_exec`` / ``tile_merge`` operators that
    :class:`NeuronDistributedVaeExecutor` runs. Reads the optional hooks documented at module level.
    """

    # ------------------------------------------------------------------
    def configure_tiling(self) -> None:
        """Enable spatial tiling with ``_VAE_TILE_LATENT`` as the tile ceiling; the tile-parallel decode
        picks the actual tile per call with ``select_vae_tile_config``."""
        n, overlap = _VAE_TILE_LATENT, _VAE_TILE_OVERLAP
        spatial = self.spatial_compression_ratio
        self.enable_tiling(
            tile_sample_min_height=n * spatial,
            tile_sample_min_width=n * spatial,
            tile_latent_min_height=n,
            tile_latent_min_width=n,
            tile_overlap_factor=overlap,
        )

    # ------------------------------------------------------------------
    def compile_decoder(self, mode: str = "on") -> None:
        """``torch.compile`` the decoder in place; a no-op once compiled.

        Under Lite the first tile-parallel decode calls it with ``"regional_fullgraph"`` if it has
        not run.

        Args:
            mode: ``"on"`` (one graph) or ``"regional"`` (:class:`RegionalDecoder`), optionally with a
                ``"_fullgraph"`` suffix.

        Raises:
            ValueError: under Lite, any mode but ``"regional_fullgraph"``.
        """
        if getattr(self, "_decoder_compiled", False):
            return  # already wrapped; wrapping a RegionalDecoder again would break it
        fullgraph = mode.endswith("fullgraph")
        if is_lite_runtime() and not (mode.startswith("regional") and fullgraph):
            # The one-graph decoder does not fit HBM at 480p/121 frames (see RegionalDecoder), and a
            # graph break would run its ops eagerly (Lite's CPU fallback).
            raise ValueError(
                f"VAE compile mode {mode!r} is not supported under the Lite runtime; use "
                "'regional_fullgraph'"
            )
        import numpy as np

        for module in self.decoder.modules():
            if type(module) is HunyuanVideo15AttnBlock:
                module.__class__ = NeuronHunyuanVideo15AttnBlock
            # diffusers stores e.g. HunyuanVideo15Upsample.add_temporal_upsample as a numpy bool (an
            # np.log2 comparison); Dynamo treats branching on it as data-dependent, which fullgraph
            # does not allow. Python scalars branch identically.
            for attr, value in list(vars(module).items()):
                if isinstance(value, (np.generic, np.ndarray)) and np.ndim(value) == 0:
                    setattr(module, attr, value.item())

        # One model_name for every stage, so identical stages (same class, same shapes) share one graph:
        # Dynamo reuses a cached graph only under an equal backend, and torch.compile's backend wrapper
        # compares its options by value, so a per-stage name would compile each stage separately.
        options = compile_options("hunyuan_vae", _vae_compiler_args())

        def compile_module(module):
            return compile_graph(module, "hunyuan_vae", fullgraph=fullgraph, options=options)

        if mode.startswith("regional"):
            self.decoder = RegionalDecoder(self.decoder, compile_module)
        else:
            self.decoder = compile_module(self.decoder)
        # Only once the wrap succeeded, so a failed compile can be retried.
        self._decoder_compiled = True
        logger.info("VAE decoder compiled (mode=%s, fullgraph=%s)", mode, fullgraph)

    # ------------------------------------------------------------------
    def _should_tile_parallel_decode(self) -> bool:
        """Whether to distribute tiles across ranks: True only on a device with more than one rank."""
        # Re-assert tiling: vllm_omni's initialize_model assigns vae.use_tiling from the engine
        # config after construction, and tile_split needs the tile_latent_min_height that
        # configure_tiling passes to enable_tiling.
        if not getattr(self, "use_tiling", False):
            self.configure_tiling()
        return (
            self.device.type != "cpu"
            and dist.is_available()
            and dist.is_initialized()
            and dist.get_world_size() > 1
        )

    # ------------------------------------------------------------------
    def init_distributed(self) -> None:
        """Bind the tile-parallel executor. Call before ``set_parallel_size``."""
        self.distributed_executor = NeuronDistributedVaeExecutor()

    def set_parallel_size(self, pp_size: int, mode: str = "tile") -> None:
        """Distribute tiles across every VAE rank; ``pp_size`` is ignored."""
        # vllm_omni passes vae_patch_parallel_size, and a degree below the group size would leave the
        # high ranks without a task bucket.
        super().set_parallel_size(self.distributed_executor.world_size, mode=mode)

    # ------------------------------------------------------------------
    def tile_split(self, z: torch.Tensor):
        """Split latent ``z`` into one ``TileTask`` per spatial grid cell.

        Returns:
            ``(tasks, grid_spec)`` for the shared executor to distribute and later reassemble.
        """
        _b, _c, latent_frames, height, width = z.shape
        spatial = self.spatial_compression_ratio
        latent_tile, overlap = select_vae_tile_config(
            latent_frames,
            int(self.tile_latent_min_height),
            latent_height=height,
            latent_width=width,
        )
        stride = max(1, int(latent_tile * (1 - overlap)))
        tile_h, tile_w = min(latent_tile, height), min(latent_tile, width)
        stride_h, stride_w = min(stride, tile_h), min(stride, tile_w)

        # One full (tile_h, tile_w) shape for every tile: an edge window shifts inward
        # and the merge crops its leading overlap. Zero padding changes the output (the convs read
        # it), and the compiler does not support narrow edge tiles at 480p.
        row_geometry = decoder_tile_geometry(height, tile_h, stride_h)
        col_geometry = decoder_tile_geometry(width, tile_w, stride_w)

        # Tasks carry (z, row_start, col_start, tile_h, tile_w); tile_exec cuts only this rank's tiles.
        tasks = []
        for row, (_, row_start, _, _) in enumerate(row_geometry):
            for col, (_, col_start, _, _) in enumerate(col_geometry):
                cut = (z, row_start, col_start, tile_h, tile_w)
                tasks.append(TileTask(len(tasks), (row, col), cut, workload=tile_h * tile_w))
        grid_spec = GridSpec(
            split_dims=(3, 4),
            grid_shape=(len(row_geometry), len(col_geometry)),
            tile_spec={
                "want_h": height * spatial,
                "want_w": width * spatial,
                "stride_h": stride_h * spatial,
                "stride_w": stride_w * spatial,
                "blend_h": (tile_h - stride_h) * spatial,
                "blend_w": (tile_w - stride_w) * spatial,
                "crop_tops": tuple(crop * spatial for _, _, crop, _ in row_geometry),
                "crop_lefts": tuple(crop * spatial for _, _, crop, _ in col_geometry),
            },
            output_dtype=self.dtype,
        )
        return tasks, grid_spec

    def tile_exec(self, task) -> torch.Tensor:
        """Decode one full-size latent tile to RGB, leaving it on the device; ``tile_merge`` crops
        the boundaries."""
        return self.decoder(self._cut_tile(*task.tensor))

    def _cut_tile(
        self, z, row_start: int, col_start: int, tile_h: int, tile_w: int
    ) -> torch.Tensor:
        """Return the ``(tile_h, tile_w)`` tile of ``z`` at ``(row_start, col_start)``, contiguous."""
        if z.device.type == "cpu":
            return z[
                ..., row_start : row_start + tile_h, col_start : col_start + tile_w
            ].contiguous()
        # index_select over host-built indices: under Lite a strided view can be neither copied
        # eagerly nor passed to a graph, and an in-graph slice would bake row_start/col_start in
        # (one graph per tile position).
        rows = torch.arange(row_start, row_start + tile_h).to(z.device)
        cols = torch.arange(col_start, col_start + tile_w).to(z.device)
        if not is_lite_runtime():
            return torch.index_select(torch.index_select(z, 3, rows), 4, cols)

        def cut(latent, row_index, col_index):
            return torch.index_select(torch.index_select(latent, 3, row_index), 4, col_index)

        key = (tuple(z.shape), z.dtype, tile_h, tile_w)
        return self.distributed_executor._compile_device_graph("tile_cut", key, cut)(z, rows, cols)

    def tile_merge(
        self,
        local_tile_tensor: torch.Tensor,
        meta_gather,
        grid_spec: GridSpec,
        tid_coord_map: dict,
    ) -> torch.Tensor | None:
        """Gather the decoded tiles and blend them on device as diffusers' ``tiled_decode`` does,
        without a clamp. Collective: every rank must call it.

        Returns:
            The frames on rank 0, else None.
        """
        tile_spec = grid_spec.tile_spec
        return self.distributed_executor.gather_and_blend_tiles(
            local_tile_tensor,
            meta_gather,
            grid_spec,
            tid_coord_map,
            full_height=tile_spec["want_h"],
            full_width=tile_spec["want_w"],
            stride_height=tile_spec["stride_h"],
            stride_width=tile_spec["stride_w"],
            blend_height=tile_spec["blend_h"],
            blend_width=tile_spec["blend_w"],
            clamp=False,
            crop_tops=tile_spec["crop_tops"],
            crop_lefts=tile_spec["crop_lefts"],
        )

    # ------------------------------------------------------------------
    def _ensure_lite_compiled(self) -> None:
        """Under Lite, compile the decoder before the first device decode unless
        :meth:`compile_decoder` already ran."""
        # An eager device decode would run op by op through Lite's CPU fallback.
        if (
            is_lite_runtime()
            and self.device.type != "cpu"
            and not getattr(self, "_decoder_compiled", False)
        ):
            # Regional (see RegionalDecoder), fullgraph so a graph break fails at trace time.
            self.compile_decoder("regional_fullgraph")

    # ------------------------------------------------------------------
    def _tile_parallel_decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode by distributing spatial tiles across ranks via the shared executor.

        Args:
            z: Latent tensor ``[B, C, latent_frames, latent_height, latent_width]``.

        Returns:
            Assembled frames ``[B, 3, T, H, W]`` on rank 0; an empty tensor on other ranks.
        """
        self._ensure_lite_compiled()
        return self.distributed_executor.execute(
            z,
            DistributedOperator(split=self.tile_split, exec=self.tile_exec, merge=self.tile_merge),
            broadcast_result=False,
        )

    # ------------------------------------------------------------------
    def _empty_decode_like(self, z: torch.Tensor):
        """Return an uninitialised, correctly shaped ``DecoderOutput`` for a rank without frames."""
        # Shape-correct because the engine's output plumbing is shape-aware; torch.empty because an
        # eager device fill is a CPU fallback under Lite.
        batch, _, latent_frames, latent_height, latent_width = z.shape
        out_t = (latent_frames - 1) * self.temporal_compression_ratio + 1
        out_h = latent_height * self.spatial_compression_ratio
        out_w = latent_width * self.spatial_compression_ratio
        frames = torch.empty((batch, 3, out_t, out_h, out_w), dtype=self.dtype, device=z.device)
        return DecoderOutput(sample=frames)

    # ------------------------------------------------------------------
    def decode(self, z, *args, return_dict: bool = True, **kwargs):
        """Decode latents to frames, tile-parallel across ranks on a multi-rank device.

        Every rank must call this on the tile-parallel path; non-zero ranks get placeholder frames of
        the right shape.

        Args:
            z: Latent tensor, already divided by the scaling factor by the caller.
            return_dict: As the base decode: a ``DecoderOutput`` when True, else ``(frames,)``.

        Returns:
            A ``DecoderOutput`` or a one-tuple of frames.
        """
        dump_hook = getattr(self, "_dump_hook", None)
        if dump_hook is not None:
            # Dump z as the caller passed it (the denoised latents in the VAE dtype, divided by the
            # scaling factor), before the device move below.
            dump_hook(z)

        # Materialise the latent before the timer starts, so device work still queued behind it (a Lite
        # launch returns before the device runs it) is not charged to decode.
        if isinstance(z, torch.Tensor):
            await_on_host(z)

        start = time.perf_counter()
        if isinstance(z, torch.Tensor) and z.device != self.device:
            if z.device.type == "cpu":
                # Cast on the host, then a same-dtype copy: Lite cannot cast while copying.
                z = z.to(self.dtype).to(self.device)
            else:
                # Off Lite only: Lite does not support a dtype-changing device copy; the Lite pipeline
                # passes latents already on this device and in this dtype (_lite_vae_input).
                z = z.to(device=self.device, dtype=self.dtype)

        # Every rank must join the tile-parallel all_gather, so this path takes precedence over the
        # base decode (after an early single-rank return the other ranks would wait in the collective).
        if self._should_tile_parallel_decode():
            out = self._tile_parallel_decode(z)
            self._record_decode_seconds(start, z, "tile_parallel")
            decoded = DecoderOutput(sample=out) if out.numel() else self._empty_decode_like(z)
            return decoded if return_dict else (decoded.sample,)

        if is_lite_runtime() and self.device.type != "cpu":
            # diffusers' single-rank decode slices ragged edge tiles (strided views, which Lite rejects)
            # and blends with eager in-place writes (Lite's CPU fallback); only the tile-parallel
            # executor path runs compiled.
            raise NotImplementedError(
                "the Hunyuan VAE decodes on device only through the tile-parallel path (world > 1)"
            )
        out = super().decode(z, *args, return_dict=return_dict, **kwargs)
        self._record_decode_seconds(start, z, None)
        return out

    # ------------------------------------------------------------------
    def _record_decode_seconds(self, t0: float, z: torch.Tensor, mode: str | None) -> None:
        """Record decode wall time via the injected hook (if any) and log it.

        Args:
            t0: ``time.perf_counter()`` value from the start of decode.
            z: The decoded latent, logged for shape context.
            mode: Decode mode label for the log line, or None to omit it.
        """
        elapsed = time.perf_counter() - t0
        hook = getattr(self, "_record_seconds_hook", None)
        if hook is not None:
            hook(elapsed)
        mode_suffix = f" mode={mode}" if mode else ""
        logger.info(
            "VAE_DECODE_TIMING device=%s latent=%s elapsed=%.1fs%s",
            self.device,
            tuple(z.shape),
            elapsed,
            mode_suffix,
        )
