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
import secrets
import time
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from diffusers import AutoencoderKLHunyuanVideo15
from diffusers.models.autoencoders.autoencoder_kl_hunyuanvideo15 import (
    HunyuanVideo15AttnBlock,
    HunyuanVideo15ResnetBlock,
    HunyuanVideo15RMS_norm,
)
from diffusers.models.autoencoders.vae import DecoderOutput
from vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor import (
    DistributedOperator,
    DistributedVaeMixin,
    GridSpec,
    TileTask,
)

from vllm_omni_neuron import envs
from vllm_omni_neuron.diffusion import ipc_compat
from vllm_omni_neuron.diffusion.device import can_run_kernel
from vllm_omni_neuron.diffusion.distributed.autoencoders.vae_executor import (
    NeuronDistributedVaeExecutor as _NeuronDistributedVaeExecutor,
)
from vllm_omni_neuron.diffusion.distributed.autoencoders.vae_executor import decoder_tile_geometry
from vllm_omni_neuron.diffusion.models.hunyuan_video_1_5.compile_utils import (
    await_on_host,
    compile_graph,
    compile_options,
)
from vllm_omni_neuron.kernels.hunyuan_video_1_5.nkilib.experimental.hunyuan_1_5.hunyuan_1_5_vae_channel_norm import (
    channel_rms_norm_silu,
)
from vllm_omni_neuron.kernels.kernel_choice import device_reason, record_kernel_choice
from vllm_omni_neuron.lite_compat import (
    get_platform_family,
    is_lite_runtime,
    wrap_nki_kernel,
)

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

# Each tile decode has a large fixed cost, so on Trn2 a latent up to 480p's area (30x53 = 1590
# cells; 720p's is 45x80 = 3600) and 121 frames (31 latent frames) decodes fastest in 7x7 tiles. On
# Trn3 a 7x7 tile does not compile at that depth. Tune in the full pipeline: the standalone decode
# fits larger tiles than fit beside the DiT.
_VAE_SMALL_LATENT_TILE = 7
_VAE_SMALL_LATENT_MAX_AREA = 2_000
_VAE_SMALL_LATENT_MAX_FRAMES = 31

# Ceiling latent tile and its overlap; _select_vae_tile_config picks the effective tile.
_VAE_TILE_LATENT, _VAE_TILE_OVERLAP = _VAE_SMALL_LATENT_TILE, 1.0 / _VAE_SMALL_LATENT_TILE


def _detected_platform_family() -> str:
    """Return this host's Neuron platform family (e.g. ``"trn2"``), or ``""`` if it cannot be
    detected (e.g. on a CPU host or for an unknown target)."""
    try:
        return get_platform_family()
    except (ImportError, RuntimeError):
        return ""


def _select_vae_tile_config(
    latent_frames: int,
    max_latent_tile: int = _VAE_TILE_LATENT,
    *,
    latent_height: int,
    latent_width: int,
) -> tuple[int, float]:
    """Return the square spatial tile size and overlap for a tile-parallel decode of a latent.

    Adjacent tiles overlap by one latent cell. On Trn2, a small latent such as 480p up to 121 frames
    takes 7x7 tiles. Otherwise, including where the platform cannot be detected, the tile is the
    largest of 5, 4 and 2 that fits the per-tile memory budget at this depth, one size smaller for a
    large video such as 720p 241 frames. The tile never exceeds ``max_latent_tile``.

    Args:
        latent_frames: Latent temporal depth, in latent frames.
        max_latent_tile: Largest allowed tile side, in latent cells.
        latent_height: Latent height, in latent cells.
        latent_width: Latent width, in latent cells.

    Returns:
        ``(latent_tile, overlap_factor)``: the tile side in latent cells, and the fraction of it
        shared with the next tile.

    Raises:
        ValueError: ``latent_frames`` is more than 244, or ``max_latent_tile`` is below 2.
    """
    # The device decode and the accuracy test's CPU reference both tile through here: tiling is not
    # reconstruction-invariant across tile sizes, so different tiles would mask the device error.
    if (
        max_latent_tile >= _VAE_SMALL_LATENT_TILE
        and latent_height * latent_width <= _VAE_SMALL_LATENT_MAX_AREA
        and latent_frames <= _VAE_SMALL_LATENT_MAX_FRAMES
        # 7x7 does not compile on Trn3; any other or undetected platform takes the tiles that work
        # on both.
        and _detected_platform_family() == "trn2"
    ):
        return _VAE_SMALL_LATENT_TILE, 1.0 / _VAE_SMALL_LATENT_TILE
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

    if latent_height * latent_width * latent_frames > _VAE_DECODE_VOLUME_CAP:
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


# Built once at import: a launcher built inside a compiled forward does not survive the precompile
# cache. The kernel launches at LNC 2 only. At another LNC (set explicitly, or defaulted to 1 by
# newer vLLM Neuron) the module must still import, so the launcher then raises when called, as the
# HunyuanVideo-1.5 transformer's do.
try:
    _channel_rms_norm_silu_launch = wrap_nki_kernel(channel_rms_norm_silu, supported_lnc=(2,))
except ValueError as error:
    _lnc_error = str(error)

    def _channel_rms_norm_silu_launch(*args, **kwargs):
        raise ValueError(f"The HunyuanVideo-1.5 VAE runs at LNC 2: {_lnc_error}")


def _use_channel_norm_kernel(norm: HunyuanVideo15RMS_norm, x: torch.Tensor) -> bool:
    """Return whether ``silu(norm(x))`` runs the NKI kernel, recording the decision.

    Raises:
        NkiKernelRequiredError: the torch fallback is chosen while
            ``VLLM_OMNI_NEURON_REQUIRE_NKI_KERNELS`` is set.
    """
    channels = x.shape[1]
    if not can_run_kernel(x):
        return record_kernel_choice("hunyuan_vae_channel_norm", False, device_reason(x))
    if not norm.channel_first or not (isinstance(norm.bias, float) and norm.bias == 0.0):
        return record_kernel_choice(
            "hunyuan_vae_channel_norm", False, "not a channel-first norm without bias"
        )
    if x.shape[0] != 1 or (channels > 128 and channels % 128):
        return record_kernel_choice(
            "hunyuan_vae_channel_norm",
            False,
            "batch is not 1, or more than 128 channels and not a multiple of 128",
        )
    return record_kernel_choice("hunyuan_vae_channel_norm", True, "eligible")


def channel_norm_silu(norm: HunyuanVideo15RMS_norm, x: torch.Tensor) -> torch.Tensor:
    """Return ``silu(norm(x))``, through the NKI kernel if eligible.

    The kernel rounds to ``x``'s dtype once, the torch path after each op, so the two differ in the
    last bits.

    Args:
        norm: The RMS norm to apply.
        x: Activations ``[B, C, T, H, W]``.

    Returns:
        ``silu(norm(x))``, with the shape and dtype of ``x``.
    """
    if not _use_channel_norm_kernel(norm, x):
        return F.silu(norm(x))
    channels = x.shape[1]
    out = _channel_rms_norm_silu_launch(x.reshape(channels, -1), norm.gamma.reshape(channels, 1))
    return out.reshape(x.shape)


class NeuronHunyuanVideo15ResnetBlock(HunyuanVideo15ResnetBlock):
    """diffusers' resnet block with each RMS norm + SiLU pair run by :func:`channel_norm_silu`.

    On CPU, or with an activation other than SiLU, it runs diffusers' forward unchanged.
    """

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.device.type == "cpu" or not isinstance(self.nonlinearity, nn.SiLU):
            return super().forward(hidden_states)
        residual = hidden_states
        hidden_states = self.conv1(channel_norm_silu(self.norm1, hidden_states))
        hidden_states = self.conv2(channel_norm_silu(self.norm2, hidden_states))
        if self.conv_shortcut is not None:
            residual = self.conv_shortcut(residual)
        return hidden_states + residual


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


# Name prefix of the tile gather files in ipc_compat.SHM_DIR (see ipc_compat.segment_name).
_GATHER_FILE_PREFIX = "hunyuan_vae_tiles_"


def _host_threads() -> int:
    """Return the number of host threads rank 0 uses to read the gather files and blend."""
    # More than rank 0's share of the cores: the other ranks are idle until it finishes.
    return min(16, len(os.sched_getaffinity(0)))


def _unlink_quietly(path: str) -> None:
    """Remove ``path``, ignoring any ``OSError`` (e.g. it is already gone)."""
    try:
        os.unlink(path)
    except OSError:
        pass


def _crossfade_overlap(
    previous: torch.Tensor, tile: torch.Tensor, overlap: int, dim: int
) -> torch.Tensor:
    """Crossfade the overlap between two adjacent decoded tiles into ``tile``, in place.

    Across the overlap, the weight of ``previous`` falls linearly from 1 towards 0 and that of
    ``tile`` rises from 0 towards 1. Matches diffusers' ``blend_v`` / ``blend_h`` bit for bit.

    Args:
        previous: The neighbouring tile: the one above for ``dim=-2``, to the left for ``dim=-1``.
        tile: The tile to blend into; its leading ``overlap`` along ``dim`` is modified in place.
        overlap: Length of the overlap along ``dim`` (pixels, for decoded tiles), clipped to both
            tiles' sizes; 0 leaves ``tile`` unchanged.
        dim: ``-2`` to blend along height, ``-1`` along width.

    Returns:
        ``tile``.
    """
    overlap = min(previous.shape[dim], tile.shape[dim], overlap)
    if overlap <= 0:
        return tile
    # (1 - y/overlap, y/overlap), y < overlap: the fp32 weights diffusers' scalar loop uses.
    shape = [1] * tile.ndim
    shape[dim] = overlap
    ramp = (torch.arange(overlap, dtype=torch.float64) / overlap).view(shape)
    previous_weight, tile_weight = (1 - ramp).float(), ramp.float()
    previous_tail = previous.narrow(dim, previous.shape[dim] - overlap, overlap)
    tile_head = tile.narrow(dim, 0, overlap)
    # Each product is rounded to the tile dtype before the add, as diffusers' reduced-precision
    # scalar multiply does; that rounding order keeps the result bit-identical.
    blended = (previous_tail.float() * previous_weight).to(tile.dtype) + (
        tile_head.float() * tile_weight
    ).to(tile.dtype)
    tile_head.copy_(blended)
    return tile


def merge_tiles_on_host(
    tiles: dict[tuple[int, int], torch.Tensor], grid_shape: tuple[int, int], tile_spec: dict
) -> torch.Tensor:
    """Stitch the decoded tiles of one decode into the full frames, on the host.

    Matches diffusers' ``tiled_decode`` (and the device blend), without its clamp.

    Args:
        tiles: ``(row, col) -> [B, 3, T, H, W]`` full-size decoded tile on the host, for every grid
            cell; blended in place.
        grid_shape: ``(rows, cols)`` of the tile grid.
        tile_spec: ``GridSpec.tile_spec`` from :meth:`NeuronAutoencoderKLHunyuan.tile_split`; its
            sizes are in pixels.

    Returns:
        The frames ``[B, 3, T, want_h, want_w]``.
    """
    rows, cols = grid_shape
    full_height, full_width = tile_spec["want_h"], tile_spec["want_w"]
    stride_height, stride_width = tile_spec["stride_h"], tile_spec["stride_w"]
    crop_tops, crop_lefts = tile_spec["crop_tops"], tile_spec["crop_lefts"]
    first = tiles[(0, 0)]
    tile_height, tile_width = first.shape[-2:]
    heights = [min(tile_height, full_height - row * stride_height) for row in range(rows)]
    widths = [min(tile_width, full_width - col * stride_width) for col in range(cols)]
    # Each tile keeps one stride of output, except the last row and column, which keep the rest.
    kept_heights = [stride_height] * (rows - 1) + [heights[-1]]
    kept_widths = [stride_width] * (cols - 1) + [widths[-1]]
    frames = torch.empty((*first.shape[:-2], full_height, full_width), dtype=first.dtype)
    blended = {}
    threads = torch.get_num_threads()
    torch.set_num_threads(max(threads, _host_threads()))
    try:
        top = 0
        for row in range(rows):
            left = 0
            for col in range(cols):
                crop_top, crop_left = crop_tops[row], crop_lefts[col]
                tile = tiles[(row, col)][
                    ...,
                    crop_top : crop_top + heights[row],
                    crop_left : crop_left + widths[col],
                ]
                if row > 0:
                    tile = _crossfade_overlap(
                        blended[(row - 1, col)], tile, tile_spec["blend_h"], dim=-2
                    )
                if col > 0:
                    tile = _crossfade_overlap(
                        blended[(row, col - 1)], tile, tile_spec["blend_w"], dim=-1
                    )
                blended[(row, col)] = tile
                frames[..., top : top + kept_heights[row], left : left + kept_widths[col]] = tile[
                    ..., : kept_heights[row], : kept_widths[col]
                ]
                left += kept_widths[col]
            top += kept_heights[row]
    finally:
        torch.set_num_threads(threads)
    return frames


# A subclass, so ``vae_executor.py`` stays unchanged: its source lines key the compile cache of the VAE
# graphs it traces for the other pipelines.
class NeuronDistributedVaeExecutor(_NeuronDistributedVaeExecutor):
    """``vae_executor.py``'s Lite VAE executor with ``hunyuan_vae_*`` device graphs that carry the
    decoder's flags, and a tile gather through host shared memory when every rank is on one host."""

    def __init__(self):
        super().__init__()
        self._host_gather_stem: str | None = None
        self._host_gather_count = 0
        self._local_tile_count = 0

    @property
    def local_tile_count(self) -> int:
        """The number of tiles this rank packed for the last decode."""
        return self._local_tile_count

    def _any_rank(self, flag: bool) -> bool:
        """Return, on every rank, whether ``flag`` is true on any rank. Collective, so it is also a
        barrier."""
        value = torch.tensor([int(flag)], dtype=torch.int32)
        dist.all_reduce(value, op=dist.ReduceOp.MAX, group=self._error_group)
        return bool(value.item())

    def _host_gather_file_stem(self) -> str:
        """Return the name stem of this executor's gather files, the same on every rank.

        Collective on the first call, on which rank 0 also removes gather files left by stopped
        processes.
        """
        if self._host_gather_stem is not None:
            return self._host_gather_stem
        # Every rank takes rank 0's token and PID, assuming the ranks share rank 0's /dev/shm (one
        # host; the text encoder also stages its checkpoint there for all of them). Where one does
        # not, rank 0 cannot find its file and that call gathers on device.
        info = torch.tensor([secrets.randbits(48), os.getpid()], dtype=torch.int64)
        dist.broadcast(info, group_src=0, group=self._error_group)
        token, rank0_pid = info.tolist()
        # Named after rank 0's process, so remove_stale_segments deletes the files once it stops.
        self._host_gather_stem = ipc_compat.segment_name(
            _GATHER_FILE_PREFIX, rank0_pid, f"{token:x}"
        )
        if self.rank == 0:
            # Rank 0 runs this alone, between collectives: an error must not stop it.
            try:
                removed = ipc_compat.remove_stale_segments((_GATHER_FILE_PREFIX,))
            except Exception as error:
                logger.warning("VAE tile gather could not remove stale /dev/shm files: %s", error)
            else:
                if removed:
                    logger.info("VAE tile gather removed %d stale /dev/shm files", len(removed))
        return self._host_gather_stem

    def gather_tiles_to_host(
        self,
        local_tile_tensor: torch.Tensor,
        tile_count: int,
        rank_tile_counts: list[int] | None = None,
    ) -> tuple[list[torch.Tensor | None] | None, bool]:
        """Gather every rank's tiles to rank 0's host through /dev/shm. Collective.

        Every rank returns ``(None, False)``, and the caller gathers on device, with a single rank,
        with ``VLLM_OMNI_NEURON_HY_VAE_HOST_GATHER=0`` on any rank, or with too little free /dev/shm
        or a failure on any rank. A failure falls back for that call only.

        Args:
            local_tile_tensor: This rank's packed tiles ``[slots, ...]`` on device, tiles first.
            tile_count: The number of this rank's tiles; the slots after them are padding.
            rank_tile_counts: On rank 0, every rank's ``tile_count``; None elsewhere.

        Returns:
            ``(stacks, True)`` on success, where on rank 0 ``stacks[rank]`` is that rank's tiles on
            the host as a ``[tile_count, ...]`` stack (None for a rank without tiles) and elsewhere
            ``stacks`` is None; or ``(None, False)`` on every rank.
        """
        if self.world_size == 1:
            return None, False
        run = self._host_gather_file_stem()
        nbytes = local_tile_tensor.numel() * local_tile_tensor.element_size()
        # Rank 0 holds every other rank's file at once before removing them; keep 2x headroom.
        free = ipc_compat.shm_free_bytes()
        # One collective decision, so a rank that turned the host path off cannot desync the others.
        if self._any_rank(
            not envs.VLLM_OMNI_NEURON_HY_VAE_HOST_GATHER
            or free is None
            or free < 2 * (self.world_size - 1) * nbytes
        ):
            return None, False
        # A fresh name per call: no call can meet a file an earlier one failed to remove.
        self._host_gather_count += 1
        base = os.path.join(ipc_compat.SHM_DIR, f"{run}_{self._host_gather_count}")
        own_file = f"{base}_{self.rank}"
        host_stack = None
        failed = created = False
        try:  # Any failure must still reach the collective below.
            # Padding slots are not sent; a rank without tiles sends nothing.
            if tile_count:
                # A compiled-graph output is contiguous; the copy waits for the graph to finish.
                host_stack = local_tile_tensor.cpu()[:tile_count]
            if self.rank != 0 and host_stack is not None:
                with open(own_file, "xb", opener=lambda p, f: os.open(p, f, 0o600)) as f:
                    created = True
                    f.write(host_stack.reshape(-1).view(torch.uint8).numpy())
        except Exception as error:
            logger.warning("VAE host tile gather write failed on rank %d: %s", self.rank, error)
            failed = True
        # Also the barrier: it returns only once every rank has written its file.
        if self._any_rank(failed):
            if created:
                _unlink_quietly(own_file)
            return None, False

        stacks = None
        if self.rank == 0:
            slot_shape = tuple(local_tile_tensor.shape[1:])
            slot_bytes = nbytes // local_tile_tensor.shape[0]

            def read(rank):
                # Read into private memory: the merge touches every byte, and a mapped file would
                # fault on each page.
                path = f"{base}_{rank}"
                count = rank_tile_counts[rank]
                try:
                    stack = torch.empty((count, *slot_shape), dtype=local_tile_tensor.dtype)
                    with open(path, "rb") as f:
                        read_bytes = f.readinto(stack.reshape(-1).view(torch.uint8).numpy())
                finally:
                    _unlink_quietly(path)
                if read_bytes != count * slot_bytes:
                    raise RuntimeError(
                        f"read {read_bytes} of {count * slot_bytes} bytes from {path}"
                    )
                return stack

            try:
                senders = [rank for rank in range(1, self.world_size) if rank_tile_counts[rank]]
                workers = max(1, min(_host_threads(), len(senders)))
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    received = dict(zip(senders, pool.map(read, senders)))
                stacks = [host_stack, *(received.get(r) for r in range(1, self.world_size))]
            except Exception as error:
                # E.g. a rank whose /dev/shm rank 0 does not share: its file is missing here.
                logger.warning("VAE host tile gather read failed on rank 0: %s", error)
        # The other ranks wait here for rank 0's reads, so a failed read falls back on every rank.
        if self._any_rank(self.rank == 0 and stacks is None):
            # Rank 0 may not have removed every file; each rank removes its own.
            if created:
                _unlink_quietly(own_file)
            return None, False
        return stacks, True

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
        """Pack this rank's tiles as the base does, and record their count for the host gather.

        Under Lite, a rank without tiles sends an uninitialised payload.
        """
        self._local_tile_count = len(local_results)
        # A rank without tiles: its meta rows are all -1, so the merge skips its slots; the base's
        # torch.zeros would fill through Lite's CPU fallback. Only geometries with fewer tiles than
        # ranks reach it.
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
        picks the actual tile per call with ``_select_vae_tile_config``."""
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

        Also swaps the decoder's attention and resnet blocks for this module's Neuron versions.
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
            elif type(module) is HunyuanVideo15ResnetBlock:
                module.__class__ = NeuronHunyuanVideo15ResnetBlock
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
        """Whether to distribute tiles across ranks: True with more than one rank."""
        # Re-assert tiling: vllm_omni's initialize_model assigns vae.use_tiling from the engine
        # config after construction, and tile_split needs the tile_latent_min_height that
        # configure_tiling passes to enable_tiling.
        if not getattr(self, "use_tiling", False):
            self.configure_tiling()
        return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1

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
        latent_tile, overlap = _select_vae_tile_config(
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
        """Gather the decoded tiles to rank 0 and blend them as diffusers' ``tiled_decode`` does.
        Collective: every rank must call it.

        The tiles go to rank 0's host through shared memory and are blended there; where that fails
        (e.g. ranks on different hosts), they are gathered and blended on device. The output is not
        clamped.

        Args:
            local_tile_tensor: This rank's packed decoded tiles on device.
            meta_gather: On rank 0, every rank's tile metadata (a negative tile id marks a padding
                slot); None elsewhere.
            grid_spec: The grid from :meth:`tile_split`.
            tid_coord_map: Tile id to ``(row, col)`` grid coordinate.

        Returns:
            The frames on rank 0, else None.
        """
        tile_spec = grid_spec.tile_spec
        executor = self.distributed_executor
        rank_tile_counts = None
        if meta_gather is not None:  # rank 0; a negative tile id marks a padding slot
            rank_tile_counts = [int((meta[:, 0] >= 0).sum()) for meta in meta_gather]
        stacks, gathered = executor.gather_tiles_to_host(
            local_tile_tensor, executor.local_tile_count, rank_tile_counts
        )
        if gathered:
            if executor.rank != 0:
                return None
            coord_index = executor._build_coord_index(meta_gather, grid_spec, tid_coord_map)
            tiles = {coord: stacks[rank][slot] for coord, (rank, slot) in coord_index.items()}
            return merge_tiles_on_host(tiles, grid_spec.grid_shape, tile_spec)
        return executor.gather_and_blend_tiles(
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
