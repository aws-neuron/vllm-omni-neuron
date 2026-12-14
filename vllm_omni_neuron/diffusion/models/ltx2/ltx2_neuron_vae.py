# SPDX-License-Identifier: Apache-2.0
"""Decode the LTX-2 video latent on Neuron in spatial tiles on the decode ranks. Encode
the image of image-to-video on Neuron in spatial windows on all ranks.

The tiled decode works as follows:

- Each decode rank holds the video VAE decoder (``ltx2_video_vae.LTX2VideoDecoder``) on
  its own core, compiled one time.
- The decode cuts the latent into equal spatial tiles. Each tile has all the latent
  frames, so the time convolutions stay exact. All tiles have one shape, so one NEFF
  decodes all.
- Decode rank ``i`` decodes tile ``i`` (with tile rounds, also ``i + ranks`` and so on).
  The skip ranks decode no tile and hold no decoder. The audio rank also decodes no tile
  if the tile size and the number of rounds stay the same without it. Rank 0 blends the
  tile overlaps with linear weights.

The tile transfer and the blend:

- Each decode rank copies its tiles from the device into its own POSIX shared-memory
  segments. It sends only a status to rank 0 on the host process group. Rank 0 maps the
  segments and reads the tiles there. A rank sends its tiles on the host process group
  (gloo) when ``/dev/shm`` has no room for its tiles and for two outputs, or when it does
  not share ``/dev/shm`` with rank 0.
- Rank 0 can blend the tiles and convert the video to uint8 in one pass, band by band
  (``video_transport_output``). It does this only when the next step is the uint8
  conversion of the output transport. The values are the same as the values
  of the fp32 blend and the upstream conversion.

The first request also compiles the decoder. On a Neuron device, the Neuron decode is the
default. For the host decode, set ``model_config["video_decoder"]`` to ``"host"``
(``--video-decoder host`` in ``examples/ltx2/run.py``).

Example::

    install_neuron_tiled_video_decode(pipe.vae, "/ckpt/ltx-2.3-22b-dev.safetensors",
                                      torch.bfloat16, torch.device("neuron:0"))
"""

from __future__ import annotations

import atexit
import contextlib
import errno
import functools
import logging
import math
import os
import queue
import re
import secrets
import threading
import time
import traceback
import weakref
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Iterator, Sequence

import torch
import torch.distributed as dist
import torch.nn as nn

logger = logging.getLogger(__name__)

#: The compiler args of the VAE graphs. With -O1, --internal-max-instruction-limit and
#: --hbm-scratchpad-page-size, the mid-block NEFF does not load ("Unable to find output tensor
#: intermediate0_sg0000", status=2), so these args are not in the list.
VAE_COMPILER_ARGS = ["--model-type=unet-inference", "--auto-cast=none"]

#: The default tile size and the minimum tile overlap, in latent pixels.
DEFAULT_TILE = 8
DEFAULT_OVERLAP = 3

#: The decoder pieces that run as frame bands in their graph, as "key:bands" pairs. The key
#: is "<channels>@<H>x<W>" for a residual block or "tail@<H>x<W>" for the decoder tail, with
#: the size of the input of the piece. On trn2, neuronx-cc 2.28 runs these pieces faster as
#: frame bands at 121 frames. Their error against the fp32 CPU piece is the same or
#: smaller. Other shapes are not faster as bands (for example 256@32x32), so they run as one
#: piece. ``VLLM_OMNI_NEURON_LTX2_VAE_FRAME_BANDS`` (the same format, or "" for none) overrides
#: this table.
DEFAULT_FRAME_BANDS = "256@40x40:2,512@40x40:4,512@32x32:4,tail@80x80:2"


def tile_starts(n: int, size: int, overlap: int) -> list[int]:
    """The start of each tile on an axis of length ``n``. Adjacent tiles overlap by at least
    ``overlap``.

    Example::

        tile_starts(24, 8, 3)  # [0, 5, 10, 15, 16]
    """
    if size >= n:
        return [0]
    stride = size - overlap
    if stride <= 0:
        raise ValueError(
            f"The tile overlap ({overlap}) is not smaller than the tile size ({size}). "
            "Use a smaller overlap or a larger tile."
        )
    return sorted(set(list(range(0, n - size, stride)) + [n - size]))


def blend_ramp(n: int, ramp: int, first: bool, last: bool) -> torch.Tensor:
    """The 1-D blend weight of a tile: 1 in the center, a linear ramp on each inner edge.

    Example::

        blend_ramp(8, 2, first=True, last=False)  # 1 ... 1, 2/3, 1/3
    """
    w = torch.ones(n)
    ramp = min(ramp, n // 2)
    if ramp > 0:
        up = torch.arange(1, ramp + 1, dtype=torch.float32) / (ramp + 1)
        if not first:
            w[:ramp] = up
        if not last:
            w[-ramp:] = up.flip(0)
    return w


def tile_weight(
    h0: int, w0: int, th: int, tw: int, lat_h: int, lat_w: int, overlap: int, scale: int = 32
) -> torch.Tensor:
    """The blend weight ``[1, 1, 1, th * scale, tw * scale]`` of the tile at ``(h0, w0)``.

    Example::

        w = tile_weight(0, 5, 8, 8, 16, 24, 3)  # [1, 1, 1, 256, 256]
    """
    ramp = overlap * scale
    wy = blend_ramp(th * scale, ramp, first=h0 == 0, last=h0 + th == lat_h)
    wx = blend_ramp(tw * scale, ramp, first=w0 == 0, last=w0 + tw == lat_w)
    return (wy[:, None] * wx[None, :])[None, None, None]


def plan_tiles(
    lat_h: int, lat_w: int, tile: int, overlap: int, ranks: int, rounds: bool = False
) -> tuple[int, int, list]:
    """The tile height, the tile width and the tile corners for ``ranks`` ranks.

    If there are more tiles than ranks, make the tile larger until the tiles fit. With
    ``rounds``, keep the tile size, and the ranks decode the tiles in rounds. A smaller
    tile needs less device memory.

    Example::

        plan_tiles(16, 24, 8, 3, 64)  # (8, 8, [(0, 0), (0, 5), ...]), 15 tiles
    """
    if rounds:
        th, tw = min(tile, lat_h), min(tile, lat_w)
        return (
            th,
            tw,
            [
                (h0, w0)
                for h0 in tile_starts(lat_h, th, overlap)
                for w0 in tile_starts(lat_w, tw, overlap)
            ],
        )
    while True:
        th, tw = min(tile, lat_h), min(tile, lat_w)
        tiles = [
            (h0, w0)
            for h0 in tile_starts(lat_h, th, overlap)
            for w0 in tile_starts(lat_w, tw, overlap)
        ]
        if len(tiles) <= ranks or (th == lat_h and tw == lat_w):
            break
        tile += 2
    return th, tw, tiles


def _round_count(n_tiles: int, ranks: int) -> int:
    """The number of decode rounds of ``n_tiles`` tiles on ``ranks`` ranks."""
    return -(-n_tiles // ranks)


def leave_out_ranks(
    workers: list[int],
    choices: list[list[int]],
    lat_h: int,
    lat_w: int,
    tile: int,
    overlap: int,
    rounds: bool = False,
) -> tuple[list[int], int, int, list]:
    """Leave ranks out of the tile ranks ``workers`` if the tiles keep their size and their
    number of rounds. Returns the tile ranks, the tile height, the tile width and the tiles.

    ``choices`` are the rank sets to leave out, the preferred set first. The first set that
    keeps the tile size and the number of rounds wins. If no set does, all ``workers`` keep
    their tiles.

    Example::

        leave_out_ranks([1, 2, 3, 4], [[4, 3], [4]], 4, 7, 4, 1)  # ([1, 2], 4, 4, 2 tiles)
    """
    th, tw, tiles = plan_tiles(lat_h, lat_w, tile, overlap, len(workers), rounds=rounds)
    for leave in choices:
        fewer = [r for r in workers if r not in leave]
        if not fewer or len(fewer) == len(workers):
            continue
        th2, tw2, tiles2 = plan_tiles(lat_h, lat_w, tile, overlap, len(fewer), rounds=rounds)
        if (th2, tw2) == (th, tw) and _round_count(len(tiles2), len(fewer)) == _round_count(
            len(tiles), len(workers)
        ):
            return fewer, th2, tw2, tiles2
    return workers, th, tw, tiles


def blend_tiles(
    outputs: list[torch.Tensor], tiles: list, th: int, tw: int, lat_h: int, lat_w: int, overlap: int
) -> torch.Tensor:
    """Put the decoded tiles together with linear blend weights in the overlaps.

    Example::

        video = blend_tiles(outs, tiles, 8, 8, 16, 24, 3)  # [B, 3, F, 512, 768]
    """
    blend = _StreamBlend(tiles, th, tw, lat_h, lat_w, overlap)
    for index, out in enumerate(outputs):
        blend.add(index, out)
    return blend.finish()


#: The blends whose thread can still run. ``_stop_blend_threads`` stops them at exit.
_LIVE_BLENDS: weakref.WeakSet[_StreamBlend | _FusedBlend] = weakref.WeakSet()
#: The time in seconds that the exit hook waits for each blend thread.
_EXIT_JOIN_SECONDS = 10.0


def _stop_blend_threads() -> None:
    """Stop the threads of the live blends at exit, before the interpreter finalizes.

    A blend thread is a daemon thread that runs torch ops with the GIL released. On Python
    3.12, a daemon thread that takes the GIL again after the finalization starts calls
    ``pthread_exit``. This unwinds the C++ frames of the torch op, and the process stops
    with "terminate called without an active exception". Python 3.13 hangs the thread
    instead (gh-87135). The atexit hooks run before the finalization, so here the thread
    can still take the GIL and stop.
    """
    for blend in list(_LIVE_BLENDS):
        blend._cancel = True
        blend._queue.put(None)
        blend._thread.join(_EXIT_JOIN_SECONDS)
        if not blend._thread.is_alive():
            _LIVE_BLENDS.discard(blend)


atexit.register(_stop_blend_threads)


class _StreamBlend:
    """Blend the decoded tiles in a second host thread while the next tiles arrive.

    The thread adds the tiles in tile order. One blend after all tiles arrive uses the
    same order, so the values are the same. ``finish`` divides by the weight sum in place.
    At 1920x1088 the fp32 video is about 3 GB, and the worker runs torch with one thread.
    Thus the constructor sets more torch threads, and ``finish`` or ``abort`` restores the
    thread count.

    Example::

        blend = _StreamBlend(tiles, 8, 8, 22, 40, 3)
        blend.add(0, tile0)
        video = blend.finish()
    """

    def __init__(self, tiles: list, th: int, tw: int, lat_h: int, lat_w: int, overlap: int) -> None:
        self._tiles, self._th, self._tw = tiles, th, tw
        self._lat_h, self._lat_w, self._overlap = lat_h, lat_w, overlap
        self._video: torch.Tensor | None = None
        self._weight: torch.Tensor | None = None
        self._error: BaseException | None = None
        self._cancel = False
        self._queue: "queue.Queue[tuple[int, torch.Tensor] | None]" = queue.Queue()
        self._threads = torch.get_num_threads()
        torch.set_num_threads(max(self._threads, min(32, os.cpu_count() or 1)))
        self._thread = threading.Thread(target=self._run, name="ltx2-vae-blend", daemon=True)
        _LIVE_BLENDS.add(self)
        self._thread.start()

    def add(self, index: int, out: torch.Tensor) -> None:
        """Queue tile ``index``. Add the tiles in tile order."""
        self._queue.put((index, out))

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            if self._error is not None or self._cancel:
                continue
            try:
                index, out = item
                h0, w0 = self._tiles[index]
                scale = out.shape[-1] // self._tw  # the spatial upscale of the VAE (32)
                if self._video is None:
                    b, c, f = out.shape[:3]
                    self._video = torch.zeros(b, c, f, self._lat_h * scale, self._lat_w * scale)
                    self._weight = torch.zeros(1, 1, 1, self._lat_h * scale, self._lat_w * scale)
                w = tile_weight(
                    h0, w0, self._th, self._tw, self._lat_h, self._lat_w, self._overlap, scale
                )
                ys = slice(h0 * scale, (h0 + self._th) * scale)
                xs = slice(w0 * scale, (w0 + self._tw) * scale)
                self._video[..., ys, xs] += out.float() * w
                self._weight[..., ys, xs] += w
            except BaseException as exc:  # raised again in finish()
                self._error = exc

    def finish(self) -> torch.Tensor:
        """Wait for the thread, then return the blended video ``[B, 3, F, H, W]`` (fp32)."""
        try:
            self._queue.put(None)
            self._thread.join()
            _LIVE_BLENDS.discard(self)
            if self._error is not None:
                raise self._error
            if self._video is None:
                raise RuntimeError(
                    "The video blend received no tile. Examine the tile plan and the decode ranks."
                )
            # In place: the same values as video / weight, with no second full-size tensor.
            return self._video.div_(self._weight)
        finally:
            torch.set_num_threads(self._threads)

    def abort(self) -> None:
        """Stop the thread after an error. Drop the queued tiles and the partial video."""
        self._cancel = True
        self._queue.put(None)
        self._thread.join()
        _LIVE_BLENDS.discard(self)
        self._video = self._weight = None
        torch.set_num_threads(self._threads)


def _host_cpus() -> int:
    """The number of CPUs in the affinity mask of this process."""
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return os.cpu_count() or 1


#: The intra-op torch threads of the fused blend. One host thread runs large ops on these
#: threads. 32 host threads with one intra-op thread each on small blocks are slower,
#: because the GIL serializes the op calls.
FUSED_BLEND_THREADS = 32
#: The fp32 elements of the accumulator of one fused-blend block (48 MiB). A block of
#: about this size is the fastest on the CPU.
_FUSED_BLOCK_ELEMENTS = 12 * 1024 * 1024


@dataclass(frozen=True)
class _Band:
    """A row band of the video canvas. The same tiles cover each row of the band."""

    y0: int
    y1: int
    #: The indices of the tiles that cover the band, in tile order.
    cover: tuple[int, ...]

    @property
    def last(self) -> int:
        """The largest tile index of the band. The band can start after this tile."""
        return max(self.cover, default=-1)


class _FusedPlan:
    """The tile weights, the weight sum and the row bands of one tile plan.

    The weights and the weight sum are the tensors of ``_StreamBlend``, with the same
    values. The band edges are the edges of the tile rows, so each tile covers all rows of
    a band or no row of it.
    """

    def __init__(
        self,
        tiles: tuple[tuple[int, int], ...],
        th: int,
        tw: int,
        lat_h: int,
        lat_w: int,
        overlap: int,
        scale: int,
    ) -> None:
        self.tiles, self.tw, self.scale = tiles, tw, scale
        self.height, self.width = lat_h * scale, lat_w * scale
        weight = torch.zeros(1, 1, 1, self.height, self.width)
        self.weights: list[torch.Tensor] = []
        for h0, w0 in tiles:
            w = tile_weight(h0, w0, th, tw, lat_h, lat_w, overlap, scale)
            weight[..., h0 * scale : (h0 + th) * scale, w0 * scale : (w0 + tw) * scale] += w
            self.weights.append(w[0, 0, 0])
        self.wsum = weight[0, 0, 0]
        edges = {0, self.height}
        for h0, _ in tiles:
            edges |= {h0 * scale, (h0 + th) * scale}
        edges = sorted(edges)
        # Cut a very high band, so that one frame of a block fits the block size.
        max_rows = max(1, _FUSED_BLOCK_ELEMENTS // (3 * self.width))
        self.bands: list[_Band] = []
        for top, bottom in zip(edges, edges[1:]):
            cover = tuple(
                i
                for i, (h0, _) in enumerate(tiles)
                if h0 * scale <= top and bottom <= (h0 + th) * scale
            )
            for y0 in range(top, bottom, max_rows):
                self.bands.append(_Band(y0, min(y0 + max_rows, bottom), cover))
        # After band k, no later band needs the tiles of release[k].
        last_band = {i: k for k, band in enumerate(self.bands) for i in band.cover}
        self.release: list[list[int]] = [[] for _ in self.bands]
        for i, k in last_band.items():
            self.release[k].append(i)


@functools.lru_cache(maxsize=4)
def _fused_plan(
    tiles: tuple[tuple[int, int], ...],
    th: int,
    tw: int,
    lat_h: int,
    lat_w: int,
    overlap: int,
    scale: int,
) -> _FusedPlan:
    """The cached ``_FusedPlan`` of a tile plan. A repeated request uses the same weights."""
    return _FusedPlan(tiles, th, tw, lat_h, lat_w, overlap, scale)


class _FusedBlend:
    """Blend the decoded tiles into the uint8 video in a second host thread, band by band.

    The output is the ``[B, F, H, W, 3]`` uint8 video that ``_prepare_ltx2_video_output``
    of upstream makes from the fp32 video of ``_StreamBlend``, with the same values. For
    each block of rows and frames, the thread runs the ops of ``_StreamBlend`` and of the
    upstream conversion in the same order (see ``_blend_band``). Thus there is no fp32
    video of the full size, and there is no full-size pass after the last tile.

    Call ``add`` in tile order. A band starts when all of its tiles are present, so the
    blend runs while the next tiles arrive. Before the first tile, the thread makes the
    output and maps all of its pages. With ``shared_output``, the output is in a new
    shared-memory segment, and the output transport gives it to the engine with no copy
    (see ``ipc_compat.allocate_shared_output``). One host thread runs the ops on 32
    intra-op torch threads. ``finish`` or ``abort`` restores the thread count of the
    caller.

    Example::

        blend = _FusedBlend(tiles, 10, 10, 34, 60, 3, (1, 3, 121, 320, 320), True)
        blend.add(0, tile0)  # then add tiles 1 to 44, in tile order
        frames = blend.finish()  # [1, 121, 1088, 1920, 3] uint8
    """

    def __init__(
        self,
        tiles: list,
        th: int,
        tw: int,
        lat_h: int,
        lat_w: int,
        overlap: int,
        tile_shape: tuple[int, ...],
        do_normalize: bool,
        shared_output: bool = False,
    ) -> None:
        b, c, f, _, tile_w = tile_shape
        scale = tile_w // tw  # the spatial upscale of the VAE (32)
        self._plan = _fused_plan(
            tuple(tuple(t) for t in tiles), th, tw, lat_h, lat_w, overlap, scale
        )
        self._tile_shape = tuple(tile_shape)
        self._shape = (b, f, lat_h * scale, lat_w * scale, c)
        self._normalize = bool(do_normalize)
        self._shared = shared_output
        self._tiles: list[torch.Tensor | None] = [None] * len(tiles)
        self._out: torch.Tensor | None = None
        self._error: BaseException | None = None
        self._cancel = False
        self._queue: "queue.Queue[tuple[int, torch.Tensor] | None]" = queue.Queue()
        self._threads = torch.get_num_threads()
        self._intra = max(1, min(FUSED_BLEND_THREADS, _host_cpus()))
        self._thread = threading.Thread(target=self._run, name="ltx2-vae-fused", daemon=True)
        _LIVE_BLENDS.add(self)
        self._thread.start()

    def add(self, index: int, out: torch.Tensor) -> None:
        """Queue tile ``index``. Add the tiles in tile order."""
        self._queue.put((index, out))

    def _frames(self, band: _Band) -> int:
        """The frames of one block of ``band``."""
        b, c, f = self._tile_shape[:3]
        rows = b * c * (band.y1 - band.y0) * self._plan.width
        return max(1, min(f, _FUSED_BLOCK_ELEMENTS // rows))

    def _new_output(self) -> torch.Tensor:
        """Make the output, and map each of its pages with the intra-op threads."""
        out = None
        if self._shared:
            from vllm_omni_neuron.diffusion.ipc_compat import allocate_shared_output

            try:
                out = allocate_shared_output(self._shape, torch.uint8)
            except (OSError, ValueError) as exc:
                logger.warning(
                    "[NeuronLTX2] Rank 0 could not put the video output in shared memory "
                    "(%s). The output transport copies the video. If /dev/shm has no room "
                    "for the copy, the worker sends the video in the result message, which "
                    "is slower. Make /dev/shm larger.",
                    exc,
                )
        if out is None:
            out = torch.empty(self._shape, dtype=torch.uint8)
        # The pages of a new buffer fault on the first write. Write all pages now, while the
        # tiles are on the way, and not during the blend.
        out.view(-1).fill_(0)
        return out

    def _blend_band(
        self, band: _Band, out: torch.Tensor, acc_buf: torch.Tensor, tmp_buf: torch.Tensor
    ) -> None:
        """Blend and convert all frames of ``band`` into ``out``, one block of frames at a time."""
        plan = self._plan
        b, c, f = self._tile_shape[:3]
        width, tile_w, scale = plan.width, plan.tw * plan.scale, plan.scale
        ny, nf = band.y1 - band.y0, self._frames(band)
        wsum = plan.wsum[band.y0 : band.y1]
        for f0 in range(0, f, nf):
            f1 = min(f0 + nf, f)
            n = f1 - f0
            # Run the ops of _StreamBlend in the same order, so that the values are the same.
            # For each tile in tile order, do a multiply, then an add (no fused multiply-add).
            acc = acc_buf[: b * c * n * ny * width].view(b, c, n, ny, width).zero_()
            for index in band.cover:
                h0, w0 = plan.tiles[index]
                ty, x0 = band.y0 - h0 * scale, w0 * scale
                tmp = tmp_buf[: b * c * n * ny * tile_w].view(b, c, n, ny, tile_w)
                tmp.copy_(self._tiles[index][:, :, f0:f1, ty : ty + ny])
                tmp.mul_(plan.weights[index][ty : ty + ny])
                acc[..., x0 : x0 + tile_w].add_(tmp)
            acc.div_(wsum)
            # The ops of the upstream _prepare_ltx2_video_output, in the same order.
            if self._normalize:
                acc.mul_(0.5).add_(0.5).clamp_(0.0, 1.0)
            else:
                acc.clamp_(0.0, 1.0)
            acc.mul_(255.0).round_()
            # The cast to uint8 of upstream, one channel at a time into the BTHWC layout. A
            # copy with the channel as the inner dimension is slower.
            dst = out[:, f0:f1, band.y0 : band.y1]
            for ch in range(c):
                dst[..., ch].copy_(acc[:, ch])

    def _fail(self, exc: BaseException) -> None:
        """Keep ``exc`` for ``finish``. Clear the variables of the frames in its traceback.

        A frame of ``_blend_band`` holds the output, and the output holds its shared-memory
        segment. The traceback keeps the frame until the exception dies. The text of the
        traceback stays the same.
        """
        traceback.clear_frames(exc.__traceback__)
        self._error = exc

    def _run(self) -> None:
        torch.set_num_threads(self._intra)
        plan, done, received = self._plan, 0, 0
        out = acc = tmp = item = tile = None
        try:
            try:
                out = self._new_output()
                b, c = self._tile_shape[:2]
                tile_w = plan.tw * plan.scale
                sizes = [(self._frames(band), band.y1 - band.y0) for band in plan.bands]
                acc = torch.zeros(max(b * c * nf * ny * plan.width for nf, ny in sizes))
                tmp = torch.zeros(max(b * c * nf * ny * tile_w for nf, ny in sizes))
            except BaseException as exc:  # raised again in finish()
                self._fail(exc)
            while True:
                item = self._queue.get()
                if item is None:
                    break
                if self._error is not None or self._cancel:
                    continue
                try:
                    index, tile = item
                    if index != received:
                        raise RuntimeError(
                            f"The video blend received tile {index} before tile {received}. "
                            "Add the tiles in tile order."
                        )
                    if tuple(tile.shape) != self._tile_shape:
                        raise ValueError(
                            f"Video tile {index} has the shape {tuple(tile.shape)}. The tile "
                            f"plan gives {self._tile_shape}. Examine the decoder of the tile."
                        )
                    self._tiles[index] = tile
                    received += 1
                    while done < len(plan.bands) and plan.bands[done].last < received:
                        self._blend_band(plan.bands[done], out, acc, tmp)
                        for i in plan.release[done]:
                            self._tiles[i] = None
                        done += 1
                except BaseException as exc:  # raised again in finish()
                    self._fail(exc)
            self._tiles = [None] * len(self._tiles)
            if self._error is None and not self._cancel:
                if received == 0:
                    self._error = RuntimeError(
                        "The video blend received no tile. Examine the tile plan and the "
                        "decode ranks."
                    )
                elif done < len(plan.bands):
                    self._error = RuntimeError(
                        f"The video blend received {received} of {len(self._tiles)} tiles. "
                        "Examine the tile plan and the decode ranks."
                    )
                else:
                    self._out = out
        finally:
            # The traceback of an error holds this frame. Without the output in the frame,
            # the output dies with the last reference outside the thread, and it unlinks
            # its segment then. It does not wait for the garbage collector.
            out = acc = tmp = item = tile = None

    def finish(self) -> torch.Tensor:
        """Wait for the thread, then return the uint8 video ``[B, F, H, W, 3]``."""
        try:
            self._queue.put(None)
            self._thread.join()
            _LIVE_BLENDS.discard(self)
            # Clear the error. Its traceback holds the frame of _run, which holds self.
            error, self._error = self._error, None
            if error is not None:
                raise error
            out, self._out = self._out, None
            return out
        finally:
            torch.set_num_threads(self._threads)

    def abort(self) -> None:
        """Stop the thread after an error. Drop the queued tiles and the partial video."""
        self._cancel = True
        self._queue.put(None)
        self._thread.join()
        _LIVE_BLENDS.discard(self)
        self._out = self._error = None
        torch.set_num_threads(self._threads)


def blend_quantize_tiles(
    outputs: list[torch.Tensor],
    tiles: list,
    th: int,
    tw: int,
    lat_h: int,
    lat_w: int,
    overlap: int,
    do_normalize: bool = True,
) -> torch.Tensor:
    """Blend the decoded tiles, and convert the video to uint8 ``[B, F, H, W, 3]``.

    The result is ``_prepare_ltx2_video_output(blend_tiles(...), do_normalize=...)`` of
    upstream, with the same values, but the call makes no fp32 video of the full size.

    Example::

        frames = blend_quantize_tiles(outs, tiles, 10, 10, 34, 60, 3)  # [1, F, 1088, 1920, 3]
    """
    blend = _FusedBlend(tiles, th, tw, lat_h, lat_w, overlap, tuple(outputs[0].shape), do_normalize)
    try:
        for index, out in enumerate(outputs):
            blend.add(index, out)
    except BaseException:
        blend.abort()
        raise
    return blend.finish()


class _PiecewiseRun:
    """Run the compiled pieces ``head``, ``blocks`` and ``tail`` in order.

    A subclass sets the three pieces. Each subclass compiles its pieces from its own
    ``contiguous_fn``, because dynamo counts the graphs of each code object.
    """

    #: Wait after this many pieces. NEFF execution is async, and the runtime queue holds 8
    #: executions. Without the wait, a warm run fails with "status=7 Execution Queue Full".
    WAIT_EVERY = 4

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        x = self.head(x)
        for i, block in enumerate(self.blocks, start=1):
            x = block(x)
            if i % self.WAIT_EVERY == 0:
                _ = x.flatten()[0].cpu()
        return self.tail(x)


def parse_frame_bands(value: str) -> dict[str, int]:
    """The frame bands for each piece key of a ``VLLM_OMNI_NEURON_LTX2_VAE_FRAME_BANDS`` value.

    Example::

        parse_frame_bands("256@40x40:2,tail@80x80:2")  # {"256@40x40": 2, "tail@80x80": 2}
    """
    out: dict[str, int] = {}
    for part in filter(None, (p.strip() for p in value.split(","))):
        match = re.fullmatch(r"(\d+|tail)@(\d+)x(\d+)\s*:\s*(\d+)", part)
        if match is None or int(match[4]) < 1:
            raise ValueError(
                f"VLLM_OMNI_NEURON_LTX2_VAE_FRAME_BANDS={value!r} is not valid at {part!r}. "
                'Use key:bands pairs, for example "256@40x40:2,tail@80x80:2".'
            )
        out[f"{match[1]}@{match[2]}x{match[3]}"] = int(match[4])
    return out


def frame_band_table() -> dict[str, int]:
    """The frame bands of the decoder pieces: the env value, else ``DEFAULT_FRAME_BANDS``.

    Example::

        frame_band_table()["256@40x40"]  # 2 by default
    """
    from vllm_omni_neuron import envs

    value = envs.VLLM_OMNI_NEURON_LTX2_VAE_FRAME_BANDS
    return parse_frame_bands(DEFAULT_FRAME_BANDS if value is None else value)


def banded_by_shape(fn: Any, table: dict[str, int], name: str, causal: bool, convs: int = 2) -> Any:
    """Run ``fn`` as the frame bands that ``table`` gives for its input shape (see in_frame_bands).

    The key is ``name@HxW`` with the input size. Dynamo traces the decision once for each input
    shape, so each shape gets its own graph.

    Example::

        run = banded_by_shape(lambda s: block(s, causal=False), {"256@40x40": 2}, "256", False)
    """

    def run(x: torch.Tensor) -> torch.Tensor:
        bands = table.get(f"{name}@{x.shape[3]}x{x.shape[4]}", 1)
        return in_frame_bands(fn, bands, causal, convs)(x)

    return run


def in_frame_bands(fn: Any, bands: int, causal: bool, convs: int = 2) -> Any:
    """Run ``fn`` on ``bands`` frame bands of ``[B, C, F, H, W]``, then join the bands.

    ``fn`` has ``convs`` convolutions with a time kernel of 3 (a residual block has 2). Thus it
    reads ``convs`` frames on each side, or ``2 * convs`` earlier frames with ``causal``. Each
    band also gets these extra frames on each side that touches another band, and the join
    drops them. So the values are the same as one call on all frames. The bands are part of
    one compiled graph.

    Example::

        run = in_frame_bands(lambda s: block(s, causal=False), 2, causal=False)
        y = run(x)  # the same values as block(x, causal=False)
    """
    if bands <= 1:
        return fn
    before, after = (2 * convs, 0) if causal else (convs, convs)

    def run(x: torch.Tensor) -> torch.Tensor:
        frames = x.shape[2]
        step = -(-frames // bands)
        outs = []
        for lo in range(0, frames, step):
            hi = min(frames, lo + step)
            a, b = max(0, lo - before), min(frames, hi + after)
            y = fn(x[:, :, a:b])
            outs.append(y[:, :, lo - a : hi - a])
        return torch.cat(outs, dim=2)

    return run


def _raise_dynamo_limits(n_pieces: int) -> None:
    """Let dynamo keep the graphs of ``n_pieces`` pieces on one code object.

    Above the limit, dynamo runs a piece in eager mode, and Neuron eager mode fails on the
    convolution.
    """
    config = torch._dynamo.config
    config.cache_size_limit = max(config.cache_size_limit, 2 * n_pieces)
    config.accumulated_cache_size_limit = max(config.accumulated_cache_size_limit, 4 * n_pieces)


class PiecewiseDecoder(_PiecewiseRun):
    """``LTX2VideoDecoder.forward`` as separate compiled graphs: the head, each up block and
    the tail. Each residual block of a ``UNetMidBlock3D`` is a separate graph. The decoder
    must have no timestep conditioning, as in LTX-2.3.

    On the native backend, one compiled module with dynamo graph breaks fails: the NEFF of
    the mid block does not load ("Unable to find output tensor intermediate0_sg0000",
    status=2). Thus each piece compiles and runs alone.

    Example::

        run = PiecewiseDecoder(decoder, "neuron_native_lite")
        video = run(latent_tile)  # [B, 3, F, H, W] in [-1, 1]
    """

    def __init__(self, dec: nn.Module, backend: str) -> None:
        from vllm_omni_neuron.diffusion.models.ltx2.ltx2_video_vae import unpatchify

        def compiled(fn, name):
            # Return a contiguous tensor from each graph. A depth-to-space block returns a
            # time slice, and Neuron eager mode cannot pass a strided view to the next graph.
            def contiguous_fn(s, _fn=fn):
                return _fn(s).contiguous()

            return torch.compile(
                contiguous_fn,
                backend=backend,
                options={
                    "model_name": f"ltx2_video_vae_{name}",
                    "compiler_args": VAE_COMPILER_ARGS,
                },
            )

        # All pieces share the code object of ``contiguous_fn``, and dynamo keeps at most
        # ``cache_size_limit`` graphs for one code object (default 8). Above the limit, it
        # runs the piece in eager mode, and Neuron eager mode fails on the convolution.
        n_pieces = 2 + sum(len(getattr(b, "res_blocks", [b])) for b in dec.up_blocks)
        _raise_dynamo_limits(n_pieces)
        causal = dec.causal
        bands = frame_band_table()
        self.head = compiled(
            lambda s: dec.conv_in(dec.per_channel_statistics.un_normalize(s), causal=causal), "head"
        )
        # A block of residual blocks (UNetMidBlock3D) compiles as one graph for each residual
        # block. As one graph at [1, 512, 61, 32, 32], its NEFF does not load (see the class
        # docstring).
        self.blocks = []
        for i, block in enumerate(dec.up_blocks):
            res_blocks = getattr(block, "res_blocks", None)
            if res_blocks is None:
                self.blocks.append(compiled(lambda s, b=block: b(s, causal=causal), f"up{i}"))
                continue
            for j, res in enumerate(res_blocks):
                # Some shapes run faster as frame bands (see DEFAULT_FRAME_BANDS).
                body = banded_by_shape(
                    lambda s, r=res: r(s, causal=causal),
                    bands,
                    str(res.out_channels),
                    causal,
                )
                self.blocks.append(compiled(body, f"up{i}_res{j}"))
        tail = banded_by_shape(
            lambda s: unpatchify(
                dec.conv_out(dec.conv_act(dec.conv_norm_out(s)), causal=causal),
                patch_size_hw=dec.patch_size,
                patch_size_t=1,
            ),
            bands,
            "tail",
            causal,
            convs=1,
        )
        self.tail = compiled(tail, "tail")


def _tile_out_shape(latent: torch.Tensor, th: int, tw: int) -> tuple[int, ...]:
    """The decoded shape of one ``th`` x ``tw`` latent tile with ``F`` latent frames.

    The shape has 3 channels, ``8 * (F - 1) + 1`` frames and 32 pixels for each latent pixel.
    """
    b, _, f, _, _ = latent.shape
    return (b, 3, (f - 1) * 8 + 1, th * 32, tw * 32)


def default_skip_ranks(world: int) -> set[int]:
    """The ranks that decode no video tile by default.

    On trn2 at 64 ranks, these are rank 0 and the ranks of guidance group 2 (32-47).
    Rank 0 also blends the tiles and holds the outputs. Group 2 runs the STG pass, which
    has more DiT state. On these ranks the video decoder does not fit next to the DiT. On
    other targets, no rank is a skip rank.
    ``VLLM_OMNI_NEURON_LTX2_VAE_SKIP_RANKS`` ("0,32-47", or "" for none) overrides it.

    Example::

        skip = default_skip_ranks(64)  # {0, 32, ..., 47} on trn2
    """
    from vllm_omni_neuron import envs

    value = envs.VLLM_OMNI_NEURON_LTX2_VAE_SKIP_RANKS
    if value is None:
        from vllm_omni_neuron.diffusion.models.ltx2.ltx2_transformer import on_trn2

        return {0, *range(32, 48)} if world == 64 and on_trn2() else set()
    return {r for r in parse_skip_ranks(value) if 0 <= r < world}


def parse_skip_ranks(value: str) -> set[int]:
    """The ranks of a ``VLLM_OMNI_NEURON_LTX2_VAE_SKIP_RANKS`` value, for example "0,32-47".

    Example::

        parse_skip_ranks("0,32-47")  # {0, 32, ..., 47}
    """
    out: set[int] = set()
    for part in filter(None, (p.strip() for p in value.split(","))):
        match = re.fullmatch(r"(\d+)(?:\s*-\s*(\d+))?", part)
        if match is None or int(match[1]) > int(match[2] or match[1]):
            raise ValueError(
                f"VLLM_OMNI_NEURON_LTX2_VAE_SKIP_RANKS={value!r} is not valid at {part!r}. "
                'Use ranks and ascending ranges, for example "0,32-47".'
            )
        out |= set(range(int(match[1]), int(match[2] or match[1]) + 1))
    return out


#: The status before each decoded tile on the host group. ``_TILE_OK``: the tile follows on
#: gloo. ``_TILE_FAILED``: the decode failed. ``_TILE_IN_SHM``: the tile is in shared memory.
_TILE_OK, _TILE_FAILED, _TILE_IN_SHM = 1, 0, 2
#: The gloo tag of the tile messages. The audio hand-off from the last rank to rank 0 uses
#: another tag, so that the two exchanges cannot take each other's messages.
TILE_TAG = 11


def _send_status(status: int, group: Any) -> None:
    """Send the status of one tile to rank 0."""
    dist.send(torch.tensor([status], dtype=torch.int32), dst=0, group=group, tag=TILE_TAG)


def _recv_status(src: int, group: Any) -> int:
    """Receive the status of the next tile of ``src``."""
    status = torch.zeros(1, dtype=torch.int32)
    dist.recv(status, src=src, group=group, tag=TILE_TAG)
    return int(status.item())


def _send_tile(tile: torch.Tensor | None, group: Any) -> None:
    """Send the status of a tile to rank 0, then the tile. ``None``: the decode failed."""
    _send_status(_TILE_OK if tile is not None else _TILE_FAILED, group)
    if tile is not None:
        dist.send(tile.contiguous(), dst=0, group=group, tag=TILE_TAG)


def _recv_tile(
    src: int, shape: tuple, dtype: torch.dtype, group: Any
) -> tuple[int, torch.Tensor | None]:
    """Receive the status of the next tile of ``src``, and the tile if it follows on gloo.

    The tile is None for each status other than ``_TILE_OK``. For ``_TILE_IN_SHM``, the
    caller reads the tile in the segment of ``src`` (``_peer_tile``).
    """
    status = _recv_status(src, group)
    if status != _TILE_OK:
        return status, None
    buf = torch.empty(shape, dtype=dtype)
    dist.recv(buf, src=src, group=group, tag=TILE_TAG)
    return status, buf


class _TileSender:
    """Send the statuses (and the gloo tiles) of a decode rank to rank 0, in tile order.

    A gloo send waits until rank 0 posts the matching receive, also for a status of 4
    bytes. Rank 0 receives the tiles in tile order. With ``immediate``, the status of a
    tile in shared memory goes at once. Then rank 0 can blend that tile while this rank
    decodes its next tile (tile rounds). Use ``immediate`` only when rank 0 decodes no
    tile. Rank 0 decodes all of its own tiles before it receives, so an early send waits
    for that decode. A tile on gloo goes after the decode of all tiles of the rank. After
    a held tile, each status waits too, to keep the tile order.

    Example::

        sender = _TileSender(group, immediate=True)
        sender.shm()  # tile 0 is in the segment of slot 0
        sender.close(failed=0)
    """

    def __init__(self, group: Any, immediate: bool = False) -> None:
        self._group, self._immediate = group, immediate
        self._held: list[torch.Tensor | None] = []  # None: a tile in shared memory

    def shm(self) -> None:
        """Report the next tile as written to its shared-memory segment."""
        if self._held or not self._immediate:
            self._held.append(None)
        else:
            _send_status(_TILE_IN_SHM, self._group)

    def host(self, tile: torch.Tensor) -> None:
        """Send the next tile on gloo after the decode."""
        self._held.append(tile)

    def close(self, failed: int) -> None:
        """Send the held tiles, then a failure status for each of the ``failed`` last tiles."""
        held, self._held = self._held, []
        for tile in held:
            if tile is None:
                _send_status(_TILE_IN_SHM, self._group)
            else:
                _send_tile(tile, self._group)
        for _ in range(failed):
            _send_tile(None, self._group)


# Shared memory of the decoded tiles. Each decode rank owns one POSIX segment for each tile
# slot (the i-th tile of the rank in a decode). It makes the segment at its first decode,
# and later requests use the segment again. The segment name holds the run name, the rank,
# the slot and the byte size, so rank 0 knows each name with no message. The run name holds
# the PID namespace and the PID of rank 0, and a random token (_prepare_tile_segments). A
# new size gives a new name and a new segment. Rank 0 maps each segment one time.
#
# A new write to a segment cannot race with a read on rank 0. Each slot has its own
# segment, so the tiles of one decode do not share a segment. The rank writes a segment
# again only in the decode of the next request. That decode starts after the full DiT loop
# of the next request, which has collectives with all ranks. Rank 0 starts that loop only
# after it returns from this decode. It returns only after its blend reads every tile.
# After an error, ``abort`` also waits for the blend thread.
#
# The tile segments stay in /dev/shm for the full run. The output of each request also
# goes through /dev/shm. The caller of the engine can hold the last output while the worker
# makes the next one. Thus a decode rank makes a new segment only if /dev/shm keeps room for
# two outputs and _SHM_MARGIN after all tile segments exist (_shm_room). Else it sends its
# tiles on gloo. A rank that stops with SIGKILL cannot unlink its segments. Rank 0 of a
# later run removes them.

#: The name prefix of the tile segments.
TILE_SEGMENT_PREFIX = "omni_neuron_vae_"
#: The free bytes that the tile segments leave in /dev/shm in addition to two outputs. The
#: other values of the output transport and the message queues of the engine use them.
_SHM_MARGIN = 512 << 20

_OWNED_SEGMENTS: set[str] = set()
_OWNED_LOCK = threading.Lock()
#: The flags of the actions that run one time in this process, and the owner of the tile
#: segments.
_ONCE: dict[str, Any] = {"exit_hook": False, "copy_warning": False, "owner": None}


def _unlink_owned_segments() -> None:
    """Unlink the tile segments of this process (at exit).

    A child of ``fork`` gets a copy of the set, and it does not unlink these segments.
    """
    from vllm_omni_neuron.diffusion.ipc_compat import unlink_shared_segment

    with _OWNED_LOCK:
        names = list(_OWNED_SEGMENTS) if _ONCE["owner"] == os.getpid() else []
        _OWNED_SEGMENTS.clear()
    for name in names:
        unlink_shared_segment(name)


def _own_segment(name: str) -> None:
    """Unlink the segment ``name`` when this process stops."""
    with _OWNED_LOCK:
        if not _ONCE["exit_hook"]:
            _ONCE["exit_hook"] = True
            _ONCE["owner"] = os.getpid()
            atexit.register(_unlink_owned_segments)
        _OWNED_SEGMENTS.add(name)


def _release_segment(name: str) -> None:
    """Unlink the segment ``name`` of this process now."""
    from vllm_omni_neuron.diffusion.ipc_compat import unlink_shared_segment

    with _OWNED_LOCK:
        _OWNED_SEGMENTS.discard(name)
    unlink_shared_segment(name)


def _tile_segment_name(run: str, rank: int, slot: int, nbytes: int) -> str:
    """The name of the tile segment of ``rank`` and ``slot`` (see the comment above)."""
    return f"{TILE_SEGMENT_PREFIX}{run}_{rank}_{slot}_{nbytes}"


def _prepare_tile_segments(state: dict, rank: int, group: Any) -> None:
    """Agree on the run name of the tile segments, and check that this rank shares /dev/shm.

    Rank 0 broadcasts a random token, its PID, its PID namespace and the identity of its
    ``/dev/shm`` (``ipc_compat.shm_identity``). Each rank makes the run name from these
    values. The format of the run name is the format of ``ipc_compat.segment_name``, so
    ``ipc_compat.remove_stale_segments`` finds the segments after rank 0 stops. A rank with
    another ``/dev/shm`` (for example, on another host) sends its tiles on gloo. Rank 0 also
    removes the segments of stopped runs. Each rank must call this function at the same
    time.
    """
    from vllm_omni_neuron.diffusion import ipc_compat

    host = ipc_compat.shm_identity()
    # Each rank gives its own values. The broadcast replaces them with the values of rank 0.
    info = torch.tensor(
        [secrets.randbits(31), os.getpid(), ipc_compat.pid_namespace(), *host], dtype=torch.int64
    )
    dist.broadcast(info, src=0, group=group)
    token, pid0, namespace0, *host0 = (int(v) for v in info.tolist())
    state["shm_run"] = f"{namespace0:x}_{pid0}_{token:08x}"
    state["shm_shared"] = tuple(host0) == host
    if rank == 0:
        # Only rank 0 cleans up, after the broadcast. An error must not stop rank 0 alone,
        # because the other ranks then wait for it in their tile sends.
        try:
            removed = ipc_compat.remove_stale_segments(
                (TILE_SEGMENT_PREFIX, ipc_compat.OUTPUT_SEGMENT_PREFIX)
            )
        except Exception as exc:
            logger.warning(
                "[NeuronLTX2] Rank 0 could not remove the segments of stopped runs: %s. The "
                "decode continues. Remove the old omni_neuron_* files from /dev/shm.",
                exc,
            )
            removed = []
        if removed:
            logger.info(
                "[NeuronLTX2] Rank 0 removed %d shared-memory segments of stopped runs from "
                "/dev/shm.",
                len(removed),
            )
    elif not state["shm_shared"]:
        logger.warning(
            "[NeuronLTX2] Rank %d does not share /dev/shm with rank 0. It sends its video "
            "tiles on gloo.",
            rank,
        )


def _shm_room(run: str, nbytes: int, count: int, reserve: int) -> tuple[int | None, int]:
    """The free bytes of /dev/shm, and the bytes that the tile segments of this size need.

    ``count`` is the number of tile segments of the plan. The need is the bytes of the
    segments of the plan that are not in /dev/shm yet, plus ``reserve``. Thus each rank
    decides for all tiles of the plan, also when the ranks make their segments at the same
    time. The free bytes are None when this process cannot get them.
    """
    from vllm_omni_neuron.diffusion import ipc_compat

    prefix, suffix = f"{TILE_SEGMENT_PREFIX}{run}_", f"_{nbytes}"
    try:
        # List the segments first, then get the free bytes. Thus a segment that another rank
        # makes between the two calls counts two times: in the need and in the used bytes.
        # The room is then too small, which is safe.
        made = sum(
            1
            for name in os.listdir(ipc_compat.SHM_DIR)
            if name.startswith(prefix) and name.endswith(suffix)
        )
    except OSError:
        made = 0
    return ipc_compat.shm_free_bytes(), max(count - made, 1) * nbytes + reserve


def _tile_slot(
    state: dict,
    run: str,
    rank: int,
    slot: int,
    nbytes: int,
    room: tuple[int, int] = (0, 0),
) -> torch.Tensor | None:
    """The uint8 view of the tile segment of ``rank`` and ``slot``, made at its first use.

    A different size unlinks the old segment and makes a new one. ``room`` is the number of
    tiles in shared memory, and the bytes that /dev/shm must keep free after all of their
    segments exist (see ``_shm_room``). None: no segment (/dev/shm has no room, or it is
    full), so the rank sends the tile on gloo.
    """
    from vllm_omni_neuron.diffusion.ipc_compat import create_shared_segment

    slots = state.setdefault("tile_slots", {})
    name = _tile_segment_name(run, rank, slot, nbytes)
    current = slots.get((rank, slot))
    if current is not None and current[0] == name:
        return current[1]
    if current is not None:
        del slots[(rank, slot)]
        _release_segment(current[0])
    try:
        free, need = _shm_room(run, nbytes, *room)
        if free is not None and free < need:
            raise OSError(
                errno.ENOSPC,
                f"/dev/shm has {free} free bytes. The tile segments and the room for two "
                f"outputs need {need} bytes",
            )
        try:
            mapping = create_shared_segment(name, nbytes)
        except FileExistsError:
            # A segment of a stopped run with the same name. In a live run, only this rank
            # makes this name.
            _release_segment(name)
            mapping = create_shared_segment(name, nbytes)
    except (OSError, ValueError) as exc:
        if not state.get("shm_warned"):
            state["shm_warned"] = True
            logger.warning(
                "[NeuronLTX2] Rank %d could not make a shared-memory segment of %d bytes for "
                "its video tiles (%s). It sends its tiles on gloo. Make /dev/shm larger.",
                rank,
                nbytes,
                exc,
            )
        return None
    _own_segment(name)
    view = torch.frombuffer(mapping, dtype=torch.uint8)
    slots[(rank, slot)] = (name, view)
    return view


def _peer_tile(
    state: dict,
    run: str,
    src: int,
    slot: int,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    nbytes: int,
    map_segment: bool = True,
) -> torch.Tensor | None:
    """The tile in the segment of ``src`` and ``slot``, as a view with no copy (rank 0).

    Rank 0 maps each segment one time and keeps the mapping. It never unlinks a segment.
    Call this function for each status of the slot, so that no old mapping stays. For a
    failed tile, a gloo tile or a tile after an error, set ``map_segment=False``.
    """
    from vllm_omni_neuron.diffusion.ipc_compat import open_shared_segment

    peers = state.setdefault("tile_peers", {})
    name = _tile_segment_name(run, src, slot, nbytes)
    current = peers.get((src, slot))
    if current is not None and current[0] != name:
        # The rank can have a new segment for the slot (a new size). Drop the old mapping
        # now. A later request can make a new segment with the old name. The old mapping
        # then shows the memory of the old segment, and not of the new segment. The mapping
        # closes when its last view dies.
        del peers[(src, slot)]
        current = None
    if not map_segment:
        return None
    if current is None:
        current = (name, torch.frombuffer(open_shared_segment(name, nbytes), dtype=torch.uint8))
        peers[(src, slot)] = current
    return current[1].view(dtype).view(shape)


def _copy_to_host(dst: torch.Tensor, src: torch.Tensor) -> None:
    """Copy the decoded tile ``src`` from the device into the host tensor ``dst``."""
    try:
        dst.copy_(src)
    except (RuntimeError, NotImplementedError) as exc:
        # A device without a copy into a given host buffer. Copy through a new host tensor.
        if not _ONCE["copy_warning"]:
            _ONCE["copy_warning"] = True
            logger.warning(
                "[NeuronLTX2] The device cannot copy a video tile into shared memory (%s). "
                "The tile goes through a second host copy.",
                exc,
            )
        dst.copy_(src.cpu())


def _host_group() -> Any:
    """The host (gloo) process group of all ranks, or None without distributed."""
    if not (dist.is_initialized() and dist.get_world_size() > 1):
        return None
    from vllm_omni.diffusion.distributed.parallel_state import get_world_group

    return get_world_group().cpu_group


def install_neuron_tiled_video_decode(
    module: nn.Module,
    checkpoint: str,
    dtype: torch.dtype,
    device: torch.device,
    tile: int = DEFAULT_TILE,
    overlap: int = DEFAULT_OVERLAP,
    rounds: bool = False,
    reserve_last_rank: bool = False,
    skip_ranks: Iterable[int] | None = None,
    reserve_ranks: Callable[[int], Iterable[int]] | None = None,
) -> None:
    """Replace ``module.decode`` (the diffusers video VAE) with the tiled Neuron decode.

    The decode gets the denormalized latent from upstream, as the host decode does. Decode
    rank ``i`` decodes the tiles ``i``, ``i + ranks`` and so on. Here, rank ``i`` is the
    ``i``-th rank that decodes. Without ``rounds``, each rank decodes one tile at most (see
    ``plan_tiles``). The ``skip_ranks`` (default: ``default_skip_ranks``) decode no tile.
    With ``reserve_last_rank``, the last rank also decodes no tile if the tile size and the
    number of rounds stay the same without it. Then it can decode the audio at the same
    time. ``reserve_ranks(world)`` gives more ranks for the audio (the helper ranks of the
    audio chain split). The decode leaves them out with the last rank under the same
    condition (see ``leave_out_ranks``). ``module.decode.tile_ranks(latent_shape)`` gives the
    ranks that decode a tile. A helper rank in this set runs no audio chain.

    Rank 0 returns ``(video,)``, ``[B, 3, F, H, W]`` in [-1, 1] on the host. In a
    ``video_transport_output`` context, rank 0 returns the uint8 video ``[B, F, H, W, 3]``
    of the output transport. The other ranks return a placeholder, which the engine
    discards. The first decode builds and compiles the decoder. Each rank must call the
    decode. ``is_distributed_enabled`` tells upstream to call it on each rank. The first
    decode also has one broadcast on all ranks (``_prepare_tile_segments``). To make this
    broadcast at an earlier point where all ranks are in step, call
    ``module.decode.prepare()`` on each rank there.

    Example::

        install_neuron_tiled_video_decode(pipe.vae, ckpt, torch.bfloat16, pipe.device)
    """
    state: dict[str, Any] = {}
    # video_transport_output finds the state of the decode here.
    module._neuron_tiled_decode_state = state
    if skip_ranks is None:
        default_skip_ranks(1)  # check the format of VLLM_OMNI_NEURON_LTX2_VAE_SKIP_RANKS at load
    # Check VLLM_OMNI_NEURON_LTX2_VAE_FRAME_BANDS at load too. The decoder reads it at the
    # first decode, after the encode and the denoise of the request.
    frame_band_table()

    def _decoder():
        dec = state.get("decoder")
        if dec is None:
            from vllm_neuron.envs import get_compile_backend_name

            from vllm_omni_neuron.diffusion.models.ltx2.ltx2_video_vae import LTX2VideoDecoder

            dec = LTX2VideoDecoder.from_safetensors(checkpoint, dtype=dtype, device="cpu")
            dec = PiecewiseDecoder(dec.to(device), get_compile_backend_name())
            state["decoder"] = dec
            logger.debug("[NeuronLTX2] The video decoder of this rank is on %s.", device)
        return dec

    def prepare() -> None:
        # Get the run name of the tile segments (one broadcast, at the first call). Each
        # rank must call this function at the same time: before the decode, or in it.
        group = _host_group()
        if group is not None and "shm_run" not in state:
            _prepare_tile_segments(state, dist.get_rank(group), group)

    def _plan(
        lat_h: int, lat_w: int, world: int, rank: int = -1
    ) -> tuple[list[int], int, int, list]:
        # The tile ranks, the tile height, the tile width and the tiles at world ranks.
        skip = (
            default_skip_ranks(world)
            if skip_ranks is None
            else {r for r in skip_ranks if 0 <= r < world}
        )
        workers = [r for r in range(world) if r not in skip]
        if not workers:
            if rank == 0:
                logger.warning(
                    "[NeuronLTX2] All ranks are skip ranks. Rank 0 decodes all tiles. "
                    "Set VLLM_OMNI_NEURON_LTX2_VAE_SKIP_RANKS to fewer ranks."
                )
            workers = [0]
        # The last rank decodes the audio, and the helper ranks run audio chains. Leave them
        # out if the tiles keep their size and their number of rounds. Else try the last rank
        # only. A reserved rank with a tile decodes it after the audio (the last rank), or it
        # runs no audio chain (a helper rank, see tile_ranks).
        last = [world - 1] if reserve_last_rank else []
        helpers = [r for r in (reserve_ranks(world) if reserve_ranks else []) if r not in last]
        choices = [last + helpers, last] if helpers and last else [last + helpers]
        return leave_out_ranks(workers, choices, lat_h, lat_w, tile, overlap, rounds)

    def tile_ranks(latent_shape: Sequence[int]) -> set[int]:
        """The ranks that decode a tile of a latent of ``latent_shape`` (``[B, C, F, H, W]``).
        All ranks get the same set.

        Example::

            busy = module.decode.tile_ranks(latents.shape)  # {1, ..., 31, 48, ..., 61}
        """
        group = _host_group()
        world = dist.get_world_size(group) if group is not None else 1
        workers, _, _, tiles = _plan(int(latent_shape[-2]), int(latent_shape[-1]), world)
        return set(workers[: len(tiles)])

    def decode(*args: Any, **kwargs: Any):
        from vllm_omni_neuron import envs

        latents = args[0] if args else kwargs["z"]
        start = time.perf_counter()
        group = _host_group()
        rank = dist.get_rank(group) if group is not None else 0
        world = dist.get_world_size(group) if group is not None else 1
        # Each rank calls the decode, so each rank gets to this broadcast. _decode_output of
        # the pipeline calls prepare() at an earlier point. There, all ranks are in step, and
        # the audio rank starts its audio decode after it.
        prepare()
        # Normalize the latent again. Upstream denormalizes it before the decode, and the
        # decoder denormalizes it internally.
        mean = state.get("mean")
        if mean is None:
            state["mean"] = module.latents_mean.detach().cpu().float().view(1, -1, 1, 1, 1)
            state["std"] = module.latents_std.detach().cpu().float().view(1, -1, 1, 1, 1)
        latent = (latents.detach().cpu().float() - state["mean"]) / state["std"]
        _, _, _, lat_h, lat_w = latent.shape
        workers, th, tw, tiles = _plan(lat_h, lat_w, world, rank)
        ranks = len(workers)
        slot = workers.index(rank) if rank in workers else None
        own = list(range(slot, len(tiles), ranks)) if slot is not None else []
        shape = _tile_out_shape(latent, th, tw)
        nbytes = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
        transport = state.get("transport")
        use_shm = group is not None and state.get("shm_shared", False)
        # The tile segments leave room in /dev/shm for two uint8 outputs (see _shm_room).
        scale = shape[-1] // tw
        room = (
            sum(workers[index % ranks] != 0 for index in range(len(tiles))),
            2 * math.prod(shape[:3]) * lat_h * scale * lat_w * scale + _SHM_MARGIN,
        )
        sender = None
        if group is not None and rank != 0:
            sender = _TileSender(group, immediate=0 not in workers)
        mine, error, blend, delivered = [], None, None, 0
        try:
            if rank == 0 and transport is not None:
                # The blend thread makes the output while the tiles decode (see _FusedBlend).
                blend = _FusedBlend(
                    tiles,
                    th,
                    tw,
                    lat_h,
                    lat_w,
                    overlap,
                    shape,
                    transport["do_normalize"],
                    shared_output=envs.VLLM_OMNI_NEURON_LTX2_ZERO_COPY_OUTPUT,
                )
            # A rank with no tile builds no decoder.
            dec = _decoder() if own else None
            for i, index in enumerate(own):
                h0, w0 = tiles[index]
                piece = latent[:, :, :, h0 : h0 + th, w0 : w0 + tw].contiguous().to(dtype)
                with torch.no_grad():
                    out = dec(piece.to(device))
                view = None
                if sender is not None and use_shm:
                    view = _tile_slot(state, state["shm_run"], rank, i, nbytes, room)
                if view is not None:
                    if tuple(out.shape) != shape or out.dtype != dtype:
                        raise RuntimeError(
                            f"The video decoder gives a tile of shape {tuple(out.shape)} "
                            f"({out.dtype}). The tile plan gives {shape} ({dtype}). Examine "
                            "the decoder and the tile plan."
                        )
                    # The copy from the device goes straight into the shared memory.
                    _copy_to_host(view.view(dtype).view(shape), out)
                    sender.shm()
                elif sender is not None:
                    sender.host(out.cpu())
                else:
                    mine.append(out.cpu())
                delivered += 1
        except Exception as exc:  # noqa: BLE001 - raised after the tile exchange below
            if group is None:
                if blend is not None:
                    blend.abort()
                raise
            error = exc
        except BaseException:
            # For example, SystemExit from the signal handler of the worker. Stop the blend
            # thread, so that the output does not keep its segment in /dev/shm.
            if blend is not None:
                blend.abort()
            raise
        t_tiles = time.perf_counter()
        if group is None:
            if blend is None:
                return (blend_tiles(mine, tiles, th, tw, lat_h, lat_w, overlap),)
            try:
                for index, out in enumerate(mine):
                    blend.add(index, out)
            except BaseException:
                blend.abort()
                raise
            return (blend.finish(),)
        if rank != 0:
            # A status before each tile tells rank 0 where the tile is, or that it failed.
            sender.close(failed=len(own) - delivered)
            if error is not None:
                raise error
            from vllm_omni_neuron.diffusion.models.ltx2.pipeline_ltx2 import (
                _PLACEHOLDER_VIDEO_SHAPE,
            )

            return (torch.zeros(_PLACEHOLDER_VIDEO_SHAPE),)
        # Blend each tile in a second thread as soon as it arrives (see _FusedBlend and
        # _StreamBlend). After a failure on any rank, receive the remaining tiles too, so
        # that no rank waits for rank 0.
        if blend is None:
            try:
                blend = _StreamBlend(tiles, th, tw, lat_h, lat_w, overlap)
            except Exception as exc:  # noqa: BLE001 - raised after the tile exchange below
                error = error or exc
        gloo_shape = tuple(mine[0].shape) if mine else shape
        in_shm = 0
        try:
            for index in range(len(tiles)):
                src = workers[index % ranks]
                if src == 0:
                    if error is None:
                        blend.add(index, mine[index // ranks])
                    continue
                status, out = _recv_tile(src, gloo_shape, dtype, group)
                peer = (state, state["shm_run"], src, index // ranks, shape, dtype, nbytes)
                if status == _TILE_IN_SHM and error is None:
                    try:
                        out = _peer_tile(*peer)
                    except (OSError, ValueError) as exc:
                        error = RuntimeError(
                            f"Rank 0 could not map video tile {index} of rank {src} ({exc}). "
                            "Examine /dev/shm on this host."
                        )
                else:
                    _peer_tile(*peer, map_segment=False)
                if status not in (_TILE_OK, _TILE_IN_SHM):
                    error = error or RuntimeError(
                        f"Rank {src} could not decode video tile {index}. Examine the log of "
                        f"rank {src}."
                    )
                if out is not None and error is None:
                    blend.add(index, out)
                    in_shm += status == _TILE_IN_SHM
            if error is not None:
                raise error
        except BaseException:
            if blend is not None:
                blend.abort()
            raise
        t_collect = time.perf_counter()
        video = blend.finish()
        end = time.perf_counter()
        logger.info(
            "[NeuronLTX2] tiled video decode: %d tiles of %dx%d latent px on %d ranks "
            "(%d rounds), %.2f s (rank 0 tiles %.2f s, collect %.2f s, blend tail %.2f s; "
            "tiles: %d in shared memory, %d on gloo, %d on rank 0; %s output)",
            len(tiles),
            th,
            tw,
            ranks,
            _round_count(len(tiles), ranks),
            end - start,
            t_tiles - start,
            t_collect - t_tiles,
            end - t_collect,
            in_shm,
            len(tiles) - in_shm - len(mine),
            len(mine),
            "uint8" if transport is not None else "fp32",
        )
        return (video,)

    decode.prepare = prepare
    decode.tile_ranks = tile_ranks
    module.decode = decode
    # Upstream _decode_output calls the decode on rank 0 only, unless the VAE reports a
    # distributed decode. This decode needs each rank.
    module.is_distributed_enabled = lambda: True


@contextlib.contextmanager
def video_transport_output(module: nn.Module, do_normalize: bool) -> Iterator[bool]:
    """Let the tiled Neuron decode of ``module`` give the uint8 video of the transport.

    Use this context only around an upstream ``_decode_output`` with ``output_type="np"``.
    There, the next step after the decode is ``_prepare_video_output_for_transport``, and
    that step must pass a uint8 ``[B, F, H, W, 3]`` video through with no change. In the
    context, rank 0 returns that video, with the values of the upstream conversion (see
    ``_FusedBlend``). ``do_normalize`` is ``video_processor.config.do_normalize`` of the
    pipeline. For another decode, the context changes nothing and gives False.

    Example::

        with video_transport_output(pipe.vae, do_normalize=True):
            out = pipe._decode_output(output_type="np", ...)
    """
    state = getattr(module, "_neuron_tiled_decode_state", None)
    if state is None:
        yield False
        return
    state["transport"] = {"do_normalize": bool(do_normalize)}
    try:
        yield True
    finally:
        state.pop("transport", None)


#: The core block and the halo of an image-encode window, in latent pixels. A full
#: 1280x704 frame does not compile (NCC_EXTP003). The windowed encode is an approximation.
#: Its error against the fp32 full-frame encode is near the error of a bf16 full-frame
#: encode.
DEFAULT_ENCODE_CORE = 2
DEFAULT_ENCODE_HALO = 2
#: The dtype of the encoder head conv (``conv_in``, 48 input channels) on Neuron. The bf16
#: form of this conv has a larger rounding error on Neuron than on the CPU. The fp32 conv,
#: rounded to bf16 after the conv, has the error of the CPU bf16 conv. The other encoder
#: pieces keep the encoder dtype.
_HEAD_DTYPE = torch.float32


def plan_encode_windows(lat_h: int, lat_w: int, core: int, halo: int) -> tuple[int, int, list]:
    """The window height, the window width and the blocks of a windowed encode.

    Each block is ``((h0, h1), (w0, w1), sh, sw)``: the core rows and columns that the
    window keeps, and the window start. A window at the frame edge moves inward, so all
    windows have one shape.

    Example::

        th, tw, blocks = plan_encode_windows(16, 24, 2, 2)  # 6, 6, 96 blocks
    """
    if core <= 0:
        raise ValueError(
            f"The encode core ({core}) is not positive. Use a core of 1 or more latent pixels."
        )
    th, tw = min(core + 2 * halo, lat_h), min(core + 2 * halo, lat_w)
    blocks = []
    for h0 in range(0, lat_h, core):
        for w0 in range(0, lat_w, core):
            h1, w1 = min(h0 + core, lat_h), min(w0 + core, lat_w)
            sh = min(max(h0 - halo, 0), lat_h - th)
            sw = min(max(w0 - halo, 0), lat_w - tw)
            blocks.append(((h0, h1), (w0, w1), sh, sw))
    return th, tw, blocks


def assemble_windows(
    outputs: list[torch.Tensor], blocks: list, lat_h: int, lat_w: int
) -> torch.Tensor:
    """Put the core block of each encoded window into one latent.

    Example::

        latent = assemble_windows(outs, blocks, 16, 24)  # [B, 128, F, 16, 24]
    """
    b, c, f = outputs[0].shape[:3]
    latent = torch.zeros(b, c, f, lat_h, lat_w)
    for ((h0, h1), (w0, w1), sh, sw), out in zip(blocks, outputs):
        latent[..., h0:h1, w0:w1] = out.float()[..., h0 - sh : h1 - sh, w0 - sw : w1 - sw]
    return latent


class PiecewiseEncoder(_PiecewiseRun):
    """``LTX2VideoEncoder.forward`` as separate compiled graphs: the head, each down block
    (each residual block alone) and the tail. See ``PiecewiseDecoder``. It does not crop
    the frames, so give ``1 + 8 * k`` frames.

    Example::

        run = PiecewiseEncoder(encoder, "neuron_native_lite")
        latent = run(window)  # [B, 128, F', h, w], normalized
    """

    def __init__(self, enc: nn.Module, backend: str) -> None:
        from vllm_omni_neuron.diffusion.models.ltx2.ltx2_video_vae import patchify

        def compiled(fn, name):
            def contiguous_fn(s, _fn=fn):
                return _fn(s).contiguous()

            return torch.compile(
                contiguous_fn,
                backend=backend,
                options={
                    "model_name": f"ltx2_video_vae_enc_{name}",
                    "compiler_args": VAE_COMPILER_ARGS,
                },
            )

        n_pieces = 2 + sum(len(getattr(b, "res_blocks", [b])) for b in enc.down_blocks)
        _raise_dynamo_limits(n_pieces)
        # The head conv runs in the dtype of its weight, and the head returns the dtype of its
        # input. NeuronImageEncoder keeps this weight in fp32 (see _HEAD_DTYPE).
        head_dtype = enc.conv_in.weight.dtype
        self.head = compiled(
            lambda s: enc.conv_in(
                patchify(s, patch_size_hw=enc.patch_size, patch_size_t=1).to(head_dtype),
                causal=True,
            ).to(s.dtype),
            "head",
        )
        self.blocks = []
        for i, block in enumerate(enc.down_blocks):
            res_blocks = getattr(block, "res_blocks", None)
            if res_blocks is None:
                self.blocks.append(compiled(lambda s, b=block: b(s, causal=True), f"down{i}"))
                continue
            for j, res in enumerate(res_blocks):
                self.blocks.append(compiled(lambda s, r=res: r(s, causal=True), f"down{i}_res{j}"))
        channels = enc.config.latent_channels
        # The first latent_channels outputs are the means in the "uniform", "constant" and
        # "per_channel" log-variance modes.
        self.tail = compiled(
            lambda s: enc.per_channel_statistics.normalize(
                enc.conv_out(enc.conv_act(enc.conv_norm_out(s)), causal=True)[:, :channels]
            ),
            "tail",
        )


def _gather_on_all_ranks(mine: torch.Tensor, group: Any) -> list[torch.Tensor]:
    """All-gather one host tensor of the same shape from each rank (gloo)."""
    parts = [torch.empty_like(mine) for _ in range(dist.get_world_size(group))]
    dist.all_gather(parts, mine.contiguous(), group=group)
    return parts


class NeuronImageEncoder:
    """Encode the first-frame image of image-to-video on Neuron, in windows on all ranks.

    Each rank encodes one window of ``core + 2 * halo`` latent pixels and keeps the core
    block of the window. A window at the frame edge moves inward (see
    ``plan_encode_windows``). More windows than ranks run in rounds. Each rank gets the full
    latent. Each rank must call the encoder at the same time.

    Example::

        encode = NeuronImageEncoder(ckpt, torch.bfloat16, torch.device("neuron:0"))
        latent = encode(video)  # [B, 3, 1, H, W] in [-1, 1] -> [B, 128, 1, H/32, W/32]
    """

    def __init__(
        self,
        checkpoint: str,
        dtype: torch.dtype,
        device: torch.device,
        core: int = DEFAULT_ENCODE_CORE,
        halo: int = DEFAULT_ENCODE_HALO,
    ) -> None:
        self._checkpoint, self._dtype, self._device = checkpoint, dtype, device
        self._core, self._halo = core, halo
        self._run: PiecewiseEncoder | None = None

    def _encoder(self) -> PiecewiseEncoder:
        if self._run is None:
            from vllm_neuron.envs import get_compile_backend_name

            from vllm_omni_neuron.diffusion.models.ltx2.ltx2_video_vae import LTX2VideoEncoder

            enc = LTX2VideoEncoder.from_safetensors(
                self._checkpoint, dtype=self._dtype, device="cpu"
            )
            # Change the dtype on the host. Neuron eager mode does not copy across dtypes.
            enc.conv_in.to(_HEAD_DTYPE)
            self._run = PiecewiseEncoder(enc.to(self._device), get_compile_backend_name())
        return self._run

    @torch.no_grad()
    def __call__(self, video: torch.Tensor) -> torch.Tensor:
        start = time.perf_counter()
        scale = 32  # the spatial downscale of the VAE
        lat_h, lat_w = video.shape[-2] // scale, video.shape[-1] // scale
        th, tw, blocks = plan_encode_windows(lat_h, lat_w, self._core, self._halo)
        group = _host_group()
        rank = dist.get_rank(group) if group is not None else 0
        world = dist.get_world_size(group) if group is not None else 1
        sample = video.detach().cpu().to(self._dtype)
        outputs: list[torch.Tensor] = []
        for r0 in range(0, len(blocks), world):
            part = blocks[r0 : r0 + world]
            # A rank with no window in this round encodes the first window again, so each
            # rank sends a tensor of the same shape.
            _, _, sh, sw = part[rank] if rank < len(part) else part[0]
            window = sample[..., sh * scale : (sh + th) * scale, sw * scale : (sw + tw) * scale]
            mine, error = None, None
            try:
                mine = self._encoder()(window.contiguous().to(self._device)).cpu().float()
            except Exception as exc:  # noqa: BLE001 - raised on each rank below
                if group is None:
                    raise
                error = exc
            if group is not None:
                # Send a status first, so that no rank waits in the gather after a failure.
                failed = _gather_on_all_ranks(
                    torch.tensor([int(error is not None)], dtype=torch.int32), group
                )
                if any(int(f) for f in failed):
                    raise error or RuntimeError(
                        "The Neuron image encode failed on another rank. Examine the logs "
                        "of all ranks."
                    )
            parts = [mine] if group is None else _gather_on_all_ranks(mine, group)
            outputs += parts[: len(part)]
        latent = assemble_windows(outputs, blocks, lat_h, lat_w)
        if rank == 0:
            logger.info(
                "[NeuronLTX2] Neuron image encode: %d windows of %dx%d latent px (core %d, "
                "halo %d) on %d ranks, %.2f s",
                len(blocks),
                th,
                tw,
                self._core,
                self._halo,
                world,
                time.perf_counter() - start,
            )
        return latent


class HostImageEncoder:
    """Encode the first-frame image on the host in fp32, on rank 0, and broadcast the latent.

    Each rank must call the encoder, because the other ranks receive the broadcast.

    Example::

        encode = HostImageEncoder(ckpt)
        latent = encode(video)  # [B, 3, 1, H, W] -> [B, 128, 1, H/32, W/32]
    """

    def __init__(self, checkpoint: str) -> None:
        self._checkpoint = checkpoint

    @torch.no_grad()
    def __call__(self, video: torch.Tensor) -> torch.Tensor:
        from vllm_omni_neuron.diffusion.models.ltx2.ltx2_video_vae import LTX2VideoEncoder

        start = time.perf_counter()
        group = _host_group()
        rank = dist.get_rank(group) if group is not None else 0
        b, _, f, h, w = video.shape
        latent = torch.empty(b, 128, 1 + (f - 1) // 8, h // 32, w // 32)
        status = torch.zeros(1, dtype=torch.int32)
        error = None
        if rank == 0:
            try:
                enc = LTX2VideoEncoder.from_safetensors(
                    self._checkpoint, dtype=torch.float32, device="cpu"
                )
                latent = enc(video.detach().cpu().float()).float().contiguous()
                del enc
            except Exception as exc:  # noqa: BLE001 - raised on each rank below
                if group is None:
                    raise
                error, status[0] = exc, 1
        if group is not None:
            dist.broadcast(status, src=0, group=group)
            if status.item():
                raise error or RuntimeError(
                    "The host image encode failed on rank 0. Examine the log of rank 0."
                )
            dist.broadcast(latent, src=0, group=group)
        if rank == 0:
            logger.info(
                "[NeuronLTX2] host image encode on rank 0: %.2f s", time.perf_counter() - start
            )
        return latent
