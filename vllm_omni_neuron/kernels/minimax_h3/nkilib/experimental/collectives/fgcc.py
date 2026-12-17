# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Fine-grained collective compute (FGCC): ``all_gather(x) @ w`` (or its SwiGLU) and
``reduce_scatter(a @ w)``, each collective chunked and hidden behind the matmul.

* In-kernel all-gathers of row chunks replace a collective-permute ring, which cannot
  span a replica group of several chips with several cores each. Each gather is hidden behind the
  previous one's matmuls, and the first one behind the matmuls of the rank's own rows.
* The LNC programs split the weight's columns, each holding its share resident in SBUF, so a single
  pass over every gathered row overlaps the gathers.
* Each rank sends its rows K-major, transposed once by the program that owns them. The gathered
  rows are the stationary operand and the weight streams through them, so results leave PSUM
  token-major.
* The reduce-scatter's row chunks are each multiplied and then sent while the next one is
  multiplied, keeping ``a`` resident when it fits and loading it per row block when it does not.
* The reduce-scatter can run the AdaLN that follows it as an epilogue, on each chunk's rows as they
  arrive. Nothing hides the last chunk's collective otherwise, and the epilogue's consumer would
  have had to wait for the whole scattered result.
* On MXFP8 the whole SwiGLU FFN runs as one kernel (``allgather_mlp_reduce_scatter_mx``): its
  intermediate rows stay in SBUF, and each gather chunk's rows feed the reduce-scatter chunk that
  sends them back.
* Every statically addressed DMA runs on the hardware DGE, as nkilib's kernels issue theirs; the
  ring's runtime-indexed loads and stores keep the default.
"""

from functools import partial

import nki
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl
from nki.collectives import ReplicaGroup

from ...core.utils.allocator import sizeinbytes
from ...core.utils.kernel_assert import kernel_assert
from ...core.utils.kernel_helpers import div_ceil
from ..norm.adaln_quant import _is_table, adaln_epilogue

_P = nl.tile_size.pmax
_COL_TILE = nl.tile_size.gemm_stationary_fmax
_ROW_TILE = nl.tile_size.gemm_moving_fmax
# Weight columns streamed per matmul, each group's float32 accumulator one PSUM bank.
_OUT_GROUP_COLS = 4 * _COL_TILE
# trn2's PSUM: 8 banks of 2 KB per partition.
_PSUM_BANKS = 8
# The reduce-scatter's 512-column groups per stationary load: two passes in flight (one accumulating
# while the previous one leaves PSUM) and a bank for the token-major ``a``'s transposes fit the banks.
_SCATTER_PASS_GROUPS = (_PSUM_BANKS - 1) // 2
# Row tiles in flight: one multiplies while the next two load, across row chunks and gathers too.
_ROW_BUFFERS = 3


def _row_chunks(rows: int) -> list[int]:
    """``rows`` in stationary-tile-sized chunks, the remainder last; each chunk is one collective.

    A chunk is at most one stationary tile, and both kernels want the fewest of them: the
    reduce-scatter replays this program's whole weight share for every chunk, and a gather tile
    (:func:`_tiles` packs a chunk's gathered slices into it) costs the same matmuls however few rows
    it holds, so full chunks leave only the remainder's tiles partly empty. The remainder chunk is
    last, so the reduce-scatter's last collective, the one no later matmul hides, is the smallest.
    """
    sizes = [_COL_TILE] * (rows // _COL_TILE)
    return sizes + ([rows % _COL_TILE] if rows % _COL_TILE else [])


def _sbuf_bytes(contraction: int, cols: int, itemsize: int, num_weights: int) -> int:
    """Per-partition SBUF of one program's pass: its share of the ``num_weights`` weights, the _ROW_BUFFERS
    row tiles as loaded (the own-row transposes work in them) and two K-major copies, the token-major
    result, and the transpose identity."""
    k_tiles = div_ceil(contraction, _P)
    weight = num_weights * k_tiles * cols
    stationary = (_ROW_BUFFERS + 2) * k_tiles * _COL_TILE
    return (weight + stationary + cols + _P) * itemsize


def _weight_fits(
    contraction: int, total_cols: int, itemsize: int, sbuf_bytes: int, num_weights: int
) -> bool:
    """Whether a program keeps all ``num_weights`` [K, total_cols] weights resident: its pass over a
    row chunk's gathered slices has to fit ``sbuf_bytes`` and PSUM (one bank per weight per
    _OUT_GROUP_COLS columns). Every row chunk is at most one stationary tile (:func:`_row_chunks`),
    so the pass does not depend on the rows. Running a weight that does not fit in column chunks
    would overlap only the first chunk's pass with the gathers, so the kernel asserts instead."""
    return (
        num_weights * div_ceil(total_cols, _OUT_GROUP_COLS) <= _PSUM_BANKS
        and _sbuf_bytes(contraction, total_cols, itemsize, num_weights) <= sbuf_bytes
    )


def _tiles(slices: int, slice_rows: int) -> list[int]:
    """Near-equal slice counts of the stationary tiles over a row chunk's ``slices`` gathered slices,
    each at most _COL_TILE rows."""
    count = div_ceil(slices, _COL_TILE // slice_rows)
    base, rem = divmod(slices, count)
    return [base + 1] * rem + [base] * (count - rem)


def _transpose_rows(x, dst, program, row0, rows, contraction, k_tiles, scratch):
    """x[row0 : row0 + rows] (at most 128 rows) into this program's 128 partitions of dst, K-major:
    partition program * 128 + p, column k * rows + r holds x[row0 + r, k * 128 + p].
    ``scratch``: two SBUF tiles to work in, at least [128, contraction] and [128, k_tiles * rows]."""
    cols = k_tiles * rows
    x_sb, xt_sb = scratch[0][:, :contraction], scratch[1][:, :cols]
    nisa.dma_copy(dst=x_sb[:rows, :], src=x.ap(pattern=[[contraction, rows], [1, contraction]], offset=row0 * contraction), dge_mode=nisa.dge_mode.hwdge)
    for k in range(k_tiles):
        depth = min(_P, contraction - k * _P)
        xt_psum = nl.ndarray((_P, _P), dtype=x.dtype, buffer=nl.psum)
        nisa.nc_transpose(xt_psum[:depth, :rows], x_sb[:rows, k * _P : k * _P + depth])
        nisa.tensor_copy(dst=xt_sb[:depth, k * rows : (k + 1) * rows], src=xt_psum[:depth, :rows], engine=nisa.engine.scalar)
    stride = dst.shape[1]
    nisa.dma_copy(dst=dst.ap(pattern=[[stride, _P], [1, cols]], offset=program * _P * stride), src=xt_sb, dge_mode=nisa.dge_mode.hwdge)


def _load_weights(weights, col_start, cols, contraction, k_tiles):
    """Each of ``weights``' columns col_start .. col_start + cols in output column groups, each group
    its own tensor of k_tiles side-by-side [128, group_cols].

    The tiles load in the order the matmuls read them, k-tile by k-tile across every weight and
    group, so the first row tile starts on k-tile 0 while the rest streams in."""
    col_groups = [(g0, min(_OUT_GROUP_COLS, cols - g0)) for g0 in range(0, cols, _OUT_GROUP_COLS)]
    groups = [
        [nl.ndarray((_P, k_tiles * group_cols), dtype=w.dtype, buffer=nl.sbuf) for _, group_cols in col_groups]
        for w in weights
    ]
    for k in range(k_tiles):
        depth = min(_P, contraction - k * _P)
        for w, w_groups in zip(weights, groups):
            total_cols = w.shape[1]
            for (g0, group_cols), w_sb in zip(col_groups, w_groups):
                nisa.dma_copy(
                    dst=w_sb[:depth, k * group_cols : (k + 1) * group_cols],
                    src=w.ap(pattern=[[total_cols, depth], [1, group_cols]], offset=k * _P * total_cols + col_start + g0),
                    dge_mode=nisa.dge_mode.hwdge,
                )
    return groups


def _load_tile(recv, buf, j0, slices, cols):
    """Gathered slices j0 .. j0 + slices of one row chunk, ``cols`` K-major columns each, into
    ``buf``, slice-major as gathered: each slice's rows load as one contiguous run."""
    stride = recv.shape[1]
    nisa.dma_copy(
        dst=buf.ap(pattern=[[buf.shape[1], _P], [cols, slices], [1, cols]]),
        src=recv.ap(pattern=[[stride, _P], [_P * stride, slices], [1, cols]], offset=j0 * _P * stride),
        dge_mode=nisa.dge_mode.hwdge,
    )


def _k_major(buf, slices, slice_rows, k_tiles):
    """A row tile of ``slices`` gathered slices, loaded slice-major, K-major (k-tile k's rows of every slice side by
    side, at columns k * tile_rows ..): the stationary operand takes one free dimension. A single slice already is."""
    if slices == 1:
        return buf
    tile_rows, slice_cols = slices * slice_rows, k_tiles * slice_rows
    rows_sb = nl.ndarray((_P, k_tiles * _COL_TILE), dtype=buf.dtype, buffer=nl.sbuf)
    for j in range(slices):
        nisa.tensor_copy(
            dst=rows_sb.ap(pattern=[[rows_sb.shape[1], _P], [tile_rows, k_tiles], [1, slice_rows]], offset=j * slice_rows),
            src=buf.ap(pattern=[[buf.shape[1], _P], [slice_rows, k_tiles], [1, slice_rows]], offset=j * slice_cols),
        )
    return rows_sb


def _matmul_tile(rows_sb, weight_groups, tile_rows, contraction, k_tiles, cols, dtype):
    """K-major ``rows_sb`` (:func:`_k_major`) as the stationary operand times each resident weight share of
    ``weight_groups`` (:func:`_load_weights`), one 512-column group per matmul, and with gate and up their SwiGLU; per
    k-tile one stationary load serves every group. Returns the token-major result tile."""
    groups = [(g * _OUT_GROUP_COLS, min(_OUT_GROUP_COLS, cols - g * _OUT_GROUP_COLS)) for g in range(len(weight_groups[0]))]
    accs = [[nl.ndarray((_P, _OUT_GROUP_COLS), dtype=nl.float32, buffer=nl.psum) for _ in groups] for _ in weight_groups]
    for k in range(k_tiles):
        depth = min(_P, contraction - k * _P)
        stationary = rows_sb[:depth, k * tile_rows : (k + 1) * tile_rows]
        for w_list, acc_list in zip(weight_groups, accs):
            for (g0, group_cols), w_sb, acc in zip(groups, w_list, acc_list):
                nisa.nc_matmul(
                    dst=acc[:tile_rows, :group_cols],
                    stationary=stationary,
                    moving=w_sb[:depth, k * group_cols : (k + 1) * group_cols],
                    accumulate=k > 0,
                )
    res = nl.ndarray((_P, cols), dtype=dtype, buffer=nl.sbuf)
    for g, (g0, group_cols) in enumerate(groups):
        dst = res[:tile_rows, g0 : g0 + group_cols]
        if len(weight_groups) == 1:
            nisa.tensor_copy(dst=dst, src=accs[0][g][:tile_rows, :group_cols])
        else:
            nisa.activation(dst=dst, op=nl.silu, data=accs[0][g][:tile_rows, :group_cols])
            nisa.tensor_tensor(dst=dst, data1=dst, data2=accs[1][g][:tile_rows, :group_cols], op=nl.multiply)
    return res


def _load_slices(buf, source, kind, members, cols, num_ranks, programs):
    """A row tile's gathered BF16 slices into ``buf``, slice-major as gathered, ``cols`` K-major columns each: a local or
    static tile's slices are consecutive and load as one DMA, a ring tile's members (at runtime ranks) one each."""
    if kind != "ring":
        _load_tile(source, buf, members[0][1] if kind == "local" else members[0], len(members), cols)
        return
    stride = source.shape[1]
    by_rank = source.reshape((num_ranks, programs * _P, stride))
    for t, (rank, owner) in enumerate(members):
        nisa.dma_copy(
            dst=buf.ap(pattern=[[buf.shape[1], _P], [1, cols]], offset=t * cols),
            src=by_rank.ap(pattern=[[stride, _P], [1, cols]], offset=owner * _P * stride, scalar_offset=rank, indirect_dim=0),
        )


def _store_rows(res, out, out_by_rank, members, rows, row_off, slice_rows, col_start, cols):
    """A row tile's token-major result, each slice's rows stored as they are: gathered slot j at j * rows + row_off of
    ``out``, (rank, owner) with the rank in a 1x1 index tile at owner * rows + row_off of that rank in ``out_by_rank``
    [R, m, N]."""
    total_cols = out.shape[1]
    pattern = [[total_cols, slice_rows], [1, cols]]
    for j, member in enumerate(members):
        src = res[j * slice_rows : (j + 1) * slice_rows, :cols]
        if isinstance(member, int):
            dst = out.ap(pattern=pattern, offset=(member * rows + row_off) * total_cols + col_start)
            nisa.dma_copy(dst=dst, src=src, dge_mode=nisa.dge_mode.hwdge)
        else:
            rank, owner = member
            dst = out_by_rank.ap(
                pattern=pattern, offset=(owner * rows + row_off) * total_cols + col_start, scalar_offset=rank, indirect_dim=0
            )
            nisa.dma_copy(dst=dst, src=src)


@nki.jit
def allgather_matmul(x: nl.NkiTensor, w: nl.NkiTensor, groups: tuple) -> nl.NkiTensor:
    """``all_gather(x) @ w`` over a replica group.

    Args:
        x (nl.NkiTensor): [m, K], this rank's rows; m divides by the LNC program count.
        w (nl.NkiTensor): [K, N], this rank's weight columns; N divides by the LNC program count.
        groups (tuple): Every replica group's ranks, in ``all_gather`` order.

    Returns:
        out (nl.NkiTensor): [R * m, N] in shared HBM, group rank i's rows at [i * m, (i + 1) * m).
    """
    return _allgather_matmul(x, [w], None, groups)


@nki.jit
def allgather_swiglu(x: nl.NkiTensor, w_gate: nl.NkiTensor, w_up: nl.NkiTensor, groups: tuple) -> nl.NkiTensor:
    """``silu(all_gather(x) @ w_gate) * (all_gather(x) @ w_up)`` over a replica group.

    Args:
        x (nl.NkiTensor): [m, K], this rank's rows; m divides by the LNC program count.
        w_gate (nl.NkiTensor): [K, N], this rank's gate columns; N divides by the LNC program count.
        w_up (nl.NkiTensor): [K, N], this rank's up columns.
        groups (tuple): Every replica group's ranks, in ``all_gather`` order.

    Returns:
        out (nl.NkiTensor): [R * m, N] in shared HBM, group rank i's rows at [i * m, (i + 1) * m).
    """
    kernel_assert(tuple(w_up.shape) == tuple(w_gate.shape), f"w_up is {w_up.shape} but w_gate is {w_gate.shape}")
    return _allgather_matmul(x, [w_gate, w_up], None, groups)


def _allgather_matmul(x, weights, scales, groups, prologue=None, down=None):
    """``all_gather(x)`` times ``weights`` (one, or SwiGLU's gate and up) on the BF16 matmul, or with ``scales`` (each
    weight's column dequant scales) on the MX matmul; with ``prologue`` (:func:`allgather_qkv_norm_rope`), a fused
    [Q | K | V] weight's attention prologue runs in the eviction; with ``down`` (:func:`allgather_mlp_reduce_scatter_mx`),
    each SwiGLU row tile multiplies on into the down projection and its reduce-scatter (:func:`_mx_down_scatter`).

    Each program sends its rows K-major once per row chunk: BF16 as they are, or MXFP8 as one FP8 buffer of the words
    and block scales the matmul reads (:func:`_mx_slice_layout`), one collective per chunk. BF16 row tiles load slice-major, each slice's rows one
    contiguous run, and are copied K-major on chip; MXFP8 ones load by DMA straight into the matmul's layout, which
    moves the FP8 words as bits."""
    mx = scales is not None
    rows_per_rank, contraction = x.shape
    if mx:
        _mx_check(contraction, weights[0])
        total_cols = weights[0].shape[1]
    else:
        w_rows, total_cols = weights[0].shape
        kernel_assert(w_rows == contraction, f"x is [m, {contraction}] but w is [{w_rows}, N]")
    num_ranks = len(groups[0])

    sharded = nl.program_ndim() == 1
    programs = nl.num_programs(0) if sharded else 1
    program = nl.program_id(0) if sharded else 0
    kernel_assert(rows_per_rank % programs == 0, f"m={rows_per_rank} does not split over {programs} LNC programs")
    kernel_assert(total_cols % programs == 0, f"N={total_cols} does not split over {programs} LNC programs")
    rows = rows_per_rank // programs
    program_cols = total_cols // programs
    num_slices = num_ranks * programs
    sizes = _row_chunks(rows)
    # This program's output (column, width) segments.
    segments = [(program * program_cols, program_cols)]
    if prologue is not None:
        kernel_assert(len(weights) == 1 and programs == 2, "the Q/K prologue needs one weight on 2 LNC programs")
        segments = _qkv_segments(total_cols, program, prologue[2] * prologue[3])
    if mx:
        banks = len(weights) * sum(div_ceil(cols, _OUT_GROUP_COLS) for _, cols in segments)
        kernel_assert(banks <= _PSUM_BANKS, f"N={total_cols} exceeds the PSUM banks")
    else:
        kernel_assert(
            _weight_fits(contraction, program_cols, sizeinbytes(weights[0].dtype), nl.tile_size.sbuf_fmax_bytes, len(weights)),
            f"[{rows_per_rank}, {contraction}] @ [{contraction}, {total_cols}] does not keep the weight resident",
        )
    k_tiles = div_ceil(contraction, _MX_TILE if mx else _P)
    group = ReplicaGroup(groups)

    if down is None:
        out = nl.ndarray((num_ranks * rows_per_rank, total_cols), dtype=x.dtype, buffer=nl.shared_hbm)
    # The row tiles in flight: BF16 rows, or MXFP8 words and block scales.
    if mx:
        bufs = [[nl.ndarray((_P, k_tiles, _COL_TILE), dtype=dtype, buffer=nl.sbuf) for dtype in (nl.float32, nl.uint8)] for _ in range(_ROW_BUFFERS)]
        x_sb = nl.ndarray((_P, contraction), dtype=x.dtype, buffer=nl.sbuf)
        q = nl.ndarray((_P, k_tiles, _MX_TILE), dtype=x.dtype, buffer=nl.sbuf)
    else:
        bufs = [[nl.ndarray((_P, k_tiles * _COL_TILE), dtype=x.dtype, buffer=nl.sbuf)] for _ in range(_ROW_BUFFERS)]
        # The own-row transposes work in the row buffers, which leaves SBUF room for a second weight.
        scratch = (bufs[-1][0], bufs[-2][0])
    prefix = "fgcc_mx" if mx else "fgcc"
    gathered, row_off = [], 0
    for c, slice_rows in enumerate(sizes):
        if mx:
            # One FP8 buffer per chunk: each slice's words and block scales (_mx_slice_layout), one collective.
            nbytes = _mx_slice_layout(contraction, k_tiles, slice_rows)[2]
            srcs = [nl.ndarray((programs, nbytes), dtype=nl.float8_e4m3fn, buffer=nl.shared_hbm, name=f"{prefix}_src_{c}")]
            recvs = [nl.ndarray((num_slices, nbytes), dtype=nl.float8_e4m3fn, buffer=nl.shared_hbm, name=f"{prefix}_recv_{c}")]
            # The row buffers are free until the schedule's first load.
            _mx_send_rows(x, srcs[0], program, program * rows + row_off, slice_rows, contraction, k_tiles, x_sb, q, bufs[-1])
        else:
            cols = k_tiles * slice_rows
            srcs = [nl.ndarray((programs * _P, cols), dtype=x.dtype, buffer=nl.shared_hbm, name=f"{prefix}_src_{c}_0")]
            recvs = [nl.ndarray((num_slices * _P, cols), dtype=x.dtype, buffer=nl.shared_hbm, name=f"{prefix}_recv_{c}_0")]
            _transpose_rows(x, srcs[0], program, program * rows + row_off, slice_rows, contraction, k_tiles, scratch)
        gathered.append((c, recvs, srcs, row_off, slice_rows))
        row_off += slice_rows
        for src, recv in zip(srcs, recvs):
            if programs > 1:
                # The gather moves both programs' slices.
                nisa.core_barrier(src, tuple(range(programs)))
            ncc.all_gather(dsts=[recv], srcs=[src], replica_group=group, collective_dim=0)

    # The first gather's tiles start with this rank's own slices (both programs'), read from src, so
    # the matmuls run while that gather is in flight; then its remote slices in ring order after this
    # rank, at runtime ranks. The later gathers are hidden behind the earlier matmuls and keep the
    # static order.
    # The ring ranks live in 1x1 SBUF index tiles that each DMA reads its offset from: registers would
    # stay live across the graph's kernels, and each engine sequencer has 64.
    me = ncc.self_index_in_replica_group(group)
    ring = [nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf) for _ in range(num_ranks)]
    for i, tile in enumerate(ring):
        nisa.scalar_store(tile, (me + i) % num_ranks if i else me)
    me, remote = ring[0], ring[1:]
    if down is None:
        out_by_rank = out.reshape((num_ranks, rows_per_rank, total_cols))
    schedule = []
    c, recvs, srcs, row_off, slice_rows = gathered[0]
    owner = 0
    for slices in _tiles(programs, slice_rows):
        schedule.append(("local", c, srcs, row_off, slice_rows, [(me, o) for o in range(owner, owner + slices)]))
        owner += slices
    members = [(rank, o) for rank in remote for o in range(programs)]
    j0 = 0
    for slices in _tiles(len(members), slice_rows):
        schedule.append(("ring", c, recvs, row_off, slice_rows, members[j0 : j0 + slices]))
        j0 += slices
    for c, recvs, srcs, row_off, slice_rows in gathered[1:]:
        j0 = 0
        for slices in _tiles(num_slices, slice_rows):
            schedule.append(("static", c, recvs, row_off, slice_rows, list(range(j0, j0 + slices))))
            j0 += slices

    if mx:
        resident = [
            [(_mx_load_weight(w, col, cols, contraction, k_tiles), _mx_load_column_scale(s, col, cols)) for w, s in zip(weights, scales)]
            for col, cols in segments
        ]
        # The fused down projection's matmuls stream _MX_BANK_COLS weight columns.
        neutral = _mx_neutral_scales(_OUT_GROUP_COLS if down is None else _MX_BANK_COLS)
    else:
        resident = [_load_weights(weights, col, cols, contraction, k_tiles) for col, cols in segments]
    if prologue is not None:
        q_gamma, k_gamma, num_heads, head_dim, eps, cos, sin = prologue
        rotary = cos.shape[1]
        gamma_sb = _load_gamma(q_gamma if program == 0 else k_gamma, num_heads, head_dim)
        eps_sb = nl.ndarray((_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(eps_sb, eps)
        scratch = nl.ndarray((_P, head_dim), dtype=nl.bfloat16, buffer=nl.sbuf)
        f32_tiles = [nl.ndarray((_P, head_dim), dtype=nl.float32, buffer=nl.sbuf) for _ in range(3)]
    if down is not None:
        down_step, finish = _mx_down_scatter(x, down, gathered, schedule, rows, program_cols, num_ranks, programs, program, group, neutral)
    barriered = set()

    def load(i):
        kind, c, sources, _, slice_rows, members = schedule[i]
        tile = bufs[i % _ROW_BUFFERS]
        if kind != "local" and programs > 1 and c not in barriered:
            # Each program reads the other's gathered slices; src's core barrier, before its gather,
            # already covers both programs' own slices.
            for source in sources:
                nisa.core_barrier(source, tuple(range(programs)))
            barriered.add(c)
        if mx:
            _mx_load_slices(tile, sources[0], kind, members, slice_rows, contraction, k_tiles, num_ranks, programs)
        else:
            _load_slices(tile[0], sources[0], kind, members, k_tiles * slice_rows, num_ranks, programs)

    for i in range(min(_ROW_BUFFERS - 1, len(schedule))):
        load(i)
    for i, (kind, _, _, row_off, slice_rows, members) in enumerate(schedule):
        if i + _ROW_BUFFERS - 1 < len(schedule):
            load(i + _ROW_BUFFERS - 1)
        tile, tile_rows = bufs[i % _ROW_BUFFERS], len(members) * slice_rows
        if not mx:
            rows_sb = _k_major(tile[0], len(members), slice_rows, k_tiles)
        if prologue is not None:
            rope_sb = [_load_rope_rows(t, kind, members, rows, row_off, slice_rows, rotary, num_ranks, programs) for t in (cos, sin)]
        for s, (col, cols) in enumerate(segments):
            if mx:
                res = _mx_matmul_tile(tile, resident[s], neutral, tile_rows, contraction, k_tiles, cols)
            else:
                res = _matmul_tile(rows_sb, resident[s], tile_rows, contraction, k_tiles, cols, x.dtype)
            if prologue is not None and s == 0:
                # The Q (program 0) or K (program 1) block: whole heads, so the prologue runs here.
                _qk_norm_rope(res, tile_rows, num_heads, head_dim, gamma_sb, eps_sb, *rope_sb, rotary, scratch, f32_tiles)
            if down is not None:
                down_step(i, res)
                continue
            _store_rows(res, out, out_by_rank, members, rows, row_off, slice_rows, col, cols)

    return out if down is None else finish()


def _scatter_bytes(contraction: int, rows: int, cols: int, itemsize: int, transpose_a: bool, a_resident: bool) -> int:
    """Per-partition SBUF of one ``matmul_reduce_scatter`` plan: this program's weight columns, ``a``
    (all of it when resident and K-major, else one row block: K-major as loaded, or token-major with
    its transpose and the transpose identity), the result tile of this program's columns and the
    zero tile."""
    k_tiles = div_ceil(contraction, _P)
    if transpose_a:
        a_cols = k_tiles * (rows if a_resident else _COL_TILE)
    else:
        a_cols = contraction + k_tiles * _COL_TILE + _P
    return (k_tiles * cols + a_cols + cols + _ROW_TILE) * itemsize


def _scatter_plan(
    contraction: int, rows: int, program_cols: int, itemsize: int, transpose_a: bool, sbuf_bytes: int
) -> bool | None:
    """``matmul_reduce_scatter``'s plan: whether K-major ``a`` stays resident in SBUF beside this
    program's weight columns, or None when not even one row block of ``a`` fits beside them. Running
    the weight in column pieces instead would reload every piece for every row chunk, so the kernel
    asserts instead.
    """
    for a_resident in ((True, False) if transpose_a else (False,)):
        if _scatter_bytes(contraction, rows, program_cols, itemsize, transpose_a, a_resident) <= sbuf_bytes:
            return a_resident
    return None


def _epilogue_view(vec, row0: int, rows: int, cols, row_indices=None):
    """``vec``'s rows ``row0 .. row0 + rows`` in the column window ``cols``, or for a per-hidden vector
    ([N] or [1, N]) or a table ``row_indices`` gathers from, all its rows there."""
    if vec is None:
        return vec
    if len(vec.shape) == 1:
        vec = vec.reshape((1, vec.shape[0]))
    if vec.shape[0] == 1 or _is_table(vec, row_indices):
        return vec[:, cols]
    return vec[nl.ds(row0, rows), cols]


def _row_sum_sq(sum_sq, rows: int, tile: int, programs: int, program: int, name: str):
    """Each row's sum of squares over every program's columns, from this program's over its own, for
    token tile ``tile``: the programs swap their partial sums through shared HBM and add them in
    program order, so both scale their columns of a row by the same statistic."""
    shared = nl.ndarray((programs * rows, 1), dtype=nl.float32, buffer=nl.shared_hbm, name=f"{name}_{tile}")
    nisa.dma_copy(dst=shared[nl.ds(program * rows, rows), :], src=sum_sq[0:rows, 0:1], dge_mode=nisa.dge_mode.hwdge)
    nisa.core_barrier(shared, tuple(range(programs)))
    total = nl.ndarray((_P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=total[0:rows, 0:1], src=shared[0:rows, :], dge_mode=nisa.dge_mode.hwdge)
    for q in range(1, programs):
        part = nl.ndarray((_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=part[0:rows, 0:1], src=shared[nl.ds(q * rows, rows), :], dge_mode=nisa.dge_mode.hwdge)
        nisa.tensor_tensor(dst=total[0:rows, 0:1], data1=total[0:rows, 0:1], data2=part[0:rows, 0:1], op=nl.add)
    return total


def _k_major_block(a, row0, rows, contraction, k_tiles):
    """K-major a[:, row0 : row0 + rows] (``a`` is [K, S]) as [128, k_tiles, rows], for when all of ``a``
    does not fit SBUF."""
    total = a.shape[1]
    block = nl.ndarray((_P, k_tiles, _COL_TILE), dtype=a.dtype, buffer=nl.sbuf)
    for k in range(k_tiles):
        depth = min(_P, contraction - k * _P)
        nisa.dma_copy(dst=block[:depth, k, :rows], src=a.ap(pattern=[[total, depth], [1, rows]], offset=k * _P * total + row0), dge_mode=nisa.dge_mode.hwdge)
    return block


def _transposed_block(a, row0, rows, contraction, k_tiles):
    """a[row0 : row0 + rows] as [128, k_tiles, rows], K-major."""
    a_sb = nl.ndarray((_P, contraction), dtype=a.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=a_sb[:rows, :], src=a.ap(pattern=[[contraction, rows], [1, contraction]], offset=row0 * contraction), dge_mode=nisa.dge_mode.hwdge)
    block = nl.ndarray((_P, k_tiles, _COL_TILE), dtype=a.dtype, buffer=nl.sbuf)
    for k in range(k_tiles):
        depth = min(_P, contraction - k * _P)
        at_psum = nl.ndarray((_P, _P), dtype=a.dtype, buffer=nl.psum)
        nisa.nc_transpose(at_psum[:depth, :rows], a_sb[:rows, k * _P : k * _P + depth])
        nisa.tensor_copy(dst=block[:depth, k, :rows], src=at_psum[:depth, :rows], engine=nisa.engine.scalar)
    return block


@nki.jit
def matmul_reduce_scatter(
    a: nl.NkiTensor,
    w: nl.NkiTensor,
    groups: tuple,
    padded_rows: int,
    transpose_a: bool = False,
    adaln=None,
    residual: nl.NkiTensor = None,
    mul: nl.NkiTensor = None,
    add: nl.NkiTensor = None,
    gate: nl.NkiTensor = None,
    row_indices: nl.NkiTensor = None,
) -> nl.NkiTensor:
    """``reduce_scatter(a @ w)`` over a replica group, scattered along the rows, with each row chunk's
    reduce-scatter hidden behind the next chunk's matmul, and optionally the following AdaLN fused
    into the kernel as an epilogue over the scattered rows.

    Each LNC program multiplies all of ``a`` by its half of the weight columns; ``a``'s rows are the
    stationary operand (one chunk of a destination's rows per tile, :func:`_row_chunks`) and the
    weight streams in 512-column groups, one stationary load per k-tile serving _SCATTER_PASS_GROUPS
    of them, so results land token-major in the send buffer. ``_scatter_plan`` says whether ``a``
    stays resident in SBUF beside the weight share.

    With ``adaln``, each chunk's rows run ``Norm(residual + gate * scattered) * mul + add``
    (:func:`adaln_epilogue`) where the plain kernel would copy them out, so the last chunk's
    reduce-scatter — the one no matmul hides — overlaps the earlier chunks' epilogues, and the
    consumer no longer waits for the whole scattered result. Each program runs it on its own columns
    of the chunk's rows, reading nothing the other program wrote; with RMSNorm the two add their
    per-row sums of squares (:func:`_row_sum_sq`) before scaling. Only RMSNorm's statistic is
    exchanged, so LayerNorm is not supported in the epilogue.

    Args:
        a (nl.NkiTensor): [S, K], or with ``transpose_a`` [K, S]; S <= padded_rows.
        w (nl.NkiTensor): [K, N], this rank's weight rows; N divides by the LNC program count.
        groups (tuple): Every replica group's ranks, in ``reduce_scatter`` order.
        padded_rows (int): R * m; rows S .. padded_rows are zero.
        transpose_a (bool): ``a`` is given K-major.
        adaln (AdaLNQuantKernelArgs): The epilogue's norm and modulation, or None for the plain
            reduce-scatter. Requires ``residual``.
        residual (nl.NkiTensor): [m, N] residual the epilogue adds the gated rows to.
        mul (nl.NkiTensor): [m, N], [1, N] or [N] modulation applied after the norm, or None.
        add (nl.NkiTensor): [m, N], [1, N] or [N] modulation added after ``mul``, or None.
        gate (nl.NkiTensor): [m, N], [1, N] or [N] scale on the scattered rows before the residual
            add, or None for a plain add.
        row_indices (nl.NkiTensor): [m, 1] int32 table row per scattered row, or None. With it, a
            multi-row ``mul`` / ``add`` / ``gate`` is a [T, N] table the epilogue gathers from.

    Returns:
        out (nl.NkiTensor): [m, N] in shared HBM, this rank's rows of the group sum; with ``adaln``,
            ``(residual_out, modulated)`` — the epilogue's residual sum and its modulated output,
            which hold the same rows when the epilogue neither normalizes nor modulates.
    """
    return _matmul_reduce_scatter(
        a, w, None, groups, padded_rows, transpose_a, adaln, residual, mul, add, gate, row_indices
    )


def _matmul_reduce_scatter(a, w, w_scale, groups, padded_rows, transpose_a, adaln, residual, mul, add, gate, row_indices):
    """:func:`matmul_reduce_scatter`, or with ``w_scale`` :func:`matmul_reduce_scatter_mx`: each row chunk's
    destination blocks multiply (:func:`_scatter_blocks`, :func:`_mx_scatter_blocks`) into its send buffer, whose
    reduce-scatter then runs behind the next chunk's matmuls."""
    mx = w_scale is not None
    contraction, rows = a.shape if transpose_a else a.shape[::-1]
    if mx:
        _mx_check(contraction, w)
        total_cols = w.shape[1]
    else:
        w_rows, total_cols = w.shape
        kernel_assert(w_rows == contraction, f"a is [{contraction}, S] but w is [{w_rows}, N]")
    num_ranks = len(groups[0])
    kernel_assert(padded_rows % num_ranks == 0 and rows <= padded_rows, f"{rows} rows do not pad to {padded_rows} over {num_ranks} ranks")
    m = padded_rows // num_ranks

    sharded = nl.program_ndim() == 1
    programs = nl.num_programs(0) if sharded else 1
    program = nl.program_id(0) if sharded else 0
    kernel_assert(total_cols % programs == 0, f"N={total_cols} does not split over {programs} LNC programs")
    program_cols = total_cols // programs
    col0 = program * program_cols
    group = ReplicaGroup(groups)

    _check_epilogue(adaln, residual, row_indices, m, total_cols, a.dtype)

    if mx:
        block = _mx_scatter_blocks(a, w, w_scale, rows, m, num_ranks, col0, program_cols, contraction, transpose_a)
    else:
        block = _scatter_blocks(a, w, rows, col0, program_cols, contraction, transpose_a)
    zeros = nl.ndarray((_P, _ROW_TILE), dtype=a.dtype, buffer=nl.sbuf)
    nisa.memset(zeros, 0.0)

    out, residual_out = _scatter_outputs(m, total_cols, a.dtype, adaln, residual)

    prefix = "fgcc_mx_rs" if mx else "fgcc_rs"
    received, off = [], 0
    col_groups = [(g, min(_ROW_TILE, program_cols - g)) for g in range(0, program_cols, _ROW_TILE)]
    for c, s in enumerate(_row_chunks(m)):
        send = nl.ndarray((num_ranks * s, total_cols), dtype=a.dtype, buffer=nl.shared_hbm, name=f"{prefix}_send_{c}")
        for b in range(num_ranks):
            row0 = b * m + off
            valid = max(0, min(s, rows - row0))
            if valid:
                # Each block leaves PSUM into one tile of this program's columns, so it stores with one
                # DMA, as the gather's tiles store theirs.
                nisa.dma_copy(
                    dst=send.ap(pattern=[[total_cols, valid], [1, program_cols]], offset=b * s * total_cols + col0),
                    src=block(b, row0, off, valid)[:valid, :program_cols],
                    dge_mode=nisa.dge_mode.hwdge,
                )
            if valid < s:
                # SP pad rows reduce to zero.
                for g, group_cols in col_groups:
                    nisa.dma_copy(
                        dst=send.ap(pattern=[[total_cols, s - valid], [1, group_cols]], offset=(b * s + valid) * total_cols + col0 + g),
                        src=zeros[: s - valid, :group_cols],
                        dge_mode=nisa.dge_mode.hwdge,
                    )
        received.append((_reduce_scatter(send, s, group, programs, f"{prefix}_recv_{c}"), 0, off, s))
        off += s

    return _finish_scatter(
        received, out, residual_out, col0, program_cols, programs, program, adaln, residual, mul, add, gate, row_indices
    )


def _check_epilogue(adaln, residual, row_indices, m, total_cols, dtype):
    """The AdaLN epilogue's inputs against the [m, total_cols] scattered rows of ``dtype``."""
    if adaln is None:
        return
    kernel_assert(residual is not None, "the AdaLN epilogue needs the residual rows")
    kernel_assert(tuple(residual.shape) == (m, total_cols), f"residual is {residual.shape} but the scattered rows are [{m}, {total_cols}]")
    # The epilogue computes in the scattered rows' dtype and stores the residual sum from the
    # same tile, so a residual of another dtype would store across dtypes.
    kernel_assert(residual.dtype == dtype, f"residual is {residual.dtype} but the scattered rows are {dtype}")
    if row_indices is not None:
        kernel_assert(tuple(row_indices.shape) == (m, 1), f"row_indices is {row_indices.shape} but the scattered rows are [{m}, 1]")


def _scatter_outputs(m, total_cols, dtype, adaln, residual):
    """The scattered [m, total_cols] rows' ``out`` in shared HBM, and with ``adaln`` the epilogue's ``residual_out``."""
    out = nl.ndarray((m, total_cols), dtype=dtype, buffer=nl.shared_hbm)
    # The epilogue's two stores need two tensors, even when both hold the same rows: one tensor
    # passed as both destinations crashes the compiler.
    residual_out = nl.ndarray((m, total_cols), dtype=residual.dtype, buffer=nl.shared_hbm) if adaln is not None else None
    return out, residual_out


def _reduce_scatter(send, rows, group, programs, name):
    """``send``'s reduce-scatter over ``group`` into a new [rows, N] tensor in shared HBM, once every program has
    written its columns."""
    if programs > 1:
        # The reduce-scatter moves both programs' columns.
        nisa.core_barrier(send, tuple(range(programs)))
    recv = nl.ndarray((rows, send.shape[1]), dtype=send.dtype, buffer=nl.shared_hbm, name=name)
    ncc.reduce_scatter(dsts=[recv], srcs=[send], op=nl.add, replica_group=group, collective_dim=0)
    return recv


def _scatter_blocks(a, w, rows, col0, program_cols, contraction, transpose_a):
    """:func:`_matmul_reduce_scatter`'s ``block(b, row0, off, valid)`` on BF16, as :func:`matmul_reduce_scatter`
    describes: rows row0 .. row0 + valid of ``a`` times this program's weight columns, a token-major tile."""
    k_tiles = div_ceil(contraction, _P)
    a_resident = _scatter_plan(contraction, rows, program_cols, sizeinbytes(w.dtype), transpose_a, nl.tile_size.sbuf_fmax_bytes)
    kernel_assert(a_resident is not None, f"[{rows}, {contraction}] @ [{contraction}, {w.shape[1]}] does not fit SBUF with the weight resident")

    a_sb = nl.ndarray((_P, k_tiles, rows), dtype=a.dtype, buffer=nl.sbuf) if a_resident else None
    w_sb = nl.ndarray((_P, k_tiles, program_cols), dtype=w.dtype, buffer=nl.sbuf)
    total_cols = w.shape[1]
    for k in range(k_tiles):
        depth = min(_P, contraction - k * _P)
        if a_resident:
            nisa.dma_copy(dst=a_sb[:depth, k, :], src=a.ap(pattern=[[rows, depth], [1, rows]], offset=k * _P * rows), dge_mode=nisa.dge_mode.hwdge)
        nisa.dma_copy(
            dst=w_sb[:depth, k, :],
            src=w.ap(pattern=[[total_cols, depth], [1, program_cols]], offset=k * _P * total_cols + col0),
            dge_mode=nisa.dge_mode.hwdge,
        )
    col_groups = [(g, min(_ROW_TILE, program_cols - g)) for g in range(0, program_cols, _ROW_TILE)]

    def block(b, row0, off, valid):
        rows_sb = None
        if not a_resident:
            rows_sb = (_k_major_block if transpose_a else _transposed_block)(a, row0, valid, contraction, k_tiles)
        res = nl.ndarray((_P, program_cols), dtype=a.dtype, buffer=nl.sbuf)
        for p0 in range(0, len(col_groups), _SCATTER_PASS_GROUPS):
            passes = col_groups[p0 : p0 + _SCATTER_PASS_GROUPS]
            # Per k-tile one stationary load serves every group of the pass, each accumulating in its own PSUM bank.
            accs = [nl.ndarray((_P, _ROW_TILE), dtype=nl.float32, buffer=nl.psum) for _ in passes]
            for k in range(k_tiles):
                depth = min(_P, contraction - k * _P)
                stationary = a_sb[:depth, k, row0 : row0 + valid] if a_resident else rows_sb[:depth, k, :valid]
                for (g, group_cols), acc in zip(passes, accs):
                    nisa.nc_matmul(
                        dst=acc[:valid, :group_cols],
                        stationary=stationary,
                        moving=w_sb[:depth, k, g : g + group_cols],
                        accumulate=k > 0,
                    )
            for j, (g, group_cols) in enumerate(passes):
                nisa.tensor_copy(dst=res[:valid, g : g + group_cols], src=accs[j][:valid, :group_cols])
        return res

    return block


def _finish_scatter(
    received, out, residual_out, col0, program_cols, programs, program, adaln, residual, mul, add, gate, row_indices
):
    """Each received chunk (recv, its first row in recv, its first row in ``out``, rows) into ``out``, or through the
    AdaLN epilogue into ``out`` and ``residual_out``.

    After every reduce-scatter is issued, so no copy queues ahead of a later chunk's stores. The epilogue takes the
    copy's place, on this program's own columns of every row of the chunk."""
    total_cols = out.shape[1]
    window = nl.ds(col0, program_cols)
    for c, (recv, r0, off, s) in enumerate(received):
        if adaln is None:
            nisa.dma_copy(
                dst=out.ap(pattern=[[total_cols, s], [1, program_cols]], offset=off * total_cols + col0),
                src=recv.ap(pattern=[[total_cols, s], [1, program_cols]], offset=r0 * total_cols + col0),
                dge_mode=nisa.dge_mode.hwdge,
            )
            continue
        row_sum = None
        if programs > 1:
            row_sum = partial(_row_sum_sq, programs=programs, program=program, name=f"fgcc_rs_sum_sq_{c}")
        # The chunk's rows are rows off .. off + s of this rank's output.
        adaln_epilogue(
            adaln,
            hidden=recv[nl.ds(r0, s), window],
            mul=_epilogue_view(mul, off, s, window, row_indices),
            add=_epilogue_view(add, off, s, window, row_indices),
            out=out[nl.ds(off, s), window],
            residual=residual[nl.ds(off, s), window],
            gate=_epilogue_view(gate, off, s, window, row_indices),
            residual_out=residual_out[nl.ds(off, s), window],
            row_sum=row_sum,
            width=total_cols,
            row_indices=None if row_indices is None else row_indices[nl.ds(off, s), :],
        )

    if adaln is not None:
        return residual_out, out
    return out


# MXFP8: the same kernels on the MX matmul, for BF16 activations and FP8 weights. Each kernel quantizes its
# activations on the vector engine (``quantize_mx``: one scale per 32 consecutive K values, 8 partitions x 4 lanes) in
# the K-major layout it builds for the matmul anyway. The weights are FP8 [K / 4, N, 4] with one FP32 scale per column
# (lane j of row p holding K = 4 p + j, as QKV CTE reads them), their MX block scales neutral.
_MX_TILE = 4 * _P
# The partition counts the MX matmul takes.
_MX_PARTITIONS = (128, 64, 32)
# quantize_mx puts a 32-partition quadrant's block scales (one per 8 partitions x 4 lanes) on its first 4 partitions,
# where the MX matmul reads them, as nkilib's MX kernels lay them out.
_MX_QUADRANT = 32
_MX_SCALE_PARTITIONS = 4
# Weight columns per MX matmul of a token-major block: one PSUM bank of BF16 accumulators.
_MX_BANK_COLS = 2 * _ROW_TILE


def _mx_slice_layout(contraction: int, k_tiles: int, rows: int):
    """One gathered MXFP8 slice of ``rows`` rows as FP8 bytes, only what the matmul reads: the full contraction tiles'
    words ([tile, 128, rows], 4 bytes each), a partial last tile's on its depth, then each quadrant's 4 scale
    partitions over the tiles that reach it ([4, tiles, rows] bytes), padded to a whole word. Returns the word runs
    (first tile, tiles, depth, word offset), the scale runs (quadrant, tiles, byte offset) and the slice's bytes."""
    depths = [_mx_depth(contraction, k) for k in range(k_tiles)]
    full = sum(1 for d in depths if d == _P)
    kernel_assert(full >= k_tiles - 1, f"K={contraction}: only the last contraction tile can be partial")
    words, off = [], 0
    if full:
        words.append((0, full, _P, 0))
        off += 4 * _P * full * rows
    for k in range(full, k_tiles):
        words.append((k, 1, depths[k], off // 4))
        off += 4 * depths[k] * rows
    scales = []
    for quadrant in range(_P // _MX_QUADRANT):
        tiles = sum(1 for d in depths if d > quadrant * _MX_QUADRANT)
        if tiles:
            scales.append((quadrant, tiles, off))
            off += _MX_SCALE_PARTITIONS * tiles * rows
    return words, scales, off + (-off % 4)


def _mx_lanes(contraction: int, k: int) -> int:
    """Partitions of contraction tile k: its K values (512, or the remainder) four per partition, lane j of partition
    p holding K = 512 k + 4 p + j."""
    return min(_MX_TILE, contraction - k * _MX_TILE) // 4


def _mx_depth(contraction: int, k: int) -> int:
    """Partitions the MX matmul runs contraction tile k on: its lanes, a 96-lane tile (which the MX matmul does not
    take) padded to 128 with zero lanes, as nkilib's output_projection_cte pads it."""
    lanes = _mx_lanes(contraction, k)
    return min(p for p in _MX_PARTITIONS if p >= lanes)


def _mx_neutral_scales(cols):
    """The MX block scales of ``cols`` weight columns, whose scale is per column: every 32-value group at 2^0."""
    from ...core.qkv.qkv_cte import MX_NEUTRAL_SCALE

    scales = nl.ndarray((_P, cols), dtype=nl.uint8, buffer=nl.sbuf)
    nisa.memset(scales, MX_NEUTRAL_SCALE)
    return scales


def _mx_load_weight(w, col_start, cols, contraction, k_tiles, parts=1):
    """``w``'s ([K / 4, N, 4]) columns col_start .. col_start + cols as [128, k_tiles, cols] 32-bit words, contraction
    tile k's on its partitions, a padded tile's extra lanes zero. With ``parts``, K splits into that many equal parts,
    each tiled from its own first row (:func:`_mx_down_scatter`)."""
    total_cols = w.shape[1]
    part_k, part_tiles = contraction // parts, k_tiles // parts
    w_sb = nl.ndarray((_P, k_tiles, cols), dtype=nl.float32, buffer=nl.sbuf)
    for k in range(k_tiles):
        part, kk = divmod(k, part_tiles)
        lanes, depth = _mx_lanes(part_k, kk), _mx_depth(part_k, kk)
        row0 = part * part_k // 4 + kk * _P
        nisa.dma_copy(
            dst=w_sb[:lanes, k, :],
            src=w.ap(pattern=[[total_cols, lanes], [1, cols]], offset=row0 * total_cols + col_start, dtype=nl.float32),
            dge_mode=nisa.dge_mode.hwdge,
        )
        if depth > lanes:
            nisa.memset(w_sb[lanes:depth, k, :], 0)
    return w_sb


def _mx_load_column_scale(scale, col_start, cols):
    """``scale``'s ([1, N]) columns col_start .. col_start + cols on every partition."""
    scale_sb = nl.ndarray((_P, cols), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=scale_sb, src=scale.ap(pattern=[[0, _P], [1, cols]], offset=col_start))
    return scale_sb


def _mx_lanes_from_rows(x, row0, rows, contraction, k_tiles, x_sb, q):
    """Token-major BF16 rows x[row0 : row0 + rows] ([S, K]) into ``q`` [128, k_tiles, 512] in the MX lane order:
    tile k's column 4 r + j of partition p holds x[row0 + r, 512 k + 4 p + j]. ``x_sb``: [128, K] to load them in.
    Each lane's columns (every fourth) transpose on the PE into one PSUM tile per contraction tile, which one copy
    interleaves into the lanes."""
    nisa.dma_copy(
        dst=x_sb[:rows, :contraction],
        src=x.ap(pattern=[[contraction, rows], [1, contraction]], offset=row0 * contraction),
        dge_mode=nisa.dge_mode.hwdge,
    )
    _mx_lanes_from_sbuf(x_sb, rows, contraction, k_tiles, q)


def _mx_lanes_from_sbuf(x_sb, rows, contraction, k_tiles, q):
    """:func:`_mx_lanes_from_rows` for rows already in SBUF: ``x_sb`` [128, >= K], row r on partition r."""
    width = x_sb.shape[1]
    for k in range(k_tiles):
        lanes = _mx_lanes(contraction, k)
        t = nl.ndarray((_P, 4, _P), dtype=x_sb.dtype, buffer=nl.psum)
        for j in range(4):
            lane = x_sb.ap(pattern=[[width, rows], [4, lanes]], offset=k * _MX_TILE + j)
            nisa.nc_transpose(t[:lanes, j, :rows], lane)
        nisa.tensor_copy(
            dst=q.ap(pattern=[[k_tiles * _MX_TILE, lanes], [1, 4], [4, rows]], offset=k * _MX_TILE),
            src=t[:lanes, :, :rows],
            engine=nisa.engine.scalar,
        )


def _mx_lanes_from_columns(a, row0, rows, contraction, k_tiles, q):
    """:func:`_mx_lanes_from_rows` for K-major BF16 ``a`` ([K, S]), columns row0 .. row0 + rows, into ``q``
    [128, k_tiles, 4 x its rows], as nkilib's output_projection_cte loads its attention for MX
    (``load_mx_input_interleaved``): each contraction tile's rows of ``a`` load four per partition, in runs of
    ``rows`` values, then interleave into the lanes on the vector and scalar engines in turn. A DMA straight into the
    lanes would write every value on its own."""
    total = a.shape[1]
    width = q.shape[2]
    a_sb = nl.ndarray((_P, k_tiles, width), dtype=a.dtype, buffer=nl.sbuf)
    for k in range(k_tiles):
        lanes = _mx_lanes(contraction, k)
        nisa.dma_copy(
            dst=a_sb.ap(pattern=[[k_tiles * width, lanes], [width // 4, 4], [1, rows]], offset=k * width),
            src=a.ap(pattern=[[4 * total, lanes], [total, 4], [1, rows]], offset=k * _MX_TILE * total + row0),
            dge_mode=nisa.dge_mode.hwdge,
        )
        nisa.tensor_copy(
            dst=q.ap(pattern=[[k_tiles * width, lanes], [4, rows], [1, 4]], offset=k * width),
            src=a_sb.ap(pattern=[[k_tiles * width, lanes], [1, rows], [width // 4, 4]], offset=k * width),
            engine=nisa.engine.vector if k % 2 == 0 else nisa.engine.scalar,
        )


def _mx_quantize(q, rows, contraction, k_tiles, xq, xs, col0=0, k0=0):
    """``q``'s rows (from :func:`_mx_lanes_from_rows` or :func:`_mx_lanes_from_columns`) as MXFP8: the data into
    ``xq`` (32-bit words, viewed x4) and the block scales into ``xs`` (uint8), row r at column col0 + r and contraction
    tile k at k0 + k, a padded tile's extra lanes as zeros."""
    data = xq.view(nl.float8_e4m3fn_x4)
    cols = nl.ds(col0, rows)
    for k in range(k_tiles):
        lanes, depth = _mx_lanes(contraction, k), _mx_depth(contraction, k)
        if depth > lanes:
            nisa.memset(q[lanes:depth, k, :], 0.0)
        nisa.quantize_mx(dst=data[:depth, k0 + k, cols], src=q[:depth, k, : 4 * rows], dst_scale=xs[:depth, k0 + k, cols])


def _mx_matmul(xq, xs, tile_rows, w_groups, contraction, k_tiles, neutral, col0=0):
    """Each ``(acc, w_sb, g0, group_cols)`` of ``w_groups``: ``acc`` [tile_rows, group_cols] PSUM = the MXFP8 rows
    (``xq`` / ``xs``, row r at column col0 + r of each contraction tile) times ``w_sb``'s columns g0 .. g0 + group_cols,
    over every contraction tile; per k-tile one stationary load serves every group. The MX matmul takes an even row
    count; an odd tile's extra row is never stored."""
    even = tile_rows + tile_rows % 2
    rows = nl.ds(col0, even)
    stationary = xq.view(nl.float8_e4m3fn_x4)
    for k in range(k_tiles):
        parts = nl.ds(0, _mx_depth(contraction, k))
        for acc, w_sb, g0, group_cols in w_groups:
            nisa.nc_matmul_mx(
                dst=acc[:even, :group_cols],
                stationary=stationary[parts, k, rows],
                moving=w_sb.view(nl.float8_e4m3fn_x4)[parts, k, g0 : g0 + group_cols],
                stationary_scale=xs[parts, k, rows],
                moving_scale=neutral[parts, :group_cols],
                accumulate=k > 0,
            )


def _mx_dequant(dst, acc, col_scale, rows, g0, group_cols):
    """``dst`` = ``acc`` x its columns' dequant scales (the rows' are in the MX scales)."""
    nisa.tensor_tensor(dst=dst, data1=acc[:rows, :group_cols], data2=col_scale[:rows, g0 : g0 + group_cols], op=nl.multiply)


def _mx_check(contraction, w):
    words, _, lanes = w.shape
    kernel_assert(lanes == 4 and 4 * words == contraction, f"activations are [S, {contraction}] but w is {w.shape}")
    kernel_assert(contraction % _P == 0, f"K={contraction} is not a multiple of {_P}")


def _mx_send_rows(x, src, program, row0, rows, contraction, k_tiles, x_sb, q, staged):
    """x[row0 : row0 + rows] as MXFP8 into this program's slice (row ``program``) of the gather's FP8 send buffer
    ``src``, laid out as :func:`_mx_slice_layout`; ``x_sb``, ``q`` and ``staged`` (a row tile's words and scales) to
    work in."""
    _mx_lanes_from_rows(x, row0, rows, contraction, k_tiles, x_sb, q)
    _mx_quantize(q, rows, contraction, k_tiles, *staged)
    words, scales, nbytes = _mx_slice_layout(contraction, k_tiles, rows)
    xq, xs = staged
    for k0, tiles, depth, woff in words:
        nisa.dma_copy(
            dst=src.ap(pattern=[[rows, depth], [depth * rows, tiles], [1, rows]], offset=program * nbytes // 4 + woff, dtype=nl.float32),
            src=xq[:depth, k0 : k0 + tiles, :rows],
            dge_mode=nisa.dge_mode.hwdge,
        )
    for quadrant, tiles, boff in scales:
        part0 = quadrant * _MX_QUADRANT
        nisa.dma_copy(
            dst=src.ap(pattern=[[tiles * rows, _MX_SCALE_PARTITIONS], [rows, tiles], [1, rows]], offset=program * nbytes + boff, dtype=nl.uint8),
            src=xs[part0 : part0 + _MX_SCALE_PARTITIONS, :tiles, :rows],
            dge_mode=nisa.dge_mode.hwdge,
        )


def _mx_load_slices(tile, source, kind, members, slice_rows, contraction, k_tiles, num_ranks, programs):
    """A row tile's gathered MXFP8 slices from the FP8 buffer ``source`` (:func:`_mx_slice_layout`) straight into the
    matmul's layout, slice t's rows at columns t * slice_rows .. of each contraction tile: the words into
    ``tile[0]``, their block scales into ``tile[1]``."""
    words, scales, nbytes = _mx_slice_layout(contraction, k_tiles, slice_rows)
    # Ring slices are read by runtime rank from the receive buffer; local ones from this rank's send buffer.
    by_rank = source.reshape((num_ranks, programs * nbytes)) if kind == "ring" else None
    for t, member in enumerate(members):
        cols = nl.ds(t * slice_rows, slice_rows)
        runs = [
            (tile[0][:depth, k0 : k0 + tiles, cols], [[slice_rows, depth], [depth * slice_rows, tiles], [1, slice_rows]], woff, 4, nl.float32)
            for k0, tiles, depth, woff in words
        ] + [
            (
                tile[1][nl.ds(quadrant * _MX_QUADRANT, _MX_SCALE_PARTITIONS), :tiles, cols],
                [[tiles * slice_rows, _MX_SCALE_PARTITIONS], [slice_rows, tiles], [1, slice_rows]],
                boff,
                1,
                nl.uint8,
            )
            for quadrant, tiles, boff in scales
        ]
        for dst, pattern, off, item, dtype in runs:
            if kind == "ring":
                rank, owner = member
                src = by_rank.ap(pattern=pattern, offset=owner * nbytes // item + off, scalar_offset=rank, indirect_dim=0, dtype=dtype)
                nisa.dma_copy(dst=dst, src=src)
                continue
            # A local member is (me, owner), read from src, which holds this rank's slices only.
            slot = member[1] if kind == "local" else member
            nisa.dma_copy(dst=dst, src=source.ap(pattern=pattern, offset=slot * nbytes // item + off, dtype=dtype), dge_mode=nisa.dge_mode.hwdge)


def _mx_matmul_tile(tile, resident, neutral, tile_rows, contraction, k_tiles, cols):
    """:func:`_matmul_tile` on MXFP8: ``tile``'s rows (words and block scales) times each ``resident`` (weight, column
    scales), one 512-column group per matmul, dequantized per column, with two weights their SwiGLU."""
    col_groups = [(g0, min(_OUT_GROUP_COLS, cols - g0)) for g0 in range(0, cols, _OUT_GROUP_COLS)]
    accs = [[nl.ndarray((_P, _OUT_GROUP_COLS), dtype=nl.float32, buffer=nl.psum) for _ in col_groups] for _ in resident]
    w_groups = [
        (acc, w_sb, g0, group_cols)
        for (w_sb, _), acc_list in zip(resident, accs)
        for acc, (g0, group_cols) in zip(acc_list, col_groups)
    ]
    _mx_matmul(*tile, tile_rows, w_groups, contraction, k_tiles, neutral)
    res = nl.ndarray((_P, cols), dtype=nl.bfloat16, buffer=nl.sbuf)
    for g, (g0, group_cols) in enumerate(col_groups):
        dst = res[:tile_rows, g0 : g0 + group_cols]
        if len(resident) == 1:
            _mx_dequant(dst, accs[0][g], resident[0][1], tile_rows, g0, group_cols)
            continue
        gate = nl.ndarray((_P, _OUT_GROUP_COLS), dtype=nl.float32, buffer=nl.sbuf)
        up = nl.ndarray((_P, _OUT_GROUP_COLS), dtype=nl.float32, buffer=nl.sbuf)
        _mx_dequant(gate[:tile_rows, :group_cols], accs[0][g], resident[0][1], tile_rows, g0, group_cols)
        _mx_dequant(up[:tile_rows, :group_cols], accs[1][g], resident[1][1], tile_rows, g0, group_cols)
        nisa.activation(dst=gate[:tile_rows, :group_cols], op=nl.silu, data=gate[:tile_rows, :group_cols])
        nisa.tensor_tensor(dst=dst, data1=gate[:tile_rows, :group_cols], data2=up[:tile_rows, :group_cols], op=nl.multiply)
    return res


def _qkv_segments(total_cols: int, program: int, inner: int):
    """A fused [Q | K | V] projection's (column, width) segments for ``program`` of 2, so the program owns whole heads:
    its Q or K block first (what the prologue runs on), then its half of V, which needs no norm."""
    kernel_assert(total_cols == 3 * inner, f"N={total_cols} is not a fused Q|K|V of {inner}-wide blocks")
    v_half = inner // 2
    return [(program * inner, inner), (2 * inner + program * v_half, v_half)]


def _load_gamma(gamma, num_heads, head_dim):
    """One head's RMSNorm gamma ([1, head_dim]) broadcast to every partition and repeated across the
    segment's heads, so the scale is one tensor_tensor over the whole [tile, heads * head_dim] row."""
    g = nl.ndarray((_P, num_heads * head_dim), dtype=nl.float32, buffer=nl.sbuf)
    for h in range(num_heads):
        nisa.dma_copy(
            dst=g[:, h * head_dim : (h + 1) * head_dim],
            src=gamma.ap(pattern=[[0, _P], [1, head_dim]], offset=0),
        )
    return g


def _load_rope_rows(table, kind, members, rows, row_off, slice_rows, rotary, num_ranks, programs):
    """The rotary table rows of a tile's gathered slices, slice t's rows at partitions
    t * slice_rows .., read like the slices themselves: a static slot by offset, a ring slice
    indirectly at its runtime rank."""
    tile = nl.ndarray((_P, rotary), dtype=table.dtype, buffer=nl.sbuf)
    rows_per_rank = rows * programs
    by_rank = table.reshape((num_ranks, rows_per_rank, rotary))
    for t, member in enumerate(members):
        dst = tile[nl.ds(t * slice_rows, slice_rows), :]
        pattern = [[rotary, slice_rows], [1, rotary]]
        if kind != "static":
            # A local or ring slice is (rank, owner), which _store_rows stores at rows
            # rank * rows_per_rank + owner * rows + row_off of out; the whole table is read there.
            rank, owner = member
            src = by_rank.ap(
                pattern=pattern,
                offset=(owner * rows + row_off) * rotary,
                scalar_offset=rank,
                indirect_dim=0,
            )
            nisa.dma_copy(dst=dst, src=src)
            continue
        # A static slot indexes the gathered row space directly.
        nisa.dma_copy(
            dst=dst,
            src=table.ap(pattern=pattern, offset=(member * rows + row_off) * rotary),
            dge_mode=nisa.dge_mode.hwdge,
        )
    return tile


def _qk_norm_rope(res, tile_rows, num_heads, head_dim, gamma_sb, eps_sb, cos_sb, sin_sb, rotary, scratch, f32_tiles):
    """Per-head RMSNorm, ``x * rsqrt(E[x^2] + eps) * gamma`` over each head's head_dim channels, then partial
    rotate-half RoPE over its first ``rotary`` channels, ``out[:h] = x[:h] cos[:h] - x[h:] sin[:h]`` and
    ``out[h:] = x[h:] cos[h:] + x[:h] sin[h:]`` with ``h = rotary // 2``, of ``res``'s rows in place. Every
    intermediate stays in FP32, so ``res`` is rounded to BF16 once."""
    rows = nl.ds(0, tile_rows)
    half = rotary // 2
    xn, t1, t2 = f32_tiles
    for h in range(num_heads):
        base = h * head_dim
        cols = nl.ds(base, head_dim)
        stat = nl.ndarray((_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation_reduce(
            dst=scratch[rows, :head_dim], op=nl.square, data=res[rows, cols], reduce_op=nl.add, reduce_res=stat[rows, 0:1], scale=1.0
        )
        nisa.activation(dst=stat[rows, 0:1], op=nl.rsqrt, data=stat[rows, 0:1], bias=eps_sb[rows, 0:1], scale=1.0 / head_dim)
        nisa.tensor_scalar(dst=xn[rows, :head_dim], data=res[rows, cols], op0=nl.multiply, operand0=stat[rows, 0:1])
        nisa.tensor_tensor(dst=xn[rows, :head_dim], data1=xn[rows, :head_dim], data2=gamma_sb[rows, cols], op=nl.multiply)
        nisa.tensor_tensor(dst=t1[rows, :half], data1=xn[rows, :half], data2=cos_sb[rows, :half], op=nl.multiply)
        nisa.tensor_tensor(dst=t2[rows, :half], data1=xn[rows, half:rotary], data2=sin_sb[rows, :half], op=nl.multiply)
        nisa.tensor_tensor(dst=res[rows, nl.ds(base, half)], data1=t1[rows, :half], data2=t2[rows, :half], op=nl.subtract)
        nisa.tensor_tensor(dst=t1[rows, :half], data1=xn[rows, half:rotary], data2=cos_sb[rows, half:rotary], op=nl.multiply)
        nisa.tensor_tensor(dst=t2[rows, :half], data1=xn[rows, :half], data2=sin_sb[rows, half:rotary], op=nl.multiply)
        nisa.tensor_tensor(dst=res[rows, nl.ds(base + half, half)], data1=t1[rows, :half], data2=t2[rows, :half], op=nl.add)
        nisa.tensor_copy(dst=res[rows, nl.ds(base + rotary, head_dim - rotary)], src=xn[rows, rotary:head_dim])


@nki.jit
def allgather_matmul_mx(x: nl.NkiTensor, w: nl.NkiTensor, w_scale: nl.NkiTensor, groups: tuple) -> nl.NkiTensor:
    """``all_gather(x) @ w`` over a replica group, on MXFP8: the rows are quantized before the gather and move as
    FP8 words and block scales, one FP8 collective per row chunk.

    Args:
        x (nl.NkiTensor): [m, K] BF16, this rank's rows; m divides by the LNC program count and K by 128.
        w (nl.NkiTensor): [K / 4, N, 4] FP8, this rank's weight columns; N divides by the LNC program count.
        w_scale (nl.NkiTensor): [1, N] FP32 dequant scale per column.
        groups (tuple): Every replica group's ranks, in ``all_gather`` order.

    Returns:
        out (nl.NkiTensor): [R * m, N] BF16 in shared HBM, group rank i's rows at [i * m, (i + 1) * m).
    """
    return _allgather_matmul(x, [w], [w_scale], groups)


@nki.jit
def allgather_qkv_norm_rope(
    x: nl.NkiTensor,
    w: nl.NkiTensor,
    groups: tuple,
    q_gamma: nl.NkiTensor,
    k_gamma: nl.NkiTensor,
    num_heads: int,
    head_dim: int,
    eps: float,
    cos: nl.NkiTensor,
    sin: nl.NkiTensor,
) -> nl.NkiTensor:
    """:func:`allgather_qkv_norm_rope_mx` on the BF16 matmul: ``w`` is [K, N] BF16, as for :func:`allgather_matmul`."""
    return _allgather_matmul(x, [w], None, groups, (q_gamma, k_gamma, num_heads, head_dim, eps, cos, sin))


@nki.jit
def allgather_qkv_norm_rope_mx(
    x: nl.NkiTensor,
    w: nl.NkiTensor,
    w_scale: nl.NkiTensor,
    groups: tuple,
    q_gamma: nl.NkiTensor,
    k_gamma: nl.NkiTensor,
    num_heads: int,
    head_dim: int,
    eps: float,
    cos: nl.NkiTensor,
    sin: nl.NkiTensor,
) -> nl.NkiTensor:
    """``all_gather(x) @ w`` on MXFP8 (FP8 rows gathered and multiplied as :func:`allgather_matmul_mx`) with the per-head QK
    RMSNorm and partial rotate-half RoPE fused into the eviction, in FP32 and rounded to BF16 once
    (:func:`_qk_norm_rope`).

    Args:
        x (nl.NkiTensor): [m, K] BF16, this rank's rows.
        w (nl.NkiTensor): [K / 4, N, 4] FP8 fused Q|K|V columns, N = 3 * num_heads * head_dim.
        w_scale (nl.NkiTensor): [1, N] FP32 dequant scale per column.
        groups (tuple): Every replica group's ranks, in ``all_gather`` order.
        q_gamma / k_gamma (nl.NkiTensor): [1, head_dim] FP32 RMSNorm weights, one per head.
        num_heads (int): Heads in the Q (and K) block.
        head_dim (int): Channels per head.
        eps (float): RMSNorm epsilon.
        cos / sin (nl.NkiTensor): [R * m, rotary] BF16 over the GATHERED row space -- the same rows
            as ``out`` -- so each slice reads its own positions, a ring slice indirectly at its
            runtime rank.

    Returns:
        out (nl.NkiTensor): [R * m, N] BF16 in shared HBM, Q and K normed and roped, V as projected.
    """
    return _allgather_matmul(x, [w], [w_scale], groups, (q_gamma, k_gamma, num_heads, head_dim, eps, cos, sin))


@nki.jit
def matmul_reduce_scatter_mx(
    a: nl.NkiTensor,
    w: nl.NkiTensor,
    w_scale: nl.NkiTensor,
    groups: tuple,
    padded_rows: int,
    transpose_a: bool = False,
    adaln=None,
    residual: nl.NkiTensor = None,
    mul: nl.NkiTensor = None,
    add: nl.NkiTensor = None,
    gate: nl.NkiTensor = None,
    row_indices: nl.NkiTensor = None,
) -> nl.NkiTensor:
    """``reduce_scatter(a @ w)`` over a replica group on MXFP8, as :func:`matmul_reduce_scatter`, with ``a`` quantized
    and multiplied as :func:`_mx_scatter_blocks` describes. The reduce-scatter and the epilogue run in BF16.

    Args:
        a (nl.NkiTensor): [S, K] BF16, or with ``transpose_a`` [K, S]; S <= padded_rows, K divides by 128.
        w (nl.NkiTensor): [K / 4, N, 4] FP8, this rank's weight rows; N divides by the LNC program count.
        w_scale (nl.NkiTensor): [1, N] FP32 dequant scale per column.
        groups, padded_rows, transpose_a, adaln, residual, mul, add, gate, row_indices: as
            :func:`matmul_reduce_scatter`.

    Returns:
        out (nl.NkiTensor): [m, N] BF16 in shared HBM, or with ``adaln`` ``(residual_out, modulated)``.
    """
    return _matmul_reduce_scatter(
        a, w, w_scale, groups, padded_rows, transpose_a, adaln, residual, mul, add, gate, row_indices
    )


def _mx_scatter_blocks(a, w, w_scale, rows, m, num_ranks, col0, program_cols, contraction, transpose_a):
    """:func:`_scatter_blocks` on MXFP8, as nkilib's output_projection_cte runs ROW_MX: K-major ``a`` quantizes once, in
    512-row tiles, and stays resident when it fits; otherwise, and token-major ``a`` (transposed on the PE first), each
    block quantizes as it loads. Each MX matmul streams 1024 weight columns into one bank of BF16 PSUM."""
    k_tiles = div_ceil(contraction, _MX_TILE)
    w_sb = _mx_load_weight(w, col0, program_cols, contraction, k_tiles)
    col_scale = _mx_load_column_scale(w_scale, col0, program_cols)
    neutral = _mx_neutral_scales(_MX_BANK_COLS)
    x_sb = None if transpose_a else nl.ndarray((_P, contraction), dtype=a.dtype, buffer=nl.sbuf)

    # K-major ``a`` stays resident as MXFP8, as matmul_reduce_scatter keeps BF16 ``a``, when its words and scales fit
    # beside the weight share, one 512-row tile's BF16 staging, and the result, zero and neutral-scale tiles. Each
    # destination's rows start at a stationary-tile column: the MX matmul's stationary load (LdweightsMX) rejects others.
    m_pad = div_ceil(m, _COL_TILE) * _COL_TILE
    word, byte, item = sizeinbytes(nl.float32), sizeinbytes(nl.uint8), sizeinbytes(a.dtype)
    resident_bytes = (
        (word + byte) * k_tiles * num_ranks * m_pad
        + word * (k_tiles + 1) * program_cols
        + 2 * item * k_tiles * 4 * _ROW_TILE
        + item * (program_cols + _ROW_TILE)
        + byte * _MX_BANK_COLS
    )
    resident = transpose_a and resident_bytes <= nl.tile_size.sbuf_fmax_bytes
    if resident:
        xq_a = nl.ndarray((_P, k_tiles, num_ranks * m_pad), dtype=nl.float32, buffer=nl.sbuf)
        xs_a = nl.ndarray((_P, k_tiles, num_ranks * m_pad), dtype=nl.uint8, buffer=nl.sbuf)
        for b in range(num_ranks):
            for t0 in range(0, max(0, min(m, rows - b * m)), _ROW_TILE):
                n = min(_ROW_TILE, rows - b * m - t0, m - t0)
                q = nl.ndarray((_P, k_tiles, 4 * _ROW_TILE), dtype=a.dtype, buffer=nl.sbuf)
                _mx_lanes_from_columns(a, b * m + t0, n, contraction, k_tiles, q)
                _mx_quantize(q, n, contraction, k_tiles, xq_a, xs_a, b * m_pad + t0)

    def block(b, row0, off, valid):
        if resident:
            xq, xs, c0 = xq_a, xs_a, b * m_pad + off
        else:
            q = nl.ndarray((_P, k_tiles, _MX_TILE), dtype=a.dtype, buffer=nl.sbuf)
            if transpose_a:
                _mx_lanes_from_columns(a, row0, valid, contraction, k_tiles, q)
            else:
                _mx_lanes_from_rows(a, row0, valid, contraction, k_tiles, x_sb, q)
            xq = nl.ndarray((_P, k_tiles, _COL_TILE), dtype=nl.float32, buffer=nl.sbuf)
            xs = nl.ndarray((_P, k_tiles, _COL_TILE), dtype=nl.uint8, buffer=nl.sbuf)
            _mx_quantize(q, valid, contraction, k_tiles, xq, xs)
            c0 = 0
        return _mx_scatter_matmul(xq, xs, c0, valid, w_sb, col_scale, neutral, contraction, k_tiles, a.dtype)

    return block


def _mx_scatter_matmul(xq, xs, c0, valid, w_sb, col_scale, neutral, contraction, k_tiles, dtype):
    """A block's ``valid`` MXFP8 rows (``xq`` / ``xs`` from column c0) times the resident weight share ``w_sb``, each MX
    matmul streaming _MX_BANK_COLS weight columns into one bank of BF16 PSUM, dequantized per column into a
    token-major tile."""
    program_cols = w_sb.shape[2]
    res = nl.ndarray((_P, program_cols), dtype=dtype, buffer=nl.sbuf)
    groups = [
        (nl.ndarray((_P, _MX_BANK_COLS), dtype=nl.bfloat16, buffer=nl.psum), w_sb, h0, min(_MX_BANK_COLS, program_cols - h0))
        for h0 in range(0, program_cols, _MX_BANK_COLS)
    ]
    _mx_matmul(xq, xs, valid, groups, contraction, k_tiles, neutral, c0)
    for acc, _, h0, cols in groups:
        _mx_dequant(res[:valid, h0 : h0 + cols], acc, col_scale, valid, h0, cols)
    return res


@nki.jit
def allgather_mlp_reduce_scatter_mx(
    x: nl.NkiTensor,
    w_gate: nl.NkiTensor,
    gate_scale: nl.NkiTensor,
    w_up: nl.NkiTensor,
    up_scale: nl.NkiTensor,
    w_down: nl.NkiTensor,
    down_scale: nl.NkiTensor,
    groups: tuple,
    adaln=None,
    residual: nl.NkiTensor = None,
    mul: nl.NkiTensor = None,
    add: nl.NkiTensor = None,
    gate: nl.NkiTensor = None,
    row_indices: nl.NkiTensor = None,
) -> nl.NkiTensor:
    """``reduce_scatter((silu(all_gather(x) @ w_gate) * (all_gather(x) @ w_up)) @ w_down)`` over a replica group on
    MXFP8: :func:`_allgather_matmul`'s gather and SwiGLU and :func:`matmul_reduce_scatter_mx` in one kernel, so the
    intermediate rows never leave SBUF (:func:`_mx_down_scatter`).

    Args:
        x (nl.NkiTensor): [m, K] BF16, this rank's rows; m divides by the 2 LNC programs and K by 128.
        w_gate / w_up (nl.NkiTensor): [K / 4, I, 4] FP8, this rank's intermediate columns; I splits over the 2 LNC
            programs, each half ending in a 128-partition MX tile (I / 2 mod 512 is 0 or above 256).
        gate_scale / up_scale (nl.NkiTensor): [1, I] FP32 dequant scale per column.
        w_down (nl.NkiTensor): [I / 4, N, 4] FP8, this rank's intermediate rows; N divides by the 2 LNC programs.
        down_scale (nl.NkiTensor): [1, N] FP32 dequant scale per column.
        groups (tuple): Every replica group's ranks, in ``all_gather`` order.
        adaln, residual, mul, add, gate, row_indices: the epilogue on this rank's m rows, as
            :func:`matmul_reduce_scatter`.

    Returns:
        out (nl.NkiTensor): [m, N] BF16 in shared HBM, or with ``adaln`` ``(residual_out, modulated)``.
    """
    kernel_assert(tuple(w_up.shape) == tuple(w_gate.shape), f"w_up is {w_up.shape} but w_gate is {w_gate.shape}")
    down = (w_down, down_scale, adaln, residual, mul, add, gate, row_indices)
    return _allgather_matmul(x, [w_gate, w_up], [gate_scale, up_scale], groups, down=down)


def _mx_down_scatter(x, down, gathered, schedule, rows, half, num_ranks, programs, program, group, neutral):
    """The down projection and reduce-scatter of :func:`allgather_mlp_reduce_scatter_mx`. Returns ``step(i, swiglu)``,
    which takes schedule step i's token-major SwiGLU tile (this program's ``half`` of the intermediate columns), and
    ``finish()``, which runs the epilogue and returns the outputs. ``neutral``: the gather's neutral MX scales, at least
    _MX_BANK_COLS wide.

    Each tile transposes into the MX lanes and quantizes once, on the program that owns its columns; the programs swap
    their FP8 halves with ``sendrecv``, as nkilib's MLP kernels exchange theirs, and each multiplies the whole
    intermediate tile into its own output columns, as :func:`matmul_reduce_scatter_mx` multiplies a block. A gather
    chunk's rows are the rows its reduce-scatter sends, so each chunk's reduce-scatter starts after its last tile,
    behind the next chunk's matmuls."""
    w_down, down_scale, adaln, residual, mul, add, gate, row_indices = down
    kernel_assert(programs == 2, "the LNC programs swap their halves of the intermediate: 2 programs")
    inner = programs * half
    _mx_check(inner, w_down)
    total_cols = w_down.shape[1]
    half_tiles = div_ceil(half, _MX_TILE)
    # Each half tiles the down projection's contraction on its own, every tile on 128 partitions (a padded last one).
    kernel_assert(_mx_depth(half, half_tiles - 1) == _P, f"I={inner}: a program's half does not end in a 128-partition tile")
    kernel_assert(total_cols % programs == 0, f"N={total_cols} does not split over {programs} LNC programs")
    program_cols = total_cols // programs
    col0 = program * program_cols
    other = 1 - program
    m = programs * rows
    _check_epilogue(adaln, residual, row_indices, m, total_cols, x.dtype)
    down_tiles = programs * half_tiles
    w_sb = _mx_load_weight(w_down, col0, program_cols, inner, down_tiles, programs)
    col_scale = _mx_load_column_scale(down_scale, col0, program_cols)
    sends = [
        nl.ndarray((num_ranks * programs * s, total_cols), dtype=x.dtype, buffer=nl.shared_hbm, name=f"fgcc_mlp_send_{c}")
        for c, _, _, _, s in gathered
    ]
    sends_by_rank = [send.reshape((num_ranks, send.shape[0] // num_ranks, total_cols)) for send in sends]
    last = {c: i for i, (_, c, *_) in enumerate(schedule)}
    out, residual_out = _scatter_outputs(m, total_cols, x.dtype, adaln, residual)
    received = []

    def step(i, swiglu):
        _, c, _, row_off, slice_rows, members = schedule[i]
        tile_rows = len(members) * slice_rows
        q = nl.ndarray((_P, half_tiles, _MX_TILE), dtype=x.dtype, buffer=nl.sbuf)
        _mx_lanes_from_sbuf(swiglu, tile_rows, half, half_tiles, q)
        xq = nl.ndarray((_P, down_tiles, _COL_TILE), dtype=nl.float32, buffer=nl.sbuf)
        xs = nl.ndarray((_P, down_tiles, _COL_TILE), dtype=nl.uint8, buffer=nl.sbuf)
        _mx_quantize(q, tile_rows, half, half_tiles, xq, xs, k0=program * half_tiles)
        # The MX matmul takes an even row count; an odd tile's extra row is never stored.
        even = tile_rows + tile_rows % 2
        mine, theirs = (nl.ds(p * half_tiles, half_tiles) for p in (program, other))
        for buf in (xq, xs):
            nisa.sendrecv(src=buf[:, mine, :even], dst=buf[:, theirs, :even], send_to_rank=other, recv_from_rank=other, pipe_id=0)
        res = _mx_scatter_matmul(xq, xs, 0, tile_rows, w_sb, col_scale, neutral, down_tiles * _MX_TILE, down_tiles, x.dtype)
        s = gathered[c][4]
        _store_rows(res, sends[c], sends_by_rank[c], members, s, 0, slice_rows, col0, program_cols)
        if i == last[c]:
            recv = _reduce_scatter(sends[c], programs * s, group, programs, f"fgcc_mlp_recv_{c}")
            # Each program's slice of the chunk: rows o * rows + row_off of this rank's output.
            received.extend((recv, o * s, o * rows + row_off, s) for o in range(programs))

    def finish():
        return _finish_scatter(
            received, out, residual_out, col0, program_cols, programs, program, adaln, residual, mul, add, gate, row_indices
        )

    return step, finish
