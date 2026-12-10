# SPDX-License-Identifier: Apache-2.0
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

"""
Constant-Max Attention over a paged KV history: the history phase, K tiles outermost.

Computes, per head, the unnormalized partial of this rank's queries over the listed history blocks of
a paged KV pool (the pool of ``fa2/fa2_paged.py``):

    acc_i = [ sum_j P_ij v_j | sum_j P_ij ],   P_ij = exp(softmax_scale * q_i . k_j - c_i)

with the per-row reference of ``attention_const_max.py``, c_i = softmax_scale * |q_i| * max_j |k_j|.
Its key side is read, not computed: ``key_maxsq`` holds, per (block, head) plane of the pool, the
largest squared key norm, written when the block was committed (a null block's entry is zero). The
entries of the listed blocks are read through the block table and max-reduced: no pass over the keys
and no collective. A listed block that ``bounds`` masks whole is left out of the reduction.

The K tiles are the outer loop and every query of the head stays resident in SBUF, so each K/V block is
read from the pool once and meets every Q block (on trn2 MM1's fp32 scores cap a Q block at 512
queries: two MM1 per K tile at Sq = 585). V lands directly in the [V|1] operand. A masked key
(``bounds``) gets ``MASK_BIAS`` through the exp's per-partition bias, so its probability is exactly
zero: no bias row and no bias matmul. There is no row maximum, no rescale and no transpose of P.

Number formats: those of ``attention_const_max.py`` (queries pre-scaled in bf16, fp32 scores on trn2
and bf16 on trn3, c in bf16, ``scores - c`` in fp16, bf16 probabilities, fp32 accumulation). With
``fp32_shift`` the queries are not pre-scaled, the scores and ``scores - c`` stay in fp32 and the exp
applies the softmax scale: the same instructions, the shifted tile twice as wide (fp16 resolves
``scores - c`` to 2^-10 of its magnitude, which is the bound's overshoot on the keys that carry a
row's mass).

The caller merges the partial with the current chunk's (each under its own c) and normalizes.
"""

from typing import Optional

import nki
import nki.isa as nisa
import nki.language as nl

from nkilib.core.utils.kernel_assert import kernel_assert

from ..fa2.fa2_paged import MASK_BIAS, _segments

# Tiling constants
_P = nl.tile_size.pmax  # 128: partition dimension
_KV_TILES_PER_BLOCK = 16  # K/V tiles (2048 keys) per pool read
_PSUM_BANK_SIZE = 2048  # PSUM bank size in bytes per partition (the address stride between banks)
_O_TILE_SIZE = nl.tile_size.gemm_stationary_fmax  # 128: output tile partition size (MM2 stationary)
_NUM_PSUM_BANKS = 8
_MAX_SQ_BLOCK_BF16_PSUM = 768  # trn3 (gen4): a bf16 score tile of this many queries fits one bank
_MIN_KEY_SCALE_SQ = 2.0**-100  # floor of the key side of c^2 (the Scalar engine's sqrt is accurate from 2^-116)


def _has_bf16_psum():
    """True on gen4+ (trn3), whose MM1 writes bf16 scores to PSUM."""
    return nisa.get_nc_version() >= nisa.nc_version.gen4


@nki.jit
def attention_const_max_paged_history(
    q: nl.NkiTensor,
    k_pool: nl.NkiTensor,
    v_pool: nl.NkiTensor,
    key_maxsq: nl.NkiTensor,
    block_table: nl.NkiTensor,
    bounds: nl.NkiTensor,
    softmax_scale: Optional[float] = None,
    num_history_blocks: int = 1,
    all_visible: bool = False,
    fp32_shift: bool = False,
):
    """Constant-max partial of ``q`` over the listed history of a paged KV pool.

    Dimensions:
        N: Number of attention heads of this rank
        d: Head dimension (must be pmax=128)
        Sq: Query sequence length of this rank
        Sh: Listed history length, num_history_blocks * block

    Args:
        q (nl.NkiTensor): [1, Sq, N, d] bf16 @ HBM, token-major queries (not pre-scaled)
        k_pool (nl.NkiTensor): [num_blocks, N, d, block] bf16 @ HBM, this layer's K pool (d-major)
        v_pool (nl.NkiTensor): [num_blocks, N, block, d] bf16 @ HBM, this layer's V pool
        key_maxsq (nl.NkiTensor): [num_blocks, N] fp32 @ HBM, per plane the largest squared key norm
        block_table (nl.NkiTensor): [N, W] int32 @ HBM, per head the folded blocks (block * N + head)
            of the listed history in entries [0, num_history_blocks), null-padded
        bounds (nl.NkiTensor): [1, 3] int32 @ HBM, (sink_end, window_start, kv_len) in listed-history
            positions; position p is visible iff p < sink_end or window_start <= p < kv_len
        softmax_scale (Optional[float]): Scaling factor of the scores. Defaults to 1/sqrt(d).
        num_history_blocks (int): Listed history blocks (static)
        all_visible (bool): ``bounds`` masks no listed position (static): no key bias is built
        fp32_shift (bool): Keep the scores and ``scores - c`` in fp32 and apply softmax_scale in the
            exp (static)

    Returns:
        acc (nl.NkiTensor): [N, Sq, d + 1] fp32 @ HBM, [sum_j P_ij v_j | sum_j P_ij]
        c_row (nl.NkiTensor): [N, Sq] bf16 @ HBM, the reference acc is relative to: c_i, or with
            ``fp32_shift`` c_i / softmax_scale (the reference of the unscaled scores)
    """
    _, Sq, Nq, d = q.shape
    num_blocks, pn, pd, block = k_pool.shape
    width_bt = block_table.shape[1]
    Sh = num_history_blocks * block

    softmax_scale = d ** (-0.5) if softmax_scale is None else softmax_scale

    kernel_assert(d == _P, f"d must be pmax (128), got {d}")
    kernel_assert(pn == Nq and pd == d, "k_pool must be [num_blocks, N, d, block]")
    kernel_assert(v_pool.shape == (num_blocks, Nq, block, d), "v_pool must be [num_blocks, N, block, d]")
    kernel_assert(key_maxsq.shape == (num_blocks, Nq), "key_maxsq must be [num_blocks, N]")
    kernel_assert(block_table.shape[0] == Nq and num_history_blocks <= width_bt, "block_table must be [N, W]")
    kernel_assert(bounds.shape == (1, 3), "bounds must be [1, 3]")
    num_shards = nl.num_programs(0) if nl.program_ndim() == 1 else 1
    kernel_assert(num_shards == 1, "the history phase is not split over the cores of an LNC 2 rank")

    has_bf16_psum = _has_bf16_psum() and not fp32_shift
    scores_dtype = nl.bfloat16 if has_bf16_psum else nl.float32
    shifted_dtype = nl.float32 if fp32_shift else nl.float16
    # Pre-scaled queries carry the scale into the scores; otherwise the exp applies it.
    q_scale = 1.0 if fp32_shift else softmax_scale
    exp_scale = softmax_scale if fp32_shift else 1.0
    max_sq_block_size = _MAX_SQ_BLOCK_BF16_PSUM if has_bf16_psum else nl.tile_size.gemm_moving_fmax
    num_q_blocks = (Sq + max_sq_block_size - 1) // max_sq_block_size
    num_output_tiles = (Sq + _O_TILE_SIZE - 1) // _O_TILE_SIZE
    num_kv_tiles = (Sh + _P - 1) // _P
    kv_block_tiles = min(_KV_TILES_PER_BLOCK, num_kv_tiles)
    num_kv_blocks = (num_kv_tiles + kv_block_tiles - 1) // kv_block_tiles
    kernel_assert(
        num_output_tiles + num_q_blocks <= _NUM_PSUM_BANKS,
        f"Sq {Sq}: {num_output_tiles} O_aug banks and {num_q_blocks} score banks exceed PSUM",
    )

    k_planes = k_pool.reshape((num_blocks * Nq, d, block))
    v_planes = v_pool.reshape((num_blocks * Nq, block, d))
    maxsq_planes = key_maxsq.reshape((num_blocks * Nq, 1))

    acc_hbm = nl.ndarray(shape=(Nq, Sq, d + 1), dtype=nl.float32, buffer=nl.shared_hbm)
    c_row_hbm = nl.ndarray(shape=(Nq, Sq), dtype=nl.bfloat16, buffer=nl.shared_hbm)

    # Block table of every head on one partition (the indirect reads take their plane from it).
    bt_sb = nl.ndarray((1, Nq * width_bt), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=bt_sb, src=block_table.ap(pattern=[[0, 1], [1, Nq * width_bt]], offset=0))

    key_bias = None
    block_visible = None
    if not all_visible:
        bnd = _load_bounds(bounds)
        key_bias = _history_key_bias(bnd, num_kv_tiles)
        block_visible = _history_block_visible(bnd, num_history_blocks, block)

    # Resident per head: the d-major queries, |q_i|^2 and c_i (partition-major and, for the subtract,
    # on the free axis of every partition).
    q_sb = nl.ndarray((d, Sq), dtype=q.dtype, buffer=nl.sbuf)
    q_sumsq = nl.ndarray((_P, num_output_tiles), dtype=nl.float32, buffer=nl.sbuf)
    c_tile = nl.ndarray((_P, num_output_tiles), dtype=nl.bfloat16, buffer=nl.sbuf)
    c_token = nl.ndarray((_P, _P), dtype=nl.bfloat16, buffer=nl.sbuf)
    c_free = nl.ndarray((_P, Sq), dtype=nl.bfloat16, buffer=nl.sbuf)
    q_token = nl.ndarray((_P, d), dtype=q.dtype, buffer=nl.sbuf)
    squared = nl.ndarray((_P, d), dtype=nl.float32, buffer=nl.sbuf)
    listed_maxsq = nl.ndarray((_P, num_history_blocks), dtype=nl.float32, buffer=nl.sbuf)
    k_scale_sq = nl.ndarray((_P, 1), dtype=nl.float32, buffer=nl.sbuf)

    # Double-buffered K block and [V|1] block: the next block's pool reads overlap this block's compute.
    k_bufs = []
    v_aug_bufs = []
    for buf in range(2):
        k_bufs.append(nl.ndarray((d, kv_block_tiles * _P), dtype=k_pool.dtype, buffer=nl.sbuf))
        v_aug = nl.ndarray((_P, kv_block_tiles, d + 1), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.memset(v_aug[:, :, d : d + 1], 1.0)
        v_aug_bufs.append(v_aug)

    for head_idx in range(Nq):
        bt_col0 = head_idx * width_bt

        # Q: token-major tiles -> |q_i|^2 (fp32) and the d-major block (PE transpose, scaled on evict).
        # Rows past Sq keep 1.0: their c is never stored, and sqrt(0) is outside the Scalar engine's
        # accurate range.
        nisa.memset(q_sumsq, 1.0)
        for tile in range(num_output_tiles):
            rows = min(_P, Sq - tile * _P)
            nisa.dma_copy(
                dst=q_token[:rows, :d],
                src=q.ap(pattern=[[Nq * d, rows], [1, d]], offset=tile * _P * Nq * d + head_idx * d),
            )
            nisa.tensor_tensor(
                dst=squared[:rows, :d], data1=q_token[:rows, :d], data2=q_token[:rows, :d], op=nl.multiply
            )
            nisa.tensor_reduce(dst=q_sumsq[:rows, tile : tile + 1], op=nl.add, data=squared[:rows, :d], axis=[1])
            q_psum = nl.ndarray((d, _P), dtype=q.dtype, buffer=nl.psum, address=(0, 0))
            nisa.nc_transpose(q_psum[:d, :rows], q_token[:rows, :d])
            nisa.tensor_scalar(
                dst=q_sb[:, tile * _P : tile * _P + rows],
                data=q_psum[:d, :rows],
                op0=nl.multiply,
                operand0=q_scale,
            )

        # Key side of the bound: the listed blocks' sidecar entries, on every partition, max-reduced
        # over the blocks that hold a visible key.
        for entry in range(num_history_blocks):
            reg = nisa.scalar_load(bt_sb[0:1, bt_col0 + entry : bt_col0 + entry + 1])
            nisa.dma_copy(
                dst=listed_maxsq[:, entry : entry + 1],
                src=maxsq_planes.ap(pattern=[[0, _P], [1, 1]], offset=0, scalar_offset=reg, indirect_dim=0),
            )
        if block_visible is not None:
            nisa.tensor_tensor(dst=listed_maxsq, data1=listed_maxsq, data2=block_visible, op=nl.multiply)
        nisa.tensor_reduce(dst=k_scale_sq, op=nl.maximum, data=listed_maxsq, axis=[1])
        # Floored: with no written block listed (every key masked) c stays a small finite number.
        nisa.tensor_scalar(
            dst=k_scale_sq,
            data=k_scale_sq,
            op0=nl.multiply,
            operand0=float(q_scale) ** 2,
            op1=nl.maximum,
            operand1=_MIN_KEY_SCALE_SQ,
        )

        # c_i = sqrt(q_scale^2 * max|k|^2 * |q_i|^2), then partition-major -> token order on the PE
        # and back from HBM onto the free axis of every partition (the subtract's operand).
        nisa.activation(dst=c_tile, op=nl.sqrt, data=q_sumsq, scale=k_scale_sq)
        c_psum = nl.ndarray((_P, _P), dtype=nl.bfloat16, buffer=nl.psum, address=(0, 0))
        nisa.nc_transpose(c_psum[:num_output_tiles, :_P], c_tile[:_P, :num_output_tiles])
        nisa.tensor_copy(dst=c_token[:num_output_tiles, :_P], src=c_psum[:num_output_tiles, :_P])
        for tile in range(num_output_tiles):
            rows = min(_P, Sq - tile * _P)
            nisa.dma_copy(
                dst=c_row_hbm[head_idx : head_idx + 1, tile * _P : tile * _P + rows],
                src=c_token[tile : tile + 1, :rows],
            )
        nisa.dma_copy(dst=c_free, src=c_row_hbm.ap(pattern=[[0, _P], [1, Sq]], offset=head_idx * Sq))

        # O_aug output tiles in PSUM, one bank each, accumulated over all K tiles; the score banks
        # follow them.
        o_aug_psums = []
        for output_tile_idx in range(num_output_tiles):
            rows = min(_O_TILE_SIZE, Sq - output_tile_idx * _O_TILE_SIZE)
            o_aug_psums.append(
                nl.ndarray(
                    shape=(rows, d + 1),
                    dtype=nl.float32,
                    buffer=nl.psum,
                    address=(0, output_tile_idx * _PSUM_BANK_SIZE),
                )
            )

        _load_kv_block(k_planes, v_planes, bt_sb, bt_col0, 0, kv_block_tiles, Sh, block, d, k_bufs[0], v_aug_bufs[0])
        for kv_tile_idx in range(num_kv_tiles):
            kv_block_idx = kv_tile_idx // kv_block_tiles
            local_tile = kv_tile_idx % kv_block_tiles
            keys = min(_P, Sh - kv_tile_idx * _P)
            if local_tile == 0 and kv_block_idx < num_kv_blocks - 1:
                nxt = (kv_block_idx + 1) % 2
                _load_kv_block(
                    k_planes, v_planes, bt_sb, bt_col0, kv_block_idx + 1, kv_block_tiles, Sh, block, d,
                    k_bufs[nxt], v_aug_bufs[nxt],
                )
            k_block = k_bufs[kv_block_idx % 2]
            v_aug = v_aug_bufs[kv_block_idx % 2]

            for q_block_idx in range(num_q_blocks):
                sq_offset = q_block_idx * max_sq_block_size
                sq_block_size = min(max_sq_block_size, Sq - sq_offset)

                # MM1: K_tile^T @ Q block -> scores [keys, sq_block_size] in PSUM
                scores = nl.ndarray(
                    shape=(_P, sq_block_size),
                    dtype=scores_dtype,
                    buffer=nl.psum,
                    address=(0, (num_output_tiles + q_block_idx) * _PSUM_BANK_SIZE),
                )
                nisa.nc_matmul(
                    dst=scores[:keys, :],
                    stationary=k_block[:, nl.ds(local_tile * _P, keys)],
                    moving=q_sb[:, sq_offset : sq_offset + sq_block_size],
                )

                # scores - c_i on Vector, exp on Scalar; a masked key's bias makes its P zero.
                shifted = nl.ndarray(shape=(_P, sq_block_size), dtype=shifted_dtype, buffer=nl.sbuf)
                nisa.tensor_tensor(
                    dst=shifted[:keys, :],
                    data1=scores[:keys, :],
                    data2=c_free[:keys, sq_offset : sq_offset + sq_block_size],
                    op=nl.subtract,
                    engine=nisa.engine.vector,
                )
                probabilities = nl.ndarray(shape=(_P, sq_block_size), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.activation(
                    dst=probabilities[:keys, :],
                    data=shifted[:keys, :],
                    op=nl.exp,
                    scale=exp_scale,
                    bias=0.0 if key_bias is None else key_bias[:keys, kv_tile_idx : kv_tile_idx + 1],
                )

                # MM2: P @ [V|1] -> accumulate into O_aug [sq_tile_size, d+1] (tiled along Sq)
                first_tile = sq_offset // _O_TILE_SIZE
                end_tile = (sq_offset + sq_block_size + _O_TILE_SIZE - 1) // _O_TILE_SIZE
                for output_tile_idx in range(first_tile, end_tile):
                    col0 = output_tile_idx * _O_TILE_SIZE - sq_offset
                    rows = min(_O_TILE_SIZE, Sq - output_tile_idx * _O_TILE_SIZE)
                    nisa.nc_matmul(
                        dst=o_aug_psums[output_tile_idx],
                        stationary=probabilities[:keys, nl.ds(col0, rows)],
                        moving=v_aug[:keys, local_tile, :],
                        accumulate=kv_tile_idx > 0,
                    )

        # Evict each output tile's [sum P v | sum P] and store it.
        for output_tile_idx in range(num_output_tiles):
            rows = min(_O_TILE_SIZE, Sq - output_tile_idx * _O_TILE_SIZE)
            acc_tile = nl.ndarray(shape=(rows, d + 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=acc_tile, src=o_aug_psums[output_tile_idx])
            nisa.dma_copy(dst=acc_hbm[head_idx, nl.ds(output_tile_idx * _O_TILE_SIZE, rows), :], src=acc_tile)

    return acc_hbm, c_row_hbm


def _load_bounds(bounds):
    """``(sink_end, window_start, kv_len)`` as [128, 3] fp32 @ SBUF, the same on every partition."""
    bnd_i = nl.ndarray((_P, 3), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=bnd_i, src=bounds.ap(pattern=[[0, _P], [1, 3]], offset=0))
    bnd = nl.ndarray((_P, 3), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=bnd, src=bnd_i)
    return bnd


def _history_key_bias(bnd, num_kv_tiles):
    """[128, num_kv_tiles] fp32 @ SBUF from the bounds (``_load_bounds``), generated on chip.

    Column t is K tile t's per-partition bias for the exp (key position p = t * 128 + partition): 0
    for a visible key, ``MASK_BIAS`` for a masked one.
    """
    pos = nl.ndarray((_P, num_kv_tiles), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(dst=pos, pattern=[[_P, num_kv_tiles]], offset=0, channel_multiplier=1)
    sink = nl.ndarray((_P, num_kv_tiles), dtype=nl.float32, buffer=nl.sbuf)
    lo = nl.ndarray((_P, num_kv_tiles), dtype=nl.float32, buffer=nl.sbuf)
    hi = nl.ndarray((_P, num_kv_tiles), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=sink, data=pos, op0=nl.less, operand0=bnd[:, 0:1])
    nisa.tensor_scalar(dst=lo, data=pos, op0=nl.greater_equal, operand0=bnd[:, 1:2])
    nisa.tensor_scalar(dst=hi, data=pos, op0=nl.less, operand0=bnd[:, 2:3])
    nisa.tensor_tensor(dst=lo, data1=lo, data2=hi, op=nl.multiply)
    nisa.tensor_tensor(dst=sink, data1=sink, data2=lo, op=nl.maximum)  # visible: 1, masked: 0
    bias = nl.ndarray((_P, num_kv_tiles), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=bias, data=sink, op0=nl.subtract, operand0=1.0, op1=nl.multiply, operand1=-MASK_BIAS)
    return bias


def _history_block_visible(bnd, num_history_blocks, block):
    """[128, num_history_blocks] fp32 @ SBUF from the bounds: 1 for a listed block with a visible key.

    Block e covers positions [e * block, (e + 1) * block). It reaches the sink when its first position
    is below sink_end, and the window when its first position is below kv_len, its last one is at or
    past window_start and the window is not empty. A block masked whole gets 0.
    """
    first = nl.ndarray((_P, num_history_blocks), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(dst=first, pattern=[[block, num_history_blocks]], offset=0, channel_multiplier=0)
    sink = nl.ndarray((_P, num_history_blocks), dtype=nl.float32, buffer=nl.sbuf)
    window = nl.ndarray((_P, num_history_blocks), dtype=nl.float32, buffer=nl.sbuf)
    last = nl.ndarray((_P, num_history_blocks), dtype=nl.float32, buffer=nl.sbuf)
    nonempty = nl.ndarray((_P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=sink, data=first, op0=nl.less, operand0=bnd[:, 0:1])
    nisa.tensor_scalar(dst=window, data=first, op0=nl.less, operand0=bnd[:, 2:3])
    nisa.tensor_scalar(
        dst=last, data=first, op0=nl.add, operand0=float(block - 1), op1=nl.greater_equal, operand1=bnd[:, 1:2]
    )
    nisa.tensor_scalar(dst=nonempty, data=bnd[:, 1:2], op0=nl.less, operand0=bnd[:, 2:3])
    nisa.tensor_tensor(dst=window, data1=window, data2=last, op=nl.multiply)
    nisa.tensor_scalar(dst=window, data=window, op0=nl.multiply, operand0=nonempty)
    nisa.tensor_tensor(dst=sink, data1=sink, data2=window, op=nl.maximum)
    return sink


def _load_kv_block(k_planes, v_planes, bt_sb, bt_col0, kv_block_idx, kv_block_tiles, Sh, block, d, k_buf, v_aug):
    """History positions of K/V block ``kv_block_idx`` into ``k_buf`` [d, keys] and ``v_aug[..., :d]``.

    One K DMA per pool block the range touches (``scalar_offset`` = its block-table entry). V carries
    the keys on partitions, 128 per tile: a pool block's rows are a leading partial tile, a run of
    whole tiles and a trailing partial tile, one DMA each.
    """
    k0 = kv_block_idx * kv_block_tiles * _P
    extent = min(kv_block_tiles * _P, Sh - k0)
    pieces = _segments(k0, extent, block)
    for i in range(len(pieces)):
        entry, a, count, r0 = pieces[i]
        reg = nisa.scalar_load(bt_sb[0:1, bt_col0 + entry : bt_col0 + entry + 1])
        nisa.dma_copy(
            dst=k_buf[:, r0 : r0 + count],
            src=k_planes.ap(pattern=[[block, d], [1, count]], offset=a, scalar_offset=reg, indirect_dim=0),
        )
        r = r0
        end = r0 + count
        while r < end:
            tile = r // _P
            p0 = r - tile * _P
            if p0 == 0 and end - r >= _P:
                tiles = (end - r) // _P
                nisa.dma_copy(
                    dst=v_aug[:, tile : tile + tiles, :d],
                    src=v_planes.ap(
                        pattern=[[d, _P], [_P * d, tiles], [1, d]],
                        offset=(a + r - r0) * d,
                        scalar_offset=reg,
                        indirect_dim=0,
                    ),
                )
                r = r + tiles * _P
            else:
                rows = min(_P - p0, end - r)
                nisa.dma_copy(
                    dst=v_aug[p0 : p0 + rows, tile, :d],
                    src=v_planes.ap(
                        pattern=[[d, rows], [1, d]], offset=(a + r - r0) * d, scalar_offset=reg, indirect_dim=0
                    ),
                )
                r = r + rows
