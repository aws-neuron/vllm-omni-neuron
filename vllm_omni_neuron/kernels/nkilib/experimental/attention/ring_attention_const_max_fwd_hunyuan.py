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

"""Ring constant-max attention forward, non-causal, for HunyuanVideo-1.5.

HunyuanVideo-1.5's fork of ``ring_attention_const_max_fwd.py`` in this directory: one compile-time
constant ``softmax_max`` stands in for every row's softmax max, so the ring steps add their unnormalized
partials and the output is normalized once.

At each ring step after the first, the neighbour's K/V arrives in this rank's HBM ring buffer by collective permute
(one per chunk of heads). Each head's K/V for the step is then loaded from HBM into SBUF once and reused by every
Q block (see _run_ring).

Zero keys (all-zero K and V rows the caller wrote as padding) can be removed from the softmax: each adds
exp(-softmax_max) to every row's sum and nothing to its numerator, so the normalize subtracts that share per
zero key.
"""

from typing import Optional

import nki
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl
from nki.collectives import ReplicaGroup

from ...core.utils.kernel_assert import kernel_assert
from ...core.utils.kernel_helpers import div_ceil
from ...core.utils.modular_allocator import ModularAllocator
from .. import neurotile as nt
from .attention_const_max import _accumulate_partial, _max_sq_block_size

_P = nl.tile_size.pmax  # 128: partition dimension (also the head dim and the 128-token group size)
_PSUM_BANK_SIZE = nl.tile_size.psum_bank_fmax_bytes  # 2048: per-bank byte stride for psum address free-offset

# Transpose pipeline: each load and store DMA moves _TRANSPOSE_SUBTILES_PER_DMA 128-token sub-tiles, and
# _TRANSPOSE_PIPELINE_DEPTH groups are in flight so the next group's load overlaps this group's transpose and
# store. Each in-flight sub-tile has its own PSUM bank so the transposes do not serialize on one bank; the
# product must not exceed the 8 banks.
_TRANSPOSE_SUBTILES_PER_DMA = 2
_TRANSPOSE_PIPELINE_DEPTH = 4

# Token groups the normalize writes before it stores them (one strided DMA per chunk), and how many such chunks
# are in flight.
# Costs _NORMALIZE_CHUNKS_IN_FLIGHT * _NORMALIZE_STORE_GROUPS * head_dim * out_dtype bytes per partition
# (4 KB at head_dim 128, bf16).
_NORMALIZE_STORE_GROUPS = 8
_NORMALIZE_CHUNKS_IN_FLIGHT = 2

# Per-partition SBUF kept free of the ring's buffers, for the probability tiles, the normalize scratch and the
# zero-key scratch.
_SBUF_RESERVE_BYTES = 40 * 1024

# KV tiles MM1+exp run ahead of MM2.
_ATTENTION_PIPELINE_DEPTH = 8


@nki.jit
def ring_attention_const_max_fwd(
    q: nl.NkiTensor,
    k: nl.NkiTensor,
    v: nl.NkiTensor,
    softmax_max: float,
    replica_groups: tuple[tuple[int, ...], ...],
    softmax_scale: Optional[float] = None,
    zero_keys: Optional[nl.NkiTensor] = None,
    q_tail: Optional[nl.NkiTensor] = None,
    k_tail: Optional[nl.NkiTensor] = None,
    v_tail: Optional[nl.NkiTensor] = None,
    num_heads: Optional[int] = None,
    q_head_offset: int = 0,
    k_head_offset: int = 0,
    v_head_offset: int = 0,
    rope_cos: Optional[nl.NkiTensor] = None,
    rope_sin: Optional[nl.NkiTensor] = None,
) -> nl.NkiTensor:
    """Fixed-max ring attention forward (non-causal), with each ring step's K/V resident in SBUF.

    Dimensions:
        b: batch, h: heads (MHA; q_h == k_h), d: head dim (must be 128),
        seqlen: per-rank sequence length (arbitrary; a non-128-multiple final group is handled).

    Q, K and V are read in place, token-major, as the QKV projection writes them: each is a head range of a
    ``[b, s, n, d]`` tensor (q, k and v may all be the projection output), followed by an optional trailing
    piece (Hunyuan's text stream; for V, also the zeroed video pad rows). RoPE, when given, is applied to Q's
    and K's leading rows in the kernel, so the caller needs no copy or re-layout of the projection.

    Args:
        q (nl.NkiTensor): Query's leading rows, token-major [b, s_lead, n, d], bf16: heads
            [q_head_offset, q_head_offset + h). seqlen = s_lead + q_tail rows.
        k (nl.NkiTensor): Key's leading rows, as q: rows [0, s_lead) of heads [k_head_offset, +h).
        v (nl.NkiTensor): Value's leading rows, as q: rows [0, seqlen - v_tail rows) of heads
            [v_head_offset, +h).
        softmax_max (float): Compile-time constant used in place of each row's softmax max. Output is
            mathematically invariant to it; too low overflows exp, too high underflows it.
        replica_groups (tuple): Every CP ring, as tuples of global ranks, all the same size (at least 2); the
            ring size is the group size. A single rank is not a ring.
        softmax_scale (float, optional): Softmax scale. Default 1/sqrt(d).
        zero_keys (nl.NkiTensor, optional): [128, 1] fp32, every row the number of all-zero keys across the
            whole ring (keys the caller zeroed in place of a mask, e.g. padding); they are removed from the
            softmax, as if absent. None keeps every key.
        q_tail, k_tail (nl.NkiTensor, optional): Query's and key's trailing rows, token-major [b, s_tail, h, d],
            bf16, not rotated. None: no trailing rows.
        v_tail (nl.NkiTensor, optional): Value's trailing rows, token-major [b, s_vtail, h, d], bf16. None: none.
        num_heads (int, optional): h. Default q's head count.
        q_head_offset, k_head_offset, v_head_offset (int): First head of Q, K and V in their tensors.
        rope_cos, rope_sin (nl.NkiTensor, optional): Interleaved rotary tables [s_lead, d] for Q's and K's
            leading rows, applied in fp32 as apply_rotary_emb does. None: no rotation.

    Returns:
        o (nl.NkiTensor): [b, h, seqlen, d], attention output.

    Notes:
        - Non-causal only. Requires Trainium2 or later.
        - MHA only (q_h == k_h; broadcast before calling).
        - Supports LNC1 and LNC2 (sharded on batch*heads, which must be divisible by the LNC core count).
        - One head's Q, K/V and fp32 accumulator must fit in SBUF together, about 10 bytes per token per
          partition; a longer seqlen fails a kernel assert.
    """
    kernel_assert(nisa.get_nc_version() > nisa.nc_version.gen2, "ring_attention_const_max_fwd not supported on trn1")

    batch, lead_rows, _, head_dim = q.shape
    q_heads = q.shape[2] if num_heads is None else num_heads
    tail_rows = 0 if q_tail is None else q_tail.shape[1]
    seqlen = lead_rows + tail_rows
    v_tail_rows = 0 if v_tail is None else v_tail.shape[1]
    kernel_assert(head_dim == _P, f"head_dim must be 128, got {head_dim}")

    def check_and_flatten(t: nl.NkiTensor, name: str, rows: int, first_head: int) -> nl.NkiTensor:
        """Check a token-major piece [b, >= rows, n, d] holding heads [first_head, first_head + h); flatten it."""
        kernel_assert(
            t.shape[0] == batch and t.shape[1] >= rows and t.shape[3] == head_dim and t.dtype == nl.bfloat16,
            f"{name} must be token-major bf16 [{batch}, >= {rows}, n, {head_dim}]; got {t.shape} {t.dtype}",
        )
        kernel_assert(
            0 <= first_head and first_head + q_heads <= t.shape[2],
            f"{name}: heads [{first_head}, {first_head + q_heads}) exceed its {t.shape[2]} heads",
        )
        return t.reshape((batch, t.shape[1], t.shape[2] * head_dim))

    q = check_and_flatten(q, "q", lead_rows, q_head_offset)
    k = check_and_flatten(k, "k", lead_rows, k_head_offset)
    v = check_and_flatten(v, "v", seqlen - v_tail_rows, v_head_offset)
    if q_tail is not None or k_tail is not None:
        kernel_assert(
            q_tail is not None and k_tail is not None and k_tail.shape[1] == tail_rows,
            "q_tail and k_tail must be given together, with the same rows",
        )
        q_tail = check_and_flatten(q_tail, "q_tail", tail_rows, 0)
        k_tail = check_and_flatten(k_tail, "k_tail", tail_rows, 0)
    if v_tail is not None:
        v_tail = check_and_flatten(v_tail, "v_tail", v_tail_rows, 0)
    if rope_cos is not None:
        kernel_assert(
            tuple(rope_cos.shape) == (lead_rows, head_dim) and tuple(rope_sin.shape) == (lead_rows, head_dim),
            f"rope_cos/rope_sin must be [{lead_rows}, {head_dim}]; got {rope_cos.shape}, {rope_sin.shape}",
        )

    # The ring size is read from the tuple: ReplicaGroup does not expose its groups.
    kernel_assert(len(replica_groups) > 0, "replica_groups must list every CP ring")
    num_workers = len(replica_groups[0])
    kernel_assert(num_workers >= 2, f"ring attention needs >= 2 ranks per ring, got {num_workers}")
    for group_idx in range(len(replica_groups)):
        kernel_assert(len(replica_groups[group_idx]) == num_workers, "every replica group must have the ring's size")

    batch_heads = batch * q_heads
    num_token_groups = div_ceil(seqlen, _P)
    # The ring's K/V buffers are padded up to a whole number of 128-token groups so every KV tile is a
    # full 128 tokens. The pad tokens are zeroed and their [V|1] ones column is zero, so they add nothing
    # to either Σ P·V or Σ P·1.
    seq_padded = num_token_groups * _P
    kv_pad_rows = seq_padded - seqlen
    softmax_scale = softmax_scale or (1.0 / float(head_dim**0.5))

    o = nl.ndarray((batch_heads, seqlen, head_dim), dtype=q.dtype, buffer=nl.shared_hbm)

    # LNC head sharding: each core stages a contiguous block of heads (the ring interleaves ownership; see
    # _run_ring).
    program_ndims = nl.program_ndim()
    shard_id = nl.program_id(0) if program_ndims == 1 else 0
    num_shards = nl.num_programs(0) if program_ndims == 1 else 1
    kernel_assert(batch_heads % num_shards == 0, "batch*heads must be divisible by the LNC core count")
    num_heads_per_shard = batch_heads // num_shards
    head_offset = shard_id * num_heads_per_shard

    # Two HBM ring buffers [batch_heads, 128, kv_row_width]: each head's K^T and [V|1] tiles sit side by side
    # along the row, so one permute carries both. Rows are padded to a multiple of 64 bytes, so every row starts
    # 64-byte aligned.
    row_align_elements = 64 // 2  # bf16 elements per 64 bytes
    kv_row_width = div_ceil(seq_padded + num_token_groups * (head_dim + 1), row_align_elements) * row_align_elements
    kv_buffers = []
    for buffer_idx in range(2):
        kv_buffers.append(
            nl.ndarray(
                (batch_heads, _P, kv_row_width), dtype=k.dtype, buffer=nl.shared_hbm, name=f"cm_kv_buf_{buffer_idx}"
            )
        )

    replica_group = ReplicaGroup(replica_groups)

    allocator = ModularAllocator(initial_address=0)
    # Prologue: K^T into the first ring buffer and Q^T once, each read in place: the leading rows (rotated),
    # then the trailing rows. _run_ring stages V.
    rope_address = allocator.get_current_address()
    rope = None
    if rope_cos is not None:
        rope_columns = div_ceil(lead_rows, _P) * head_dim
        rope = tuple(
            allocator.alloc_sbuf_tensor(shape=(_P, rope_columns), dtype=t.dtype) for t in (rope_cos, rope_sin)
        )
        for table_sbuf, table in zip(rope, (rope_cos, rope_sin)):
            _load_token_tiles(table_sbuf, table, lead_rows, head_dim)
    q_transposed = nl.ndarray((batch_heads, head_dim, seqlen), dtype=q.dtype, buffer=nl.shared_hbm, name="cm_q_t")
    for dst, lead, first_head, tail, dst_row_len in (
        (kv_buffers[0], k, k_head_offset, k_tail, kv_row_width),
        (q_transposed, q, q_head_offset, q_tail, seqlen),
    ):
        _transpose_heads(
            dst, lead, head_dim, lead_rows, num_heads_per_shard, head_offset, allocator, dst_row_len=dst_row_len,
            heads_per_batch=q_heads, src_head_offset=first_head, rope=rope,
        )
        if tail_rows > 0:
            _transpose_heads(
                dst, tail, head_dim, tail_rows, num_heads_per_shard, head_offset, allocator, dst_row_len=dst_row_len,
                heads_per_batch=q_heads, dst_col_offset=lead_rows,
            )
    allocator.set_current_address(rope_address)
    if kv_pad_rows > 0:
        _zero_k_pad(kv_buffers[0], seqlen, seq_padded, head_dim, num_heads_per_shard, head_offset, allocator)
    if num_shards > 1:
        nisa.core_barrier(q_transposed, (0, 1))
        nisa.core_barrier(kv_buffers[0], (0, 1))
    # V's token-major pieces, (src, src_first_head, first_row, rows): the leading rows, then the trailing ones.
    v_pieces = [(v, v_head_offset, 0, seqlen - v_tail_rows)]
    if v_tail_rows > 0:
        v_pieces.append((v_tail, 0, seqlen - v_tail_rows, v_tail_rows))
    _run_ring(
        q_transposed, kv_buffers, v_pieces, o, replica_group, num_workers, softmax_scale, softmax_max, seqlen,
        seq_padded, kv_pad_rows, head_dim, num_token_groups, num_heads_per_shard, q_heads, shard_id, num_shards,
        allocator, zero_keys,
    )
    return o.reshape((batch, q_heads, seqlen, head_dim))


# Local helpers (attention_const_max.py provides neither). softmax_max is a compile-time float here, so
# _prepare_softmax_max returns a scalar.
def _has_vector_engine_exp() -> bool:
    """True when nisa.exponential is available (gen4-sub1+), using the Vector engine for exp."""
    return (nisa.get_nc_version() > nisa.nc_version.gen4) or (
        nisa.get_nc_version() == nisa.nc_version.gen4 and nisa.get_nc_sub_version() == 1
    )


def _prepare_softmax_max(softmax_max: float) -> float:
    """Return ``softmax_max`` signed for :func:`_exp_scores`: +max for nisa.exponential, which subtracts
    ``max_value``, and -max for nisa.activation, which adds ``bias``."""
    return softmax_max if _has_vector_engine_exp() else -softmax_max


def _copy_token_major_heads(
    dst: nl.NkiTensor,
    dst_row: int,
    src: nl.NkiTensor,
    src_first_head: int,
    rows: int,
    heads_per_batch: int,
    first_head: int,
    num_heads: int,
) -> None:
    """Copy ``rows`` token rows of heads ``[first_head, first_head + num_heads)`` from a token-major HBM tensor
    into head-major ``dst``.

    ``src`` is ``[batch, >= rows, n * head_dim]``. Head ``b * heads_per_batch + h`` reads ``src`` head
    ``src_first_head + h`` of batch ``b`` into rows ``[dst_row, dst_row + rows)`` of its ``dst`` row
    (``dst`` is ``[batch_heads, seq, head_dim]``).
    """
    head_dim = dst.shape[2]
    src_row_len = src.shape[2]
    for local_idx in range(num_heads):
        head_idx = first_head + local_idx
        nisa.dma_copy(
            dst=dst[head_idx][dst_row : dst_row + rows, :],
            src=src.select(dim=0, index=head_idx // heads_per_batch).ap(
                pattern=[[src_row_len, rows], [1, head_dim]],
                offset=(src_first_head + head_idx % heads_per_batch) * head_dim,
            ),
        )


def _zero_k_pad(
    k_buffer: nl.NkiTensor,
    seqlen: int,
    seq_padded: int,
    head_dim: int,
    num_heads_per_shard: int,
    head_offset: int,
    allocator: ModularAllocator,
) -> None:
    """Zero the pad tokens [seqlen, seq_padded) of this shard's heads in ``k_buffer``, K^T in columns
    [0, seq_padded) of [batch_heads, head_dim, >= seq_padded]."""
    # The pad makes every KV tile a full 128 tokens. Fresh HBM is not guaranteed to be zero: a stale pad key
    # could overflow exp(). The V pad is zeroed and its [V|1] ones column cleared when _run_ring stages V.
    scratch_address = allocator.get_current_address()
    # seq_padded - seqlen < 128, so one (128, head_dim) zero tile covers the pad.
    zeros = allocator.alloc_sbuf_tensor(shape=(_P, head_dim), dtype=k_buffer.dtype)
    nisa.memset(zeros, 0.0)
    pad = seq_padded - seqlen
    for local_idx in range(num_heads_per_shard):
        head_idx = local_idx + head_offset
        nisa.dma_copy(dst=k_buffer[head_idx][:, seqlen:seq_padded], src=zeros[:head_dim, :pad])
    allocator.set_current_address(scratch_address)


def _rotate_kv(src_kv: nl.NkiTensor, dst_kv: nl.NkiTensor, replica_group: ReplicaGroup) -> None:
    """Rotate one ring step's packed K/V heads around the ring: send ``src_kv``, receive into ``dst_kv``."""
    # K^T and [V|1] share one packed buffer, so a single collective carries both.
    ncc.collective_permute_implicit(
        srcs_by_channel=[[src_kv]],
        dsts_by_channel=[[dst_kv]],
        replica_group=replica_group,
    )


def _rotate_interleaved(
    dst: nl.NkiTensor,
    x: nl.NkiTensor,
    cos: nl.NkiTensor,
    sin: nl.NkiTensor,
    rows: int,
    columns: int,
    scratch: tuple[nl.NkiTensor, nl.NkiTensor],
) -> None:
    """Write the interleaved RoPE of the bf16 SBUF tile ``x`` [rows, columns] into ``dst``, computed in fp32.

    Lane pairs (2i, 2i+1) of every token row rotate by ``cos``/``sin`` (bf16 or fp32, same [rows, columns]
    layout): dst[2i] = x[2i]*c - x[2i+1]*s and dst[2i+1] = x[2i+1]*c + x[2i]*s, rounded as apply_rotary_emb
    rounds them (fp32 products and sum, then the bf16 store). ``scratch`` is two fp32 [_P, >= columns] tiles.
    """
    x_cos, x_sin = scratch
    x, cos, sin, dst = x[:rows, :columns], cos[:rows, :columns], sin[:rows, :columns], dst[:rows, :columns]
    x_cos, x_sin = x_cos[:rows, :columns], x_sin[:rows, :columns]

    def even(t: nl.NkiTensor) -> nl.NkiTensor:
        return t.slice(1, 0, columns, 2)

    def odd(t: nl.NkiTensor) -> nl.NkiTensor:
        return t.slice(1, 1, columns, 2)

    nisa.tensor_tensor(dst=x_cos, data1=x, data2=cos, op=nl.multiply)
    # x_sin[2i] = x[2i+1]*s[2i], x_sin[2i+1] = x[2i]*s[2i+1]
    nisa.tensor_tensor(dst=even(x_sin), data1=odd(x), data2=even(sin), op=nl.multiply)
    nisa.tensor_tensor(dst=odd(x_sin), data1=even(x), data2=odd(sin), op=nl.multiply)
    nisa.tensor_tensor(dst=even(dst), data1=even(x_cos), data2=even(x_sin), op=nl.subtract)
    nisa.tensor_tensor(dst=odd(dst), data1=odd(x_cos), data2=odd(x_sin), op=nl.add)


def _load_token_tiles(dst: nl.NkiTensor, src: nl.NkiTensor, rows: int, head_dim: int) -> None:
    """Load HBM ``src`` [rows, head_dim] into SBUF ``dst`` [_P, T * head_dim]: token ``t`` at partition ``t % 128``,
    columns ``(t // 128) * head_dim``, the layout of :func:`_transpose_head`'s loaded tiles."""
    whole = rows // _P
    if whole > 0:
        nisa.dma_copy(
            dst=dst[:_P, : whole * head_dim],
            src=src.ap(pattern=[[head_dim, _P], [_P * head_dim, whole], [1, head_dim]], offset=0),
        )
    if rows > whole * _P:
        tail = rows - whole * _P
        nisa.dma_copy(dst=dst[:tail, whole * head_dim : (whole + 1) * head_dim], src=src[whole * _P : rows, :])


def _transpose_head(
    dst_head: nl.NkiTensor,
    src_batch: nl.NkiTensor,
    head_dim: int,
    seqlen: int,
    loaded_tiles: list[nl.NkiTensor],
    transposed_tiles: list[nl.NkiTensor],
    psum_banks: list[list[nl.NkiTensor]],
    subtiles_per_group: int,
    dst_row_len: int,
    src_row_len: int,
    src_col_offset: int = 0,
    dst_col_offset: int = 0,
    rope: Optional[tuple] = None,
) -> None:
    """Transpose one head into columns ``[dst_col_offset, dst_col_offset + seqlen)`` of ``dst_head``
    [head_dim, dst_row_len] on the PE.

    The head is the ``head_dim`` columns at ``src_col_offset`` of every token row of ``src_batch``
    [seqlen, src_row_len] (token-major). ``loaded_tiles``, ``transposed_tiles`` and ``psum_banks`` are the
    pipeline's per-slot SBUF and PSUM buffers from :func:`_transpose_heads`; ``subtiles_per_group`` sub-tiles
    move per DMA. ``rope`` is None, or ``(cos, sin, rotated, scratch)``: the RoPE tables in
    :func:`_load_token_tiles` layout, a per-slot bf16 tile for the rotated tokens, and per-slot fp32 scratch;
    the tokens are then rotated (:func:`_rotate_interleaved`) before the transpose.
    """
    # Each group: one strided load, one PE transpose per sub-tile, and one contiguous store.
    pipeline_depth = len(loaded_tiles)
    group_columns = subtiles_per_group * _P  # columns spanning one coalesced group (== subtiles_per_group*head_dim)

    def rotated(slot: int, rows: int, columns: int, first_column: int) -> nl.NkiTensor:
        """The slot's loaded tokens, rotated when ``rope`` is set; ``first_column`` is their column in the tables."""
        if rope is None:
            return loaded_tiles[slot]
        cos, sin, rotated_tiles, scratch = rope
        _rotate_interleaved(
            rotated_tiles[slot], loaded_tiles[slot], cos[:, first_column : first_column + columns],
            sin[:, first_column : first_column + columns], rows, columns, (scratch[0][slot], scratch[1][slot]),
        )
        return rotated_tiles[slot]

    num_coalesced_groups = seqlen // group_columns
    for group_idx in range(num_coalesced_groups):
        pipeline_slot = group_idx % pipeline_depth
        group_start_token = group_idx * group_columns

        src_group = src_batch.ap(
            pattern=[[src_row_len, _P], [_P * src_row_len, subtiles_per_group], [1, head_dim]],
            offset=src_col_offset + group_start_token * src_row_len,
        )
        nisa.dma_copy(
            dst=loaded_tiles[pipeline_slot][:_P, :group_columns],
            src=src_group,
            dge_mode=nisa.dge_mode.hwdge,
            engine=nisa.engine.sync,
        )
        tokens = rotated(pipeline_slot, _P, group_columns, group_start_token // _P * head_dim)

        for subtile_idx in range(subtiles_per_group):
            nisa.nc_transpose(
                psum_banks[pipeline_slot][subtile_idx][:head_dim, :_P],
                tokens[:_P, subtile_idx * head_dim : subtile_idx * head_dim + head_dim],
            )
            nisa.tensor_copy(
                transposed_tiles[pipeline_slot][:head_dim, subtile_idx * _P : subtile_idx * _P + _P],
                psum_banks[pipeline_slot][subtile_idx][:head_dim, :_P],
                engine=nisa.engine.scalar,
            )

        # Contiguous store: the group's transposed sub-tiles sit side by side along dst's free axis.
        dst_group = dst_head.ap(
            pattern=[[dst_row_len, head_dim], [1, group_columns]], offset=dst_col_offset + group_start_token
        )
        nisa.dma_copy(dst=dst_group, src=transposed_tiles[pipeline_slot][:head_dim, :group_columns])

    # Remainder: the trailing seqlen % group_columns tokens, one sub-tile per DMA. A whole sub-tile and the
    # sub-128 tail cannot share one strided load (their partition counts differ).
    remainder = seqlen - num_coalesced_groups * group_columns
    for remainder_subtile_idx in range((remainder + _P - 1) // _P):
        rows = min(_P, remainder - remainder_subtile_idx * _P)  # real tokens: 128, or the tail's < 128
        pipeline_slot = (num_coalesced_groups + remainder_subtile_idx) % pipeline_depth
        token_start = num_coalesced_groups * group_columns + remainder_subtile_idx * _P
        src_tile = src_batch.ap(
            pattern=[[src_row_len, rows], [1, head_dim]], offset=src_col_offset + token_start * src_row_len
        )
        nisa.dma_copy(
            dst=loaded_tiles[pipeline_slot][:rows, :head_dim],
            src=src_tile,
            dge_mode=nisa.dge_mode.hwdge,
            engine=nisa.engine.sync,
        )
        tokens = rotated(pipeline_slot, rows, head_dim, token_start // _P * head_dim)
        nisa.nc_transpose(psum_banks[pipeline_slot][0][:head_dim, :rows], tokens[:rows, :head_dim])
        nisa.tensor_copy(
            transposed_tiles[pipeline_slot][:head_dim, :rows],
            psum_banks[pipeline_slot][0][:head_dim, :rows],
            engine=nisa.engine.scalar,
        )
        dst_tile = dst_head.ap(pattern=[[dst_row_len, head_dim], [1, rows]], offset=dst_col_offset + token_start)
        nisa.dma_copy(dst=dst_tile, src=transposed_tiles[pipeline_slot][:head_dim, :rows])


def _transpose_heads(
    dst: nl.NkiTensor,
    src: nl.NkiTensor,
    head_dim: int,
    seqlen: int,
    num_heads_per_shard: int,
    head_offset: int,
    allocator: ModularAllocator,
    dst_row_len: int,
    heads_per_batch: int,
    src_head_offset: int = 0,
    dst_col_offset: int = 0,
    rope: Optional[tuple[nl.NkiTensor, nl.NkiTensor]] = None,
) -> None:
    """Transpose this LNC shard's heads of token-major HBM src [batch, >= seqlen, n * head_dim] into columns
    ``[dst_col_offset, dst_col_offset + seqlen)`` of HBM dst [batch_heads, head_dim, dst_row_len] on the PE.

    Head ``head_idx`` is batch ``head_idx // heads_per_batch``, src head
    ``src_head_offset + head_idx % heads_per_batch`` of every token row.

    Args:
        dst, src: HBM destination and source.
        head_dim, seqlen: head size and the tokens to transpose.
        num_heads_per_shard, head_offset: this shard's contiguous heads.
        allocator: SBUF allocator; the scratch is freed on return.
        dst_row_len: dst's row length, at least ``dst_col_offset + seqlen``. Only those columns are written.
        heads_per_batch, src_head_offset: heads per batch, and the first one's head in src's token row.
        dst_col_offset: dst column of the first token.
        rope: None, or SBUF ``(cos, sin)`` tables in :func:`_load_token_tiles` layout: the tokens are rotated
            (interleaved RoPE, fp32) before the transpose.
    """
    subtiles_per_group, pipeline_depth = _TRANSPOSE_SUBTILES_PER_DMA, _TRANSPOSE_PIPELINE_DEPTH
    group_columns = subtiles_per_group * _P

    scratch_address = allocator.get_current_address()
    # One tile per pipeline slot.
    loaded_tiles = allocator.alloc_sbuf_tensor(shape=(_P, group_columns), dtype=dst.dtype, block_dim=[pipeline_depth])
    transposed_tiles = allocator.alloc_sbuf_tensor(
        shape=(head_dim, group_columns), dtype=dst.dtype, block_dim=[pipeline_depth]
    )
    rope_buffers = None
    if rope is not None:
        rotated_tiles = allocator.alloc_sbuf_tensor(
            shape=(_P, group_columns), dtype=dst.dtype, block_dim=[pipeline_depth]
        )
        # align_to=4: fp32 operands must start 4-byte aligned, and the allocator packs tiles end to end.
        scratch = [
            allocator.alloc_sbuf_tensor(
                shape=(_P, group_columns), dtype=nl.float32, block_dim=[pipeline_depth], align_to=4
            )
            for _ in range(2)
        ]
        rope_buffers = (rope[0], rope[1], rotated_tiles, scratch)
    # One PSUM bank per in-flight sub-tile, at explicit bank addresses: `allocator` packs SBUF tiles end to end
    # and cannot place whole PSUM banks.
    psum_banks = []
    for pipeline_slot in range(pipeline_depth):
        group_banks = []
        for subtile_idx in range(subtiles_per_group):
            group_banks.append(
                nl.ndarray(
                    (head_dim, _P),
                    dtype=dst.dtype,
                    buffer=nl.psum,
                    address=(0, (pipeline_slot * subtiles_per_group + subtile_idx) * _PSUM_BANK_SIZE),
                )
            )
        psum_banks.append(group_banks)

    for local_head_idx in range(num_heads_per_shard):
        head_idx = local_head_idx + head_offset
        _transpose_head(
            dst.select(dim=0, index=head_idx),
            src.select(dim=0, index=head_idx // heads_per_batch),
            head_dim,
            seqlen,
            loaded_tiles,
            transposed_tiles,
            psum_banks,
            subtiles_per_group,
            dst_row_len=dst_row_len,
            src_row_len=src.shape[2],
            src_col_offset=(src_head_offset + head_idx % heads_per_batch) * head_dim,
            dst_col_offset=dst_col_offset,
            rope=rope_buffers,
        )

    allocator.set_current_address(scratch_address)


def _normalize_head(
    accumulator: nl.NkiTensor,
    accumulator_offset: int,
    out: nl.NkiTensor,
    head_dim: int,
    num_token_groups: int,
    seqlen: int,
    allocator: ModularAllocator,
    zero_share: Optional[nl.NkiTensor] = None,
) -> None:
    """Normalize one head from the resident SBUF accumulator and store it to HBM.

    o = o_acc / max(sum_acc, 1e-30), or with ``zero_share``
    o = o_acc / max(sum_acc - zero_share, 1e-6 * sum_acc, 1e-30).

    This head's token-group g lives at accumulator[:, accumulator_offset + g*(head_dim+1) : +(head_dim+1)]:
    head_dim output columns, then the sum column. ``zero_share`` ([128, 1] fp32 SBUF, or None) is the zero
    keys' share of every row's sum.
    """
    # Floor on a row's sum after the zero keys' share is removed, relative to the sum before. When the zero keys
    # hold nearly all of a row's mass, fp32 cancellation can leave sum - zero_share at or below 0; the floor keeps
    # the rescale bounded and changes only rows whose real keys hold less than this fraction of the sum.
    zero_key_sum_floor = 1e-6
    scratch_address = allocator.get_current_address()
    num_chunks = div_ceil(num_token_groups, _NORMALIZE_STORE_GROUPS)
    chunks_in_flight = min(num_chunks, _NORMALIZE_CHUNKS_IN_FLIGHT)
    rotating_tiles = min(num_token_groups, _NORMALIZE_STORE_GROUPS * chunks_in_flight)
    # align_to=4: the bf16 buffers allocated before this can leave the allocator 2 bytes past 4-byte
    # alignment, and neuronx-cc requires fp32 operands to be 4-byte aligned.
    sum_clamped = allocator.alloc_sbuf_tensor(
        shape=(_P, 1), dtype=nl.float32, block_dim=[num_token_groups], num_free_tiles=[rotating_tiles], align_to=4
    )
    reciprocal_sum = allocator.alloc_sbuf_tensor(
        shape=(_P, 1), dtype=nl.float32, block_dim=[num_token_groups], num_free_tiles=[rotating_tiles]
    )
    # One chunk buffer holds _NORMALIZE_STORE_GROUPS groups side by side along the free axis, so the whole
    # chunk stores in one strided DMA.
    out_chunks = allocator.alloc_sbuf_tensor(
        shape=(_P, _NORMALIZE_STORE_GROUPS * head_dim),
        dtype=out.dtype,
        block_dim=[num_chunks],
        num_free_tiles=[chunks_in_flight],
    )

    for chunk_idx in range(num_chunks):
        first_group = chunk_idx * _NORMALIZE_STORE_GROUPS
        groups_in_chunk = min(_NORMALIZE_STORE_GROUPS, num_token_groups - first_group)
        o_chunk = out_chunks[chunk_idx]
        # Groups in this chunk whose 128 rows are all real. Only a trailing partial group (seqlen not a
        # 128-multiple) is excluded, and it is always the last group of the last chunk.
        whole_groups = min(groups_in_chunk, max(0, seqlen // _P - first_group))

        for local_idx in range(groups_in_chunk):
            group_idx = first_group + local_idx
            token_start = group_idx * _P
            rows = min(_P, seqlen - token_start)  # final query group is partial when seqlen % 128 != 0
            group_offset = accumulator_offset + group_idx * (head_dim + 1)
            o_view = accumulator[:rows, group_offset : group_offset + head_dim]
            sum_view = accumulator[:rows, group_offset + head_dim : group_offset + head_dim + 1]
            sum_tile = sum_clamped[group_idx]
            reciprocal_tile = reciprocal_sum[group_idx]
            o_slot = o_chunk[:, local_idx * head_dim : (local_idx + 1) * head_dim]

            # Floor near the fp32 minimum: a sum far below 1 is legitimate when softmax_max exceeds a row's true max,
            # so only an all-underflow row is clamped.
            if zero_share is None:
                nisa.tensor_scalar(dst=sum_tile[:rows, :], data=sum_view, op0=nl.maximum, operand0=1e-30)
            else:
                # reciprocal_tile holds the floor until the reciprocal overwrites it.
                nisa.tensor_scalar(
                    dst=reciprocal_tile[:rows, :],
                    data=sum_view,
                    op0=nl.multiply,
                    operand0=zero_key_sum_floor,
                    op1=nl.maximum,
                    operand1=1e-30,
                )
                nisa.tensor_scalar(
                    dst=sum_tile[:rows, :], data=sum_view, op0=nl.subtract, operand0=zero_share[:rows, 0:1]
                )
                nisa.tensor_tensor(
                    dst=sum_tile[:rows, :], data1=sum_tile[:rows, :], data2=reciprocal_tile[:rows, :], op=nl.maximum
                )
            nisa.reciprocal(dst=reciprocal_tile[:rows, :], data=sum_tile[:rows, :])

            # Scale straight from the SBUF accumulator into this group's slot of the chunk buffer.
            nisa.tensor_scalar(dst=o_slot[:rows, :], data=o_view, op0=nl.multiply, operand0=reciprocal_tile[:rows, :])

        # One strided DMA for the chunk's whole groups: element (r, g, c) of the chunk buffer lands at
        # out[(first_group + g)*128 + r, c], so partitions stride by head_dim and each group
        # strides by a whole 128-token block.
        if whole_groups > 0:
            nisa.dma_copy(
                dst=out.ap(
                    pattern=[[head_dim, _P], [_P * head_dim, whole_groups], [1, head_dim]],
                    offset=first_group * _P * head_dim,
                ),
                src=o_chunk[:_P, : whole_groups * head_dim],
                dge_mode=nisa.dge_mode.hwdge,
                engine=nisa.engine.sync,
            )
        # A trailing partial group cannot join that pattern (fewer real rows), so it stores on its own.
        if whole_groups < groups_in_chunk:
            tail_group = first_group + whole_groups
            tail_start = tail_group * _P
            tail_rows = seqlen - tail_start
            nisa.dma_copy(
                dst=out[tail_start : tail_start + tail_rows, :],
                src=o_chunk[:tail_rows, whole_groups * head_dim : (whole_groups + 1) * head_dim],
                dge_mode=nisa.dge_mode.hwdge,
                engine=nisa.engine.sync,
            )

    # Free this head's normalize scratch before the next head's fold+normalize.
    allocator.set_current_address(scratch_address)


# ---------------------------------------------------------------------------------------------------
# Ring
#
# The next permute waits for this step's HBM-to-SBUF K/V loads (the write-back dependency before each
# _rotate_kv call).
# ---------------------------------------------------------------------------------------------------
def _sbuf_bytes_per_head(seqlen: int, seq_padded: int, num_token_groups: int, head_dim: int) -> tuple[int, int]:
    """Return ``(fixed_bytes, kv_bytes)``, one head's per-partition SBUF footprint.

    ``fixed_bytes`` is the fp32 accumulator plus bf16 Q^T; ``kv_bytes`` is one bf16 K^T plus one [V|1] copy.
    """
    accumulator_bytes = num_token_groups * (head_dim + 1) * 4
    kv_bytes = seq_padded * 2 + num_token_groups * (head_dim + 1) * 2
    return accumulator_bytes + seqlen * 2, kv_bytes


def _exp_scores(
    probs: nl.NkiTensor,
    scores: nl.NkiTensor,
    softmax_max: float,
    exp_scale: float,
    has_vector_exp: bool,
) -> None:
    """Write ``exp(scores * exp_scale - max)`` into ``probs``.

    ``softmax_max`` comes from :func:`_prepare_softmax_max`; ``has_vector_exp`` selects the engine. The Vector
    exp applies no scale, so ``exp_scale`` must be 1.0 when ``has_vector_exp``.
    """
    if has_vector_exp:
        nisa.exponential(dst=probs, src=scores, max_value=softmax_max)
    else:
        nisa.activation(dst=probs, data=scores, op=nl.exp, scale=exp_scale, bias=softmax_max)


def _accumulate_weighted_values(
    psum_pool: nt.NDSlice,
    probs_slots: nl.NkiTensor,
    v_tiles: nl.NkiTensor,
    v_slot: int,
    tile_idx: int,
    probs_slot: int,
    sq_block_size: int,
) -> None:
    """Accumulate ``P @ [V|1]`` for KV tile ``tile_idx`` into a Q block's PSUM output tiles.

    ``P`` is ``probs_slots[:, probs_slot]``; the tile's [V|1] is ``v_tiles[:, v_slot + tile_idx]``.
    """
    for output_tile_idx in range(div_ceil(sq_block_size, _P)):
        sq_tile_size = psum_pool[output_tile_idx].data.shape[0]
        nisa.nc_matmul(
            dst=psum_pool[output_tile_idx].data,
            stationary=probs_slots[:, probs_slot, nl.ds(output_tile_idx * _P, sq_tile_size)],
            moving=v_tiles[:, v_slot + tile_idx, :],
            accumulate=tile_idx != 0,
        )


def _fold_into_accumulator(
    psum_pool: nt.NDSlice,
    sq_block_size: int,
    accumulator: nl.NkiTensor,
    accumulator_offset: int,
    first_group: int,
    head_dim: int,
    is_accumulate_step: bool,
) -> None:
    """Fold a Q block's PSUM output tiles into ``accumulator``, starting at token group ``first_group``."""
    for output_tile_idx in range(div_ceil(sq_block_size, _P)):
        _accumulate_partial(
            psum_pool[output_tile_idx].data,
            accumulator,
            accumulator_offset + (first_group + output_tile_idx) * (head_dim + 1),
            is_accumulate_step,
        )


def _attend_head_step(
    q_sbuf: nl.NkiTensor,
    q_offset: int,
    k_sbuf: nl.NkiTensor,
    k_offset: int,
    v_tiles: nl.NkiTensor,
    v_slot: int,
    accumulator: nl.NkiTensor,
    accumulator_offset: int,
    seqlen: int,
    num_token_groups: int,
    softmax_max: float,
    exp_scale: float,
    is_accumulate_step: bool,
) -> None:
    """Fold one head's attention over one ring step's K/V into its accumulator.

    Args:
        q_sbuf, q_offset: SBUF Q^T; this head is ``q_sbuf[:, q_offset:q_offset + seqlen]``, ``[d, Sq]``.
        k_sbuf, k_offset: SBUF K^T; this step's keys are ``k_sbuf[:, k_offset:k_offset + T*128]``.
        v_tiles, v_slot: SBUF [V|1] tiles; KV tile ``t`` is ``v_tiles[:, v_slot + t, :]``, ``[128, d+1]``.
        accumulator, accumulator_offset: fp32 accumulator; token group ``g`` is
            ``accumulator[:, accumulator_offset + g*(d+1) : +d+1]``.
        seqlen: query rows.
        num_token_groups: KV tiles ``T``, which is also the number of query token groups.
        softmax_max: the exp's max operand, from :func:`_prepare_softmax_max`.
        exp_scale: the scale the exp applies to the scores (1.0 when Q is pre-scaled).
        is_accumulate_step: False initializes ``accumulator``, True adds to it.
    """
    head_dim = _P
    max_sq_block_size = _max_sq_block_size()
    has_vector_exp = _has_vector_engine_exp()
    scores_dtype = nl.bfloat16 if nisa.get_nc_version() >= nisa.nc_version.gen4 else nl.float32
    pipeline_depth = min(_ATTENTION_PIPELINE_DEPTH, num_token_groups - 1) if num_token_groups > 1 else 1
    num_probs_slots = pipeline_depth + 1
    probs_slots = nl.ndarray(shape=(_P, num_probs_slots, max_sq_block_size), dtype=nl.bfloat16, buffer=nl.sbuf)
    groups_per_q_block = max_sq_block_size // _P
    num_q_blocks = div_ceil(seqlen, max_sq_block_size)

    psum_pools = []
    block_sizes = []
    for q_block_idx in range(num_q_blocks):
        sq_block_size = min(max_sq_block_size, seqlen - q_block_idx * max_sq_block_size)
        block_sizes.append(sq_block_size)
        psum_pools.append(nt.psum_pool(tile_size=(_P, head_dim + 1), element_shape=(sq_block_size, head_dim + 1)))

    # One pipeline across all Q blocks: block b+1's first `pipeline_depth` MM1+exp tiles are interleaved with
    # block b's last MM2s, so the pipeline never drains at a block boundary. The probability slots rotate on
    # a flat tile index so the interleaved tiles never share a slot.
    flat_tile_offset = 0
    for q_block_idx in range(num_q_blocks):
        q_start = q_block_idx * max_sq_block_size
        sq_block_size = block_sizes[q_block_idx]
        q_block = q_sbuf[:, q_offset + q_start : q_offset + q_start + sq_block_size]
        for region in range(2):
            first_tile = 0 if region == 0 else pipeline_depth
            end_tile = pipeline_depth if region == 0 else num_token_groups
            with nl.no_reorder():
                for tile_idx in range(first_tile, end_tile):
                    probs_slot = (flat_tile_offset + tile_idx) % num_probs_slots
                    scores = nl.ndarray(shape=(_P, sq_block_size), dtype=scores_dtype, buffer=nl.psum)
                    nisa.nc_matmul(
                        dst=scores,
                        stationary=k_sbuf[:, k_offset + tile_idx * _P : k_offset + (tile_idx + 1) * _P],
                        moving=q_block,
                    )
                    _exp_scores(
                        probs_slots[:, probs_slot, :sq_block_size], scores, softmax_max, exp_scale, has_vector_exp
                    )
                    lagging_probs_slot = (flat_tile_offset + tile_idx - pipeline_depth) % num_probs_slots
                    if tile_idx >= pipeline_depth:
                        _accumulate_weighted_values(
                            psum_pools[q_block_idx], probs_slots, v_tiles, v_slot, tile_idx - pipeline_depth,
                            lagging_probs_slot, sq_block_size,
                        )
                    elif q_block_idx > 0:
                        _accumulate_weighted_values(
                            psum_pools[q_block_idx - 1], probs_slots, v_tiles, v_slot,
                            num_token_groups - pipeline_depth + tile_idx, lagging_probs_slot,
                            block_sizes[q_block_idx - 1],
                        )
            # Region 0 issued the previous Q block's last MM2s, so its PSUM output tiles are complete here.
            if region == 0 and q_block_idx > 0:
                _fold_into_accumulator(
                    psum_pools[q_block_idx - 1], block_sizes[q_block_idx - 1], accumulator, accumulator_offset,
                    (q_block_idx - 1) * groups_per_q_block, head_dim, is_accumulate_step,
                )
        flat_tile_offset += num_token_groups
    last_block_idx = num_q_blocks - 1
    with nl.no_reorder():
        for drain_idx in range(pipeline_depth):
            _accumulate_weighted_values(
                psum_pools[last_block_idx], probs_slots, v_tiles, v_slot, num_token_groups - pipeline_depth + drain_idx,
                (flat_tile_offset - pipeline_depth + drain_idx) % num_probs_slots, block_sizes[last_block_idx],
            )
    _fold_into_accumulator(
        psum_pools[last_block_idx], block_sizes[last_block_idx], accumulator, accumulator_offset,
        last_block_idx * groups_per_q_block, head_dim, is_accumulate_step,
    )


def _load_kv(
    k_sbuf: nl.NkiTensor,
    k_offset: int,
    v_sbuf: nl.NkiTensor,
    v_offset: int,
    k_src: nl.NkiTensor,
    v_src: nl.NkiTensor,
    seq_padded: int,
    num_token_groups: int,
    head_dim: int,
) -> None:
    """Load one head's ring-step K^T ``[d, seq_padded]`` and [V|1] tiles ``[128, T*(d+1)]`` into SBUF, where
    ``T = num_token_groups``."""
    nisa.dma_copy(dst=k_sbuf[:, k_offset : k_offset + seq_padded], src=k_src)
    nisa.dma_copy(dst=v_sbuf[:, v_offset : v_offset + num_token_groups * (head_dim + 1)], src=v_src)


def _run_ring(
    q_transposed: nl.NkiTensor,
    kv_buffers: list[nl.NkiTensor],
    v_pieces: list[tuple[nl.NkiTensor, int, int, int]],
    o: nl.NkiTensor,
    replica_group: ReplicaGroup,
    num_workers: int,
    softmax_scale: float,
    softmax_max: float,
    seqlen: int,
    seq_padded: int,
    kv_pad_rows: int,
    head_dim: int,
    num_token_groups: int,
    num_heads_per_shard: int,
    heads_per_batch: int,
    shard_id: int,
    num_shards: int,
    allocator: ModularAllocator,
    zero_keys: Optional[nl.NkiTensor] = None,
) -> None:
    """Run the ring for this core's heads and write their normalized output to ``o``.

    Args:
        q_transposed: HBM Q^T, ``[batch_heads, d, seqlen]``.
        kv_buffers: the two HBM ring buffers, ``[batch_heads, 128, kv_row_width]``: per head, K^T in columns
            ``[0, seq_padded)`` and the [V|1] tiles in ``[seq_padded, seq_padded + T*(d+1))``, with
            ``T = num_token_groups``.
            ``kv_buffers[0]`` holds the local K^T on entry.
        v_pieces: HBM V as token-major pieces ``(src, src_first_head, first_row, rows)``: rows
            ``[first_row, first_row + rows)`` of head ``b * heads_per_batch + h`` are ``src`` head
            ``src_first_head + h`` of batch ``b`` (see :func:`_copy_token_major_heads`). Together they cover
            ``[0, seqlen)``.
        o: HBM output, ``[batch_heads, seqlen, d]``.
        replica_group, num_workers: the CP ring.
        softmax_scale, softmax_max: as for :func:`ring_attention_const_max_fwd`.
        seqlen, seq_padded, kv_pad_rows, head_dim, num_token_groups: per-rank geometry.
        num_heads_per_shard, heads_per_batch, shard_id, num_shards: this core's head count, the heads per batch,
            this core's LNC index and the LNC size. The ring interleaves head ownership across cores.
        allocator: the driver's SBUF allocator.
        zero_keys: as for :func:`ring_attention_const_max_fwd`.
    """
    fixed_bytes, kv_bytes = _sbuf_bytes_per_head(seqlen, seq_padded, num_token_groups, head_dim)
    budget = nl.tile_size.sbuf_fmax_bytes - _SBUF_RESERVE_BYTES
    kernel_assert(
        fixed_bytes + kv_bytes <= budget,
        f"ring attention: one head needs {fixed_bytes + kv_bytes} B/partition of SBUF, budget {budget}",
    )
    # Largest head count per chunk that divides this core's heads and fits SBUF.
    heads_per_chunk = 1
    for candidate in range(1, num_heads_per_shard + 1):
        if num_heads_per_shard % candidate == 0 and candidate * (fixed_bytes + kv_bytes) <= budget:
            heads_per_chunk = candidate
    # A second K/V slot lets step s+1's load overlap step s's compute.
    kv_slots = 2 if budget >= heads_per_chunk * (fixed_bytes + 2 * kv_bytes) else 1
    num_chunks = num_heads_per_shard // heads_per_chunk

    prepared_max = _prepare_softmax_max(softmax_max)
    exp_scale = 1.0 if _has_vector_engine_exp() else softmax_scale

    # The zero keys' share of each row's sum: count * P(score 0). P(score 0) goes through the same exp and bf16
    # rounding as every probability, so the subtraction matches what the zero keys added, up to fp32 summation
    # order.
    zero_share = None
    if zero_keys is not None:
        kernel_assert(
            zero_keys.dtype == nl.float32 and tuple(zero_keys.shape) == (_P, 1),
            f"zero_keys must be [128, 1] fp32, got {zero_keys.shape} {zero_keys.dtype}",
        )
        zero_share = allocator.alloc_sbuf_tensor(shape=(_P, 1), dtype=nl.float32)
        zero_count = allocator.alloc_sbuf_tensor(shape=(_P, 1), dtype=nl.float32)
        zero_scores = allocator.alloc_sbuf_tensor(shape=(_P, 1), dtype=nl.float32)
        zero_key_prob = allocator.alloc_sbuf_tensor(shape=(_P, 1), dtype=nl.bfloat16)
        nisa.memset(zero_scores, 0.0)
        _exp_scores(zero_key_prob, zero_scores, prepared_max, exp_scale, _has_vector_engine_exp())
        nisa.dma_copy(dst=zero_count, src=zero_keys[:_P, 0:1])
        nisa.tensor_tensor(dst=zero_share, data1=zero_count, data2=zero_key_prob, op=nl.multiply)

    head_columns = num_token_groups * (head_dim + 1)  # one head's accumulator or [V|1] columns
    # align_to=4: the bf16 zero-key scratch above can leave the allocator 2 bytes past 4-byte alignment.
    accumulator = allocator.alloc_sbuf_tensor(shape=(_P, heads_per_chunk * head_columns), dtype=nl.float32, align_to=4)
    q_sbuf = allocator.alloc_sbuf_tensor(shape=(_P, heads_per_chunk * seqlen), dtype=q_transposed.dtype)
    k_sbuf = allocator.alloc_sbuf_tensor(shape=(_P, kv_slots * heads_per_chunk * seq_padded), dtype=kv_buffers[0].dtype)
    v_sbuf = allocator.alloc_sbuf_tensor(
        shape=(_P, kv_slots * heads_per_chunk * head_columns), dtype=kv_buffers[0].dtype
    )
    v_tiles = v_sbuf.reshape_dim(1, [kv_slots * heads_per_chunk * num_token_groups, head_dim + 1])

    chunk_width = heads_per_chunk * num_shards
    # V is copied once into v_padded and every [V|1] is built from that copy, not from strided per-chunk reads
    # of the kernel input V. Each core copies and reads only the heads it owns in the ring, so no core barrier
    # is needed.
    v_padded = nl.ndarray(
        (q_transposed.shape[0], seq_padded, head_dim), dtype=kv_buffers[0].dtype, buffer=nl.shared_hbm,
        name="cm_v_padded",
    )
    scratch_address = allocator.get_current_address()
    if kv_pad_rows > 0:
        # kv_pad_rows < 128, so one (128, head_dim) zero tile covers every head's pad.
        zeros = allocator.alloc_sbuf_tensor(shape=(_P, head_dim), dtype=kv_buffers[0].dtype)
        nisa.memset(zeros, 0.0)
    for chunk_idx in range(num_chunks):
        first_owned_head = chunk_idx * chunk_width + shard_id * heads_per_chunk
        for src, src_first_head, first_row, rows in v_pieces:
            _copy_token_major_heads(
                v_padded, first_row, src, src_first_head, rows, heads_per_batch, first_owned_head, heads_per_chunk
            )
        if kv_pad_rows > 0:
            for local_idx in range(heads_per_chunk):
                nisa.dma_copy(
                    dst=v_padded[first_owned_head + local_idx][seqlen:seq_padded, :], src=zeros[:kv_pad_rows, :head_dim]
                )
    allocator.set_current_address(scratch_address)
    # The step-0 slots' ones column, set once for all chunks: later writes to these slots are either the per-chunk
    # V columns below or received [V|1] rows, whose ones column has the same pattern on every rank (all ranks share
    # seqlen). Pad tokens get a zero ones column, so they add nothing to Σ P·1. The pad rows are the last tile's
    # trailing partitions, so its ones column is cleared whole and its real rows set again: every memset starts at
    # partition 0.
    for local_idx in range(heads_per_chunk):
        first_tile = local_idx * num_token_groups
        nisa.memset(v_tiles[:, first_tile : first_tile + num_token_groups, head_dim : head_dim + 1], 1.0)
        if kv_pad_rows > 0:
            last_tile = first_tile + num_token_groups - 1
            nisa.memset(v_tiles[:, last_tile, head_dim : head_dim + 1], 0.0)
            nisa.memset(v_tiles[0 : _P - kv_pad_rows, last_tile, head_dim : head_dim + 1], 1.0)
    for chunk_idx in range(num_chunks):
        # Interleaved ownership: each chunk holds heads from every core, so every core works in every chunk,
        # and the chunk is one contiguous global head range that each step rotates with one permute.
        chunk_first_head = chunk_idx * chunk_width
        first_owned_head = chunk_first_head + shard_id * heads_per_chunk

        # Each owned head's step-0 [V|1] is built in its own slot and used by step 0 as is, without reloading the
        # stored row. Pad tokens' V rows are zero in v_padded.
        for local_idx in range(heads_per_chunk):
            head_idx = first_owned_head + local_idx
            first_tile = local_idx * num_token_groups
            nisa.dma_copy(
                dst=v_tiles[:, first_tile : first_tile + num_token_groups, 0:head_dim],
                src=v_padded[head_idx].ap(
                    pattern=[[head_dim, _P], [_P * head_dim, num_token_groups], [1, head_dim]], offset=0
                ),
            )
            nisa.dma_copy(
                dst=kv_buffers[0][head_idx][:, seq_padded : seq_padded + head_columns],
                src=v_sbuf[:, local_idx * head_columns : (local_idx + 1) * head_columns],
            )

        for local_idx in range(heads_per_chunk):
            head_idx = first_owned_head + local_idx
            nisa.dma_copy(dst=q_sbuf[:, local_idx * seqlen : (local_idx + 1) * seqlen], src=q_transposed[head_idx])
            if _has_vector_engine_exp():
                nisa.tensor_scalar(
                    dst=q_sbuf[:, local_idx * seqlen : (local_idx + 1) * seqlen],
                    data=q_sbuf[:, local_idx * seqlen : (local_idx + 1) * seqlen],
                    op0=nl.multiply,
                    operand0=softmax_scale,
                )

        for step in range(num_workers):
            hbm_buffer_idx = step % 2
            kv_slot = step % kv_slots
            for local_idx in range(heads_per_chunk):
                head_idx = first_owned_head + local_idx
                head_slot = kv_slot * heads_per_chunk + local_idx
                kv_row = kv_buffers[hbm_buffer_idx][head_idx]
                if step == 0:
                    # This step's [V|1] is already in its slot (built above).
                    nisa.dma_copy(
                        dst=k_sbuf[:, head_slot * seq_padded : (head_slot + 1) * seq_padded],
                        src=kv_row[:, 0:seq_padded],
                    )
                else:
                    _load_kv(
                        k_sbuf, head_slot * seq_padded, v_sbuf, head_slot * head_columns, kv_row[:, 0:seq_padded],
                        kv_row[:, seq_padded : seq_padded + head_columns], seq_padded, num_token_groups, head_dim,
                    )
            if step + 1 < num_workers:
                next_hbm_buffer_idx = (step + 1) % 2
                # Make the next permute wait for this step's loads: write one element of the K^T region and one of
                # the [V|1] region (loaded by separate DMAs) back from their SBUF copies (the same values), a
                # dependency the permute must honour; the core barrier covers the other core's heads. The two HBM
                # buffers alternate, so this relies on a neighbour's step-s+1 write into this buffer waiting for
                # this rank to issue its own step-s+1 permute, which follows this step's loads. At step 0 no
                # [V|1] is loaded; the [V|1] store above writes the region the permute sends.
                for local_idx in range(heads_per_chunk):
                    head_idx = first_owned_head + local_idx
                    head_slot = kv_slot * heads_per_chunk + local_idx
                    nisa.dma_copy(
                        dst=kv_buffers[hbm_buffer_idx][head_idx][0:1, 0:1],
                        src=k_sbuf[0:1, head_slot * seq_padded : head_slot * seq_padded + 1],
                    )
                    nisa.dma_copy(
                        dst=kv_buffers[hbm_buffer_idx][head_idx][0:1, seq_padded : seq_padded + 1],
                        src=v_sbuf[0:1, head_slot * head_columns : head_slot * head_columns + 1],
                    )
                if num_shards > 1:
                    nisa.core_barrier(kv_buffers[hbm_buffer_idx], (0, 1))
                _rotate_kv(
                    kv_buffers[hbm_buffer_idx][chunk_first_head : chunk_first_head + chunk_width],
                    kv_buffers[next_hbm_buffer_idx][chunk_first_head : chunk_first_head + chunk_width],
                    replica_group,
                )
            for local_idx in range(heads_per_chunk):
                head_idx = first_owned_head + local_idx
                head_slot = kv_slot * heads_per_chunk + local_idx
                _attend_head_step(
                    q_sbuf, local_idx * seqlen, k_sbuf, head_slot * seq_padded, v_tiles, head_slot * num_token_groups,
                    accumulator, local_idx * head_columns, seqlen, num_token_groups, prepared_max, exp_scale, step > 0,
                )
                if step == num_workers - 1:
                    _normalize_head(
                        accumulator, local_idx * head_columns, o[head_idx], head_dim, num_token_groups, seqlen,
                        allocator, zero_share,
                    )
