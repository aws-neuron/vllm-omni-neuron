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
Constant-Max Attention Kernel, HunyuanVideo-1.5's fork of ``attention_const_max.py`` in this
directory.

Computes: Output = softmax(Q @ K^T * scale - const_max) @ V

Taking the max as given removes the online softmax max-reduction pass and the DMA transpose
between Q@K^T and P@V, which cannot run concurrently with a collective.

The output is mathematically invariant to the choice of max; in finite precision the choice
affects accuracy (see ``softmax_max`` in :func:`attention_const_max`).
"""

from typing import Optional

import nki
import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert
from nkilib.experimental import neurotile as nt

# Tiling constants
_P = nl.tile_size.pmax  # 128: partition dimension
_SK_BLOCK = 2048  # KV streaming block size (16 tiles of 128)
_PSUM_BANK_SIZE = 2048  # PSUM bank size in bytes per partition (the address stride between banks)
_O_TILE_SIZE = nl.tile_size.gemm_stationary_fmax  # 128: output tile partition size (MM2 stationary)
_KV_TILES_PER_BLOCK = _SK_BLOCK // _P  # 16: number of K/V tiles per KV block

# PSUM bank allocation: 2 banks hold the MM1 scores (double-buffered) and up to 6 hold the O_aug
# output tiles, which accumulate across all KV blocks. Each O tile covers 128 Sq rows (the
# probabilities are MM2's stationary operand), so a Q/O block spans at most 6 x 128 = 768 Sq rows.
# On trn2 (gen3) MM1's f32 scores cap the block at gemm_moving_fmax = 512; trn3 (gen4) has bf16
# scores and uses the full 768.
_NUM_PSUM_BANKS = 8
_MM1_BUFFER_BANKS = 2
_MAX_O_AUG_BANKS = _NUM_PSUM_BANKS - _MM1_BUFFER_BANKS  # 6


def _has_bf16_psum():
    """True on gen4+ (trn3), whose MM1 writes bf16 scores to PSUM."""
    return nisa.get_nc_version() >= nisa.nc_version.gen4


def _has_vector_engine_exp():
    """True when nisa.exponential is available (gen4-sub1+), using the Vector engine for exp."""
    return (nisa.get_nc_version() > nisa.nc_version.gen4) or (
        nisa.get_nc_version() == nisa.nc_version.gen4 and nisa.get_nc_sub_version() == 1
    )


@nki.jit
def attention_const_max(
    q_hbm: nl.NkiTensor,
    k_hbm: nl.NkiTensor,
    v_hbm: nl.NkiTensor,
    softmax_max: float = 0.0,
    softmax_scale: Optional[float] = None,
    zero_keys: Optional[nl.NkiTensor] = None,
) -> nl.NkiTensor:
    """Constant-max attention: softmax(Q@K^T * softmax_scale - softmax_max) @ V.

    Dimensions:
        N: Number of attention heads (batch of heads)
        d: Head dimension (must be pmax=128)
        Sq: Query sequence length
        Sk: Key/Value sequence length (must be multiple of pmax=128)

    Args:
        q_hbm (nl.NkiTensor): [N, d, Sq] bf16 @ HBM, Query
        k_hbm (nl.NkiTensor): [N, d, Sk] bf16 @ HBM, Key
        v_hbm (nl.NkiTensor): [N, Sk, d] bf16 @ HBM, Value
        softmax_max (float): Constant subtracted from every scaled score in place of the row max
            (a [128, 1] fp32 @ HBM tensor is also accepted). Output is mathematically invariant to
            it; a score far enough above it overflows exp() (inf/NaN), and rows whose scores all lie
            far below it underflow. For scores without such a bound use an online-softmax kernel.
        softmax_scale (Optional[float]): Scaling factor applied to Q. Defaults to 1/sqrt(d).
        zero_keys (Optional[nl.NkiTensor]): [128, 1] fp32 @ HBM, every row the number of keys whose
            K and V are all zero (padding); they are removed from the softmax, as if absent. None
            keeps every key.

    Returns:
        output (nl.NkiTensor): [N, Sq, d] bf16 @ HBM, Normalized attention output
    """
    Nq, d, Sq = q_hbm.shape
    _, d_k, Sk = k_hbm.shape
    Sv, d_v = v_hbm.shape[1], v_hbm.shape[2]

    softmax_scale = d ** (-0.5) if softmax_scale is None else softmax_scale

    kernel_assert(d == _P, f"d must be pmax (128), got {d}")
    kernel_assert(d_k == d, f"K head dim must match Q, got {d_k=}, {d=}")
    kernel_assert(d_v == d, f"V head dim must match Q, got {d_v=}, {d=}")
    kernel_assert(Sv == Sk, f"V seq length must match K, got {Sv=}, {Sk=}")
    kernel_assert(Sk % _P == 0, f"Sk must be multiple of pmax, got {Sk}")
    kernel_assert(Sq >= 1, f"Sq must be at least 1, got {Sq}")

    has_bf16_psum = _has_bf16_psum()
    has_vector_engine_exp = _has_vector_engine_exp()

    # softmax_max as an SBUF [_P, 1] column, signed for the exp: nisa.exponential subtracts
    # max_value, so it takes +max; nisa.activation adds bias, so it takes -max.
    max_sbuf = nl.ndarray(shape=(_P, 1), dtype=nl.float32, buffer=nl.sbuf)
    if isinstance(softmax_max, (int, float)):
        nisa.memset(dst=max_sbuf, value=softmax_max)
    else:
        nisa.dma_copy(dst=max_sbuf, src=softmax_max[:_P, 0:1])

    if has_vector_engine_exp:
        softmax_max_for_exp = max_sbuf
    else:
        neg_max_sbuf = nl.ndarray(shape=(_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=neg_max_sbuf, data=max_sbuf, op0=nl.multiply, operand0=-1.0)
        softmax_max_for_exp = neg_max_sbuf

    # The zero keys' share of each denominator: count * P(score 0), where P(score 0) is produced by the same
    # exp instruction and bf16 rounding as every probability, so the subtraction matches what the zero keys
    # added, up to fp32 summation order.
    zero_share = None
    if zero_keys is not None:
        zero_scores = nl.ndarray(shape=(_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=zero_scores, value=0.0)
        zero_key_prob = nl.ndarray(shape=(_P, 1), dtype=nl.bfloat16, buffer=nl.sbuf)
        if has_vector_engine_exp:
            nisa.exponential(dst=zero_key_prob, src=zero_scores, max_value=softmax_max_for_exp)
        else:
            nisa.activation(
                dst=zero_key_prob, data=zero_scores, op=nl.exp, scale=1.0, bias=softmax_max_for_exp
            )
        zero_count = nl.ndarray(shape=(_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=zero_count, src=zero_keys[:_P, 0:1])
        zero_share = nl.ndarray(shape=(_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=zero_share, data1=zero_count, data2=zero_key_prob, op=nl.multiply)

    max_sq_block_size = (
        _MAX_O_AUG_BANKS * _O_TILE_SIZE if has_bf16_psum else nl.tile_size.gemm_moving_fmax
    )

    num_full_kv_blocks = Sk // _SK_BLOCK
    kv_remainder = Sk % _SK_BLOCK
    kv_remainder_tiles = kv_remainder // _P

    o_hbm = nl.ndarray(shape=(Nq, Sq, d), dtype=q_hbm.dtype, buffer=nl.shared_hbm)

    head_start, local_Nq, local_sq_offset_base, local_Sq = _compute_lnc_sharding(Nq, Sq)
    num_q_blocks = (local_Sq + max_sq_block_size - 1) // max_sq_block_size

    for local_head_idx in range(local_Nq):
        head_idx = head_start + local_head_idx
        for q_block_idx in range(num_q_blocks):
            sq_offset = local_sq_offset_base + q_block_idx * max_sq_block_size
            sq_block_size = min(max_sq_block_size, local_sq_offset_base + local_Sq - sq_offset)

            # Load Q block into SBUF and pre-scale
            q_block = nl.ndarray(shape=(_P, sq_block_size), dtype=q_hbm.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dst=q_block, src=q_hbm[head_idx, :_P, sq_offset : sq_offset + sq_block_size]
            )
            nisa.tensor_scalar(dst=q_block, data=q_block, op0=nl.multiply, operand0=softmax_scale)

            # O_aug output tiles in PSUM, one bank each, accumulated over all KV blocks (see the
            # PSUM bank notes above).
            num_output_tiles = (sq_block_size + _O_TILE_SIZE - 1) // _O_TILE_SIZE
            last_output_tile_size = sq_block_size - (num_output_tiles - 1) * _O_TILE_SIZE
            kernel_assert(
                num_output_tiles <= _MAX_O_AUG_BANKS,
                "Q block too large: O_aug tiles exceed available PSUM banks.",
            )

            o_aug_psums = []
            for output_tile_idx in range(num_output_tiles):
                sq_tile_size = (
                    last_output_tile_size
                    if output_tile_idx == num_output_tiles - 1
                    else _O_TILE_SIZE
                )
                o_aug_psums.append(
                    nl.ndarray(
                        shape=(sq_tile_size, d + 1),
                        dtype=nl.float32,
                        buffer=nl.psum,
                        address=(0, output_tile_idx * _PSUM_BANK_SIZE),
                    )
                )

            # Stream full KV blocks with double-buffered prefetch
            if num_full_kv_blocks > 0:
                k_view = nt.blocks(
                    k_hbm[head_idx, :, : num_full_kv_blocks * _SK_BLOCK],
                    block_size=(1, 1),
                    tile_size=(_P, _SK_BLOCK),
                )
                v_view = nt.blocks(
                    v_hbm[head_idx, : num_full_kv_blocks * _SK_BLOCK, :],
                    block_size=(_KV_TILES_PER_BLOCK, 1),
                    tile_size=(_P, d),
                )
                k_stream = k_view[0, :].stream(buffer_count=2)
                v_stream = v_view[:, 0].stream(buffer_count=2)
                k_stream.load(0)
                v_stream.load(0)

                for kv_block_idx in range(num_full_kv_blocks):
                    if kv_block_idx < num_full_kv_blocks - 1:
                        k_stream.load(kv_block_idx + 1)
                        v_stream.load(kv_block_idx + 1)
                    _process_kv_block(
                        k_block=k_stream[kv_block_idx].data,
                        v_block=v_stream[kv_block_idx].data.reshape((_P, _KV_TILES_PER_BLOCK, d)),
                        q_block=q_block,
                        o_aug_psums=o_aug_psums,
                        softmax_max=softmax_max_for_exp,
                        is_first_block=(kv_block_idx == 0),
                    )

            # Process remaining KV tokens that don't fill a complete block
            if kv_remainder_tiles > 0:
                remainder_start = num_full_kv_blocks * _SK_BLOCK
                k_remainder = nl.ndarray(shape=(_P, kv_remainder), dtype=k_hbm.dtype, buffer=nl.sbuf)
                nisa.dma_copy(
                    dst=k_remainder, src=k_hbm[head_idx, :_P, remainder_start : remainder_start + kv_remainder]
                )
                v_remainder = nl.ndarray(
                    shape=(_P, kv_remainder_tiles, d), dtype=v_hbm.dtype, buffer=nl.sbuf
                )
                nisa.dma_copy(
                    dst=v_remainder,
                    src=v_hbm[head_idx].ap(
                        pattern=[[d, _P], [_P * d, kv_remainder_tiles], [1, d]],
                        offset=remainder_start * d,
                    ),
                )
                _process_kv_block(
                    k_block=k_remainder,
                    v_block=v_remainder,
                    q_block=q_block,
                    o_aug_psums=o_aug_psums,
                    softmax_max=softmax_max_for_exp,
                    is_first_block=(num_full_kv_blocks == 0),
                )

            # Normalize each output tile by its accumulated sum_exp, then store to HBM
            for output_tile_idx in range(num_output_tiles):
                sq_tile_size = (
                    last_output_tile_size
                    if output_tile_idx == num_output_tiles - 1
                    else _O_TILE_SIZE
                )
                o_out = _normalize(o_aug_psums[output_tile_idx], sq_tile_size, zero_share)
                nisa.dma_copy(
                    dst=o_hbm[
                        head_idx,
                        nl.ds(sq_offset + output_tile_idx * _O_TILE_SIZE, sq_tile_size),
                        :d,
                    ],
                    src=o_out,
                )

    return o_hbm


def _compute_lnc_sharding(Nq, Sq):
    """Return this core's ``(head_start, local_Nq, local_sq_offset_base, local_Sq)`` for LNC sharding.

    Shards on heads when Nq divides evenly across the cores, otherwise on the sequence (the last core
    takes the remainder).
    """
    num_cores = nl.num_programs()
    core_id = nl.program_id(0)

    if Nq % num_cores == 0:
        # Head sharding: each core processes a subset of heads, full sequence
        heads_per_core = Nq // num_cores
        head_start = core_id * heads_per_core
        local_Nq = heads_per_core
        local_sq_offset_base = 0
        local_Sq = Sq
    else:
        # Sequence sharding: each core processes all heads, a portion of Sq
        head_start = 0
        local_Nq = Nq
        sq_per_core = Sq // num_cores
        local_sq_offset_base = core_id * sq_per_core
        local_Sq = Sq - local_sq_offset_base if core_id == num_cores - 1 else sq_per_core

    return head_start, local_Nq, local_sq_offset_base, local_Sq


def _process_kv_block(
    k_block,
    v_block,
    q_block,
    o_aug_psums,
    softmax_max,
    is_first_block,
):
    """Process one KV block: scores (MM1) → exp → weighted accumulation (MM2).

    V is augmented with a ones column [V|1] so that MM2 simultaneously accumulates
    the weighted output and sum_exp into o_aug_psums.

    Args:
        k_block: [d, Sk_block] in SBUF — d on partition, Sk tokens on free
        v_block: [_P, num_kv_tiles, d] in SBUF — 128 Sk tokens per tile, d head elements
        q_block: [d, sq_block_size] in SBUF — pre-scaled Q block
        o_aug_psums: list of [sq_tile_size, d+1] PSUM tiles for output accumulation
        softmax_max: [_P, 1] SBUF max operand for the exp, signed as in attention_const_max
        is_first_block: if True, first write to o_aug (no accumulate)
    """
    d = v_block.shape[2]
    num_kv_tiles = v_block.shape[1]
    num_output_tiles = len(o_aug_psums)
    last_output_tile_size = o_aug_psums[-1].shape[0]

    has_bf16_psum = _has_bf16_psum()
    has_vector_engine_exp = _has_vector_engine_exp()
    scores_dtype = nl.bfloat16 if has_bf16_psum else nl.float32
    sq_block_size = (num_output_tiles - 1) * _O_TILE_SIZE + last_output_tile_size

    # Double-buffered V_aug: [128 Sk tokens, d+1] — prepares next tile while current is in MM2
    v_aug_buf_0 = nl.ndarray(shape=(_P, d + 1), dtype=nl.bfloat16, buffer=nl.sbuf)
    v_aug_buf_1 = nl.ndarray(shape=(_P, d + 1), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.memset(v_aug_buf_0[:, d : d + 1], 1.0)
    nisa.memset(v_aug_buf_1[:, d : d + 1], 1.0)
    v_aug_buffers = (v_aug_buf_0, v_aug_buf_1)

    copy_engine = nisa.engine.scalar if has_vector_engine_exp else nisa.engine.vector
    nisa.tensor_copy(dst=v_aug_buf_0[:, :d], src=v_block[:, 0, :], engine=copy_engine)

    for kv_tile_idx in range(num_kv_tiles):
        cur_v_aug = v_aug_buffers[kv_tile_idx % 2]

        if kv_tile_idx < num_kv_tiles - 1:
            nisa.tensor_copy(
                dst=v_aug_buffers[(kv_tile_idx + 1) % 2][:, :d],
                src=v_block[:, kv_tile_idx + 1, :],
                engine=copy_engine,
            )

        # MM1: Q @ K_tile^T → scores [128 Sk tokens, sq_block_size] in PSUM
        scores = nl.ndarray(
            shape=(_P, sq_block_size),
            dtype=scores_dtype,
            buffer=nl.psum,
            address=(0, (num_output_tiles + kv_tile_idx % 2) * _PSUM_BANK_SIZE),
        )
        nisa.nc_matmul(
            dst=scores,
            stationary=k_block[:, nl.ds(kv_tile_idx * d, d)],
            moving=q_block,
        )

        # Fused eviction + exp: P = exp(scores - softmax_max), shape [128 Sk, sq_block_size]
        probabilities = nl.ndarray(shape=(_P, sq_block_size), dtype=nl.bfloat16, buffer=nl.sbuf)
        if has_vector_engine_exp:
            nisa.exponential(dst=probabilities, src=scores, max_value=softmax_max)
        else:
            nisa.activation(dst=probabilities, data=scores, op=nl.exp, scale=1.0, bias=softmax_max)

        # MM2: P @ [V|1] → accumulate into O_aug [sq_tile_size, d+1] (tiled along Sq)
        should_accumulate = not (is_first_block and kv_tile_idx == 0)
        for output_tile_idx in range(num_output_tiles):
            sq_tile_size = (
                last_output_tile_size if output_tile_idx == num_output_tiles - 1 else _O_TILE_SIZE
            )
            nisa.nc_matmul(
                dst=o_aug_psums[output_tile_idx],
                stationary=probabilities[:, nl.ds(output_tile_idx * _O_TILE_SIZE, sq_tile_size)],
                moving=cur_v_aug,
                accumulate=should_accumulate,
            )


def _normalize(o_aug_psum, sq_tile_size, zero_share=None):
    """Normalize directly from PSUM: O = O_aug[:, :d] * (1 / max(O_aug[:, d] - zero_share, eps)).

    o_aug_psum: [sq_tile_size, d+1] in PSUM — columns 0..d-1 are weighted output, column d is sum_exp.
    zero_share: [_P, 1] fp32 in SBUF, the zero keys' share of sum_exp, or None.
    Returns: [sq_tile_size, d] bf16 in SBUF.
    """
    d = o_aug_psum.shape[1] - 1

    sum_exp = nl.ndarray(shape=(sq_tile_size, 1), dtype=nl.float32, buffer=nl.sbuf)
    if zero_share is None:
        nisa.tensor_copy(dst=sum_exp, src=o_aug_psum[:, d : d + 1])
    else:
        nisa.tensor_tensor(
            dst=sum_exp,
            data1=o_aug_psum[:, d : d + 1],
            data2=zero_share[:sq_tile_size, 0:1],
            op=nl.subtract,
        )
    # Clamp sum_exp to avoid division by zero when all scores underflow or the zero keys hold the whole sum
    nisa.tensor_scalar(dst=sum_exp, data=sum_exp, op0=nl.maximum, operand0=1e-9)

    inv_sum_exp = nl.ndarray(shape=(sq_tile_size, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.reciprocal(dst=inv_sum_exp, data=sum_exp)

    o_out = nl.ndarray(shape=(sq_tile_size, d), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=o_out, data=o_aug_psum[:, :d], op0=nl.multiply, operand0=inv_sum_exp)
    return o_out
