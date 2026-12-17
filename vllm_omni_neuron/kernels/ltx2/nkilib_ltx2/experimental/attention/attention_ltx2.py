# SPDX-License-Identifier: Apache-2.0
"""Fused LTX-2 self-attention megakernel, tiled for arbitrary shapes.

Supports sequence-parallel (SP / context-parallel) execution. When sp_size > 1 the
kernel takes this rank's QUERY shard hidden=[B, S/sp, D] plus shard-sliced RoPE caches,
projects Q/K/V on the shard, exchanges the K/V shards over sp_replica_group (a ring of
collective permutes by default, else one all-gather), runs flash attention for the query
shard against all S keys, and returns the query-sharded pre-o-proj attn [B, S/sp, inner].

Pipeline: AdaLN modulate (optional, via qkv() fused RMS-norm) -> QKV projection ->
all-head RMS QK-norm -> split RoPE (d_head <= 128, even) -> flash SDPA (non-causal).
The caller runs the output projection. sp_size == 1 disables every SP branch.
"""

from __future__ import annotations

from typing import Optional

import nki
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl
from nki.collectives import ReplicaGroup

from ...core.utils.kernel_assert import kernel_assert
from ...core.utils.kernel_helpers import div_ceil, resolve_fp8_e4m3_dtype
from ...core.qkv.qkv import qkv
from ...core.utils.common_types import QKVOutputLayout, NormType, DtypeMode, QuantizationType
from ...core.utils.allocator import create_auto_alloc_manager
from ...core.utils.stream_shuffle_broadcast import stream_shuffle_broadcast
from .sqsum_sbuf_helper import sqsum_sbuf_chunk
from ...core.utils.logging import get_logger

# Hardware tile limits
P_TILE = nl.tile_size.pmax              # partition (contraction) dim tile (128, hardware limit)
# Matmul-moving / vector free-dim tile. Capped at 512: one PSUM bank holds 512 fp32 per partition
# and matmul outputs are tiled by F_TILE into PSUM. In nki 0.7.0 (the plugin CI image),
# gemm_moving_fmax is 512 on gen3 and on gen4.
F_TILE = min(nl.tile_size.gemm_moving_fmax, 512)
SQ_TILE = nl.tile_size.pmax             # sequence Q-tile (partition dim, <= 128)
SKV_TILE = nl.tile_size.pmax            # sequence KV-tile for flash attention (partition dim, <= 128)

import os as _os_mod
_SP_NORECOMPUTE = _os_mod.environ.get("LTX2_SP_NORECOMPUTE") == "1" # diagnostic: skip sqsum-recompute (use qkv() stat)
# LTX2_SP_PV_PETRANSPOSE=0/1: route the flash-PV probs transpose through the PE (nc_transpose) instead
# of the DMA engine. Unset, it follows LTX2_SP_RING (ON unless LTX2_SP_RING=0): under the ring a DMA
# transpose stalls behind the collective hops. Applies to every _flash_pv call. Numerically identical.
_SP_PV_PETRANSPOSE_ENV = _os_mod.environ.get("LTX2_SP_PV_PETRANSPOSE")
# tensor_copy's own engine default. The copies that use it are not pinned to the Scalar engine,
# because a Scalar-engine copy out of PSUM costs more than a Vector-engine one.
_COPY_ENG = nisa.unknown_engine

# LTX2_SP_RING (default ON): exchange the SP K/V shards with a ring pipeline. The K/V all_gather fallback
# needs LTX2_SP_RING=0 AND LTX2_SP_RING_CONSTMAX=0, because const-max implies the ring. K/V move one hop
# at a time via ncc.collective_permute_implicit and flash consumes each shard as it lands, so sp_size-1
# hops overlap sp_size-1 blocks of flash work. Rotating HBM slots; per-step SBUF spans Sq, not S. Each
# slot is ONE packed [2*Sq, inner] buffer (K rows, then V rows; see the d-major note below) so a hop is
# a SINGLE permute (collective_permute_implicit rejects coalesced multi-tensor srcs/dsts). Correctness:
# attention is non-causal and each rank RMS-norms + RoPEs its own K shard at its own positions before
# the transfer (Stage 2b), so a received shard needs no mask/offset; only the KV accumulation ORDER
# changes, which the cross-step merge handles exactly. Not bit-identical to the gather path. SP only.
_SP_RING = _os_mod.environ.get("LTX2_SP_RING", "1") != "0"
# LTX2_SP_RING_CONSTMAX (default ON; implies the ring): K-stationary flash so scores come out [kv,Sq]
# directly and PV needs NO probsT transpose. The softmax shift is constant across steps rather than a
# per-step running max; which constant is chosen is _CM_PERROW's business (see below). Because every
# step uses the same shift, each step's PV output and softmax denominator add straight into the fp32
# accumulators, with no cross-step rescale. Not bit-identical to the LTX2_SP_RING_CONSTMAX=0 ring,
# which runs _flash_scores -> _flash_softmax -> _flash_pv with a probs transpose and shares step 0's
# row max across the steps (FIXSHIFT, below).
# Set LTX2_SP_RING_CONSTMAX=0 to disable.
_SP_RING_CONSTMAX = _os_mod.environ.get("LTX2_SP_RING_CONSTMAX", "1") != "0"
# LTX2_DMA_HWDGE=1 (default OFF): the dma_copy calls that pass dge_mode=_DGE use hwdge. Kernel-issued
# DMAs default to dge_mode=unknown, and the compiler then assigns them SOFTWARE DGE on the GpSimd queue.
# At each kernel exit the Tensor, Scalar AND Vector engines then all block until that ONE queue drains
# its descriptors, although GpSimd itself is lightly loaded.
# hwdge moves descriptor generation to hardware, off that software queue. Legality is validated by the
# backend, so an unsupported access pattern fails the compile rather than silently degrading.
# Applied to dma_copy ONLY: hwdge dma_transpose requires src.shape[0] == 16 (2-D) and ours are
# 128-row probs/q tiles, so every dma_transpose site fails validate_hwdge_transpose.
_DMA_HWDGE = _os_mod.environ.get("LTX2_DMA_HWDGE") == "1"
_DGE = nisa.dge_mode.hwdge if _DMA_HWDGE else nisa.dge_mode.unknown
# Which const-max shift: STATIC (a plain -_CM_SOFTMAX_MAX, set by LTX2_CM_SOFTMAX_MAX) by default, or
# per-row under LTX2_CM_PERROW=1 (the Cauchy-Schwarz bound c_i = scale*||q_i||*max_j||k_j||, with
# max_j||k_j|| from an all_reduce(max) over the SP group). The shift only has to keep the exponential
# in range, and a constant does in practice; the per-row bound is tighter but costs a
# square -> matmul -> sqrt -> broadcast chain per (sq_tile, head) plus the Vector subtract it feeds.
# The static path does not build that ||q|| chain, because nothing reads it there (see the
# `use_constmax and _cm_need_crow` guard). A row whose scores all fall far below
# the shift can underflow, so the ring normalize clamps the denominator before the reciprocal.
# The per-row path ignores LTX2_CM_SOFTMAX_MAX.
_CM_SOFTMAX_MAX = float(_os_mod.environ.get("LTX2_CM_SOFTMAX_MAX", "8.0"))
_CM_PERROW = _os_mod.environ.get("LTX2_CM_PERROW", "0") == "1"
# LTX2_CM_WEXP=G (G>=2; use 2): in the const-max wide flash, score G consecutive KV tiles of a block into ONE
# [kv, G, blk_w] PSUM tile (G banks) and run ONE exp over it instead of G. Each Scalar-engine ACTIVATE pays a
# fixed cost on top of its per-column cost, and at long Sq the flash issues so many exps that this fixed cost
# paces the flash. The scores, the elementwise exp and the PV order do not change, so the output is bit-identical.
# The flag acts only on gen3 (trn2: fp32 PSUM, exp on the Scalar engine), with the static shift (LTX2_CM_PERROW=0)
# and without bhs_out.
# G=3 does not compile. G=4 overcommits PSUM: the two G-bank score buffers alone fill all 8 banks.
_CM_WEXP = int(_os_mod.environ.get("LTX2_CM_WEXP", "0"))
# LTX2_SP_HOP_AFTER=N (prefetch depth 1; use 4 with LTX2_SP_HOP_DEP=1): move the ring hop launch from the top of
# the step to after a head chunk's K/V SBUF loads. The loads share the DMA queues with the hop. If the hop starts
# first, the loads wait behind the whole transfer and the flash stalls.
#   1: steps >= 1, after the FIRST chunk's loads (hop 1 stays seeded before the loop)   2: 1 + hop 1 as well
#   3: steps >= 1, after the LAST chunk's loads                                          4: 3 + hop 1 as well
# Program order alone does not hold the hop back; HOP_DEP adds the dependency that makes it wait.
# A two-channel P2P hop (LTX2_SP_RING_P2P) always starts at the top of the step. See _hop_after_on.
_SP_HOP_AFTER_MODE = int(_os_mod.environ.get("LTX2_SP_HOP_AFTER", "0"))
_SP_HOP_AFTER = _SP_HOP_AFTER_MODE in (1, 2, 3, 4)
# 2 / 4: the same for hop 1 too (not seeded before the loop; launched inside step 0).
_SP_HOP_AFTER0 = _SP_HOP_AFTER_MODE in (2, 4)
# 3 / 4: launch after the LAST head chunk's loads of the step (else after the first chunk's).
_SP_HOP_AFTER_LAST = _SP_HOP_AFTER_MODE in (3, 4)
# LTX2_SP_HOP_DEP=1 (with HOP_AFTER): make the hop WAIT for the chunk's K/V loads by writing one loaded V element
# back to its own location in the hop's source slot right before the launch. The hop reads that slot, so the
# scheduler must order the hop after the write (read-after-write). The value does not change, so the output is
# bit-identical. On the fp8 ring this works only with the default LTX2_SP_RING_FP8_DIRECT (and LOCAL8 for hop 1).
_SP_HOP_DEP = _os_mod.environ.get("LTX2_SP_HOP_DEP", "0") == "1"
# LTX2_SP_HOP_MIN_SQ: HOP_AFTER/HOP_DEP engage only when this rank's shard Sq is at least this long. At Sq=1536 a
# hop takes longer than a head chunk's flash, so holding it back behind the loads costs more than it saves. From
# Sq=3520 up it saves time, so the default 2048 sits between the two.
_SP_HOP_MIN_SQ = int(_os_mod.environ.get("LTX2_SP_HOP_MIN_SQ", "2048"))

# Resolve the flash-PV transpose engine: unset follows LTX2_SP_RING; an explicit LTX2_SP_PV_PETRANSPOSE wins.
if _SP_PV_PETRANSPOSE_ENV is None:
    _SP_PV_PETRANSPOSE = _SP_RING
else:
    _SP_PV_PETRANSPOSE = _SP_PV_PETRANSPOSE_ENV == "1"
# LTX2_SP_RING_NCH=N: stripe each hop across N fabric channels. Unset = 2 on gen4+ (trn3), 1 below (trn2, where
# a second channel is slower); see _ring_nch. N=2 is the CEILING for this replica group (4 ranks
# strided by tp_size gets only 2 channels; N=4 compiles but fails at load).
_SP_RING_NCH_ENV = _os_mod.environ.get("LTX2_SP_RING_NCH")
# LTX2_SP_RING_P2P=1: send a two-channel ring hop with ncc.collective_permute over explicit one-way
# pairs, not with one collective_permute_implicit. Since libnrt 2.36.38, the runtime sends a large
# single-node implicit hop as one DMA copy, and the trn3 1920x1088 fp8 DiT hangs in that permute.
# In a permute with one-way pairs, a rank only sends or only receives. The runtime then uses its
# point-to-point path, which sends the data in credited tiles. Each channel becomes two permutes:
# the members at even ring positions send, then the members at odd ring positions send.
# The pairs follow the ring of the implicit permute, so the output is bit-identical. The runtime
# moves an implicit permute on the ring of links that it finds, not in the order of the rank list.
# On trn3, an SP group [r, r+4, r+8, r+12] has one rank on each of 4 chips in 2 JBOGs. The runtime
# joins two chips only in the same JBOG or in the same slot, so the ring is the Gray-code order of
# the positions: 0, 1, 3, 2. Channel 0 goes forward on this ring and channel 1 goes back.
# On another layout, a pair can have no link, and the load fails with "no physical path". Then set
# LTX2_SP_RING_P2P=0. The path uses this hardware behavior: a permute does not write the output of a
# rank that only sends. The NKI simulator writes zeros there. The flag has no effect on a one-channel hop.
# The four permutes take longer than one implicit permute, so LTX2_SP_HOP_AFTER does not apply to a P2P
# hop. A P2P hop always starts at the top of the step (see _hop_after_on).
_SP_RING_P2P = _os_mod.environ.get("LTX2_SP_RING_P2P", "0") == "1"
# LTX2_SP_RING_FP8=1: carry the SP ring K|V hops in fp8_e4m3 instead of bf16, halving the bytes on the
# wire. Our own shard is cast to fp8 once per layer; each received shard is widened back to bf16 on its
# way into the K/V SBUF tiles (see LTX2_SP_RING_FP8_DIRECT), so the flash still reads bf16. NOT
# bit-exact: e4m3 keeps only 3 mantissa bits, so validate it on the output quality, never on
# byte-identical output.
_SP_RING_FP8 = _os_mod.environ.get("LTX2_SP_RING_FP8", "1") != "0"   # default ON; =0 selects the bf16 ring
# With the fp8 ring, each ARRIVED shard is read straight into the bf16 K/V SBUF tiles -- the consuming
# dma_copy converts, so the shard is never materialized in bf16 in HBM. Casting it back in HBM first
# costs an extra HBM read and write of the whole shard and a second core barrier per hop.
# LTX2_SP_RING_FP8_DIRECT=0 selects that cast-back path.
_SP_RING_FP8_DIRECT = _SP_RING_FP8 and _os_mod.environ.get("LTX2_SP_RING_FP8_DIRECT", "1") != "0"
# DMA converts dtypes, so each _cast_hbm_rows cast (the pre-hop cast of THIS rank's shard, and the cast back
# under DIRECT=0) is an HBM->HBM dma_copy per 128-row tile. LTX2_SP_RING_FP8_DMACAST=0 stages it through SBUF.
_SP_RING_FP8_DMACAST = _SP_RING_FP8 and _os_mod.environ.get("LTX2_SP_RING_FP8_DMACAST", "1") != "0"
# With DIRECT, step 0 reads this rank's OWN shard from its fp8 copy as well, so all sp_size shards enter the
# softmax with the same e4m3 rounding instead of mixing one exact bf16 shard with sp_size-1 rounded ones.
# One extra rotating slot keeps that copy alive until the hop that overwrites it.
# LTX2_SP_RING_FP8_LOCAL8=0 reads the exact bf16 local shard at step 0 instead.
_SP_RING_FP8_LOCAL8 = _SP_RING_FP8_DIRECT and _os_mod.environ.get("LTX2_SP_RING_FP8_LOCAL8", "1") != "0"
# LTX2_SP_RING_PREFETCH=N: how many ring hops to keep in flight (pipeline depth). Default 1: hop 1 is
# launched before the loop and each step s >= 1 launches hop s+1. Depth N uses N+1 rotating K|V slots
# (one more under LOCAL8) and seeds the first N hops before the loop. At depth 1 a layer's FIRST hop
# hides only behind the Q-prep and the step-0 local flash, which can end before it does; a deeper
# pipeline keeps a hop in flight across the step boundary so it overlaps the prior step's compute.
# LTX2_SP_HOP_AFTER acts only at depth 1.
# Clamped to [1, sp_size-1] at the call site.
_SP_RING_PREFETCH = int(_os_mod.environ.get("LTX2_SP_RING_PREFETCH", "1"))
# K RIDES THE RING d-MAJOR (unconditional on the ring path; with two ring channels, each half has this layout).
#
# The packed hop buffer is [2*Sq, inner] with K d-major in ROWS [0, Sq) and V token-major in rows
# [Sq, 2*Sq), rather than [Sq, 2*inner] with both token-major. Stage 3 then reads head h's [d_head, Sq]
# plane with ONE strided dma_copy instead of a dma_transpose. Two reasons this is the right layout:
#   * A dma_transpose cannot run concurrently with a collective, so a per-arrival K transpose blocks the
#     in-flight ring hop. Storing K already transposed pays the cost ONCE, on the PE, out of the SBUF
#     tile RoPE just produced. (Transposing on the PE at CONSUMPTION time instead cannot help at
#     steps >= 1: nc_transpose needs an SBUF source, so it must dma_copy K back out of HBM first,
#     relocating DMA work onto the very path it is trying to clear.)
#   * The read becomes d_head runs of Sq contiguous elements instead of Sq runs of d_head, i.e. Sq/d_head
#     times fewer DMA runs for the same bytes.
#
# Why the ROW split rather than keeping [Sq, 2*inner]:
#   * K's elements must be CONTIGUOUS to address a per-head d-major plane by flat offset. In
#     [Sq, 2*inner] each row interleaves K then V columns, so a [d_head, Sq] plane is not expressible.
#     With rows, K is one contiguous Sq*inner block and head h's plane is offset h*d_head*Sq.
#   * V's internal layout is then UNCHANGED -- still token-major [Sq, inner], just based at row Sq. So
#     V_res, `_v_copy_batched` and the pmax-bound V path are all untouched.
# Element count, bytes per hop, permutes per hop (ONE) and the single LNC core_barrier are all unchanged,
# and a PE transpose of already-bf16 values reorders nothing numerically, so output is bit-identical.

# LTX2_SP_SCORES_BF16=1: hold the raw flash scores (`sc_buf`) in bf16 instead of fp32. `sc` is the
# single biggest dtype-sensitive buffer in the layer: the PSUM evict that writes it
# (tensor_scalar_reduce, fused scale + per-block max) and the exp that reads it are two of the most
# expensive instructions of the flash. bf16 halves the bytes on BOTH sides and the SBUF footprint of
# the 3 rotating [SQ_TILE, S_full] tiles.
# Precedent that bf16 scores are numerically acceptable: `_flash_constmax_step_wide` already does
# `scores_dtype = nl.bfloat16 if has_bf16_psum else nl.float32` -- it falls back to fp32 only because
# bf16 PSUM needs gen4 and trn2 is gen3. That is a PSUM limitation; `sc` is SBUF, so the evict can write
# bf16 from an fp32 PSUM on gen3 too.
# The max subtraction stays fp32 (it is the activation's `bias` operand), so only the STORED score
# rounds -- ~0.2% relative, which the softmax normalisation partly cancels.
# NOT bit-identical, so it stays OFF by default. The const-max flash (the default ring) never reads
# `sc_buf`, so there the flag does not change the output.
_SCORES_BF16 = _os_mod.environ.get("LTX2_SP_SCORES_BF16") == "1"
# FIXSHIFT (always on in the non-const-max ring): every ring step uses the SAME softmax shift (the
# step-0 row max, over this rank's own shard), so, softmax being shift-invariant, the cross-step merge
# is EXACT plain accumulation (sum_acc += rsum; out_acc += probs @ V), removing the cross-step rescale.
# Overflow-safe: post-RMS-norm scores are bounded ~sqrt(d_head) << exp's fp32 overflow at 88.

# LTX2_FLASH_RETILE=1: widen the _flash_scores moving-block from F_TILE (512) to _SCORE_BLOCK_WIDE, so
# ONE resident qT LoadStationary streams a WIDER K block and num_kv_blocks (== qT weight reloads per
# (t-tile,head)) drops. Default OFF => the block stays F_TILE (512).
#
# INERT ON gen3 (Trn2). On gen3 the Tensor Engine moving free-dim AND the PSUM
# free-dim are BOTH hard-capped at 512 (one PSUM bank = 512 fp32), so KV_BLOCK == F_TILE == 512 is
# already the hardware moving limit: _flash_scores already streams K 512-wide against ONE resident qT
# (one LoadStationary per 512-wide K block), and num_kv_blocks = ceil(S/512) is STRUCTURAL, not a tiling
# choice. `_score_block_width()` therefore returns F_TILE on gen3 whether the flag is on or off, so
# gen3 is untouched. The widen only fires on gen4 (Trn3), where the matmul moving free-dim and
# PSUM go up to 4096; a 1024-fp32 score PSUM tile is 2 banks, double-buffered = 4 banks, alongside the
# flash-PV pv_ps within the 8-bank PSUM.
#
# BIT-EXACT vs F_TILE=512: each score element sc[i,j] = scale*(qT[:,i].K[:,j]) is an independent
# d_head-contraction whose fp32 result and accumulation order do NOT depend on how many OTHER columns
# share the nc_matmul, so sc is unchanged. The row max is max over the per-block maxes, and max is
# associative -- max over ceil(S/1024) wide-block maxes == max over ceil(S/512) narrow-block maxes ==
# max over all S columns. exp(sc - rowmax) and its sum run over the full [:S_full] row regardless of
# block width. So probs and row_sum are identical; this is a pure operand-orientation retile.
_FLASH_RETILE = _os_mod.environ.get("LTX2_FLASH_RETILE") == "1"
# Wide block for the retile: 1024 (2 PSUM banks) on gen4. Not read on gen3 (see _score_block_width).
_SCORE_BLOCK_WIDE = 1024


def _ring_nch(sq_rows):
    """SP ring channels per hop, resolved at TRACE time: LTX2_SP_RING_NCH if set, else 2 on gen4+ and 1 below.

    With 2 channels each channel must carry K AND V of the same tokens, so the shard is packed [K0|V0|K1|V1].
    Half 0 holds the first ceil(n_tiles/2) whole SQ_TILE tiles and half 1 holds the rest, so the halves can
    have different sizes (Sq=8160: 4096 + 4064). The gen4 default uses 1 channel below 2 tiles.
    """
    if _SP_RING_NCH_ENV is not None:
        return int(_SP_RING_NCH_ENV)
    if nisa.get_nc_version() < nisa.nc_version.gen4 or sq_rows < 2 * SQ_TILE:
        return 1
    return 2


def _hop_after_on(sq_rows: int, use_ring: bool) -> bool:
    """Return True when LTX2_SP_HOP_AFTER holds the ring hops of this call back behind the K/V loads.

    A two-channel P2P hop (LTX2_SP_RING_P2P) always starts at the top of the step. Its four permutes
    take longer than one implicit permute. Behind the K/V loads, the flash then waits for the hop:
    at trn3 1280x704 bf16, the request takes 1.1 s more. The decision is made at trace time.
    """
    if not _SP_HOP_AFTER or sq_rows < _SP_HOP_MIN_SQ:
        return False
    return not (_SP_RING_P2P and use_ring and _ring_nch(sq_rows) == 2)


def _score_block_width():
    """Score-matmul moving-block width, resolved at TRACE time (nc_version is a trace-time constant).

    F_TILE (512) unless LTX2_FLASH_RETILE is on AND the target is gen4+ (where moving/PSUM go past 512).
    _flash_scores, _flash_softmax and the block_max allocations of the ring and non-ring loops all call
    this, so they always agree on num_kv_blocks. Returns a compile-time-constant int (both branches are
    ints), so PSUM/SBUF allocations keyed off it stay statically shaped.
    """
    if _FLASH_RETILE and nisa.get_nc_version() >= nisa.nc_version.gen4:
        return _SCORE_BLOCK_WIDE
    return F_TILE


def _k_transpose_batched(KT_res_h, k_hbm, kv0: int, kv_n: int, col_off: int, d_head: int):
    """KT_res_h[:d_head, kv0:kv0+kv_n] = transpose(k_hbm[kv0:kv0+kv_n, col_off:col_off+d_head]).

    ONE dma_transpose for the whole kv_n span instead of one per SQ_TILE. src stays on HBM (no 128-row
    partition limit); dst is [d_head, kv_n]. Used by the gather Stage 3 only (the ring K arrives d-major).
    """
    nisa.dma_transpose(KT_res_h[:d_head, kv0:kv0 + kv_n],
                       k_hbm[kv0:kv0 + kv_n, col_off:col_off + d_head])


def _v_copy_batched(V_res_h, v_hbm, kv_n: int, num_kv_tiles: int, sq_tile: int,
                    col_off: int, d_head: int, inner2: int, dst_tile_w: int = 0,
                    dst_tile0: int = 0, pitch_tiles: int = 0):
    """V_res_h[:, t*W : t*W+d_head] = v_hbm[t*sq_tile + p, col_off : col_off+d_head]  for all t.

    ONE strided dma_copy for ALL num_kv_tiles tiles of one head (a 3-D access pattern over
    (partition, tile, d_head)) instead of one descriptor per (tile, head). Same bytes, same addresses.
    Requires kv_n % sq_tile == 0 (no ragged tail) -- the caller must check and fall back per-tile.

    ``dst_tile_w`` is the destination per-tile column stride W (0 => d_head, the packed layout). For the
    const-max ``[V|1]``-augmented layout it is ``d_head + 1``: only the d_head data columns are written,
    so each tile's trailing ones column keeps the value the caller memset. For the two-channel halves,
    ``dst_tile0`` is the first destination tile and ``pitch_tiles`` the SBUF row pitch in tiles (0 => num_kv_tiles).
    """
    W = dst_tile_w if dst_tile_w else d_head
    # SBUF dst: partition stride MUST be the row pitch (_pt*W), then tile block (W), then d.
    _pt = pitch_tiles if pitch_tiles else num_kv_tiles
    _dst_pat = [[_pt * W, sq_tile], [W, num_kv_tiles], [1, d_head]]
    _src_pat = [[inner2, sq_tile], [sq_tile * inner2, num_kv_tiles], [1, d_head]]
    nisa.dma_copy(dst=V_res_h.ap(pattern=_dst_pat, offset=dst_tile0 * W),
                  src=v_hbm.ap(pattern=_src_pat, offset=col_off))


def _cast_hbm_rows(dst_hbm, src_hbm, rows: int, cols: int, p_tile: int = 128,
                   r_start: int = 0, r_end: int = 0):
    """dst_hbm[r_start:r_end, :cols] = src_hbm[same rows], converting the dtype, in p_tile-row tiles.

    Used by the fp8 ring transport: bf16 -> fp8_e4m3 before a hop, and fp8_e4m3 -> bf16 after one when
    LTX2_SP_RING_FP8_DIRECT=0. Under LTX2_SP_RING_FP8_DMACAST (the default) each tile is one HBM->HBM
    dma_copy, which converts the dtype.

    Otherwise each tile is loaded, cast in SBUF, and stored. The two SBUF tiles are allocated ONCE
    outside the loop -- allocating inside would stack a fresh pair per iteration.

    ``r_start``/``r_end`` let the caller give each LNC core its own row band. That matters: unlike a
    collective (which the runtime issues once for the pair), this is plain DMA + compute, so without the
    split BOTH cores would redundantly cast the WHOLE buffer and double the HBM traffic.
    """
    _e = r_end if r_end else rows
    _w = cols
    if _SP_RING_FP8_DMACAST:
        # DMA converts dtypes, so the staging tiles and the Vector pass are both unnecessary.
        for _r0 in range(r_start, _e, p_tile):
            _rn = min(p_tile, _e - _r0)
            nisa.dma_copy(dst=dst_hbm[_r0:_r0 + _rn, :cols], src=src_hbm[_r0:_r0 + _rn, :cols])
    else:
        _src_sb = nl.ndarray((p_tile, _w), dtype=src_hbm.dtype, buffer=nl.sbuf)
        _dst_sb = nl.ndarray((p_tile, _w), dtype=dst_hbm.dtype, buffer=nl.sbuf)
        for _r0 in range(r_start, _e, p_tile):
            _rn = min(p_tile, _e - _r0)
            nisa.dma_copy(dst=_src_sb[:_rn, :_w],
                          src=src_hbm[_r0:_r0 + _rn, :cols])
            nisa.tensor_copy(_dst_sb[:_rn, :_w], _src_sb[:_rn, :_w])
            nisa.dma_copy(dst=dst_hbm[_r0:_r0 + _rn, :cols], src=_dst_sb[:_rn, :_w])


def _ring_p2p_pairs(replica_group, shift: int, parity: int):
    """One-way (source, target) pairs on the Gray-code ring of each rank list (see LTX2_SP_RING_P2P).

    Ring position p holds member p ^ (p >> 1) of the rank list. The member at position p sends to
    the member at position (p + shift) mod n. Only the positions with p % 2 == parity send. Two
    calls, one for each parity, give each member one send and one receive. Then a rank in the pairs
    of one parity only sends or only receives, and each rank of the world is in one pair.
    """
    pairs = []
    for g in replica_group._value:
        n = len(g)
        kernel_assert(n >= 2 and (n & (n - 1)) == 0,
                      "[LTX2 Attention] LTX2_SP_RING_P2P needs a power-of-two SP degree. Set LTX2_SP_RING_P2P=0.")
        for p in range(parity, n, 2):
            q = (p + shift) % n
            pairs.append((g[p ^ (p >> 1)], g[q ^ (q >> 1)]))
    return pairs


def _ring_hop_p2p(src_hbm, dst_hbm, replica_group, rows: int, split_row: int):
    """A two-channel ring hop as four one-way permutes (see LTX2_SP_RING_P2P). Same data as _ring_hop."""
    _split = split_row if split_row > 0 else rows // 2
    # (first row, end row, direction): channel 0 goes forward on the ring, channel 1 goes back.
    for _band in ((0, _split, 1), (_split, rows, -1)):
        for _parity in range(2):
            ncc.collective_permute(srcs=[src_hbm[_band[0]:_band[1], :]], dsts=[dst_hbm[_band[0]:_band[1], :]],
                                   source_target_pairs=_ring_p2p_pairs(replica_group, _band[2], _parity))


def _ring_hop(src_hbm, dst_hbm, replica_group, rows: int, num_channels: int, split_row: int = 0):
    """One ring hop: dst_hbm <- predecessor's src_hbm, striped over `num_channels` fabric channels.

    Channel c carries rows [c*rows/N, (c+1)*rows/N) of the packed K|V buffer. With N=2 and split_row > 0,
    channel 0 carries rows [0, split_row) and channel 1 the rest. See LTX2_SP_RING_NCH. The channels go in
    opposite directions, so N sets the order in which the K/V halves arrive. Thus N changes the rounding.
    With LTX2_SP_RING_P2P, a two-channel hop goes through _ring_hop_p2p.
    """
    if num_channels == 2 and _SP_RING_P2P:
        kernel_assert(split_row > 0 or rows % 2 == 0,
                      "[LTX2 Attention] LTX2_SP_RING_NCH must divide the KV shard row count evenly.")
        _ring_hop_p2p(src_hbm, dst_hbm, replica_group, rows, split_row)
        return
    if num_channels == 1:
        ncc.collective_permute_implicit(srcs_by_channel=[[src_hbm]],
                                       dsts_by_channel=[[dst_hbm]],
                                       replica_group=replica_group)
        return
    if num_channels == 2 and split_row > 0:
        # Unequal halves of the packed [K0|V0|K1|V1] buffer: channel 0 carries rows [0, split_row).
        ncc.collective_permute_implicit(srcs_by_channel=[[src_hbm[0:split_row, :]], [src_hbm[split_row:rows, :]]],
                                       dsts_by_channel=[[dst_hbm[0:split_row, :]], [dst_hbm[split_row:rows, :]]],
                                       replica_group=replica_group, channel_ids=[0, 1])
        return
    kernel_assert(
        rows % num_channels == 0,
        "[LTX2 Attention] LTX2_SP_RING_NCH must divide the KV shard row count evenly.",
    )
    _chunk = rows // num_channels
    # Explicit loop, NOT a comprehension: the NKI parser frontend parses this helper even on the
    # non-ring path and rejects a comprehension over tensor slices. The tracer frontend, which the
    # Lite compile path uses by default, accepts it.
    _srcs = []
    _dsts = []
    _chans = []
    for c in range(num_channels):
        _r0 = c * _chunk
        _srcs.append([src_hbm[_r0:_r0 + _chunk, :]])
        _dsts.append([dst_hbm[_r0:_r0 + _chunk, :]])
        _chans.append(c)
    ncc.collective_permute_implicit(srcs_by_channel=_srcs, dsts_by_channel=_dsts,
                                   replica_group=replica_group, channel_ids=_chans)


def _local_sqsum_tiled(out_sb, x_sb, S: int, inner: int):
    """Sum of squares over the free (inner) dim, tiled in F_TILE chunks -> out_sb[S, 1].

    x_sb is [S, inner]. Result is the partial (per-rank) sum(x**2).
    """
    first_sz = min(F_TILE, inner)
    scratch = nl.ndarray((S, first_sz), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation_reduce(
        dst=scratch[:S, :first_sz],
        op=nl.square,
        data=x_sb[:S, :first_sz],
        reduce_op=nl.add,
        reduce_res=out_sb[:S, :1],
    )
    # Accumulate remaining tiles
    for free_off in range(F_TILE, inner, F_TILE):
        f_sz = min(F_TILE, inner - free_off)
        scratch2 = nl.ndarray((S, f_sz), dtype=nl.float32, buffer=nl.sbuf)
        partial = nl.ndarray((S, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation_reduce(
            dst=scratch2[:S, :f_sz],
            op=nl.square,
            data=x_sb[:S, free_off:free_off+f_sz],
            reduce_op=nl.add,
            reduce_res=partial[:S, :1],
        )
        nisa.tensor_tensor(out_sb[:S, :1], out_sb[:S, :1], partial[:S, :1], op=nl.add)


def _apply_rms_norm_tiled(out_sb, x_sb, gamma_sb, sqsum_sb, eps_bias_sb, S: int, inner: int, inv_inner_full: float, sbm,
                          f_start: int = 0, f_size: int = None):
    """Apply RMS norm: out = x * rsqrt(sqsum * inv_inner_full + eps) * gamma.

    gamma_sb is the partition-broadcast [>=S, inner] gamma (qg_sb/kg_sb). sqsum_sb is [S, 1] (already
    all-reduced for TP), or None to compute from x_sb in-place (only correct when tp_size == 1, since no
    cross-rank all-reduce happens here). eps_bias_sb is a kernel-scope [>=S, 1] constant set to eps.

    ``f_start``/``f_size`` restrict the SCALE+gamma pass to a column slice, for callers that shard
    columns across LNC cores. The per-token rsqrt is column-independent, so a partial range is
    bit-identical for the columns it writes. Only valid with a pre-computed sqsum_sb.
    """
    if f_size is None:
        f_size = inner
    kernel_assert(
        sqsum_sb is not None or (f_start == 0 and f_size == inner),
        "[LTX2 Attention] _apply_rms_norm_tiled column slicing requires a pre-reduced sqsum_sb.",
    )
    # tp_size == 1: fold the partial sumsq from x_sb here. activation(op=square, reduce_op=add) does
    # x^2 + per-lane reduce in ONE instruction.
    if sqsum_sb is None:
        sqsum_sb = sbm.alloc_stack((S, 1), dtype=nl.float32)
        x_sq_scratch = sbm.alloc_stack((S, inner), dtype=nl.float32)  # dst sink for squared values
        nisa.activation(
            dst=x_sq_scratch[:S, :inner],
            op=nl.square,
            data=x_sb[:S, :inner],
            reduce_op=nl.add,
            reduce_res=sqsum_sb[:S, :1],
            reduce_cmd=nisa.reduce_cmd.reset_reduce,
        )
    # rsqrt in-place on sqsum_sb using the hoisted eps_bias constant.
    nisa.activation(
        dst=sqsum_sb[:S, :1],
        op=nl.rsqrt,
        data=sqsum_sb[:S, :1],
        bias=eps_bias_sb[:S, :1],
        scale=inv_inner_full,
    )
    # out = x * rsqrt_val * gamma, per F_TILE chunk: the rsqrt scale and gamma multiply fuse into one
    # scalar_tensor_tensor. gamma_sb is already the partition-broadcast tile (qg_sb/kg_sb).
    for free_off in range(f_start, f_start + f_size, F_TILE):
        f_sz = min(F_TILE, f_start + f_size - free_off)
        nisa.scalar_tensor_tensor(
            dst=out_sb[:S, free_off:free_off+f_sz],
            data=x_sb[:S, free_off:free_off+f_sz],
            op0=nl.multiply,
            operand0=sqsum_sb[:S, :1],
            op1=nl.multiply,
            operand1=gamma_sb[:S, free_off:free_off+f_sz],
        )


def _apply_split_rope_block(dst_sb, src_sb, cos_pk, sin_pk, tmp3, S: int, num_heads: int,
                            d_head: int, h_start: int, heads: int):
    """Vectorized split RoPE over a CONTIGUOUS block of ``heads`` heads at once.

    Uses 6 WIDE tensor_tensor ops covering the whole head block instead of the naive
    per-head 6-op inner loop (6 narrow d_half-wide ops per head), cutting RoPE instruction
    count by ``heads`` x. A narrow tensor_tensor is dominated by its fixed per-instruction
    overhead, so paying that overhead 6 times per head-block instead of 6 times per head
    is the gain -- element throughput is unchanged.
    The result is bit-identical to the per-head form (same three multiplies and the same
    add/subtract per element in the same operand order; only the carrying instruction is
    widened over the head axis).

    The Vector work it removes mostly lands in slack, because the layer is
    dependency-bound rather than Vector-bound, so it seldom shortens the wall time. It is
    kept because it is bit-identical, issues fewer instructions, and pays off if Vector
    becomes the binding engine.

    src_sb/dst_sb : [S, inner]  (inner = num_heads*d_head); the block is heads h_start..h_start+heads.
    cos_pk/sin_pk : [S, heads*d_half]  packed per-head caches for THIS block (head-major).
    tmp3          : [S, heads*d_half]  scratch.
    Math per head: out_first = first*cos - second*sin ; out_second = second*cos + first*sin.
    """
    d_half = d_head // 2
    # Reshape the flat [S, inner] tiles to [S, num_heads, d_head] and select this block's heads.
    # src_sb/dst_sb are allocated with partition dim == S, so reshape splits only the free dim.
    src3 = src_sb.reshape((S, num_heads, d_head))[:, h_start:h_start + heads, :]
    dst3 = dst_sb.reshape((S, num_heads, d_head))[:, h_start:h_start + heads, :]
    cos3 = cos_pk.reshape((S, heads, d_half))
    sin3 = sin_pk.reshape((S, heads, d_half))
    tmp = tmp3.reshape((S, heads, d_half))
    first = src3[:, :, 0:d_half]
    second = src3[:, :, d_half:d_head]
    out_first = dst3[:, :, 0:d_half]
    out_second = dst3[:, :, d_half:d_head]
    # out_first = first*cos - second*sin
    nisa.tensor_tensor(tmp, second, sin3, op=nl.multiply)
    nisa.tensor_tensor(out_first, first, cos3, op=nl.multiply)
    nisa.tensor_tensor(out_first, out_first, tmp, op=nl.subtract)
    # out_second = second*cos + first*sin
    nisa.tensor_tensor(tmp, first, sin3, op=nl.multiply)
    nisa.tensor_tensor(out_second, second, cos3, op=nl.multiply)
    nisa.tensor_tensor(out_second, out_second, tmp, op=nl.add)


def _flash_scores(
    sc,           # [Sq, num_kv_tiles*SKV_TILE] SBUF score buffer to fill (cols [:S_full] used)
    qT_res,       # [d_head, Sq] Q for this head+tile, RoPE'd + pre-transposed, in SBUF
    KT_res_h,     # [d_head, S_full] K for this head, RoPE'd + transposed, RESIDENT in SBUF
    d_head: int,
    Sq: int,      # current Q tile size (<= SQ_TILE)
    S_full: int,  # full sequence length
    scale: float, # 1/sqrt(d_head); applied to scores here in the fused evict+scale+max pass
    block_max,    # [Sq, num_kv_blocks] OUT: per-KV-block scaled row-max (caller-owned, rotating)
):
    """PE-only phase of flash attention: scores = Q^T @ K into the SBUF score row ``sc``.

    Separated from the softmax/PV consumer so the NEXT unit's score matmul can be issued (into a
    different ``sc`` buffer) and run on the PE while this unit's softmax runs on vector/scalar.

    The PSUM->SBUF eviction fuses (tensor_scalar_reduce) the ``scale`` multiply and a per-block
    free-dim max into ``block_max[:, blk]``, so ``sc`` holds ALREADY-SCALED scores and the consumer
    only reduces the tiny per-block maxes. Numerically identical (scale>0 is monotone).
    """
    # Score-matmul moving width: F_TILE (512) by default and always on gen3;
    # LTX2_FLASH_RETILE widens it on gen4 so ONE resident qT streams a wider K block (fewer LoadStationary).
    KV_BLOCK = _score_block_width()
    num_kv_blocks = div_ceil(S_full, KV_BLOCK)
    # Double-buffer the score PSUM: two rotating banks so iter i+1's matmul writes bank B while iter
    # i's evict reads bank A (a single bank would stall the PE on a write-after-read hazard).
    sc_ps_buf = [
        nl.ndarray((Sq, KV_BLOCK), dtype=nl.float32, buffer=nl.psum),
        nl.ndarray((Sq, KV_BLOCK), dtype=nl.float32, buffer=nl.psum),
    ]
    for blk in range(num_kv_blocks):
        blk_start = blk * KV_BLOCK
        blk_sz = min(KV_BLOCK, S_full - blk_start)
        sc_ps = sc_ps_buf[blk % 2]
        # accumulate=False REQUIRED: banks are reused from the 3rd block on; default accumulate=None
        # would add onto stale contents 2 blocks earlier -> corrupt scores.
        nisa.nc_matmul(sc_ps[:Sq, :blk_sz], qT_res[:d_head, :Sq], KT_res_h[:d_head, blk_start:blk_start+blk_sz],
                       accumulate=False)
        # Fused evict+scale+per-block-max (single Vector pass, reads fp32 PSUM directly).
        nisa.tensor_scalar_reduce(
            sc[:Sq, blk_start:blk_start+blk_sz],
            data=sc_ps[:Sq, :blk_sz],
            op0=nl.multiply,
            operand0=scale,
            reduce_op=nl.maximum,
            reduce_res=block_max[:Sq, blk:blk+1],
        )


def _flash_softmax(
    sc_bf,        # [Sq, num_kv_tiles*SKV_TILE] OUTPUT probs buffer (caller-owned, ping-pong; bf16)
    row_sum,      # [Sq, 1] OUTPUT softmax denominator (caller-owned, ping-pong)
    sc,           # [Sq, num_kv_tiles*SKV_TILE] ALREADY-SCALED scores (scale*rawscore) from _flash_scores
    block_max,    # [Sq, num_kv_blocks] per-block scaled row-max from _flash_scores
    Sq: int,      # current Q tile size (<= SQ_TILE)
    S_full: int,  # full sequence length
    sbm,          # SbufManager (SBUF allocations scoped here)
    neg_max_out=None,  # [Sq, 1] OPTIONAL caller-owned buffer to receive the NEGATED row max
    neg_shift_in=None, # [Sq, 1] RING FIXSHIFT: use THIS pre-negated shift; skip the row-max entirely
):
    """Vector/scalar-only softmax phase: probs = exp(sc - rowmax); row_sum = sum(probs).

    ``sc`` already holds scale*rawscore and ``block_max`` the per-block max, so the whole-row max is a
    tiny num_kv_blocks-wide reduce. Probs go into caller-owned ``sc_bf`` and the denominator into
    ``row_sum`` (both ping-pong), so this unit's PV can run on DMA/PE while the next unit's softmax runs
    here -- the dominant cross-engine overlap in the Stage-4b pipeline.

    RING (neg_max_out given): the negated row max is written to the caller's buffer (the cross-step
    merge needs it after the scope closes); ``S_full`` is the per-step KV span, so the stats are partial.
    RING FIXSHIFT (neg_shift_in given): the caller supplies the negated shift, so no row max is computed
    (the reduce+negate are skipped and ``block_max`` goes unread); every shard shares the shift, making
    row_sums and probs@V directly addable (softmax is shift-invariant).
    """
    sbm.open_scope(name="flash-softmax")
    # Must match _flash_scores' block count (_score_block_width(), not F_TILE) so block_max[:, :num_kv_blocks]
    # covers exactly the maxes it wrote. Bit-exact vs F_TILE: max is associative, so max over the wider
    # blocks' maxes == max over all S_full columns == the narrow-block result.
    num_kv_blocks = div_ceil(S_full, _score_block_width())
    if neg_shift_in is not None:
        # FIXSHIFT: shared shift supplied -- no row max, no negate.
        neg_max = neg_shift_in
    else:
        # Row max = max over the per-block maxes (num_kv_blocks-wide, not S_full-wide).
        row_max = sbm.alloc_stack((Sq, 1), dtype=nl.float32)
        nisa.tensor_reduce(dst=row_max[:Sq, :1], op=nl.maximum, data=block_max[:Sq, :num_kv_blocks], axis=1)
        neg_max = neg_max_out if neg_max_out is not None else sbm.alloc_stack((Sq, 1), dtype=nl.float32)
        nisa.tensor_scalar(dst=neg_max[:Sq, :1], data=row_max[:Sq, :1], op0=nl.multiply, operand0=-1.0)
    # exp(score - max): score/max already scaled (no scale here), fused with the bf16 cast and the
    # denominator sum (reduce_op=add in fp32) in ONE scalar-engine instruction.
    nisa.activation(
        dst=sc_bf[:Sq, :S_full], op=nl.exp, data=sc[:Sq, :S_full],
        bias=neg_max[:Sq, :1],
        reduce_op=nl.add, reduce_res=row_sum[:Sq, :1], reduce_cmd=nisa.reduce_cmd.reset_reduce,
    )
    sbm.close_scope()


def _row_to_column(dst_col, src_row_sb, n_chunks: int):
    """[1, n_chunks*P_TILE] SBUF row -> [P_TILE, n_chunks] column-major SBUF tile, on the PE.

    Turns a per-model-dim parameter ROW (AdaLN gamma / beta, laid out along the free axis) into a
    tile whose PARTITION axis is the model dim -- the axis the gate weight contracts over. That is
    what lets the AdaLN modulate fold into the gate WEIGHT (a per-partition scale) instead of
    needing a [tokens, D_model] partition broadcast of gamma, which on this hardware is expressible
    only via DMA and would cost more than the modulate it replaces. Runs once per invocation:
    ``n_chunks`` [1, 128] -> [128, 1] ``nc_transpose``es on the PE, ~free.
    """
    for c in range(n_chunks):
        # nc_transpose (gen3+) requires dst.dtype == data.dtype.
        ps = nl.ndarray((P_TILE, 1), dtype=src_row_sb.dtype, buffer=nl.psum)
        nisa.nc_transpose(ps[:P_TILE, :1], src_row_sb[0:1, c * P_TILE:(c + 1) * P_TILE])
        nisa.tensor_copy(dst_col[:P_TILE, c:c + 1], ps[:P_TILE, :1])


def _transpose_chunks_batched(dst_3d, src_sb, rows: int, n_chunks: int):
    """Transpose ``n_chunks`` [rows, P_TILE] slices of ``src_sb`` into ``dst_3d`` [P_TILE, n, rows].

    ``nc_transpose`` runs on the Tensor engine but every result must be drained PSUM->SBUF by a
    ``tensor_copy`` on Vector. Issuing one narrow drain per chunk makes the Vector cost scale with
    the chunk count, so transpose a whole group into ONE contiguous PSUM tile and drain it in a
    SINGLE wide copy. A PSUM bank holds 2KB per partition = 512 fp32 words, bounding the group at
    ``512 // rows`` chunks; bf16 PSUM sub-tile writes must be 4-byte (even-element) aligned, so odd
    ``rows`` cannot be sub-tiled and falls back to one transpose + one narrow drain per chunk.
    """
    if rows % 2 != 0:
        for c in range(n_chunks):
            t_ps = nl.ndarray((P_TILE, rows), dtype=dst_3d.dtype, buffer=nl.psum)
            nisa.nc_transpose(t_ps[:P_TILE, :rows], src_sb[:rows, c * P_TILE:(c + 1) * P_TILE])
            nisa.tensor_copy(dst_3d[:P_TILE, c, :rows], t_ps[:P_TILE, :rows])
        return
    group = max(1, min(n_chunks, 512 // rows))
    for g0 in range(0, n_chunks, group):
        g = min(group, n_chunks - g0)
        t_ps = nl.ndarray((P_TILE, g, rows), dtype=dst_3d.dtype, buffer=nl.psum)
        for k in range(g):
            cb = (g0 + k) * P_TILE
            nisa.nc_transpose(t_ps[:P_TILE, k, :rows], src_sb[:rows, cb:cb + P_TILE])
        nisa.tensor_copy(dst_3d[:P_TILE, g0:g0 + g, :rows], t_ps[:P_TILE, :g, :rows])


def _gate_logits_tile(dst_sb, x_sb, wg_sb, gb_bc_sb, r_col, rows: int, n_chunks: int,
                      h_start: int, n_heads_out: int, sbm):
    """gate = 2 * sigmoid(r * (x @ Wg') + b') for one Sq-tile, into ``dst_sb`` [rows, n_heads_out].

    ``x_sb`` is the RAW (un-modulated) hidden [rows, n_chunks*P_TILE]; ``wg_sb``
    [P_TILE, n_chunks, num_heads] is the gate weight ALREADY pre-scaled by the AdaLN gamma;
    ``gb_bc_sb`` is the partition-broadcast effective bias (gate bias + ``beta @ Wg``); ``r_col``
    [rows, 1] is the per-token RMS reciprocal (None when the caller pre-modulated, i.e. no AdaLN
    fold). See the ``q_gate_weight`` docstring for why the modulate factors out this way.

    x must be transposed to put the model dim on the partition (contraction) axis; that is the only
    non-trivial work here. The matmuls are ``n_chunks`` accumulating [P_TILE, rows] x
    [P_TILE, num_heads] products -- the gate projection is only ``num_heads`` columns wide, so the
    whole thing is ~1/d_head of the flops of the expanded [D_model, inner] matmul torch runs.
    """
    sbm.open_scope(name="gate-proj")
    xT_blk = sbm.alloc_stack((P_TILE, n_chunks, rows), dtype=x_sb.dtype)
    _transpose_chunks_batched(xT_blk, x_sb, rows, n_chunks)
    gps = nl.ndarray((rows, n_heads_out), dtype=nl.float32, buffer=nl.psum)
    for c in range(n_chunks):
        nisa.nc_matmul(gps[:rows, :n_heads_out], xT_blk[:P_TILE, c, :rows],
                       wg_sb[:P_TILE, c, h_start:h_start + n_heads_out],
                       accumulate=(c != 0))
    logit = sbm.alloc_stack((rows, n_heads_out), dtype=nl.float32)
    if r_col is not None:
        # (data * r) + bias in ONE op: r is per-token (partition axis), bias is the broadcast row.
        nisa.scalar_tensor_tensor(
            dst=logit[:rows, :n_heads_out], data=gps[:rows, :n_heads_out],
            op0=nl.multiply, operand0=r_col[:rows, :1],
            op1=nl.add, operand1=gb_bc_sb[:rows, h_start:h_start + n_heads_out],
        )
    else:
        nisa.tensor_tensor(logit[:rows, :n_heads_out], gps[:rows, :n_heads_out],
                           gb_bc_sb[:rows, h_start:h_start + n_heads_out], op=nl.add)
    nisa.activation(dst=dst_sb[:rows, :n_heads_out], op=nl.sigmoid, data=logit[:rows, :n_heads_out])
    nisa.tensor_scalar(dst=dst_sb[:rows, :n_heads_out], data=dst_sb[:rows, :n_heads_out],
                       op0=nl.multiply, operand0=2.0)
    sbm.close_scope()


def _flash_pv(
    out_sb,       # BSH: [Sq, d_head]; BHS (bhs_out=True): [d_head, Sq] -- output buffer for this head
    sc_bf,        # [Sq, num_kv_tiles*SKV_TILE] probs from _flash_softmax (bf16)
    row_sum,      # [Sq, 1] softmax denominator from _flash_softmax
    V_res_h,      # [P_TILE, num_kv_tiles*d_head] V for this head, RESIDENT in SBUF (kv on partition, col-tiled)
    d_head: int,
    Sq: int,      # current Q tile size (<= SQ_TILE)
    S_full: int,  # full sequence length
    sbm,          # SbufManager (SBUF allocations scoped here)
    bhs_out: bool = False,  # True -> emit [d_head, Sq] (head on partition) via PV operand swap
    raw_out: bool = False,  # RING step 0: out_sb = probs @ V, UNNORMALIZED (no /row_sum)
    pv_scale=None,          # rescale merge (BSH only; currently unused): [Sq,1] factor on this step's probs @ V
    acc_scale=None,         # rescale merge (BSH only; currently unused): [Sq,1] factor on the running out_sb
    acc_add: bool = False,  # RING FIXSHIFT step r>0: out_sb += probs @ V (no rescale of either side)
    gate_col=None,          # [Sq, 1] per-token output gate for THIS head, folded into the /row_sum divide
):
    """DMA/PE PV phase: out = (probs @ V) / row_sum. Runs concurrently with the NEXT unit's softmax.

    Contraction (kv) <= 128 on partition -> 128-wide sub-tiles, PSUM-accumulated. Each probs slice is
    transposed (PE or DMA, see LTX2_SP_PV_PETRANSPOSE) then matmul'd, so it overlaps unit i+1's softmax.

    Output layout: nc_matmul(stationary[kv,A], moving[kv,B]) -> [A, B]. Both probsT and V have kv on
    the partition axis, so which is stationary picks the layout:
      - BSH (default): stationary=probsT -> pv_ps [Sq, d_head] (sequence on partition).
      - BHS (bhs_out):  stationary=V     -> pv_ps [d_head, Sq] (head on partition).
    Numerically identical; only the row_sum divide differs (per-partition [Sq,1] BSH vs [1,Sq] BHS).

    RING modes replace the trailing /row_sum (a ring step's row_sum is only PARTIAL):
      - ``raw_out=True`` (step 0): write the UNNORMALIZED probs @ V into the fp32 accumulator.
      - ``pv_scale``/``acc_scale`` (BSH only, unused): out_sb = out_sb*acc_scale + (probs @ V)*pv_scale.
      - ``acc_add=True`` (FIXSHIFT step r>0): out_sb += probs @ V, ONE tensor_tensor (legal only when
        every step shared the same shift, making the partials directly addable).
    The single true /sum_acc runs once after the last step, in the caller.

    ``gate_col`` [Sq, 1] is the optional per-token output gate for this head (already 2*sigmoid'd).
    The gate and the softmax denominator are both per-(token, head) scalars, so the gate folds into
    the reciprocal -- one [Sq,1] multiply, no extra pass over the output tile. Note this gates the
    fp32 PSUM value BEFORE the output cast, whereas an external multiply gates the already-rounded
    output, so the fused result is slightly MORE accurate (not bit-identical). Under the RING the
    normalize happens in the caller, which folds the gate there instead.
    """
    sbm.open_scope(name="flash-pv")
    num_kv_tiles = div_ceil(S_full, SKV_TILE)
    pv_ps = nl.ndarray((d_head, Sq), dtype=nl.float32, buffer=nl.psum) if bhs_out \
        else nl.ndarray((Sq, d_head), dtype=nl.float32, buffer=nl.psum)
    # Transpose probs [Sq,kv] -> [kv,Sq] (nc_matmul contracts kv on partition) in WIDE F_TILE chunks into a
    # [SKV_TILE, 4-subtile, Sq] buffer: one dma_transpose (or one Vector drain of the PE transposes) per
    # 512-wide chunk instead of one per 128-wide subtile, then 4 PSUM-accumulating matmuls. Identical numerics.
    KVW = F_TILE                                  # 512 = 4 * SKV_TILE
    subs_per_chunk = KVW // SKV_TILE              # 4
    num_chunks = div_ceil(S_full, KVW)
    # Row pitch of sc_bf / probsT, needed as the PARTITION step of the wide-chunk transpose below.
    _scbf_pitch = num_kv_tiles * SKV_TILE
    for ck in range(num_chunks):
        ck_start = ck * KVW
        ck_sz = min(KVW, S_full - ck_start)
        n_sub = div_ceil(ck_sz, SKV_TILE)         # subtiles in this chunk (4, or fewer at the tail)
        # One wide transpose: [Sq, ck_sz] -> [ck_sz, Sq] (kv on partition, tiled by SKV_TILE).
        probsT = sbm.alloc_stack((SKV_TILE, subs_per_chunk, Sq), dtype=V_res_h.dtype)
        if _SP_PV_PETRANSPOSE:
            # PE transpose + ONE batched Vector drain, instead of n_sub DMA transposes. nc_transpose
            # (gen3+) requires dst.dtype == data.dtype, so the PSUM tile carries probsT's dtype.
            _pT_ps = nl.ndarray((SKV_TILE, subs_per_chunk, Sq), dtype=V_res_h.dtype, buffer=nl.psum)
            for _s in range(n_sub):
                _s0 = _s * SKV_TILE
                _ss = min(SKV_TILE, ck_sz - _s0)
                nisa.nc_transpose(_pT_ps[:_ss, _s, :Sq], sc_bf[:Sq, ck_start+_s0:ck_start+_s0+_ss],
                                  engine=nisa.engine.tensor)
            nisa.tensor_copy(probsT[:SKV_TILE, :n_sub, :Sq], _pT_ps[:SKV_TILE, :n_sub, :Sq],
                             engine=nisa.engine.vector)
        elif ck_sz == n_sub * SKV_TILE:
            # ONE wide dma_transpose for the whole chunk (swap partition <-> last free), replacing n_sub
            # separate ones. Only valid for exactly n_sub full subtiles; ragged tail falls through below.
            # The APs are explicit because the PARTITION step must be the true SBUF ROW PITCH (chunk via
            # `offset`). Do NOT reshape a free-dim slice -- that folds the slice width into the partition
            # stride and the backend rejects it ("illegal partition step").
            nisa.dma_transpose(
                dst=probsT.ap([[subs_per_chunk * Sq, SKV_TILE], [1, 1], [Sq, n_sub], [1, Sq]]),
                src=sc_bf.ap([[_scbf_pitch, Sq], [1, 1], [SKV_TILE, n_sub], [1, SKV_TILE]],
                             offset=ck_start),
            )
        else:
            for _s in range(n_sub):
                _s0 = _s * SKV_TILE
                _ss = min(SKV_TILE, ck_sz - _s0)
                nisa.dma_transpose(probsT[:_ss, _s, :Sq], sc_bf[:Sq, ck_start+_s0:ck_start+_s0+_ss])
        for _s in range(n_sub):
            _s0 = _s * SKV_TILE
            _ss = min(SKV_TILE, ck_sz - _s0)
            sub = ck * subs_per_chunk + _s
            if bhs_out:
                nisa.nc_matmul(pv_ps[:d_head, :Sq],
                               V_res_h[:_ss, sub*d_head:sub*d_head+d_head],
                               probsT[:_ss, _s, :Sq],
                               accumulate=(sub != 0))
            else:
                nisa.nc_matmul(pv_ps[:Sq, :d_head], probsT[:_ss, _s, :Sq],
                               V_res_h[:_ss, sub*d_head:sub*d_head+d_head],
                               accumulate=(sub != 0))

    # RING: no /row_sum here -- row_sum is a PARTIAL denominator for this KV shard only.
    if raw_out:
        # Step 0: seed the fp32 accumulator with the unnormalized probs @ V.
        # BHS: accumulator is [d_head, Sq]; pure orientation swap, no broadcast needed (the ring
        # denominator is applied once in the caller's final normalize, not here).
        if bhs_out:
            nisa.tensor_copy(out_sb[:d_head, :Sq], pv_ps[:d_head, :Sq], engine=_COPY_ENG)
        else:
            nisa.tensor_copy(out_sb[:Sq, :d_head], pv_ps[:Sq, :d_head], engine=_COPY_ENG)
        sbm.close_scope()
        return
    if acc_add:
        # FIXSHIFT step r>0: shared shift => partials addable as-is; this add doubles as the PSUM evict.
        if bhs_out:
            nisa.tensor_tensor(out_sb[:d_head, :Sq], out_sb[:d_head, :Sq], pv_ps[:d_head, :Sq], op=nl.add)
        else:
            nisa.tensor_tensor(out_sb[:Sq, :d_head], out_sb[:Sq, :d_head], pv_ps[:Sq, :d_head], op=nl.add)
        sbm.close_scope()
        return
    if pv_scale is not None:
        # Step r>0: out_sb = out_sb*acc_scale + pv_ps*pv_scale. Pass 1 evicts PSUM scaled by pv_scale
        # (replaces the default /row_sum); pass 2 (scalar_tensor_tensor) fuses the rescale and add.
        pv_scaled = sbm.alloc_stack((Sq, d_head), dtype=nl.float32)
        nisa.tensor_scalar(dst=pv_scaled[:Sq, :d_head], data=pv_ps[:Sq, :d_head],
                           op0=nl.multiply, operand0=pv_scale[:Sq, :1])
        nisa.scalar_tensor_tensor(dst=out_sb[:Sq, :d_head], data=out_sb[:Sq, :d_head],
                                  op0=nl.multiply, operand0=acc_scale[:Sq, :1],
                                  op1=nl.add, operand1=pv_scaled[:Sq, :d_head])
        sbm.close_scope()
        return

    # out = pv * gate / row_sum
    if bhs_out:
        # pv_ps [d_head, Sq]: the denominator varies per Sq token = per FREE column, so build the [1, Sq]
        # reciprocal row and broadcast it across all d_head partitions, then elementwise-multiply
        # (tensor_scalar broadcasts over the wrong axis; tensor_tensor won't broadcast 1 partition).
        recip_bc = sbm.alloc_stack((d_head, Sq), dtype=nl.float32)
        # row_sum is [Sq, 1]; fold the gate in on the PARTITION axis first (one [Sq,1] multiply), then
        # transpose the combined scalar so the broadcast below carries both factors.
        if gate_col is not None:
            _rg = sbm.alloc_stack((Sq, 1), dtype=nl.float32)
            nisa.reciprocal(_rg[:Sq, :1], row_sum[:Sq, :1])
            nisa.tensor_tensor(_rg[:Sq, :1], _rg[:Sq, :1], gate_col[:Sq, :1], op=nl.multiply)
            nisa.dma_transpose(recip_bc[:1, :Sq], _rg[:Sq, :1])
        else:
            nisa.dma_transpose(recip_bc[:1, :Sq], row_sum[:Sq, :1])
            nisa.reciprocal(recip_bc[:1, :Sq], recip_bc[:1, :Sq])
        stream_shuffle_broadcast(recip_bc[0:1, :Sq], recip_bc[:d_head, :Sq])
        nisa.tensor_tensor(out_sb[:d_head, :Sq], pv_ps[:d_head, :Sq], recip_bc[:d_head, :Sq], op=nl.multiply)
    else:
        recip = sbm.alloc_stack((Sq, 1), dtype=nl.float32)
        nisa.reciprocal(recip[:Sq, :1], row_sum[:Sq, :1])
        if gate_col is not None:
            # Fold the gate into the softmax denominator: both are per-token scalars, so
            # (pv / row_sum) * gate == pv * (gate / row_sum) -- one extra [Sq,1] multiply instead of
            # a second full pass over the [Sq, d_head] output tile.
            nisa.tensor_tensor(recip[:Sq, :1], recip[:Sq, :1], gate_col[:Sq, :1], op=nl.multiply)
        nisa.tensor_scalar(dst=out_sb[:Sq, :d_head], data=pv_ps[:Sq, :d_head], op0=nl.multiply, operand0=recip[:Sq, :1])
    sbm.close_scope()


def _flash_constmax_wexp(out_acc_h, sum_acc_h, qT_all_h, KT_res_h, V_aug_h, num_sq_tiles, sq_sizes,
                         d_head, S_full, is_first, kv_dtype, softmax_max, G, sbm):
    """LTX2_CM_WEXP body (static const-max shift, PV with probs stationary): KV tiles in groups of G,
    one exp per (group, block)."""
    num_kv_tiles = div_ceil(S_full, SKV_TILE)
    dp1 = d_head + 1
    _BLK = 512 // SQ_TILE
    num_blocks = div_ceil(num_sq_tiles, _BLK)
    num_groups = div_ceil(num_kv_tiles, G)
    sc_g = [nl.ndarray((SKV_TILE, G, 512), dtype=nl.float32, buffer=nl.psum),
            nl.ndarray((SKV_TILE, G, 512), dtype=nl.float32, buffer=nl.psum)]
    probs_g = [sbm.alloc_stack((SKV_TILE, G, 512), dtype=kv_dtype),
               sbm.alloc_stack((SKV_TILE, G, 512), dtype=kv_dtype)]
    for bl in range(num_blocks):
        t0 = bl * _BLK
        t1 = min(t0 + _BLK, num_sq_tiles)
        blk_c0 = t0 * SQ_TILE
        blk_w = 0
        for t in range(t0, t1):
            blk_w += sq_sizes[t]
        pv_ps = []
        for t in range(t0, t1):
            pv_ps.append(nl.ndarray((sq_sizes[t], dp1), dtype=nl.float32, buffer=nl.psum))
        # scores for group 0
        for g in range(min(G, num_kv_tiles)):
            _n0 = g * SKV_TILE
            _nsz = min(SKV_TILE, S_full - _n0)
            nisa.nc_matmul(sc_g[0][:_nsz, g, :blk_w], KT_res_h[:d_head, _n0:_n0+_nsz],
                           qT_all_h[:d_head, blk_c0:blk_c0+blk_w], accumulate=False)
        for gi in range(num_groups):
            kt0 = gi * G
            ng = min(G, num_kv_tiles - kt0)
            if gi + 1 < num_groups:
                _kn = (gi + 1) * G
                for g in range(min(G, num_kv_tiles - _kn)):
                    _n0 = (_kn + g) * SKV_TILE
                    _nsz = min(SKV_TILE, S_full - _n0)
                    nisa.nc_matmul(sc_g[(gi + 1) % 2][:_nsz, g, :blk_w], KT_res_h[:d_head, _n0:_n0+_nsz],
                                   qT_all_h[:d_head, blk_c0:blk_c0+blk_w], accumulate=False)
            # one exp over every full-height tile of the group; a short (last) tile gets its own exp
            n_full = 0
            for g in range(ng):
                if (kt0 + g + 1) * SKV_TILE <= S_full:
                    n_full = g + 1
            if n_full > 0:
                nisa.activation(dst=probs_g[gi % 2][:SKV_TILE, 0:n_full, :blk_w],
                                data=sc_g[gi % 2][:SKV_TILE, 0:n_full, :blk_w],
                                op=nl.exp, scale=1.0, bias=float(-softmax_max))
            for g in range(n_full, ng):
                _ksz = min(SKV_TILE, S_full - (kt0 + g) * SKV_TILE)
                nisa.activation(dst=probs_g[gi % 2][:_ksz, g, :blk_w], data=sc_g[gi % 2][:_ksz, g, :blk_w],
                                op=nl.exp, scale=1.0, bias=float(-softmax_max))
            for g in range(ng):
                kt = kt0 + g
                kv_sz = min(SKV_TILE, S_full - kt * SKV_TILE)
                _off = 0
                for t in range(t0, t1):
                    _j = t - t0
                    _sz = sq_sizes[t]
                    nisa.nc_matmul(pv_ps[_j][:_sz, :dp1], probs_g[gi % 2][:kv_sz, g, _off:_off+_sz],
                                   V_aug_h[:kv_sz, kt*dp1:kt*dp1+dp1], accumulate=(kt != 0))
                    _off += _sz
        for t in range(t0, t1):
            _j = t - t0
            _sz = sq_sizes[t]
            if is_first:
                nisa.tensor_copy(out_acc_h[t][:_sz, :d_head], pv_ps[_j][:_sz, :d_head])
                nisa.tensor_copy(sum_acc_h[t][:_sz, :1], pv_ps[_j][:_sz, d_head:dp1])
            else:
                nisa.tensor_tensor(out_acc_h[t][:_sz, :d_head], out_acc_h[t][:_sz, :d_head], pv_ps[_j][:_sz, :d_head], op=nl.add)
                nisa.tensor_tensor(sum_acc_h[t][:_sz, :1], sum_acc_h[t][:_sz, :1], pv_ps[_j][:_sz, d_head:dp1], op=nl.add)


def _flash_constmax_step_wide(
    out_acc_h, sum_acc_h, qT_all_h, KT_res_h, V_aug_h, c_row_all_h,
    num_sq_tiles, sq_sizes, d_head, Sq_full, S_full, scale, sbm,
    is_first, kv_dtype, softmax_max, use_perrow, bhs=False, ones_kv=None,
):
    """WIDE const-max flash: MM1 moving = a BLOCK of sq-tiles (<= 512 moving cap) so scores come out
    [kv, blk_w] and the shift and exp run as wide ops per (KV-tile, block), a 4x instruction cut. MM2 tiles
    each block's probs back into per-sq-tile [sq,d+1] (BSH), or accumulates one [d_head, blk_w] PV per block (bhs)."""
    sbm.open_scope(name="flash-constmax-wide")
    num_kv_tiles = div_ceil(S_full, SKV_TILE)
    dp1 = d_head + 1
    has_bf16_psum = nisa.get_nc_version() >= nisa.nc_version.gen4
    has_dve_exp = (nisa.get_nc_version() > nisa.nc_version.gen4) or (
        nisa.get_nc_version() == nisa.nc_version.gen4 and nisa.get_nc_sub_version() == 1
    )
    scores_dtype = nl.bfloat16 if has_bf16_psum else nl.float32
    _BLK = 512 // SQ_TILE                 # sq-tiles per wide block (4 at SQ_TILE=128 -> 512 moving cap)
    num_blocks = div_ceil(num_sq_tiles, _BLK)
    if _CM_WEXP >= 2 and not bhs and not use_perrow and not has_dve_exp and not has_bf16_psum:
        _flash_constmax_wexp(
            out_acc_h, sum_acc_h, qT_all_h, KT_res_h, V_aug_h, num_sq_tiles, sq_sizes,
            d_head, S_full, is_first, kv_dtype, softmax_max, _CM_WEXP, sbm)
        sbm.close_scope()
        return

    sc_ps = [nl.ndarray((SKV_TILE, 512), dtype=scores_dtype, buffer=nl.psum),
             nl.ndarray((SKV_TILE, 512), dtype=scores_dtype, buffer=nl.psum)]
    # `shifted` (per-row path only) is SBUF, so a PSUM->SBUF evict COULD downcast it to bf16 even though
    # gen3 PSUM must stay fp32 -- but a bf16 `shifted` does not pay off, so it stays fp32.
    # (The static shift needs no `shifted`: the exp instruction applies it directly.)
    shifted = [sbm.alloc_stack((SKV_TILE, 512), dtype=nl.float32),
               sbm.alloc_stack((SKV_TILE, 512), dtype=nl.float32)]
    probs = [sbm.alloc_stack((SKV_TILE, 512), dtype=kv_dtype),
             sbm.alloc_stack((SKV_TILE, 512), dtype=kv_dtype)]
    # qT_all_h and c_row_all_h are contiguous (., Sq) per-head buffers, so a block of sq-tiles is a direct
    # column slice: there is no per-block tensor_copy gather, which would be among the most expensive
    # instructions of the kernel.
    # BHS: PV emits [d_head, blk_w] with V as the STATIONARY operand, so the moving dim becomes the
    # WHOLE block of sq-tiles (<=512) instead of dp1 = d_head+1 -> a wider PV matmul, and probs[] already holds
    # the block contiguously so it costs nothing extra. The softmax denominator CANNOT ride along as
    # V's extra column here (that column would land on the PARTITION axis, dp1=129 > the 128-partition
    # PSUM limit), so it is a separate rank-1 matmul against a [kv,1] ones vector -> [1, blk_w].
    pv_blk = nl.ndarray((d_head, 512), dtype=nl.float32, buffer=nl.psum) if bhs else None
    sum_blk = nl.ndarray((1, 512), dtype=nl.float32, buffer=nl.psum) if bhs else None

    for bl in range(num_blocks):
        t0 = bl * _BLK
        t1 = min(t0 + _BLK, num_sq_tiles)
        # This block's tiles are already contiguous in qT_all_h / c_row_all_h -- just compute the
        # column window. No gather.
        blk_c0 = t0 * SQ_TILE
        blk_w = 0
        for t in range(t0, t1):
            blk_w += sq_sizes[t]
        pv_ps = []
        for t in range(t0, t1):
            pv_ps.append(nl.ndarray((sq_sizes[t], dp1), dtype=nl.float32, buffer=nl.psum))

        if num_kv_tiles > 0:
            _kv0 = min(SKV_TILE, S_full)
            nisa.nc_matmul(sc_ps[0][:_kv0, :blk_w], KT_res_h[:d_head, 0:_kv0], qT_all_h[:d_head, blk_c0:blk_c0+blk_w],
                           accumulate=False)
        for kt in range(num_kv_tiles):
            kv_sz = min(SKV_TILE, S_full - kt * SKV_TILE)
            if kt + 1 < num_kv_tiles:
                _n0 = (kt + 1) * SKV_TILE
                _nsz = min(SKV_TILE, S_full - _n0)
                nisa.nc_matmul(sc_ps[(kt + 1) % 2][:_nsz, :blk_w], KT_res_h[:d_head, _n0:_n0+_nsz],
                               qT_all_h[:d_head, blk_c0:blk_c0+blk_w], accumulate=False)
            if use_perrow:
                nisa.tensor_tensor(dst=shifted[kt % 2][:kv_sz, :blk_w], data1=sc_ps[kt % 2][:kv_sz, :blk_w],
                                   data2=c_row_all_h[:kv_sz, blk_c0:blk_c0+blk_w], op=nl.subtract)
                if has_dve_exp:
                    nisa.exponential(dst=probs[kt % 2][:kv_sz, :blk_w], src=shifted[kt % 2][:kv_sz, :blk_w], max_value=0.0)
                else:
                    nisa.activation(dst=probs[kt % 2][:kv_sz, :blk_w], data=shifted[kt % 2][:kv_sz, :blk_w],
                                    op=nl.exp, scale=1.0, bias=0.0)
            else:
                if has_dve_exp:
                    nisa.exponential(dst=probs[kt % 2][:kv_sz, :blk_w], src=sc_ps[kt % 2][:kv_sz, :blk_w],
                                     max_value=float(softmax_max))
                else:
                    nisa.activation(dst=probs[kt % 2][:kv_sz, :blk_w], data=sc_ps[kt % 2][:kv_sz, :blk_w],
                                    op=nl.exp, scale=1.0, bias=float(-softmax_max))
            if bhs:
                # ONE PV matmul for the whole block: stationary = V (shared by every sq-tile of this
                # head), moving = the block's probs. V occupies the first d_head columns of each dp1
                # group in V_aug_h; the trailing ones column is simply not read here.
                nisa.nc_matmul(pv_blk[:d_head, :blk_w], V_aug_h[:kv_sz, kt*dp1:kt*dp1+d_head],
                               probs[kt % 2][:kv_sz, :blk_w], accumulate=(kt != 0))
                # Denominator: sum over kv of probs -> [1, blk_w] (per-token on the FREE axis).
                nisa.nc_matmul(sum_blk[0:1, :blk_w], ones_kv[:kv_sz, 0:1],
                               probs[kt % 2][:kv_sz, :blk_w], accumulate=(kt != 0))
            else:
                _off = 0
                for t in range(t0, t1):
                    _j = t - t0
                    _sz = sq_sizes[t]
                    nisa.nc_matmul(pv_ps[_j][:_sz, :dp1], probs[kt % 2][:kv_sz, _off:_off+_sz],
                                   V_aug_h[:kv_sz, kt*dp1:kt*dp1+dp1], accumulate=(kt != 0))
                    _off += _sz
        _off = 0
        for t in range(t0, t1):
            _j = t - t0
            _sz = sq_sizes[t]
            if bhs:
                # Split the block's [d_head, blk_w] / [1, blk_w] results back per sq-tile.
                if is_first:
                    nisa.tensor_copy(out_acc_h[t][:d_head, :_sz], pv_blk[:d_head, _off:_off+_sz])
                    nisa.tensor_copy(sum_acc_h[t][0:1, :_sz], sum_blk[0:1, _off:_off+_sz])
                else:
                    nisa.tensor_tensor(out_acc_h[t][:d_head, :_sz], out_acc_h[t][:d_head, :_sz],
                                       pv_blk[:d_head, _off:_off+_sz], op=nl.add)
                    nisa.tensor_tensor(sum_acc_h[t][0:1, :_sz], sum_acc_h[t][0:1, :_sz],
                                       sum_blk[0:1, _off:_off+_sz], op=nl.add)
                _off += _sz
                continue
            if is_first:
                nisa.tensor_copy(out_acc_h[t][:_sz, :d_head], pv_ps[_j][:_sz, :d_head])
                nisa.tensor_copy(sum_acc_h[t][:_sz, :1], pv_ps[_j][:_sz, d_head:dp1])
            else:
                nisa.tensor_tensor(out_acc_h[t][:_sz, :d_head], out_acc_h[t][:_sz, :d_head], pv_ps[_j][:_sz, :d_head], op=nl.add)
                nisa.tensor_tensor(sum_acc_h[t][:_sz, :1], sum_acc_h[t][:_sz, :1], pv_ps[_j][:_sz, d_head:dp1], op=nl.add)
    sbm.close_scope()
@nki.jit
def attention_ltx2(
    hidden: nl.ndarray,     # [B, Sq, D_model]  Sq = S//sp_size (SP: this rank's query shard; sp_size==1 => Sq==S)
    w_qkv: nl.ndarray,      # [D_model, 3*inner + qkv_gate_cols]  fused Q|K|V (+ gate logits), per-rank column-parallel
    q_gamma: nl.ndarray,    # [1, inner]
    k_gamma: nl.ndarray,    # [1, inner]
    cos_cache: nl.ndarray,  # [num_heads, Sq, d_head//2]  (per-head split-RoPE cache, sliced to the query shard)
    sin_cache: nl.ndarray,  # [num_heads, Sq, d_head//2]
    w_o: nl.ndarray,        # [inner, D_model]; shape-checked only (the caller runs the output projection)
    num_heads: int,
    d_head: int,
    eps: float = 1e-6,
    scale: Optional[float] = None,
    qkv_bias: Optional[nl.ndarray] = None,  # [1, 3*inner + qkv_gate_cols] fused Q|K|V (+ gate) bias (per-rank)
    input_norm_weights: Optional[nl.ndarray] = None,  # [1, D_model] = (1+AdaLN scale); fuses AdaLN modulate into qkv()'s RMS-norm (shift: input_norm_bias or folded into qkv_bias). None => hidden pre-modulated.
    qkv_fp8_static: bool = False,  # STATIC fp8 QKV projection (double_row)
    qkv_w_scale: Optional[nl.ndarray] = None,   # [1, 3] per-tensor or [1, G] per-512-group fp8 weight dequant scale
    qkv_in_scale: Optional[nl.ndarray] = None,  # [1, 1] per-tensor input quant scale
    input_norm_bias: Optional[nl.ndarray] = None,  # [1, D_model] = AdaLN shift, applied inside qkv()'s RMS-norm as rms_norm(x)*gamma+beta. Alternative to the caller folding shift @ w_qkv into qkv_bias (which costs a [1,D_model]x[D_model,3*inner] GEMV per layer).
    bhs_out: bool = False,  # True -> return [B, num_heads, d_head, Sq] (head-first, BNdS)
                            # instead of seq-major [B, Sq, inner]. For an o_proj that reads BNdS,
                            # it removes the caller's [S,inner]->[1,H,D,S] permute (a per-layer PE
                            # transpose of the whole [Sq, inner] activation). This copy of
                            # output_projection_cte has no BNdS path. Every PV site emits
                            # [d_head, Sq] directly under bhs_out, with V as the stationary operand.
    w_o_bias: Optional[nl.ndarray] = None,  # [1, D_model] o-proj bias; loaded but not applied (the caller adds it)
    q_gate_weight: Optional[nl.ndarray] = None,  # [D_model, num_heads] COMPACT gated-attention weight (one column per head); opts the gate projection into the kernel
    q_gate_bias: Optional[nl.ndarray] = None,    # [1, num_heads] compact gate bias
    adaln_beta: Optional[nl.ndarray] = None,     # [1, D_model] AdaLN shift, UNFOLDED; required by the gate projection (the shift folded into qkv_bias is not recoverable here)
    qkv_gate_cols: int = 0,  # >0: w_qkv/qkv_bias carry this many TRAILING gate-logit columns (compact gate, zero-padded), so the gate comes out of the QKV projection itself
    qkv_gate_skip: bool = False,  # with qkv_gate_cols: project the columns but do NOT apply the gate (the caller gates, e.g. after an STG blend)
    tp_size: int = 1,
    replica_group: Optional[ReplicaGroup] = None,
    sp_size: int = 1,                                 # SP degree; 1 => sequence-parallel disabled
    sp_replica_group: Optional[ReplicaGroup] = None,  # SP group for the K/V ring or all-gather (required when sp_size > 1); distinct from replica_group
) -> nl.ndarray:
    """LTX-2 self-attention sublayer for a single TP rank, composed on the library qkv() kernel.

    Pipeline: QKV projection + per-rank partial sum(Q^2)/sum(K^2) via qkv() (qkv_cte path, stat computed
    while the tile is SBUF-resident) -> one coalesced TP all_reduce of the partials -> all-head RMS
    QK-norm -> split RoPE -> flash SDPA. The caller runs the output projection (+ all_reduce, +bias).

    Dimensions: B == 1, inner = num_heads*d_head, inner_full = inner*tp_size (RMS-norm mean over ranks).

    Constraints:
        - Self-attention only; non-causal; bf16 I/O, fp32 compute.
        - d_head <= 128 and even (split RoPE).
        - qkv() always takes its qkv_cte path here: output_hbm and the squared-sum outputs are qkv_cte-only.
        - tp_size > 1 requires replica_group (the Q/K sum-of-squares all_reduce runs over it).

    AdaLN input modulation. ``input_norm_weights`` = (1 + scale) rides qkv()'s fused RMS-norm. The
    shift can reach the projection two ways, algebraically identical since the projection is affine:

        (rms_norm(x)*g + s) @ W + b  ==  (rms_norm(x)*g) @ W + (b + s @ W)

    Passing it as ``input_norm_bias`` takes the LEFT form -- qkv_cte applies beta on the same
    ``tensor_scalar`` that applies gamma, so it is free. Folding ``s @ W`` into ``qkv_bias`` at the
    caller takes the RIGHT form, which costs a [1, D_model] x [D_model, 3*inner] matmul per layer;
    that matmul has M == 1, so the PE array loads a full 128x128 weight tile per 1x128 output row and
    gets no weight reuse. Prefer ``input_norm_bias``. Pass only one of the two (both => double-counted
    shift).

    Gated attention (``q_gate_weight``/``q_gate_bias``/``adaln_beta``) moves the gate PROJECTION in
    here. The caller's gate is ``2*sigmoid(x_mod @ Wg + b)`` where ``x_mod`` is the AdaLN-modulated
    hidden, so while the gate lives outside, the caller must materialize ``x_mod`` for it -- and the
    AdaLN fold above then DUPLICATES the modulate rather than removing it. With both in here,
    ``hidden`` is the raw activation and the modulated tensor is never materialized anywhere.

    Weight layout is COMPACT [D_model, num_heads] -- one column per head. A caller that holds the gate
    expanded to [D_model, inner] (each head's column repeated ``d_head`` times, which makes the torch
    matmul ``d_head``x wider than the information it carries) passes a ``[:, ::d_head]`` view (or the
    pre-expansion parameter) instead.

    Why this does not need the modulated hidden. With ``g = 1 + scale`` (``input_norm_weights``),
    ``s = shift`` (``adaln_beta``) and ``r`` the per-token RMS reciprocal:

        x_mod @ Wg + b = ((x * r) * g + s) @ Wg + b = r * (x @ (g[:, None] * Wg)) + (s @ Wg + b)

    so gamma folds into the WEIGHT (a per-partition scale on a [D_model, num_heads] tile, done once
    per invocation), beta folds into the BIAS (a [1, num_heads] row, one small matmul), and only the
    per-token ``r`` is applied per token. No [Sq, D_model] modulated tensor and no partition
    broadcast of gamma (which on this hardware is DMA-only). ``r`` is recomputed here from the raw
    hidden rather than read out of ``qkv_cte`` (which does not expose it): one [tile, D_model]
    square-and-reduce, the same op the fused norm runs internally. ``adaln_beta`` must be the RAW
    shift -- the caller folds ``shift @ w_qkv`` into ``qkv_bias``, which is not invertible here.

    Returns out_hbm [B, Sq, inner] (pre-o-proj attention), or [B, num_heads, d_head, Sq] under bhs_out.
    """
    # SP: hidden is this rank's QUERY shard of length Sq; full KV sequence is S = Sq*sp_size.
    # sp_size == 1 => Sq == S and every SP branch is skipped.
    B, Sq, D_model = hidden.shape
    use_sp = sp_size > 1
    S = Sq * sp_size                    # full sequence length (KV span, and query span at sp_size==1)
    inner = num_heads * d_head
    inner_full = inner * tp_size
    fused = 3 * inner
    # Gate-in-QKV: the trailing qkv_gate_cols of the projection are the per-head gate logits
    # (the first num_heads of them; the rest are zero padding to a full 128-column tile).
    gate_in_qkv = qkv_gate_cols > 0 and not qkv_gate_skip
    qkv_width = fused + qkv_gate_cols
    if scale == None:
        scale = 1.0 / (d_head ** 0.5)
    fp32 = nl.float32
    out_dtype = hidden.dtype
    use_tp = tp_size > 1
    # RING is SP-only.
    use_ring = use_sp and (_SP_RING or _SP_RING_CONSTMAX)
    use_constmax = use_ring and _SP_RING_CONSTMAX
    _cm_need_crow = use_constmax and _CM_PERROW
    _hop_after = _hop_after_on(Sq, use_ring)
    _hop_after0 = _SP_HOP_AFTER0 and _hop_after
    # In-kernel gated attention: project the gate here from the RAW hidden (see the docstring).
    _proj_gate = q_gate_weight is not None   # gate projected separately from the raw hidden
    use_gate = _proj_gate or gate_in_qkv

    # ---- input validation ----
    kernel_assert(B >= 1, f"[LTX2 Attention] B must be >= 1, got B = {B}.")
    kernel_assert(
        d_head <= P_TILE,
        f"[LTX2 Attention] d_head must be <= {P_TILE} (single partition tile for SDPA), got {d_head}.",
    )
    kernel_assert(d_head % 2 == 0, f"[LTX2 Attention] d_head must be even for split RoPE, got {d_head}.")
    # bhs_out is implemented at every PV site it reaches: _flash_pv (the non-ring path and the
    # non-const-max ring steps) and the const-max ring PV (_flash_constmax_step_wide; its LTX2_CM_WEXP
    # body has no bhs_out branch and is skipped under bhs_out). The const-max PV uses V as the
    # stationary operand, so its moving dim is the whole <=512-wide block of sq-tiles, and the softmax
    # denominator is a separate [kv,1]-ones matmul: V's fused +1 column would put dp1 = d_head+1 on the
    # PARTITION axis, which is over the 128-partition PSUM limit at d_head = 128.
    # A PV site without a bhs_out branch writes a seq-major tile into the [d_head, Sq] accumulator: the
    # output is then wrong (for example all zeros) while the run time looks normal, so validate any
    # bhs_out change on the output values, never on the run time alone. bhs_out also requires B == 1.
    kernel_assert(
        not use_tp or replica_group != None,
        "[LTX2 Attention] replica_group must be provided when tp_size > 1.",
    )
    kernel_assert(
        not use_sp or sp_replica_group != None,
        "[LTX2 Attention] sp_replica_group must be provided when sp_size > 1.",
    )
    kernel_assert(
        Sq * sp_size == S,
        f"[LTX2 Attention] query shard Sq={Sq} * sp_size={sp_size} must equal full S={S}.",
    )
    kernel_assert(
        w_qkv.shape == (D_model, qkv_width),
        f"[LTX2 Attention] w_qkv must have shape [D_model, 3*inner + qkv_gate_cols] = {(D_model, qkv_width)}, got {w_qkv.shape}.",
    )
    kernel_assert(
        w_o.shape == (inner, D_model),
        f"[LTX2 Attention] w_o must have shape [inner, D_model] = {(inner, D_model)}, got {w_o.shape}.",
    )
    kernel_assert(
        q_gamma.shape == (1, inner) and k_gamma.shape == (1, inner),
        f"[LTX2 Attention] q_gamma/k_gamma must have shape [1, inner] = {(1, inner)}, "
        f"got {q_gamma.shape} and {k_gamma.shape}.",
    )
    kernel_assert(
        cos_cache.shape == (num_heads, Sq, d_head // 2) and sin_cache.shape == (num_heads, Sq, d_head // 2),
        f"[LTX2 Attention] cos_cache/sin_cache must have shape [num_heads, Sq, d_head//2] = "
        f"{(num_heads, Sq, d_head // 2)} (Sq = query shard length), got {cos_cache.shape} and {sin_cache.shape}.",
    )
    kernel_assert(
        qkv_bias == None or qkv_bias.shape == (1, qkv_width),
        f"[LTX2 Attention] qkv_bias must have shape [1, 3*inner + qkv_gate_cols] = {(1, qkv_width)}, got "
        f"{qkv_bias.shape if qkv_bias != None else None}.",
    )
    kernel_assert(
        w_o_bias == None or w_o_bias.shape == (1, D_model),
        f"[LTX2 Attention] w_o_bias must have shape [1, D_model] = {(1, D_model)}, got "
        f"{w_o_bias.shape if w_o_bias != None else None}.",
    )
    # Gate projection: COMPACT [D_model, num_heads] weight (one column per head), not the
    # d_head-expanded [D_model, inner] form -- see the docstring.
    kernel_assert(
        not _proj_gate or q_gate_weight.shape == (D_model, num_heads),
        f"[LTX2 Attention] q_gate_weight must have COMPACT shape [D_model, num_heads] = "
        f"{(D_model, num_heads)} (one column per head), got "
        f"{q_gate_weight.shape if _proj_gate else None}.",
    )
    kernel_assert(
        q_gate_bias == None or (_proj_gate and q_gate_bias.shape == (1, num_heads)),
        f"[LTX2 Attention] q_gate_bias requires q_gate_weight and must have shape [1, num_heads] = "
        f"{(1, num_heads)}, got {q_gate_bias.shape if q_gate_bias != None else None}.",
    )
    kernel_assert(
        adaln_beta == None or (_proj_gate and adaln_beta.shape == (1, D_model)),
        f"[LTX2 Attention] adaln_beta requires q_gate_weight and must have shape [1, D_model] = "
        f"{(1, D_model)}, got {adaln_beta.shape if adaln_beta != None else None}.",
    )
    # Gate-in-QKV reads the logits straight off qkv_out, so they must already carry the modulated
    # input and the gate bias: that is the fused-AdaLN projection with qkv_cte adding the bias
    # (the SP+TP path). The separate projection must not also run.
    kernel_assert(
        not gate_in_qkv or (not _proj_gate and qkv_gate_cols >= num_heads and qkv_gate_cols % P_TILE == 0
                            and input_norm_weights is not None and qkv_bias is not None
                            and sp_size > 1 and tp_size > 1),
        f"[LTX2 Attention] qkv_gate_cols={qkv_gate_cols} requires no q_gate_weight, a multiple of "
        f"{P_TILE} >= num_heads={num_heads}, fused AdaLN (input_norm_weights), qkv_bias, and SP+TP.",
    )
    # input_norm_bias rides the fused RMS_NORM, so it requires the gamma that turns that norm on.
    kernel_assert(
        input_norm_bias == None or (input_norm_weights != None and input_norm_bias.shape == (1, D_model)),
        f"[LTX2 Attention] input_norm_bias requires input_norm_weights and must have shape "
        f"[1, D_model] = {(1, D_model)}, got "
        f"{input_norm_bias.shape if input_norm_bias != None else None}.",
    )
    # The gate contracts over the model dim in P_TILE chunks; a ragged tail would need a masked
    # matmul for no benefit (the LTX-2 D_model values are multiples of 128).
    kernel_assert(
        not use_gate or D_model % P_TILE == 0,
        f"[LTX2 Attention] in-kernel gate requires D_model % {P_TILE} == 0, got D_model = {D_model}.",
    )
    # bhs_out keeps the batch dim (out is [B, num_heads, d_head, Sq]) but is single-batch only --
    # same constraint audio_cross_attention_ltx2's head_first_out carries.
    kernel_assert(
        not bhs_out or B == 1,
        f"[LTX2 Attention] bhs_out requires B == 1, got B = {B}.",
    )
    # bhs_out emits [B, num_heads, d_head, Sq] where num_heads is THIS RANK's head count (the same
    # count the seq-major path covers with its `inner`-wide rows: inner == num_heads * d_head, and
    # each LNC core fills its own head slice). A caller must therefore reshape to (num_heads,
    # d_head, Sq) -- NOT to a further-divided per-core count, which mis-sizes the planes and walks
    # off the Sq axis.
    # Pre-o-proj attention output: BSH [B, Sq, inner], or head-first [B, num_heads, d_head, Sq]
    # under bhs_out (the BNdS layout -- see the bhs_out param).
    if bhs_out:
        # LEADING AXIS = B, mirroring the BSH output and every other shared_hbm tensor here.
        # A 3-D (num_heads, d_head, Sq) output, whose leading axis was NOT B, was written correctly
        # by both cores, yet the graph read all zeros. Under the 2-core SPMD launch the outermost
        # axis of the output is the one that interacts with the program grid, so keep it B=1 and
        # put the heads INSIDE.
        # This is also exactly the BNdS [1, H, D, S] layout, so an o_proj that reads BNdS needs no
        # permute. This copy of output_projection_cte has no BNdS path.
        out_hbm = nl.ndarray((B, num_heads, d_head, Sq), dtype=out_dtype, buffer=nl.shared_hbm)
    else:
        out_hbm = nl.ndarray((B, Sq, inner), dtype=out_dtype, buffer=nl.shared_hbm)
    inv_inner_full = 1.0 / inner_full

    # Single SBUF manager for the whole kernel: per-stage/per-tile scopes free their working sets so the
    # live SBUF set stays bounded (a flat allocation spilled).
    sbm = create_auto_alloc_manager(logger=get_logger("ltx2-attn"))
    sbm.open_scope(name="ltx2-attn")

    # gamma (and the unused w_o_bias) resident for the whole kernel (top scope)
    qg_sb = sbm.alloc_stack((P_TILE, inner), dtype=fp32)
    kg_sb = sbm.alloc_stack((P_TILE, inner), dtype=fp32)
    nisa.dma_copy(dst=qg_sb[0:1, :inner], src=q_gamma)
    nisa.dma_copy(dst=kg_sb[0:1, :inner], src=k_gamma)
    # Broadcast gamma [1, inner] -> [P_TILE, inner]: tensor_tensor needs matching partition counts.
    stream_shuffle_broadcast(qg_sb[0:1, :inner], qg_sb)
    stream_shuffle_broadcast(kg_sb[0:1, :inner], kg_sb)
    # Hoisted RMS-norm eps bias [P_TILE, 1], reused by every _apply_rms_norm_tiled call (SP sets it again).
    eps_bias_sb = sbm.alloc_stack((P_TILE, 1), dtype=fp32)
    nisa.memset(eps_bias_sb[:P_TILE, :1], value=eps)
    wob_sb = None
    if w_o_bias != None:
        wob_sb = sbm.alloc_stack((1, D_model), dtype=fp32)
        nisa.dma_copy(dst=wob_sb, src=w_o_bias, dge_mode=_DGE)

    # ---- in-kernel gate projection: once-per-invocation weight/bias prep ----
    # Wg' = gamma[:, None] * Wg  and  b' = beta @ Wg + b, so the per-token AdaLN modulate never has to
    # be materialized (see the docstring's algebra). Both are tiny: Wg' is [D_model, num_heads] and
    # b' is [1, num_heads].
    wg_sb = None
    gb_bc_sb = None
    n_gchunks = 0
    _gate_fold_adaln = _proj_gate and (input_norm_weights is not None)
    if _proj_gate:
        n_gchunks = D_model // P_TILE
        # [P_TILE, n_chunks, num_heads]: model dim on the partition axis, chunk-major, so the matmul
        # reads wg_sb[:, c, :] directly against the transposed hidden chunk.
        wg_sb = sbm.alloc_stack((P_TILE, n_gchunks, num_heads), dtype=out_dtype)
        for c in range(n_gchunks):
            nisa.dma_copy(dst=wg_sb[:P_TILE, c, :num_heads],
                          src=q_gate_weight[c * P_TILE:(c + 1) * P_TILE, 0:num_heads], dge_mode=_DGE)
        # Effective bias row b' = beta @ Wg + b, broadcast across partitions once. This MUST be
        # computed BEFORE the gamma scale below: in x_mod @ Wg = r * (x @ (gamma*Wg)) + beta @ Wg the
        # beta term contracts against the RAW weight -- the shift is added after the gamma multiply, so
        # taking beta @ Wg from the scaled weight would multiply the shift by gamma as well.
        gb_bc_sb = sbm.alloc_stack((P_TILE, num_heads), dtype=fp32)
        if _gate_fold_adaln and adaln_beta is not None:
            # beta @ Wg contracts over the model dim: beta as a [P_TILE, 1] column per chunk is the
            # stationary operand, Wg the moving one -> a [1, num_heads] PSUM row. dtype must MATCH
            # wg_sb: nc_matmul rejects a mixed fp32/bf16 operand pair, and the weight it contracts
            # against is already out_dtype, so nothing is lost by casting here.
            bcol = sbm.alloc_stack((P_TILE, n_gchunks), dtype=out_dtype)
            brow_f32 = sbm.alloc_stack((1, D_model), dtype=fp32)
            brow = sbm.alloc_stack((1, D_model), dtype=out_dtype)
            nisa.dma_copy(dst=brow_f32[0:1, :D_model], src=adaln_beta)
            nisa.tensor_copy(brow[0:1, :D_model], brow_f32[0:1, :D_model])
            _row_to_column(bcol, brow, n_gchunks)
            bps = nl.ndarray((1, num_heads), dtype=fp32, buffer=nl.psum)
            for c in range(n_gchunks):
                nisa.nc_matmul(bps[0:1, :num_heads], bcol[:P_TILE, c:c + 1],
                               wg_sb[:P_TILE, c, :num_heads], accumulate=(c != 0))
            nisa.tensor_copy(gb_bc_sb[0:1, :num_heads], bps[0:1, :num_heads])
            if q_gate_bias is not None:
                gbr = sbm.alloc_stack((1, num_heads), dtype=fp32)
                nisa.dma_copy(dst=gbr[0:1, :num_heads], src=q_gate_bias)
                nisa.tensor_tensor(gb_bc_sb[0:1, :num_heads], gb_bc_sb[0:1, :num_heads],
                                   gbr[0:1, :num_heads], op=nl.add)
        elif q_gate_bias is not None:
            nisa.dma_copy(dst=gb_bc_sb[0:1, :num_heads], src=q_gate_bias)
        else:
            nisa.memset(gb_bc_sb[0:1, :num_heads], value=0.0)
        stream_shuffle_broadcast(gb_bc_sb[0:1, :num_heads], gb_bc_sb)

        if _gate_fold_adaln:
            # Wg' = gamma * Wg, gamma as a COLUMN per chunk (model dim on partitions) so it is a
            # per-partition scale. Applied AFTER b' above, which needs the unscaled weight.
            gcol = sbm.alloc_stack((P_TILE, n_gchunks), dtype=fp32)
            grow = sbm.alloc_stack((1, D_model), dtype=fp32)
            nisa.dma_copy(dst=grow[0:1, :D_model], src=input_norm_weights)
            _row_to_column(gcol, grow, n_gchunks)
            for c in range(n_gchunks):
                nisa.tensor_scalar(dst=wg_sb[:P_TILE, c, :num_heads], data=wg_sb[:P_TILE, c, :num_heads],
                                   op0=nl.multiply, operand0=gcol[:P_TILE, c:c + 1])

    # ===== Stage 1: QKV projection via qkv() =====
    # tp_size==1: the per-rank sum(Q^2)/sum(K^2) is the global sum, folded into the RMS-norm pass.
    # tp_size>1: per-rank partials (from qkv(), or from the pass below under _do_sqsum) are all_reduce'd
    # over the TP group. Under SP the projection runs on the Sq query tokens only.
    # qkv_out is FP32, not out_dtype: the bias must be added to x@W in full precision (rounding x@W to bf16
    # before the add would lose much of a ~0.05 bias). Q/K are cast to bf16 once, in the norm+RoPE prep.
    qkv_out = nl.ndarray((B, Sq, qkv_width), dtype=fp32, buffer=nl.shared_hbm, name="ltx2_qkv_out")
    q_sqsum_hbm = None
    k_sqsum_hbm = None
    qk_sqsum_src = None
    # Squared-sum ownership: on the SP+TP _do_sqsum path the manual pass below recomputes the sums from
    # the biased tile into the packed all_reduce source, so qkv()'s own sums would be dead work (only ask
    # for them on the other paths). Each named tensor is allocated only where it is written+read.
    # _cte_bias: qkv_cte owns the bias (on its PSUM->SBUF eviction) and emits the sqsum on that biased+
    # normed tile -- exactly what QK-norm must sum over.
    _fused_adaln = input_norm_weights is not None
    _cte_bias = use_sp and use_tp and not _SP_NORECOMPUTE and qkv_bias is not None
    _do_sqsum = use_tp and use_sp and not _SP_NORECOMPUTE and not _cte_bias
    if use_tp:
        # ONE packed [B,Sq,2] tensor (Q col 0, K col 1) so a SINGLE all_reduce covers both sums (two
        # tensors would force one latency-bound collective each). qkv() emits into q/k_sqsum_hbm when the
        # manual recompute is off; otherwise the manual pass writes qk_sqsum_src. Each on its own path.
        if not _do_sqsum:
            qk_sqsum_hbm = nl.ndarray((B, Sq, 2), dtype=fp32, buffer=nl.shared_hbm, name="ltx2_qk_sqsum")
            q_sqsum_hbm = qk_sqsum_hbm
            k_sqsum_hbm = qk_sqsum_hbm
        if _do_sqsum:
            qk_sqsum_src = nl.ndarray((B, Sq, 2), dtype=fp32, buffer=nl.shared_hbm, name="ltx2_qk_sqsum_src")
    _qkv_q_sqsum_out = q_sqsum_hbm if not _do_sqsum else None
    _qkv_k_sqsum_out = k_sqsum_hbm if not _do_sqsum else None

    # ---- qkv() projection + optional separate bias/sqsum pass ----
    # AdaLN fusion (input_norm_weights given): qkv() projects rms_norm(x)*gamma(+beta); else NO_NORM.
    # qkv() adds qkv_bias only on the _cte_bias path (SP+TP); otherwise the pass below adds it.
    _qkv_bias_arg = qkv_bias if _cte_bias else None
    _qkv_norm_type = NormType.RMS_NORM if _fused_adaln else NormType.NO_NORM
    _qkv_gamma_arg = input_norm_weights if _fused_adaln else None
    # AdaLN shift inside the fused RMS_NORM: qkv_cte applies beta on the SAME tensor_scalar that applies
    # gamma (op1=nl.add), so the affine form rms_norm(x)*gamma+beta costs no extra instruction. The
    # alternative -- the caller folding shift @ w_qkv into qkv_bias -- is algebraically equivalent but
    # spends a [1, D_model] x [D_model, 3*inner] matmul per layer, and an M=1 matmul gets no weight reuse
    # from the PE array (one 128x128 weight tile loaded per 1x128 output row).
    _qkv_beta_arg = input_norm_bias if _fused_adaln else None
    sbm.open_scope(name="qkv")  # free qkv()'s SBUF working set before the downstream stages
    qkv(
        input=hidden,
        fused_qkv_weights=w_qkv,
        output_layout=QKVOutputLayout.BSD,
        bias=_qkv_bias_arg,                 # _cte_bias: qkv_bias; else None (manual add below)
        fused_norm_type=_qkv_norm_type,     # fused: RMS_NORM (AdaLN modulate); else NO_NORM
        gamma_norm_weights=_qkv_gamma_arg,  # fused: (1+scale); else None
        layer_norm_bias=_qkv_beta_arg,      # fused: AdaLN shift, applied as rms_norm(x)*gamma+beta; else None
        norm_eps=eps,
        d_head=d_head,
        num_q_heads=num_heads,
        num_kv_heads=num_heads,
        output_hbm=qkv_out,
        sbm=sbm,
        use_auto_allocation=True,
        q_squared_sum_out=_qkv_q_sqsum_out,   # TP: per-rank partials; None at tp_size==1 or under _do_sqsum
        k_squared_sum_out=_qkv_k_sqsum_out,
        q_squared_sum_col=0,                  # both sums in the ONE packed [B,Sq,2] tensor -> one all_reduce
        k_squared_sum_col=1,
        extra_output_cols=qkv_gate_cols,      # gate-in-QKV: trailing gate-logit columns
        fp32_output_tile=(_cte_bias and not qkv_fp8_static),  # STATIC keeps a bf16 tile; the store widens it
        # qkv_cte's own final core_barrier(qkv_out) is redundant with the core-layout fix below, but
        # only safe to skip on the _cte_bias path (nothing reads qkv_out between the two barriers).
        skip_output_core_barrier=_cte_bias,
        **({"quantization_type": QuantizationType.STATIC, "qkv_w_scale": qkv_w_scale,
            "qkv_in_scale": qkv_in_scale} if qkv_fp8_static else {}),
    )
    sbm.close_scope()
    # Fused bias-add + sqsum-recompute in ONE pass over qkv_out: load each Sq tile once, add bias, compute
    # Q and K partial sum-of-squares from the biased tile in SBUF (no re-read), write both back in fp32.
    # Bias is added BEFORE the sqsum so it is on the biased Q/K (matches torch q=x@W+bias then norm).
    # The bias add is off under _cte_bias (qkv() already added the bias -> a manual add would double it).
    _do_bias = (qkv_bias is not None) and not _cte_bias
    if _do_bias or _do_sqsum:
        _bias_bcast = None
        if _do_bias:
            # Broadcast bias [1, fused] to [P_TILE, fused] once, then add per tile.
            _bias_bcast = sbm.alloc_stack((P_TILE, fused), dtype=fp32)
            nisa.dma_copy(dst=_bias_bcast[0:1, :fused], src=qkv_bias)
            stream_shuffle_broadcast(_bias_bcast[0:1, :fused], _bias_bcast)
        for _bt in range(div_ceil(Sq, SQ_TILE)):
            _b0 = _bt * SQ_TILE
            _bs = min(SQ_TILE, Sq - _b0)
            sbm.open_scope(name="qkv-bias-sqsum")
            _tile = sbm.alloc_stack((_bs, fused), dtype=fp32)
            nisa.dma_copy(dst=_tile[:_bs, :fused], src=qkv_out[0, _b0:_b0+_bs, :fused], dge_mode=_DGE)
            if _do_bias:
                for _fo in range(0, fused, F_TILE):
                    _fs = min(F_TILE, fused - _fo)
                    nisa.tensor_tensor(_tile[:_bs, _fo:_fo+_fs], _tile[:_bs, _fo:_fo+_fs],
                                       _bias_bcast[:_bs, _fo:_fo+_fs], op=nl.add)
            # Persist the modified tile: downstream Q/K/V loads re-read qkv_out.
            if _do_bias:
                nisa.dma_copy(dst=qkv_out[0, _b0:_b0+_bs, :fused], src=_tile[:_bs, :fused])
            if _do_sqsum:
                # Partial sum(Q^2)/sum(K^2) from the BIASED tile in SBUF (no re-read); Q = cols [0:inner],
                # K = cols [inner:2*inner]. Written to col0/col1 of the packed all_reduce source directly.
                _qs = sbm.alloc_stack((_bs, 1), dtype=fp32)
                _local_sqsum_tiled(_qs, _tile[:_bs, 0:inner], _bs, inner)
                nisa.dma_copy(dst=qk_sqsum_src[0, _b0:_b0+_bs, 0:1], src=_qs[:_bs, :1])
                _local_sqsum_tiled(_qs, _tile[:_bs, inner:2*inner], _bs, inner)
                nisa.dma_copy(dst=qk_sqsum_src[0, _b0:_b0+_bs, 1:2], src=_qs[:_bs, :1])
            sbm.close_scope()
    qkv_out_3d = qkv_out      # [B, Sq, qkv_width]  (Sq == S at sp_size==1)

    # SP core-layout fix: qkv() seq-shards its outputs with its own internal core_barrier, but under the
    # SP core-group layout the compiler's per-core "first definition" tracking loses the sqsum tensors.
    # One core_barrier over both LNC cores re-establishes the shared-tensor definition before the
    # head-sharded consumers read them. LNC2 only.
    if use_tp and nl.num_programs(0) == 2:
        nisa.core_barrier(qkv_out, (0, 1))
        if _do_sqsum:
            nisa.core_barrier(qk_sqsum_src, (0, 1))
        else:
            # q_sqsum_hbm and k_sqsum_hbm both alias the SAME packed [B,Sq,2] tensor
            # (qk_sqsum_hbm; see the not-_do_sqsum branch above), so one core_barrier fences
            # both columns -- a second barrier on the same tensor is a redundant PSEUDO_CORE_BARRIER.
            nisa.core_barrier(q_sqsum_hbm, (0, 1))

    # ===== Stage 2: TP all_reduce of the partial Q/K sum-of-squares =====
    # One coalesced all_reduce(add) over the packed [B, Sq, 2] source -> col 0 = global sum(Q^2), col 1 =
    # sum(K^2). Both producers write that layout directly (no repack). Collectives need dedicated named
    # shared_hbm tensors. The reduce is per-token over the TP group, orthogonal to the SP shard.
    qk_sqsum_reduced = None
    _q_red_t = None
    _k_red_t = None
    _q_red_c = 0
    _k_red_c = 1
    if use_tp:
        # Under _do_sqsum, the manual pass above writes the all_reduce source (qk_sqsum_src).
        # Otherwise, qkv() writes it (qk_sqsum_hbm).
        if _do_sqsum:
            _sqsum_reduce_src = qk_sqsum_src
        else:
            _sqsum_reduce_src = qk_sqsum_hbm
        qk_sqsum_reduced = nl.ndarray((B, Sq, 2), dtype=fp32, buffer=nl.shared_hbm, name="ltx2_qk_sqsum_dst")
        ncc.all_reduce(
            dsts=[qk_sqsum_reduced],
            srcs=[_sqsum_reduce_src],
            op=nl.add,
            replica_group=replica_group,
        )
        _q_red_t = qk_sqsum_reduced
        _k_red_t = qk_sqsum_reduced
        # SP core-layout fix: re-sync the all-reduced sqsum across both cores before the head-sharded
        # norm reads it; without this the SP graph reads stale data -> rsqrt(neg) -> NaN.
        if use_sp and nl.num_programs(0) == 2:
            nisa.core_barrier(qk_sqsum_reduced, (0, 1))

    # Query tiles cover the SHARD (Sq); KV tiles cover the FULL sequence (S).
    num_sq_tiles = div_ceil(Sq, SQ_TILE)   # query-shard tiles
    num_kv_tiles = div_ceil(S, SQ_TILE)    # full-KV tiles  (SKV_TILE == SQ_TILE == pmax)

    # ---- LNC head-sharding: split heads across SPMD cores (n_prgs); each core processes its slice. ----
    # Hoisted above SP Stage 2b and the K/V transfer so the SP Q-prep can run in the transfer's shadow.
    n_prgs = nl.num_programs(0)
    prg_id = nl.program_id(0)
    heads_per_core = num_heads // n_prgs
    core_h_start = prg_id * heads_per_core
    core_h_end = core_h_start + heads_per_core
    HEAD_CHUNK = 2  # cap heads/core per flash pass (>2 miscompiles under SP+AdaLN)

    # ===== In-kernel gate projection (per query-shard tile, this core's heads only) =====
    # Hoisted here so both the ring and the gather flash paths consume the same gate_res, and so the
    # projection sits BEFORE the SP K-prep/gather -- its Tensor+Vector work lands in the collective's
    # shadow. Only this core's heads are projected: the gate multiplies this core's output slice, so
    # the matmul is heads_per_core columns wide, not inner.
    gate_res = [None] * num_sq_tiles
    if gate_in_qkv:
        # The logits came out of the QKV projection (after the qkv_out core_barrier above, so either
        # core may read any row): load this core's heads per query tile and take 2*sigmoid.
        for _gt in range(num_sq_tiles):
            _g0 = _gt * SQ_TILE
            _gs = min(SQ_TILE, Sq - _g0)
            gate_res[_gt] = sbm.alloc_stack((_gs, heads_per_core), dtype=fp32)
            nisa.dma_copy(dst=gate_res[_gt][:_gs, :heads_per_core],
                          src=qkv_out[0, _g0:_g0+_gs, fused+core_h_start:fused+core_h_start+heads_per_core],
                          dge_mode=_DGE)
            nisa.activation(dst=gate_res[_gt][:_gs, :heads_per_core], op=nl.sigmoid,
                            data=gate_res[_gt][:_gs, :heads_per_core])
            nisa.tensor_scalar(dst=gate_res[_gt][:_gs, :heads_per_core],
                               data=gate_res[_gt][:_gs, :heads_per_core], op0=nl.multiply, operand0=2.0)
    if _proj_gate:
        _g_eps_bias = sbm.alloc_stack((P_TILE, 1), dtype=fp32)
        nisa.memset(_g_eps_bias[:P_TILE, :1], value=eps)
        _inv_dm = 1.0 / D_model
        for _gt in range(num_sq_tiles):
            _g0 = _gt * SQ_TILE
            _gs = min(SQ_TILE, Sq - _g0)
            gate_res[_gt] = sbm.alloc_stack((_gs, heads_per_core), dtype=fp32)
            sbm.open_scope(name="gate-input")
            xg = sbm.alloc_stack((_gs, D_model), dtype=out_dtype)
            nisa.dma_copy(dst=xg[:_gs, :D_model], src=hidden[0, _g0:_g0+_gs, :D_model], dge_mode=_DGE)
            r_col = None
            if _gate_fold_adaln:
                # Per-token RMS reciprocal over the model dim (not sharded, so no all_reduce). This is
                # the same r the fused norm computes inside qkv_cte, which does not expose it.
                r_col = sbm.alloc_stack((_gs, 1), dtype=fp32)
                xsq = sbm.alloc_stack((_gs, D_model), dtype=fp32)
                nisa.activation(
                    dst=xsq[:_gs, :D_model], op=nl.square, data=xg[:_gs, :D_model],
                    reduce_op=nl.add, reduce_res=r_col[:_gs, :1],
                    reduce_cmd=nisa.reduce_cmd.reset_reduce,
                )
                nisa.activation(dst=r_col[:_gs, :1], op=nl.rsqrt, data=r_col[:_gs, :1],
                                bias=_g_eps_bias[:_gs, :1], scale=_inv_dm)
            _gate_logits_tile(gate_res[_gt], xg, wg_sb, gb_bc_sb, r_col, _gs, n_gchunks,
                              core_h_start, heads_per_core, sbm)
            sbm.close_scope()

    # ===== Stage 2b (SP only): RoPE-before-transfer of K, plus V (ring hops or all_gather) =====
    # Q stays query-sharded; attention needs K/V for ALL S tokens. Each rank RMS-norms + split-RoPEs its
    # OWN K shard at its OWN positions, then shares the normed+roped K (ring hops, or one all_gather);
    # this avoids a full-length K RoPE cache. V needs no norm/RoPE. all_gather on HBM is collective_dim=0
    # only, so the gather path gathers 2D [Sq, inner] -> [S, inner] in sp-rank order.
    k_full_hbm = None
    v_full_hbm = None
    kv_shard = None
    kv_ring = None
    if use_sp:
        kernel_assert(B == 1, f"[LTX2 Attention] SP path requires B == 1, got B = {B}.")
        # Ring layout: K d-major in ROWS [0, Sq), V token-major in rows [Sq, 2*Sq) -- see the layout
        # comment at the top of the file. The gather path keeps separate token-major [Sq, inner] buffers.
        _kv_rows = (2 * Sq) if use_ring else Sq
        _kv_cols = inner
        if use_ring:
            # RING: K and V share ONE packed buffer so each hop is a SINGLE permute
            # (collective_permute_implicit rejects multi-tensor srcs).
            kv_shard = nl.ndarray((_kv_rows, _kv_cols), dtype=out_dtype, buffer=nl.shared_hbm, name="ltx2_kv_shard")
        else:
            k_roped_shard = nl.ndarray((Sq, inner), dtype=out_dtype, buffer=nl.shared_hbm, name="ltx2_k_roped_shard")
            v_shard = nl.ndarray((Sq, inner), dtype=out_dtype, buffer=nl.shared_hbm, name="ltx2_v_shard")
        # K/V write targets + bases: separate buffers on the gather path, packed row halves under the ring
        # (so V's base is a ROW offset, and its column offset is always 0).
        _k_tgt = kv_shard if use_ring else k_roped_shard
        _v_tgt = kv_shard if use_ring else v_shard
        _k_off = 0
        _v_off = 0
        _v_row0 = Sq if use_ring else 0
        _ring_nch_n = _ring_nch(Sq) if use_ring else 1
        _kvh = use_ring and _ring_nch_n == 2
        # NCH=2 halves: half 0 = the first ceil(n_tiles/2) whole tiles (_H0 rows), half 1 = the rest (_H1).
        # Packed rows: K0 [0,_H0) | V0 [_H0,2*_H0) | K1 [_R1,_R1+_H1) | V1 [_R1+_H1, 2*Sq), with _R1 = 2*_H0.
        # For Sq divisible by 2*SQ_TILE both halves are Sq/2.
        _H0 = ((((Sq + SQ_TILE - 1) // SQ_TILE) + 1) // 2) * SQ_TILE
        _H1 = Sq - _H0
        _R1 = 2 * _H0
        _hsplit = _R1 if (_kvh and _H0 != _H1) else 0   # equal halves keep _ring_hop's even split
        if _kvh:
            kernel_assert(_H1 > 0, "[LTX2 Attention] LTX2_SP_RING_NCH=2 needs at least 2 SQ_TILE tiles of Sq.")
        # CONST-MAX: per-head max_j||k_j||^2 over the LOCAL K shard (RoPE preserves per-token L2),
        # all_reduce(max)'d over the SP group to the GLOBAL per-head max for the c_i bound.
        cm_local_kmaxsq = None
        cm_global_kmaxsq = None
        if use_constmax:
            cm_local_kmaxsq = nl.ndarray((1, num_heads), dtype=fp32, buffer=nl.shared_hbm, name="ltx2_cm_local_kmaxsq")
            cm_global_kmaxsq = nl.ndarray((1, num_heads), dtype=fp32, buffer=nl.shared_hbm, name="ltx2_cm_global_kmaxsq")
        # LNC column-sharding of the (pre-gather, fully exposed) K-prep: the RMS-norm is column-separable
        # (per-token rsqrt comes from the global TP-reduced sum(K^2)) and RoPE is per-head, so each core
        # norm+RoPEs only its own head-columns and writes that disjoint slice. Bit-identical to both cores
        # doing all heads. Requires the TP-reduced sqsum.
        _kp_shard = (n_prgs == 2) and use_tp
        _kp_c0 = core_h_start * d_head if _kp_shard else 0
        _kp_csz = heads_per_core * d_head if _kp_shard else inner
        _kp_h0 = core_h_start if _kp_shard else 0
        _kp_h1 = core_h_end if _kp_shard else num_heads
        # CONST-MAX: SBUF running per-head max||k||^2, folded across the sq tiles below (seeded 0).
        cm_run_tok = None
        if use_constmax:
            cm_run_tok = sbm.alloc_stack((SQ_TILE, _kp_h1 - _kp_h0), dtype=fp32)
            nisa.memset(cm_run_tok[:SQ_TILE, :_kp_h1 - _kp_h0], 0.0)
        for sq_t in range(num_sq_tiles):
            sq_start = sq_t * SQ_TILE
            sq_sz = min(SQ_TILE, Sq - sq_start)
            sbm.open_scope(name="sp-k-prep")
            # Tiles stay full-inner wide (RoPE head offsets unchanged); only this core's columns are used.
            k_tile = sbm.alloc_stack((sq_sz, inner), dtype=fp32)
            nisa.dma_copy(dst=k_tile[:sq_sz, _kp_c0:_kp_c0+_kp_csz],
                          src=qkv_out[0, sq_start:sq_start+sq_sz, inner+_kp_c0:inner+_kp_c0+_kp_csz], dge_mode=_DGE)
            # bf16 K-prep RoPE (only when const-max is off, LTX2_SP_RING_CONSTMAX=0): the normed tile, the
            # caches and the scratch are 2-byte, so the Vector ops process twice as many elements per
            # cycle, and RoPE writes straight into the bf16 k_bf tile below, which also removes the
            # separate full-width fp32->bf16 cast.
            # _rope_dt is the dtype of kn_tile (the norm output), cos_all/sin_all and rope_tmp; the sum of
            # squares that the norm uses stays fp32.
            #
            # Why this matters on the K side: the K-prep RoPE is a true PREDECESSOR of the K/V transfer
            # (the ring's first hop, or the all_gather). Stage 2b writes the K shard, a core_barrier
            # follows, and only then does the transfer read it, so the transfer cannot start before the
            # last K-prep RoPE instruction ends. RoPE is most of the Vector work in front of it, so its
            # per-element cost, not its instruction count, sets when the transfer starts.
            #
            # Precision: the result is not bit-identical to the fp32 RoPE and is further from an fp32
            # reference. It keeps qkv_out's rule of one cast to bf16 per element: the cast moves from
            # after RoPE to the norm output. qkv_out is fp32 for the bias add, and that add runs upstream
            # (in qkv_cte or the bias pass) unchanged. fp32 was only the projection's output dtype here,
            # not a RoPE requirement.
            # Test coverage: the default const-max ring never takes this path, and with fp32 I/O
            # _rope_dt is fp32 too, so only the bf16 SP test cases run with LTX2_SP_RING_CONSTMAX=0
            # test the bf16 RoPE.
            #
            # Why const-max is excluded -- buffer ALIASING, not precision: the const-max block below
            # squares `k_tile`. In the fp32 path RoPE writes its result BACK INTO `k_tile`, so that block
            # reads the normed+roped K. Here RoPE writes `k_bf` instead, and `k_tile` still holds the RAW
            # projection output DMA'd in above (not normed, not roped). Squaring it would bound
            # ||raw k||^2 and silently corrupt the per-row c_i, which must bound EVERY score.
            # To allow both: RoPE is a per-pair ROTATION and therefore exactly norm-preserving,
            # (a*c-b*s)^2 + (b*c+a*s)^2 = a^2+b^2, so ||RoPE(k)||^2 == ||k||^2, and const-max could square
            # `kn_tile` (normed, pre-RoPE) for the same answer. That sum would then run in bf16, and
            # because c_i must be an UPPER bound, it would need an epsilon.
            _rope_bf = not use_constmax
            if _rope_bf:
                _rope_dt = out_dtype
            else:
                _rope_dt = fp32
            kn_tile = sbm.alloc_stack((sq_sz, inner), dtype=_rope_dt)
            k_sqsum_sb = None
            if use_tp:
                k_sqsum_sb = sbm.alloc_stack((sq_sz, 1), dtype=fp32)
                nisa.dma_copy(dst=k_sqsum_sb[:sq_sz, :1], src=_k_red_t[0, sq_start:sq_start+sq_sz, _k_red_c:_k_red_c+1], dge_mode=_DGE)
            _apply_rms_norm_tiled(kn_tile, k_tile, kg_sb, k_sqsum_sb, eps_bias_sb, sq_sz, inner,
                                  inv_inner_full, sbm, f_start=_kp_c0, f_size=_kp_csz)
            d_half = d_head // 2
            _n_h = _kp_h1 - _kp_h0
            rope_tmp = sbm.alloc_stack((sq_sz, _n_h * d_half), dtype=_rope_dt)
            # ONE strided DMA per cache for this shard's head range.
            cos_all = sbm.alloc_stack((sq_sz, _n_h * d_half), dtype=_rope_dt)
            sin_all = sbm.alloc_stack((sq_sz, _n_h * d_half), dtype=_rope_dt)
            _src_off = _kp_h0 * Sq * d_half + sq_start * d_half
            _src_pat = [[d_half, sq_sz], [Sq * d_half, _n_h], [1, d_half]]
            _dst_pat = [[_n_h * d_half, sq_sz], [d_half, _n_h], [1, d_half]]
            nisa.dma_copy(dst=cos_all.ap(pattern=_dst_pat, offset=0),
                          src=cos_cache.ap(pattern=_src_pat, offset=_src_off))
            nisa.dma_copy(dst=sin_all.ap(pattern=_dst_pat, offset=0),
                          src=sin_cache.ap(pattern=_src_pat, offset=_src_off))
            # Batched split RoPE for this shard's whole head block (6 WIDE ops vs 6*_n_h narrow).
            k_bf = None
            if _rope_bf:
                # RoPE straight into the bf16 staging tile -> the fp32->bf16 tensor_copy below disappears.
                k_bf = sbm.alloc_stack((sq_sz, inner), dtype=out_dtype)
                _apply_split_rope_block(k_bf, kn_tile, cos_all, sin_all, rope_tmp,
                                        sq_sz, num_heads, d_head, _kp_h0, _n_h)
            else:
                _apply_split_rope_block(k_tile, kn_tile, cos_all, sin_all, rope_tmp,
                                        sq_sz, num_heads, d_head, _kp_h0, _n_h)
            # CONST-MAX: fold this tile's per-head ||k||^2 into the running max. After the all_reduce
            # below, the global per-head max_j ||k_j||^2 feeds the per-row shift c_i (LTX2_CM_PERROW=1);
            # the static shift does not read it. k_tile holds the normed+roped K here (const-max keeps
            # the fp32 RoPE, see _rope_bf above).
            # cm_run_tok keeps one running max per (token partition, head) across the sq tiles. The
            # token axis is folded only once, after the loop (tensor_partition_reduce on GpSimd), so no
            # tile needs a transpose or a cross-partition reduce, and nothing here adds DMA work in
            # front of the ring's first hop.
            if use_constmax:
                # Square + sum over d_head on the SCALAR engine (activation_reduce), then ONE wide Vector
                # max to fold the whole tile into the [sq, heads] running max. The per-head alternative
                # (Vector square, Vector row-reduce, dma_transpose, Vector free-max, Vector max) costs 5
                # instructions per head per tile on Vector and Sync -- both binding here, ahead of the
                # ring's first hop -- and its dma_transpose cannot run while a collective does.
                _nh_c = _kp_h1 - _kp_h0
                _ksq_all = sbm.alloc_stack((sq_sz, _nh_c), dtype=fp32)
                for head_idx in range(_kp_h0, _kp_h1):
                    _hh = head_idx - _kp_h0
                    ho = head_idx * d_head
                    _ksq_scr = sbm.alloc_stack((sq_sz, d_head), dtype=fp32)
                    nisa.activation_reduce(dst=_ksq_scr[:sq_sz, :d_head], op=nl.square,
                                           data=k_tile[:sq_sz, ho:ho+d_head], reduce_op=nl.add,
                                           reduce_res=_ksq_all[:sq_sz, _hh:_hh+1])
                nisa.tensor_tensor(dst=cm_run_tok[:sq_sz, :_nh_c], data1=cm_run_tok[:sq_sz, :_nh_c],
                                   data2=_ksq_all[:sq_sz, :_nh_c], op=nl.maximum)
            # Cast normed+roped K (fp32) to out_dtype in SBUF, then store it into the shard buffer _k_tgt.
            # Under _rope_bf the RoPE already wrote k_bf in out_dtype, so this cast is skipped entirely.
            if k_bf == None:
                k_bf = sbm.alloc_stack((sq_sz, inner), dtype=out_dtype)
                nisa.tensor_copy(k_bf[:sq_sz, _kp_c0:_kp_c0+_kp_csz], k_tile[:sq_sz, _kp_c0:_kp_c0+_kp_csz],
                                 engine=_COPY_ENG)
            if use_ring:
                # K d-major: transpose each of THIS core's heads on the PE straight out of the k_bf tile
                # RoPE just wrote (no HBM round-trip), then store the [d_head, sq_sz] plane into head h's
                # contiguous region at flat offset h*d_head*Sq + sq_start. AP dim 0 walks d_head "rows"
                # of the plane at stride Sq; dim 1 is sq_sz contiguous token columns.
                for _kh in range(_kp_h0, _kp_h1):
                    _kho = _kh * d_head
                    _kx_ps = nl.ndarray((d_head, sq_sz), dtype=out_dtype, buffer=nl.psum)
                    nisa.nc_transpose(_kx_ps[:d_head, :sq_sz], k_bf[:sq_sz, _kho:_kho+d_head],
                                      engine=nisa.engine.tensor)
                    _kx_sb = sbm.alloc_stack((d_head, sq_sz), dtype=out_dtype)
                    nisa.tensor_copy(_kx_sb[:d_head, :sq_sz], _kx_ps[:d_head, :sq_sz],
                                     engine=nisa.engine.vector)
                    _hc = 1 if sq_start >= _H0 else 0
                    _hn = _H1 if _hc else _H0
                    nisa.dma_copy(dst=_k_tgt.ap(pattern=[[_hn, d_head], [1, sq_sz]],
                                                offset=_hc * _R1 * inner + _kh * d_head * _hn
                                                + (sq_start - _hc * _H0)) if _kvh else
                                  _k_tgt.ap(pattern=[[Sq, d_head], [1, sq_sz]],
                                            offset=_kh * d_head * Sq + sq_start),
                                  src=_kx_sb[:d_head, :sq_sz], dge_mode=_DGE)
            else:
                nisa.dma_copy(dst=_k_tgt[sq_start:sq_start+sq_sz, _k_off+_kp_c0:_k_off+_kp_c0+_kp_csz],
                              src=k_bf[:sq_sz, _kp_c0:_kp_c0+_kp_csz], dge_mode=_DGE)
            # V: raw shard straight from qkv_out (no norm/RoPE on V). V stays token-major; under the ring
            # only its row base moves (to Sq, or to the V0/V1 half rows under NCH=2).
            _vr0 = ((_R1 + _H1 + sq_start - _H0) if sq_start >= _H0 else (_H0 + sq_start)) if _kvh else (_v_row0 + sq_start)
            nisa.dma_copy(dst=_v_tgt[_vr0:_vr0+sq_sz,
                                     _v_off+_kp_c0:_v_off+_kp_c0+_kp_csz],
                          src=qkv_out[0, sq_start:sq_start+sq_sz, 2*inner+_kp_c0:2*inner+_kp_c0+_kp_csz])
            sbm.close_scope()
        # CONST-MAX: publish this core's per-head local max||k||^2, then all_reduce(max) over the SP
        # group so every rank has the GLOBAL per-head max (c_i must bound EVERY score).
        if use_constmax:
            # Fold the token axis once, on GpSimd (idle here), instead of per tile per head.
            _cm_fin = sbm.alloc_stack((1, _kp_h1 - _kp_h0), dtype=fp32)
            nisa.tensor_partition_reduce(dst=_cm_fin[:1, :_kp_h1 - _kp_h0], op=nl.maximum,
                                         data=cm_run_tok[:SQ_TILE, :_kp_h1 - _kp_h0])
            nisa.dma_copy(dst=cm_local_kmaxsq[0:1, _kp_h0:_kp_h1], src=_cm_fin[:1, :_kp_h1 - _kp_h0])
        # LNC2: barrier both cores so the shard buffers are fully defined before the all_gather or the
        # ring reads them; otherwise the SP graph reads a partial shard -> garbage K/V -> NaN.
        if nl.num_programs(0) == 2:
            if use_ring:
                nisa.core_barrier(kv_shard, (0, 1))     # packed K|V: ONE barrier covers both halves
            else:
                nisa.core_barrier(k_roped_shard, (0, 1))
                nisa.core_barrier(v_shard, (0, 1))
            if use_constmax:
                nisa.core_barrier(cm_local_kmaxsq, (0, 1))
        if use_constmax:
            ncc.all_reduce(dsts=[cm_global_kmaxsq], srcs=[cm_local_kmaxsq], op=nl.maximum,
                           replica_group=sp_replica_group)

        # ===== K/V transfer (ring or all-gather), HOISTED ABOVE Stage-4a Q-prep so it launches FIRST =====
        # Issued here, in program order before Q-prep, so its DMA/network overlaps Q-prep's compute
        # (which has no data dep on the K/V). The gather path's barrier stays below (before Stage 3).
        if use_ring:
            # RING pipeline. Depth N (=_ring_prefetch) keeps N hops in flight over num_kv_buf = N+1
            # rotating [2*Sq, inner] buffers (one more with LTX2_SP_RING_FP8_LOCAL8); slot 0 is OUR shard
            # (kv_shard). The first N hops are seeded here, before Q-prep, so they overlap Q-prep and the
            # first flash steps. At depth 1 the first hop's only compute shadow is Q-prep and the step-0
            # flash, and the hop can outlast it; a deeper pipeline keeps a hop in flight across each step.
            _ring_prefetch = min(max(_SP_RING_PREFETCH, 1), max(sp_size - 1, 1))
            _num_kv_buf = _ring_prefetch + 1 + (1 if _SP_RING_FP8_LOCAL8 else 0)
            # slot 0 = kv_shard; allocate the other num_kv_buf-1 rotating buffers.
            _ring_kv = [kv_shard]
            for _bi in range(1, _num_kv_buf):
                _ring_kv.append(nl.ndarray((_kv_rows, _kv_cols), dtype=out_dtype, buffer=nl.shared_hbm,
                                           name="ltx2_kv_ring" + str(_bi)))
            # Hoist the first _ring_prefetch permutes (each hop reads slot j-1, writes slot j) so they
            # overlap Q-prep + step-0 flash. ONE permute per hop (K and V in one packed slot; four
            # one-way permutes for a two-channel hop under LTX2_SP_RING_P2P). No priority=:
            # DMA QoS is v4-only and trn2 (v3) rejects it at compile time. Guard: launch only the hops a real
            # step consumes (j <= sp_size-1). With LTX2_SP_HOP_AFTER=2/4 at depth 1, step 0 launches hop 1.
            # fp8 transport: a PARALLEL set of fp8 slots carries the hops (half the network bytes). Our
            # own shard is cast once here. By default (LTX2_SP_RING_FP8_DIRECT) each arrival is read
            # from its fp8 slot directly; LTX2_SP_RING_FP8_DIRECT=0 first casts it back into its bf16 slot.
            _ring_kv8 = None
            if _SP_RING_FP8:
                _ring_kv8 = []
                # OCP e4m3fn on trn3, legacy e4m3 elsewhere: trn3 rejects the legacy type next to OCP fp8.
                _ring8_dt = resolve_fp8_e4m3_dtype(DtypeMode.AUTO)
                for _bi in range(_num_kv_buf):
                    _ring_kv8.append(nl.ndarray((_kv_rows, _kv_cols), dtype=_ring8_dt,
                                                buffer=nl.shared_hbm, name="ltx2_kv_ring8_" + str(_bi)))
                # Split the cast across the LNC cores (see _cast_hbm_rows) and barrier, so the hop below
                # reads a COMPLETE fp8 shard rather than whichever half this core happened to finish.
                _c8_n = nl.num_programs(0)
                # Band over ALL _kv_rows, not Sq: the ring buffer is PACKED K and V, so it has
                # 2*Sq rows. Bands over Sq would cast only the first Sq rows (all of K and none of V in
                # the one-channel layout), so the rest of each received shard would be whatever the fp8
                # buffer held before. The cast back after each hop (LTX2_SP_RING_FP8_DIRECT=0) reuses
                # the same bands.
                _c8_band = ((_kv_rows + _c8_n - 1) // _c8_n) if _c8_n > 1 else _kv_rows
                _c8_lo = nl.program_id(0) * _c8_band if _c8_n > 1 else 0
                _c8_hi = min(_c8_lo + _c8_band, _kv_rows) if _c8_n > 1 else _kv_rows
                _cast_hbm_rows(_ring_kv8[0], kv_shard, _kv_rows, _kv_cols,
                               r_start=_c8_lo, r_end=_c8_hi)
                if _c8_n == 2:
                    nisa.core_barrier(_ring_kv8[0], (0, 1))
            for _j in range(1, _ring_prefetch + 1):
                if _j <= sp_size - 1 and not (_hop_after0 and _ring_prefetch == 1):
                    if _SP_RING_FP8:
                        _ring_hop(_ring_kv8[_j - 1], _ring_kv8[_j], sp_replica_group, _kv_rows, _ring_nch_n, _hsplit)
                    else:
                        _ring_hop(_ring_kv[_j - 1], _ring_kv[_j], sp_replica_group, _kv_rows, _ring_nch_n, _hsplit)
        k_full_hbm = nl.ndarray((S, inner), dtype=out_dtype, buffer=nl.shared_hbm, name="ltx2_k_full") \
            if not use_ring else None
        v_full_hbm = nl.ndarray((S, inner), dtype=out_dtype, buffer=nl.shared_hbm, name="ltx2_v_full") \
            if not use_ring else None
        if use_ring:
            pass                        # ring hops replace the gather entirely (issued above / per step)
        else:
            # Coalesce K and V into ONE collective so both ride a single ring, paying launch/sync once.
            # Numerically identical; K and V stay distinct dst buffers.
            ncc.all_gather(srcs=[k_roped_shard, v_shard], dsts=[k_full_hbm, v_full_hbm],
                           replica_group=sp_replica_group, collective_dim=0)

        # ===== Stage 4a (SP), RUNS INSIDE THE ALL_GATHER / RING-HOP SHADOW =====
        # Q norm+RoPE+transpose builds this core's RESIDENT qT_res (qT_all under const-max) while the
        # gather or the seeded hops are in flight (it reads only qkv_out's Q columns + qk_sqsum_reduced,
        # not the K/V). Both are allocated in the top scope, so they stay resident into the flash loop.
        qT_res = [None] * (num_sq_tiles * num_heads)
        # CONST-MAX: per-(tile, head) ||q_i||^2 rows for the per-row shift, allocated outside the q-prep scope.
        cm_qnrm = [None] * (num_sq_tiles * num_heads) if use_constmax else None
        cm_qsq = [None] * (num_sq_tiles * num_heads) if use_constmax else None
        cm_ones_kv = None
        cm_ones_d = None
        cm_ones_kvcol = None
        cm_kfac = None
        if use_constmax:
            # Resident ones [1, SKV_TILE]. Unused: the per-row shift subtracts the pre-broadcast cm_qnrm_all.
            cm_ones_kv = sbm.alloc_stack((1, SKV_TILE), dtype=out_dtype)
            nisa.memset(cm_ones_kv[:1, :SKV_TILE], 1.0)
            # Resident ones [d_head, 1] for the ||q_i||^2 ones-matmul -> [1, sq] directly (no dma_transpose,
            # which can't overlap the collective).
            cm_ones_d = sbm.alloc_stack((d_head, 1), dtype=out_dtype)
            nisa.memset(cm_ones_d[:d_head, :1], 1.0)
            # Resident ones [SKV_TILE, 1]: STATIONARY for the const-max BHS denominator matmul
            # (stationary [kv,1] x moving probs [kv,blk_w] -> [1, blk_w]). Separate from cm_ones_d
            # because SKV_TILE and d_head are independent even though both are 128 today.
            cm_ones_kvcol = sbm.alloc_stack((SKV_TILE, 1), dtype=out_dtype)
            nisa.memset(cm_ones_kvcol[:SKV_TILE, :1], 1.0)
            # Per-head kfac[h] = sqrt(maxk_h), hoisted once per rank (Q is pre-scaled below, so scale is
            # already baked into ||q||).
            cm_kfac = sbm.alloc_stack((1, num_heads), dtype=fp32)
            nisa.dma_copy(dst=cm_kfac[0:1, :num_heads], src=cm_global_kmaxsq[0:1, :num_heads])
            nisa.activation(dst=cm_kfac[0:1, :num_heads], data=cm_kfac[0:1, :num_heads], op=nl.sqrt)
        sq_sizes = [0] * num_sq_tiles
        # Re-init the resident Q-norm gamma + eps: the Stage-2b K-prep can cause the auto-allocator to
        # clobber the resident qg_sb/eps_bias_sb region -> garbage gamma/eps -> NaN.
        nisa.dma_copy(dst=qg_sb[0:1, :inner], src=q_gamma)
        stream_shuffle_broadcast(qg_sb[0:1, :inner], qg_sb)
        nisa.memset(eps_bias_sb[:P_TILE, :1], value=eps)
        b = 0                          # B == 1 under SP (asserted above)
        qkv_2d = qkv_out_3d[0]         # [Sq, qkv_width] query-shard view
        # Q-prep does ONE pass over this core's whole head range (no HEAD_CHUNK grouping, which would
        # re-run the chunk-invariant load+norm), narrowed to this core's own head columns like the
        # Stage-2b K-prep. Requires the pre-reduced sqsum (the sqsum_sb=None path must see every column).
        _qp_hoist = use_tp
        _qp_chunk = heads_per_core if _qp_hoist else HEAD_CHUNK
        # CONTIGUOUS per-head qT / c_row (const-max only). The wide const-max flash needs a
        # <=512-wide moving operand spanning several sq-tiles. With per-(tile, head) buffers it
        # would have to copy each block into staging tiles first, one tensor_copy per buffer. A
        # (d_head, Sq) qT buffer per head (and a (P_TILE, Sq) c_row buffer under LTX2_CM_PERROW=1)
        # lets the flash take each block as a column slice instead.
        qT_all = [None] * num_heads
        cm_qnrm_all = [None] * num_heads
        for _hc0 in range(core_h_start, core_h_end, _qp_chunk):
            h_start = _hc0
            h_end = min(_hc0 + _qp_chunk, core_h_end)
            my_inner = (h_end - h_start) * d_head
            out_off = h_start * d_head
            # Narrowed column window for load+norm (full width only on the no-TP fallback).
            _qp_c0 = out_off if _qp_hoist else 0
            _qp_csz = my_inner if _qp_hoist else inner
            if use_constmax:
                for _h in range(h_start, h_end):
                    qT_all[_h] = sbm.alloc_stack((d_head, Sq), dtype=out_dtype)
                    if _cm_need_crow:
                        cm_qnrm_all[_h] = sbm.alloc_stack((P_TILE, Sq), dtype=fp32)
            for sq_t in range(num_sq_tiles):
                sq_start = sq_t * SQ_TILE
                sq_sz = min(SQ_TILE, Sq - sq_start)   # query tiles span the SHARD (Sq), not full S
                sq_sizes[sq_t] = sq_sz
                for _h in range(h_start, h_end):
                    if not use_constmax:
                        qT_res[sq_t * num_heads + _h] = sbm.alloc_stack((d_head, sq_sz), dtype=out_dtype)
                    if use_constmax:
                        # ||q_i||^2 row for this (tile, head). The per-row pass below fills it after RoPE and
                        # turns it into c_i in cm_qnrm_all, pre-broadcast for the flash's free-axis subtract.
                        cm_qsq[sq_t * num_heads + _h] = sbm.alloc_stack((1, sq_sz), dtype=fp32)

                sbm.open_scope(name="q-prep-hoist")
                # Tiles stay full-inner wide (RoPE head offsets unchanged); only this core's columns used.
                q_tile = sbm.alloc_stack((sq_sz, inner), dtype=fp32)
                nisa.dma_copy(dst=q_tile[:sq_sz, _qp_c0:_qp_c0+_qp_csz],
                              src=qkv_2d[sq_start:sq_start+sq_sz, _qp_c0:_qp_c0+_qp_csz], dge_mode=_DGE)
                qn_tile = sbm.alloc_stack((sq_sz, inner), dtype=fp32)
                q_sqsum_sb = None
                if use_tp:
                    q_sqsum_sb = sbm.alloc_stack((sq_sz, 1), dtype=fp32)
                    nisa.dma_copy(dst=q_sqsum_sb[:sq_sz, :1], src=_q_red_t[b, sq_start:sq_start+sq_sz, _q_red_c:_q_red_c+1], dge_mode=_DGE)
                _inv = inv_inner_full
                _apply_rms_norm_tiled(qn_tile, q_tile, qg_sb, q_sqsum_sb, eps_bias_sb, sq_sz, inner, _inv, sbm,
                                      f_start=_qp_c0, f_size=_qp_csz)
                # Bulk-load cos/sin for ALL heads in this pass with ONE strided DMA each (head -> free-
                # block, sq -> partition), collapsing 2*n_h tiny transfers into 2.
                d_half = d_head // 2
                _n_h = h_end - h_start
                rope_tmp = sbm.alloc_stack((sq_sz, _n_h * d_half), dtype=fp32)
                cos_all = sbm.alloc_stack((sq_sz, _n_h * d_half), dtype=fp32)
                sin_all = sbm.alloc_stack((sq_sz, _n_h * d_half), dtype=fp32)
                _src_off = h_start * Sq * d_half + sq_start * d_half
                _src_pat = [[d_half, sq_sz], [Sq * d_half, _n_h], [1, d_half]]
                _dst_pat = [[_n_h * d_half, sq_sz], [d_half, _n_h], [1, d_half]]
                nisa.dma_copy(dst=cos_all.ap(pattern=_dst_pat, offset=0),
                              src=cos_cache.ap(pattern=_src_pat, offset=_src_off))
                nisa.dma_copy(dst=sin_all.ap(pattern=_dst_pat, offset=0),
                              src=sin_cache.ap(pattern=_src_pat, offset=_src_off))
                # Batched split RoPE for this pass's whole head block (6 WIDE ops vs 6*_n_h narrow).
                _apply_split_rope_block(q_tile, qn_tile, cos_all, sin_all, rope_tmp,
                                        sq_sz, num_heads, d_head, h_start, _n_h)
                for head_idx in range(h_start, h_end):
                    ho = head_idx * d_head
                    qr_bf = sbm.alloc_stack((sq_sz, d_head), dtype=out_dtype)
                    nisa.tensor_copy(qr_bf[:sq_sz, :d_head], q_tile[:sq_sz, ho:ho+d_head],
                                     engine=_COPY_ENG)
                    # Under const-max, write straight into this head's contiguous (d_head, Sq)
                    # buffer at column sq_start; _qc0 is 0 for the per-tile (non-const-max) path.
                    _qT = qT_all[head_idx] if use_constmax else qT_res[sq_t * num_heads + head_idx]
                    _qc0 = sq_start if use_constmax else 0
                    # PE transpose + Vector drain, NOT dma_transpose: a dma_transpose cannot run
                    # concurrently with a collective, so issuing one here blocks an in-flight ring
                    # hop. Bit-identical to the dma_transpose form. qr_bf is already in SBUF and
                    # sq_sz <= SQ_TILE, so no staging load is needed.
                    _qx_ps = nl.ndarray((d_head, sq_sz), dtype=_qT.dtype, buffer=nl.psum)
                    nisa.nc_transpose(_qx_ps[:d_head, :sq_sz], qr_bf[:sq_sz, :d_head],
                                      engine=nisa.engine.tensor)
                    nisa.tensor_copy(_qT[:d_head, _qc0:_qc0+sq_sz], _qx_ps[:d_head, :sq_sz],
                                     engine=nisa.engine.vector)
                    if use_constmax:
                        # Pre-scale qT by softmax_scale so the flash's score matmul yields scale*(K^T . Q)
                        # directly and the shift is a plain subtract; c_i = ||q_scaled||*sqrt(maxk_h).
                        nisa.tensor_scalar(dst=_qT[:d_head, _qc0:_qc0+sq_sz], data=_qT[:d_head, _qc0:_qc0+sq_sz],
                                           op0=nl.multiply, operand0=float(scale))
                sbm.close_scope()  # free q-prep working set; qT_res stays resident

            if use_constmax and _cm_need_crow:
                # Per-row c_i only. The static shift needs no ||q||: the flash applies the constant
                # -softmax_max inside the exp instruction. With the static shift nothing reads cm_qnrm_all,
                # so the guard skips that dead SBUF chain.
                # Batched depth-4 pipeline computing ||q||^2 -> c_i across all (sq_t, head) pairs:
                # sqsum_sbuf_chunk -> activation(sqrt, scale=kfac) -> stream_shuffle_broadcast. Rotating
                # buffers so square/matmul(k+1) overlap the sqrt+broadcast of pair k (compute vs compute).
                sbm.open_scope(name="q-sqsum-hoist")
                _CM_DEPTH = 4
                _sq_scr = []
                _sumsq_ps = []
                _crow_scr = []
                for _d in range(_CM_DEPTH):
                    _sq_scr.append(sbm.alloc_stack((d_head, SQ_TILE), dtype=out_dtype))
                    _sumsq_ps.append(nl.ndarray(shape=(1, SQ_TILE), dtype=fp32, buffer=nl.psum))
                    _crow_scr.append(sbm.alloc_stack((1, SQ_TILE), dtype=fp32))
                pair_idx = 0
                for sq_t in range(num_sq_tiles):
                    _sz = sq_sizes[sq_t]
                    for _h in range(h_start, h_end):
                        k = pair_idx % _CM_DEPTH
                        sqsum_sbuf_chunk(_sq_scr[k], _sumsq_ps[k], cm_qsq[sq_t * num_heads + _h],
                                          qT_all[_h], d_head, _sz, cm_ones_d,
                                          q_c0=sq_t * SQ_TILE)
                        # c_i = sqrt(maxk_h)*||q_i|| fused into ONE Scalar op.
                        nisa.activation(dst=_crow_scr[k][:1, :_sz], data=cm_qsq[sq_t * num_heads + _h][:1, :_sz],
                                        op=nl.sqrt, scale=cm_kfac[0:1, _h:_h+1])
                        _cc0 = sq_t * SQ_TILE
                        stream_shuffle_broadcast(_crow_scr[k][0:1, :_sz],
                                                 cm_qnrm_all[_h][:P_TILE, _cc0:_cc0+_sz])
                        pair_idx += 1
                sbm.close_scope()

        # Post-gather barrier so the gathered full-S K/V are visible on both cores before the flash loop.
        # RING has no gathered buffer to barrier here (step 0 reads the local shard, barriered above; each
        # hop's dst is barriered inside the ring loop).
        if nl.num_programs(0) == 2 and not use_ring:
            nisa.core_barrier(k_full_hbm, (0, 1))
            nisa.core_barrier(v_full_hbm, (0, 1))

    if use_ring:
        # ==================== RING (use_ring) attention over sp_size KV shards ====================
        # Replaces the gather path's Stage-3 + Stage-4b below. STEP-outer / head-chunk-inner: a shard
        # passes by once, so every head consumes it before the next hop overwrites the buffer. Softmax
        # accumulators live across the whole step loop; per-step KT_res/V_res + flash buffers are
        # re-scoped each (step, chunk) and span the SHARD (Sq), sp_size times smaller than the gather path.
        b = 0
        num_kv_tiles_step = div_ceil(Sq, SQ_TILE)     # KV tiles in ONE shard (== num_sq_tiles)
        # Block width is F_TILE unless LTX2_FLASH_RETILE on gen4; the count must match _flash_scores' count.
        num_kv_blocks_step = div_ceil(Sq, _score_block_width())
        # fp32 running (unnormalized out, raw denominator, negated row max) per (Sq-tile, head); the ring
        # is not spill-bound so accumulator precision is kept.
        _acc_dtype = fp32
        # RING-BHS: emit [d_head, Sq] from the ring PV so V becomes the STATIONARY matmul operand.
        # Prerequisite for de-skinning the PV: with V stationary, the MOVING dim is Sq, which can be
        # widened by batching Q-tiles (V is shared across all Q-tiles of a head). In BSH the stationary
        # operand is probsT -- unique per (head, Q-tile) -- so nothing can be batched and the moving dim
        # stays at d_head (128), which limits PE utilization.
        # Without const-max the ring PV uses raw_out (step 0) and acc_add (step r>0), and both have BHS
        # branches in _flash_pv (the const-max flash has its own bhs path). The pv_scale path is NOT
        # BHS-capable (its operand0 is a per-partition [Sq,1] scalar) but the ring never takes it.
        _bhs_ring = bhs_out
        out_acc = [None] * (num_sq_tiles * num_heads)
        sum_acc = [None] * (num_sq_tiles * num_heads)
        negmax_acc = [None] * (num_sq_tiles * num_heads)
        for sq_t in range(num_sq_tiles):
            for _h in range(core_h_start, core_h_end):
                # BHS: [d_head, Sq] so the PV can use V as the STATIONARY operand (the prerequisite
                # for de-skinning the PV moving dim from d_head=128 up to 4*SQ_TILE via Q-tile batching).
                out_acc[sq_t * num_heads + _h] = sbm.alloc_stack(
                    (d_head, sq_sizes[sq_t]) if _bhs_ring else (sq_sizes[sq_t], d_head), dtype=_acc_dtype)
                # const-max BHS produces the denominator as [1, blk_w] (per-token on the FREE axis),
                # so the accumulator matches that orientation and the final divide needs no transpose.
                sum_acc[sq_t * num_heads + _h] = sbm.alloc_stack(
                    (1, sq_sizes[sq_t]) if (_bhs_ring and use_constmax) else (sq_sizes[sq_t], 1), dtype=fp32)
                negmax_acc[sq_t * num_heads + _h] = sbm.alloc_stack((sq_sizes[sq_t], 1), dtype=fp32)

        # Rotating buffers (_ring_kv / _ring_kv8, num_kv_buf slots) built above; slot 0 held OUR shard
        # at step 0, and the first _ring_prefetch hops were seeded before the loop. Step r reads slot
        # r % num_kv_buf (where hop r landed). Each slot is one packed [2*Sq, inner] K|V buffer (row
        # layout in Stage 2b), so the K and V reads below index the same buffer.
        for step in range(sp_size):
            _cur = step % _num_kv_buf
            kv_src = _ring_kv[_cur]
            if step == 0 and _SP_RING_FP8_LOCAL8:
                # Our own shard, through the same fp8 rounding every received shard went through. It was
                # already barriered after the pre-hop cast, and the extra slot keeps hop _num_kv_buf-1 from
                # landing on it while this step still reads it.
                kv_src = _ring_kv8[0]
            # Index kv_src DIRECTLY with these bases at the consumption site: a slice-of-a-slice on an
            # HBM tensor produces an illegal partition step.
            _k_base = 0
            # One channel: V is at ROW Sq, column 0, in a buffer whose row pitch is inner; the row base is
            # folded into the flat offset below as _v_row0*_kv_cols (NCH=2 computes per-half offsets).
            _v_base = 0
            _v_flat0 = _v_row0 * _kv_cols
            if step >= 1:
                # Hop `step` wrote this step's slot (the fp8 slot on the fp8 ring); barrier it before reading
                # (both cores issue the same permute). With LTX2_SP_RING_FP8_DIRECT=0, cast the fp8 slot up
                # into the bf16 slot (each core casts its own row band), then barrier again so neither core
                # starts Stage 3 before the other core's band is written.
                if _SP_RING_FP8_DIRECT:
                    # Consume the fp8 slot in place: every read below (the K strided load and the batched
                    # V copy) targets a bf16 SBUF tile, and DMA converts dtypes on the fly.
                    if nl.num_programs(0) == 2:
                        nisa.core_barrier(_ring_kv8[_cur], (0, 1))
                    kv_src = _ring_kv8[_cur]
                elif _SP_RING_FP8:
                    if nl.num_programs(0) == 2:
                        nisa.core_barrier(_ring_kv8[_cur], (0, 1))
                    _cast_hbm_rows(kv_src, _ring_kv8[_cur], _kv_rows, _kv_cols,
                                   r_start=_c8_lo, r_end=_c8_hi)
                    if nl.num_programs(0) == 2:
                        nisa.core_barrier(kv_src, (0, 1))
                elif nl.num_programs(0) == 2:
                    nisa.core_barrier(kv_src, (0, 1))   # one barrier for the packed K|V buffer

                # Launch the hop for step (step + _ring_prefetch) BEFORE this step's flash so the transfer
                # overlaps compute. At depth 1 this is hop step+1 (classic); at depth>=2 the deeper hops
                # were already seeded before the loop, so per-step we launch the one that is `prefetch`
                # ahead, keeping `prefetch` hops in flight. Guard: only launch hops a real step consumes.
                # Reads slot (produce_step-1)%num_kv_buf (just-received), writes slot produce_step%num_kv_buf.
                # LTX2_SP_HOP_AFTER moves this launch after Stage 3; that helps only with LTX2_SP_HOP_DEP.
                _produce_step = step + _ring_prefetch
                if _produce_step <= sp_size - 1 and not (_hop_after and _ring_prefetch == 1):
                    if _SP_RING_FP8:
                        _ring_hop(_ring_kv8[(_produce_step - 1) % _num_kv_buf],
                                  _ring_kv8[_produce_step % _num_kv_buf], sp_replica_group, _kv_rows,
                                  _ring_nch_n, _hsplit)
                    else:
                        _ring_hop(_ring_kv[(_produce_step - 1) % _num_kv_buf],
                                  _ring_kv[_produce_step % _num_kv_buf], sp_replica_group, _kv_rows,
                                  _ring_nch_n, _hsplit)

            for _hc0 in range(core_h_start, core_h_end, HEAD_CHUNK):
                h_start = _hc0
                h_end = min(_hc0 + HEAD_CHUNK, core_h_end)
                sbm.open_scope(name="ring-step")

                # ---- Stage 3 (per step): resident KT_res/V_res over THIS shard only (Sq, not S) ----
                # K in kv_src's K rows is already normed + RoPE'd at its own positions (Stage 2b,
                # pre-transfer), so a received shard needs no norm/RoPE/mask/offset (non-causal).
                KT_res = [None] * num_heads
                V_res = [None] * num_heads
                _vw = (d_head + 1) if use_constmax else d_head
                for _h in range(h_start, h_end):
                    KT_res[_h] = sbm.alloc_stack((d_head, Sq), dtype=out_dtype)
                    V_res[_h] = sbm.alloc_stack((P_TILE, num_kv_tiles_step * _vw), dtype=out_dtype)
                    if use_constmax:
                        # Set the entire V_res to 1.0; the V DMA below overwrites the d_head columns,
                        # leaving the ones column = 1.0 (avoids a strided single-column memset).
                        nisa.memset(V_res[_h][:P_TILE, :num_kv_tiles_step * _vw], 1.0)
                # K: one strided read per head over the whole shard span (KV positions contiguous in the
                # free axis). V_res holds KV on the partition axis, so V is laid out per KV tile (at most
                # pmax rows per tile).
                # There is no K transpose here at any step -- K arrives d-major (see the layout comment at
                # the top of the file), which is what keeps a dma_transpose off the ring hop's DMA path.
                # The K loads are issued before the V copy. In this order a V dma_copy can wait on its own
                # DMA queue behind the K descriptors, but that wait is off the critical path, and issuing
                # the V copy first does not make the step faster.
                for head_idx in range(h_start, h_end):
                    # K already arrived d-major: NO transpose. One contiguous read of head_idx's
                    # [d_head, Sq] plane -- d_head runs of Sq elements, versus the dma_transpose's
                    # Sq runs of d_head. Same bytes, Sq/d_head times fewer DMA runs, and no
                    # dma_transpose to serialize against the in-flight hop.
                    if _kvh:
                        for _c in range(2):
                            _hn = _H1 if _c else _H0
                            nisa.dma_copy(dst=KT_res[head_idx][:d_head, _c * _H0:_c * _H0 + _hn],
                                          src=kv_src.ap(pattern=[[_hn, d_head], [1, _hn]],
                                                        offset=_c * _R1 * inner + head_idx * d_head * _hn))
                    else:
                        nisa.dma_copy(dst=KT_res[head_idx][:d_head, 0:Sq],
                                      src=kv_src.ap(pattern=[[Sq, d_head], [1, Sq]],
                                                    offset=head_idx * d_head * Sq))
                # In the per-tile form (the fallback below) the V copy is descriptor-rate-bound: one
                # d_head-wide descriptor per (kv_tile, head). That is DMA issue work, not collective
                # wait: step 0, which reads the local shard, costs the same. The batched form issues
                # one strided DMA per head instead and moves the same bytes to the same places.
                # const-max uses the SAME batched path with dst_tile_w=_vw: the [V|1] layout only widens
                # the destination per-tile stride, so the d_head data columns still land in one strided
                # DMA/head and the memset ones column survives (the innermost run is d_head < _vw).
                if Sq % SQ_TILE == 0:
                    # ONE strided DMA per head over ALL kv tiles. Guarded on an exact tile split (the
                    # batched access pattern has no ragged-tail form).
                    for head_idx in range(h_start, h_end):
                        if _kvh:
                            for _c in range(2):
                                _hn = _H1 if _c else _H0
                                _v_copy_batched(V_res[head_idx], kv_src, _hn, _hn // SQ_TILE, SQ_TILE,
                                                (_c * _R1 + _hn) * _kv_cols + _v_base + head_idx * d_head,
                                                d_head, _kv_cols, dst_tile_w=_vw,
                                                dst_tile0=_c * (_H0 // SQ_TILE), pitch_tiles=num_kv_tiles_step)
                        else:
                            _v_copy_batched(V_res[head_idx], kv_src, Sq, num_kv_tiles_step, SQ_TILE,
                                            _v_flat0 + _v_base + head_idx * d_head, d_head, _kv_cols,
                                            dst_tile_w=_vw)
                else:
                    for kv_t in range(num_kv_tiles_step):
                        kv_start = kv_t * SQ_TILE
                        kv_sz = min(SQ_TILE, Sq - kv_start)
                        for head_idx in range(h_start, h_end):
                            ho = head_idx * d_head
                            nisa.dma_copy(dst=V_res[head_idx][:kv_sz, kv_t*_vw:kv_t*_vw+d_head],
                                          src=kv_src[(((_R1 + _H1 + kv_start - _H0) if kv_start >= _H0 else (_H0 + kv_start)) if _kvh else (_v_row0 + kv_start)):
                                                     (((_R1 + _H1 + kv_start - _H0) if kv_start >= _H0 else (_H0 + kv_start)) if _kvh else (_v_row0 + kv_start)) + kv_sz,
                                                     _v_base+ho:_v_base+ho+d_head], dge_mode=_DGE)

                if (_hop_after and _ring_prefetch == 1 and (step >= 1 or _hop_after0)
                        and (_hc0 + HEAD_CHUNK >= core_h_end if _SP_HOP_AFTER_LAST else _hc0 == core_h_start)
                        and step + 1 <= sp_size - 1):
                    if _SP_HOP_DEP:
                        _hd = h_end - 1
                        _wb_off = ((_H0 * _kv_cols) if _kvh else _v_flat0) + _v_base + _hd * d_head
                        nisa.dma_copy(dst=kv_src.ap(pattern=[[_kv_cols, 1], [1, 1]], offset=_wb_off),
                                      src=V_res[_hd][0:1, 0:1])
                    if _SP_RING_FP8:
                        _ring_hop(_ring_kv8[step % _num_kv_buf], _ring_kv8[(step + 1) % _num_kv_buf],
                                  sp_replica_group, _kv_rows, _ring_nch_n, _hsplit)
                    else:
                        _ring_hop(_ring_kv[step % _num_kv_buf], _ring_kv[(step + 1) % _num_kv_buf],
                                  sp_replica_group, _kv_rows, _ring_nch_n, _hsplit)

                # ---- Stage 4b (per step): same 3-stage software pipeline, KV span = Sq ----
                n_units = num_sq_tiles * (h_end - h_start)
                unit_sqt = [0] * n_units
                unit_head = [0] * n_units
                u = 0
                for sq_t in range(num_sq_tiles):
                    for head_idx in range(h_start, h_end):
                        unit_sqt[u] = sq_t
                        unit_head[u] = head_idx
                        u = u + 1
                # Score-pipeline depth 3: overlaps scores(i+2)/softmax(i+1)/pv(i).
                _SC_N = 3
                if _SCORES_BF16:
                    _sc_dt = out_dtype
                else:
                    _sc_dt = fp32
                sc_buf = [sbm.alloc_stack((SQ_TILE, num_kv_tiles_step * SKV_TILE), dtype=_sc_dt),
                          sbm.alloc_stack((SQ_TILE, num_kv_tiles_step * SKV_TILE), dtype=_sc_dt),
                          sbm.alloc_stack((SQ_TILE, num_kv_tiles_step * SKV_TILE), dtype=_sc_dt)]
                blkmax_buf = [sbm.alloc_stack((SQ_TILE, num_kv_blocks_step), dtype=fp32),
                              sbm.alloc_stack((SQ_TILE, num_kv_blocks_step), dtype=fp32),
                              sbm.alloc_stack((SQ_TILE, num_kv_blocks_step), dtype=fp32)]
                _scbf_dtype = out_dtype
                scbf_buf = [
                    sbm.alloc_stack((SQ_TILE, num_kv_tiles_step * SKV_TILE), dtype=_scbf_dtype),
                    sbm.alloc_stack((SQ_TILE, num_kv_tiles_step * SKV_TILE), dtype=_scbf_dtype),
                ]
                rsum_buf = [
                    sbm.alloc_stack((SQ_TILE, 1), dtype=fp32),
                    sbm.alloc_stack((SQ_TILE, 1), dtype=fp32),
                ]
                # Per-step negated row max (keyed like rsum_buf), readable after the softmax scope closes.
                nmax_buf = [
                    sbm.alloc_stack((SQ_TILE, 1), dtype=fp32),
                    sbm.alloc_stack((SQ_TILE, 1), dtype=fp32),
                ]
                if use_constmax:
                    # CONST-MAX: K-stationary flash, NO probs transpose. c_i is static across steps, so
                    # every step folds straight into out_acc/sum_acc (the same pure-add merge FIXSHIFT
                    # uses). WIDE: process each head's full Sq in one flash call. negmax_acc unused.
                    for head_idx in range(h_start, h_end):
                        # Explicit for-append: the NKI parser frontend rejects list comprehensions.
                        # The tracer frontend, which the Lite compile path uses by default,
                        # accepts them.
                        _out_h = []
                        _sum_h = []
                        for t in range(num_sq_tiles):
                            _out_h.append(out_acc[t * num_heads + head_idx])
                            _sum_h.append(sum_acc[t * num_heads + head_idx])
                        # qT and c_row are ONE contiguous (., Sq) buffer per head, so the flash
                        # slices each block's column window directly instead of gathering tiles.
                        _flash_constmax_step_wide(
                            _out_h, _sum_h, qT_all[head_idx], KT_res[head_idx], V_res[head_idx],
                            cm_qnrm_all[head_idx] if _cm_need_crow else None,
                            num_sq_tiles, sq_sizes, d_head, Sq, Sq, scale, sbm,
                            is_first=(step == 0), kv_dtype=out_dtype,
                            softmax_max=_CM_SOFTMAX_MAX, use_perrow=_cm_need_crow,
                            bhs=_bhs_ring, ones_kv=cm_ones_kvcol,
                        )
                    sbm.close_scope()  # ring-step scope
                    continue
                if n_units > 0:
                    s0 = unit_sqt[0]
                    h0 = unit_head[0]
                    _flash_scores(sc_buf[0], qT_res[s0 * num_heads + h0], KT_res[h0], d_head,
                                  sq_sizes[s0], Sq, scale, blkmax_buf[0])
                if n_units > 1:
                    s1 = unit_sqt[1]
                    h1 = unit_head[1]
                    _flash_scores(sc_buf[1 % _SC_N], qT_res[s1 * num_heads + h1], KT_res[h1], d_head,
                                  sq_sizes[s1], Sq, scale, blkmax_buf[1 % _SC_N])
                # FIXSHIFT: steps>0 exponentiate against the shift step 0 captured in negmax_acc, so no
                # per-shard row max is computed and the merge collapses to a plain add. Step 0's own row
                # max IS the shift.
                if n_units > 0:
                    _u0 = unit_sqt[0] * num_heads + unit_head[0]
                    _flash_softmax(scbf_buf[0], rsum_buf[0], sc_buf[0], blkmax_buf[0],
                                   sq_sizes[unit_sqt[0]], Sq, sbm, neg_max_out=nmax_buf[0],
                                   neg_shift_in=negmax_acc[_u0] if step > 0 else None)
                for i in range(n_units):
                    if i + 2 < n_units:
                        sj = unit_sqt[i + 2]
                        hj = unit_head[i + 2]
                        _flash_scores(sc_buf[(i + 2) % _SC_N], qT_res[sj * num_heads + hj], KT_res[hj],
                                      d_head, sq_sizes[sj], Sq, scale, blkmax_buf[(i + 2) % _SC_N])
                    if i + 1 < n_units:
                        _un = unit_sqt[i + 1] * num_heads + unit_head[i + 1]
                        _flash_softmax(scbf_buf[(i + 1) % 2], rsum_buf[(i + 1) % 2], sc_buf[(i + 1) % _SC_N],
                                       blkmax_buf[(i + 1) % _SC_N], sq_sizes[unit_sqt[i + 1]], Sq, sbm,
                                       neg_max_out=nmax_buf[(i + 1) % 2],
                                       neg_shift_in=negmax_acc[_un] if step > 0 else None)
                    sq_t = unit_sqt[i]
                    head_idx = unit_head[i]
                    sq_sz = sq_sizes[sq_t]
                    _ai = sq_t * num_heads + head_idx
                    _rs = rsum_buf[i % 2]
                    _nm = nmax_buf[i % 2]
                    if step == 0:
                        # Seed the accumulators: unnormalized probs @ V, plus this shard's raw stats.
                        _flash_pv(out_acc[_ai], scbf_buf[i % 2], _rs, V_res[head_idx], d_head, sq_sz,
                                  Sq, sbm, raw_out=True, bhs_out=_bhs_ring)
                        nisa.tensor_copy(sum_acc[_ai][:sq_sz, :1], _rs[:sq_sz, :1], engine=_COPY_ENG)
                        nisa.tensor_copy(negmax_acc[_ai][:sq_sz, :1], _nm[:sq_sz, :1], engine=_COPY_ENG)
                    else:
                        # FIXSHIFT merge: shared shift => addable; two adds replace the min/2-exp/2-rescale
                        # chain. negmax_acc untouched (holds the shared shift).
                        nisa.tensor_tensor(dst=sum_acc[_ai][:sq_sz, :1], data1=sum_acc[_ai][:sq_sz, :1],
                                           data2=_rs[:sq_sz, :1], op=nl.add)
                        _flash_pv(out_acc[_ai], scbf_buf[i % 2], _rs, V_res[head_idx], d_head, sq_sz,
                                  Sq, sbm, acc_add=True, bhs_out=_bhs_ring)
                sbm.close_scope()  # ring-step scope: frees KT_res/V_res + flash buffers for the next step

        # ---- Single final normalization, after the last shard: out = out_acc / sum_acc (exact over S) ----
        _core_inner = (core_h_end - core_h_start) * d_head
        _core_off = core_h_start * d_head
        for sq_t in range(num_sq_tiles):
            sq_start = sq_t * SQ_TILE
            sq_sz = sq_sizes[sq_t]
            sbm.open_scope(name="ring-normalize")
            if _bhs_ring:
                # BHS: out_acc is [d_head, sq]. The denominator varies per TOKEN, which is the FREE axis
                # here, so tensor_scalar's per-partition broadcast is the wrong axis. Mirror _flash_pv's
                # BHS divide: fold the gate on the partition axis, dma_transpose [sq,1] -> [1,sq], then
                # stream_shuffle_broadcast across the d_head partitions and elementwise-multiply.
                # Each head is written straight to out_hbm[b, head] -- no seq-major staging tile and
                # no [Sq, inner] transpose.
                _rb = sbm.alloc_stack((d_head, sq_sz), dtype=fp32)
                _rg = sbm.alloc_stack((sq_sz, 1), dtype=fp32)
                for head_idx in range(core_h_start, core_h_end):
                    _ai = sq_t * num_heads + head_idx
                    if use_constmax:
                        # const-max BHS already accumulated the denominator as [1, sq] (per-token on
                        # the FREE axis), so the reciprocal lands straight in the broadcast row with no
                        # [sq,1] -> [1,sq] dma_transpose. The gate is still partition-major [sq,1], so
                        # only the gate needs the transpose.
                        nisa.tensor_scalar(dst=sum_acc[_ai][0:1, :sq_sz], data=sum_acc[_ai][0:1, :sq_sz],
                                           op0=nl.maximum, operand0=1e-30)
                        nisa.reciprocal(_rb[0:1, :sq_sz], sum_acc[_ai][0:1, :sq_sz])
                        if use_gate:
                            _gt = sbm.alloc_stack((1, sq_sz), dtype=fp32)
                            nisa.dma_transpose(
                                _gt[:1, :sq_sz],
                                gate_res[sq_t][:sq_sz, head_idx - core_h_start:head_idx - core_h_start + 1])
                            nisa.tensor_tensor(_rb[0:1, :sq_sz], _rb[0:1, :sq_sz], _gt[0:1, :sq_sz],
                                               op=nl.multiply)
                    else:
                        nisa.reciprocal(_rg[:sq_sz, :1], sum_acc[_ai][:sq_sz, :1])
                        if use_gate:
                            nisa.tensor_tensor(
                                _rg[:sq_sz, :1], _rg[:sq_sz, :1],
                                gate_res[sq_t][:sq_sz, head_idx - core_h_start:head_idx - core_h_start + 1],
                                op=nl.multiply)
                        nisa.dma_transpose(_rb[:1, :sq_sz], _rg[:sq_sz, :1])
                    stream_shuffle_broadcast(_rb[0:1, :sq_sz], _rb[:d_head, :sq_sz])
                    _obhs = sbm.alloc_stack((d_head, sq_sz), dtype=out_dtype)
                    nisa.tensor_tensor(_obhs[:d_head, :sq_sz], out_acc[_ai][:d_head, :sq_sz],
                                       _rb[:d_head, :sq_sz], op=nl.multiply)
                    nisa.dma_copy(dst=out_hbm[b, head_idx, :d_head, sq_start:sq_start+sq_sz],
                                  src=_obhs[:d_head, :sq_sz], dge_mode=_DGE)
                sbm.close_scope()
                continue
            attn_tile = sbm.alloc_stack((sq_sz, _core_inner), dtype=out_dtype)
            recip = sbm.alloc_stack((sq_sz, 1), dtype=fp32)
            for head_idx in range(core_h_start, core_h_end):
                _ai = sq_t * num_heads + head_idx
                _lo = (head_idx - core_h_start) * d_head
                if use_constmax:
                    # const-max carries a STATIC max, so a genuinely all-underflow query row leaves
                    # sum_acc near 0 with no online-max floor to catch it. Clamp it before the reciprocal,
                    # as attention_const_max's _normalize does, but at 1e-30 rather than its 1e-9: a loud
                    # head's legitimate peaked-row sum can sit around e^-25 (~1e-11), and a 1e-9 floor
                    # would overwrite that valid value and rescale the row ~100x.
                    nisa.tensor_scalar(dst=sum_acc[_ai][:sq_sz, :1], data=sum_acc[_ai][:sq_sz, :1],
                                       op0=nl.maximum, operand0=1e-30)
                nisa.reciprocal(recip[:sq_sz, :1], sum_acc[_ai][:sq_sz, :1])
                if use_gate:
                    # Gate and softmax denominator are both per-(token, head) scalars: fold the gate
                    # into the reciprocal instead of taking a second pass over [sq_sz, d_head].
                    nisa.tensor_tensor(recip[:sq_sz, :1], recip[:sq_sz, :1],
                                       gate_res[sq_t][:sq_sz, head_idx - core_h_start:head_idx - core_h_start + 1],
                                       op=nl.multiply)
                nisa.tensor_scalar(dst=attn_tile[:sq_sz, _lo:_lo+d_head],
                                   data=out_acc[_ai][:sq_sz, :d_head],
                                   op0=nl.multiply, operand0=recip[:sq_sz, :1])
            nisa.dma_copy(dst=out_hbm[b, sq_start:sq_start+sq_sz, _core_off:_core_off+_core_inner],
                          src=attn_tile[:sq_sz, :_core_inner], dge_mode=_DGE)
            sbm.close_scope()
        sbm.close_scope()  # top scope
        return out_hbm

    # ===== Per-batch attention: each batch element attends only within itself. =====
    for b in range(B):
        qkv_2d = qkv_out_3d[b]    # [Sq, qkv_width] view for this batch (query shard; Sq==S at sp_size==1)
        for _hc0 in range(core_h_start, core_h_end, HEAD_CHUNK):
            h_start = _hc0
            h_end = min(_hc0 + HEAD_CHUNK, core_h_end)
            my_inner = (h_end - h_start) * d_head
            out_off = h_start * d_head
            sbm.open_scope(name="batch")

            # ===== Stage 3: KV prep -- build resident KT_res[h] [d_head, S] and V_res[h] over the FULL S,
            # both RESIDENT so flash never reloads K/V. SP: from the gathered buffers (K normed+roped, V
            # raw) -- transpose K, load V. non-SP: from qkv_2d, norm + split-RoPE inline. =====
            KT_res = [None] * num_heads
            V_res = [None] * num_heads
            for _h in range(h_start, h_end):
                KT_res[_h] = sbm.alloc_stack((d_head, S), dtype=out_dtype)
                V_res[_h] = sbm.alloc_stack((P_TILE, num_kv_tiles * d_head), dtype=out_dtype)
            _v_batched = False
            if use_sp:
                # K: one wide transpose per head over the full gathered span.
                for head_idx in range(h_start, h_end):
                    _k_transpose_batched(KT_res[head_idx], k_full_hbm, 0, S,
                                         head_idx * d_head, d_head)
                # V: pmax-bound tile but the transfer is not (see _v_copy_batched).
                if S % SQ_TILE == 0:
                    for head_idx in range(h_start, h_end):
                        _v_copy_batched(V_res[head_idx], v_full_hbm, S, num_kv_tiles, SQ_TILE,
                                        head_idx * d_head, d_head, inner)
                    _v_batched = True
            for sq_t in range(num_kv_tiles):
                sq_start = sq_t * SQ_TILE
                sq_sz = min(SQ_TILE, S - sq_start)
                sbm.open_scope(name="kv-prep")

                if use_sp:
                    # K already normed+roped in k_full_hbm (transposed above); V raw in v_full_hbm.
                    for head_idx in range(h_start, h_end):
                        ho = head_idx * d_head
                        if not _v_batched:
                            nisa.dma_copy(dst=V_res[head_idx][:sq_sz, sq_t*d_head:sq_t*d_head+d_head],
                                          src=v_full_hbm[sq_start:sq_start+sq_sz, ho:ho+d_head], dge_mode=_DGE)
                    sbm.close_scope()
                    continue

                # ---- non-SP path: K from this rank's fused QKV output, normed + roped here ----
                k_tile = sbm.alloc_stack((sq_sz, inner), dtype=fp32)
                nisa.dma_copy(dst=k_tile[:sq_sz, :inner], src=qkv_2d[sq_start:sq_start+sq_sz, inner:2*inner], dge_mode=_DGE)
                kn_tile = sbm.alloc_stack((sq_sz, inner), dtype=fp32)
                # TP: use the all_reduced global sum(K^2) (col 1); else fold the local sumsq (None).
                k_sqsum_sb = None
                if use_tp:
                    k_sqsum_sb = sbm.alloc_stack((sq_sz, 1), dtype=fp32)
                    nisa.dma_copy(dst=k_sqsum_sb[:sq_sz, :1], src=_k_red_t[b, sq_start:sq_start+sq_sz, _k_red_c:_k_red_c+1], dge_mode=_DGE)
                _apply_rms_norm_tiled(kn_tile, k_tile, kg_sb, k_sqsum_sb, eps_bias_sb, sq_sz, inner, inv_inner_full, sbm)

                # RoPE writes back into k_tile (dead after norm). ONE strided DMA per cache.
                d_half = d_head // 2
                _n_h = h_end - h_start
                rope_tmp = sbm.alloc_stack((sq_sz, _n_h * d_half), dtype=fp32)
                cos_all = sbm.alloc_stack((sq_sz, _n_h * d_half), dtype=fp32)
                sin_all = sbm.alloc_stack((sq_sz, _n_h * d_half), dtype=fp32)
                _src_off = h_start * Sq * d_half + sq_start * d_half
                _src_pat = [[d_half, sq_sz], [Sq * d_half, _n_h], [1, d_half]]
                _dst_pat = [[_n_h * d_half, sq_sz], [d_half, _n_h], [1, d_half]]
                nisa.dma_copy(dst=cos_all.ap(pattern=_dst_pat, offset=0),
                              src=cos_cache.ap(pattern=_src_pat, offset=_src_off))
                nisa.dma_copy(dst=sin_all.ap(pattern=_dst_pat, offset=0),
                              src=sin_cache.ap(pattern=_src_pat, offset=_src_off))
                # Batched split RoPE for this chunk's whole head block (6 WIDE ops vs 6*_n_h narrow).
                _apply_split_rope_block(k_tile, kn_tile, cos_all, sin_all, rope_tmp,
                                        sq_sz, num_heads, d_head, h_start, _n_h)
                # Per head: transpose K -> KT_res[h]; load V tile -> V_res[h].
                for head_idx in range(h_start, h_end):
                    ho = head_idx * d_head
                    kr_bf = sbm.alloc_stack((sq_sz, d_head), dtype=out_dtype)
                    nisa.tensor_copy(kr_bf[:sq_sz, :d_head], k_tile[:sq_sz, ho:ho+d_head])  # fp32->bf16 for dma_transpose
                    nisa.dma_transpose(KT_res[head_idx][:d_head, sq_start:sq_start+sq_sz], kr_bf[:sq_sz, :d_head])
                    nisa.dma_copy(dst=V_res[head_idx][:sq_sz, sq_t*d_head:sq_t*d_head+d_head],
                                  src=qkv_2d[sq_start:sq_start+sq_sz, 2*inner+ho:2*inner+ho+d_head])
                sbm.close_scope()

            # ===== Stage 4a: Q norm+RoPE+transpose for EVERY Sq-tile into RESIDENT qT_res (bf16), so the
            # flash loop's only dependency is qT_res -- which lets Stage 4b software-pipeline the score
            # matmuls. SP already built qT_res above (in the all_gather shadow); non-SP builds now.
            # Flat store indexed qT_res[sq_t * num_heads + head_idx]. The NKI parser frontend
            # rejects nested comprehensions. The tracer frontend, which the Lite compile path uses
            # by default, accepts them. =====
            if not use_sp:
                qT_res = [None] * (num_sq_tiles * num_heads)
                sq_sizes = [0] * num_sq_tiles
                for sq_t in range(num_sq_tiles):
                    sq_start = sq_t * SQ_TILE
                    sq_sz = min(SQ_TILE, Sq - sq_start)   # query tiles span the SHARD (Sq), not full S
                    sq_sizes[sq_t] = sq_sz
                    for _h in range(h_start, h_end):
                        qT_res[sq_t * num_heads + _h] = sbm.alloc_stack((d_head, sq_sz), dtype=out_dtype)

                    sbm.open_scope(name="q-prep")
                    # Q RMS-norm + split RoPE. tp_size==1 folds the sumsq inside _apply_rms_norm_tiled;
                    # TP uses the all_reduced global sum(Q^2) (col 0).
                    q_tile = sbm.alloc_stack((sq_sz, inner), dtype=fp32)
                    nisa.dma_copy(dst=q_tile[:sq_sz, :inner], src=qkv_2d[sq_start:sq_start+sq_sz, 0:inner], dge_mode=_DGE)
                    qn_tile = sbm.alloc_stack((sq_sz, inner), dtype=fp32)
                    q_sqsum_sb = None
                    if use_tp:
                        q_sqsum_sb = sbm.alloc_stack((sq_sz, 1), dtype=fp32)
                        nisa.dma_copy(dst=q_sqsum_sb[:sq_sz, :1], src=_q_red_t[b, sq_start:sq_start+sq_sz, _q_red_c:_q_red_c+1], dge_mode=_DGE)
                    _inv = inv_inner_full
                    _apply_rms_norm_tiled(qn_tile, q_tile, qg_sb, q_sqsum_sb, eps_bias_sb, sq_sz, inner, _inv, sbm)
                    # ONE strided DMA per cache for this chunk's head range.
                    d_half = d_head // 2
                    _n_h = h_end - h_start
                    rope_tmp = sbm.alloc_stack((sq_sz, _n_h * d_half), dtype=fp32)
                    cos_all = sbm.alloc_stack((sq_sz, _n_h * d_half), dtype=fp32)
                    sin_all = sbm.alloc_stack((sq_sz, _n_h * d_half), dtype=fp32)
                    _src_off = h_start * Sq * d_half + sq_start * d_half
                    _src_pat = [[d_half, sq_sz], [Sq * d_half, _n_h], [1, d_half]]
                    _dst_pat = [[_n_h * d_half, sq_sz], [d_half, _n_h], [1, d_half]]
                    nisa.dma_copy(dst=cos_all.ap(pattern=_dst_pat, offset=0),
                                  src=cos_cache.ap(pattern=_src_pat, offset=_src_off))
                    nisa.dma_copy(dst=sin_all.ap(pattern=_dst_pat, offset=0),
                                  src=sin_cache.ap(pattern=_src_pat, offset=_src_off))
                    # Batched split RoPE for this chunk's whole head block (6 WIDE ops vs 6*_n_h narrow).
                    _apply_split_rope_block(q_tile, qn_tile, cos_all, sin_all, rope_tmp,
                                            sq_sz, num_heads, d_head, h_start, _n_h)
                    # fp32 q_tile -> bf16 -> DMA transpose into resident qT_res
                    for head_idx in range(h_start, h_end):
                        ho = head_idx * d_head
                        qr_bf = sbm.alloc_stack((sq_sz, d_head), dtype=out_dtype)
                        nisa.tensor_copy(qr_bf[:sq_sz, :d_head], q_tile[:sq_sz, ho:ho+d_head],
                                         engine=_COPY_ENG)
                        nisa.dma_transpose(qT_res[sq_t * num_heads + head_idx][:d_head, :sq_sz], qr_bf[:sq_sz, :d_head])
                    sbm.close_scope()  # free q-prep working set; qT_res stays resident

            # ===== Stage 4b: 3-stage software-pipelined flash SDPA over the flat (Sq-tile, head) unit
            # list. Per iteration i: scores(i+2) [PE], softmax(i+1) [Vector+Scalar], pv(i) [DMA+PE];
            # softmax and PV hit different engines, so overlapping them recovers cross-engine overlap.
            # Flat unit list as two parallel int lists (no comprehensions). =====
            n_units = num_sq_tiles * (h_end - h_start)   # heads in THIS chunk (<=HEAD_CHUNK)
            unit_sqt = [0] * n_units
            unit_head = [0] * n_units
            u = 0
            for sq_t in range(num_sq_tiles):
                for head_idx in range(h_start, h_end):
                    unit_sqt[u] = sq_t
                    unit_head[u] = head_idx
                    u = u + 1

            # attn_res packs this core's per-head outputs along the free (inner) axis for the BSH write.
            attn_res = [None] * num_sq_tiles
            for sq_t in range(num_sq_tiles):
                if not bhs_out:
                    # Seq-major staging only: bhs_out writes each head's plane straight to HBM.
                    attn_res[sq_t] = sbm.alloc_stack((sq_sizes[sq_t], my_inner), dtype=out_dtype)
            # THREE rotating raw-score buffers (distinct physical SBUF for the 2-stage gap, no anti-dep).
            if _SCORES_BF16:
                _sc_dt = out_dtype
            else:
                _sc_dt = fp32
            sc_buf = [
                sbm.alloc_stack((SQ_TILE, num_kv_tiles * SKV_TILE), dtype=_sc_dt),
                sbm.alloc_stack((SQ_TILE, num_kv_tiles * SKV_TILE), dtype=_sc_dt),
                sbm.alloc_stack((SQ_TILE, num_kv_tiles * SKV_TILE), dtype=_sc_dt),
            ]
            # THREE rotating per-block-max buffers, keyed identically to sc_buf (filled by _flash_scores).
            # Block width is F_TILE unless LTX2_FLASH_RETILE on gen4; the count must match _flash_scores' count.
            num_kv_blocks = div_ceil(S, _score_block_width())
            blkmax_buf = [
                sbm.alloc_stack((SQ_TILE, num_kv_blocks), dtype=fp32),
                sbm.alloc_stack((SQ_TILE, num_kv_blocks), dtype=fp32),
                sbm.alloc_stack((SQ_TILE, num_kv_blocks), dtype=fp32),
            ]
            # TWO rotating probs/row_sum buffers: softmax(i+1) writes one while pv(i) reads the other.
            _scbf_dtype = out_dtype
            scbf_buf = [
                sbm.alloc_stack((SQ_TILE, num_kv_tiles * SKV_TILE), dtype=_scbf_dtype),
                sbm.alloc_stack((SQ_TILE, num_kv_tiles * SKV_TILE), dtype=_scbf_dtype),
            ]
            rsum_buf = [
                sbm.alloc_stack((SQ_TILE, 1), dtype=fp32),
                sbm.alloc_stack((SQ_TILE, 1), dtype=fp32),
            ]

            # prologue: scores(0); scores(1); softmax(0), all inlined. The NKI parser frontend
            # rejects a direct call of a def nested in the kernel. The tracer frontend, which the
            # Lite compile path uses by default, accepts it.
            if n_units > 0:
                s0 = unit_sqt[0]
                h0 = unit_head[0]
                _flash_scores(sc_buf[0], qT_res[s0 * num_heads + h0], KT_res[h0], d_head, sq_sizes[s0], S, scale, blkmax_buf[0])
            if n_units > 1:
                s1 = unit_sqt[1]
                h1 = unit_head[1]
                _flash_scores(sc_buf[1 % 3], qT_res[s1 * num_heads + h1], KT_res[h1], d_head, sq_sizes[s1], S, scale, blkmax_buf[1 % 3])
            if n_units > 0:
                _flash_softmax(scbf_buf[0], rsum_buf[0], sc_buf[0], blkmax_buf[0], sq_sizes[unit_sqt[0]], S, sbm)
            for i in range(n_units):
                if i + 2 < n_units:
                    # PE: scores(i+2)
                    sj = unit_sqt[i + 2]
                    hj = unit_head[i + 2]
                    _flash_scores(sc_buf[(i + 2) % 3], qT_res[sj * num_heads + hj], KT_res[hj],
                                  d_head, sq_sizes[sj], S, scale, blkmax_buf[(i + 2) % 3])
                if i + 1 < n_units:
                    # Vector+Scalar: softmax(i+1) overlaps pv(i) below
                    _flash_softmax(scbf_buf[(i + 1) % 2], rsum_buf[(i + 1) % 2], sc_buf[(i + 1) % 3],
                                   blkmax_buf[(i + 1) % 3], sq_sizes[unit_sqt[i + 1]], S, sbm)
                sq_t = unit_sqt[i]
                head_idx = unit_head[i]
                sq_sz = sq_sizes[sq_t]
                local_o = (head_idx - h_start) * d_head
                # bhs_out flips the PV output orientation: [d_head, sq] (head on partition)
                # instead of [sq, d_head]. _flash_pv allocates its PSUM accordingly.
                head_out = sbm.alloc_stack((d_head, sq_sz) if bhs_out else (sq_sz, d_head),
                                           dtype=out_dtype)
                # gate_res is indexed by this CORE's head slice; _flash_pv folds it into the /row_sum.
                _gc = None
                if use_gate:
                    _gcl = head_idx - core_h_start
                    _gc = gate_res[sq_t][:sq_sz, _gcl:_gcl+1]
                _flash_pv(head_out, scbf_buf[i % 2], rsum_buf[i % 2], V_res[head_idx], d_head, sq_sz, S, sbm,
                          gate_col=_gc, bhs_out=bhs_out)
                if bhs_out:
                    # head_out is [d_head, sq_sz] (head on the partition axis). Write this head's
                    # plane straight to HBM -- heads cannot stack on partitions (my_inner > 128),
                    # so there is no seq-major staging tile and no [Sq, inner] transpose. Mirrors
                    # audio_cross_attention_ltx2's head_first_out path.
                    sq_start = sq_t * SQ_TILE
                    nisa.dma_copy(dst=out_hbm[b, head_idx, :d_head, sq_start:sq_start+sq_sz],
                                  src=head_out[:d_head, :sq_sz], dge_mode=_DGE)
                else:
                    nisa.tensor_copy(attn_res[sq_t][:sq_sz, local_o:local_o+d_head], head_out[:sq_sz, :d_head],
                                     engine=_COPY_ENG)
                    # Emit this tile once its last head on this core is done.
                    if head_idx == h_end - 1:
                        sq_start = sq_t * SQ_TILE
                        nisa.dma_copy(dst=out_hbm[b, sq_start:sq_start+sq_sz, out_off:out_off+my_inner],
                                      src=attn_res[sq_t][:sq_sz, :my_inner], dge_mode=_DGE)
            sbm.close_scope()  # batch scope

    sbm.close_scope()  # top scope
    return out_hbm
