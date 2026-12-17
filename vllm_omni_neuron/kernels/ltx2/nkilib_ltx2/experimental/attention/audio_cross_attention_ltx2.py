# SPDX-License-Identifier: Apache-2.0
"""Fused LTX-2 AUDIO cross-attention megakernel (dim_head=64) for a single TP rank.

Purpose: run the LTX-2 audio / AV-cross attentions (dim_head=64, 32 heads, inner=2048) on
device. The general ``attention_cte`` flash kernel corrupts the audio output in-graph at
TP<16 (heads_per_rank>2), and the torch SDPA alternative runs the whole projection -> QK-norm ->
RoPE -> gather -> SDPA chain in eager torch inside the compiled graph, with a graph break
and per-op dispatch.

This kernel does the ENTIRE pre-o-proj cross-attention on device in ONE NKI program:

    Q  = hidden_q  @ w_q  (+ q_bias)            # column-parallel query proj
    KV = hidden_kv @ w_kv (+ k_bias|v_bias)     # fused K|V proj
    Q  = rms_norm(Q over inner) * q_gamma       # all-head QK RMS-norm (TP: all_reduce sqsum)
    K  = rms_norm(K over inner) * k_gamma
    Q  = split_rope(Q, q_cos, q_sin)            # independent Q-RoPE over T (optional)
    K  = split_rope(K, k_cos, k_sin)            # independent K-RoPE over S (optional)
    out = softmax(scale * Q @ K^T) @ V          # non-causal SDPA, full [Tq, S] scores
    out = out * gate                            # optional per-head output gate (2*sigmoid)

    # o-proj (+ all_reduce) + o_bias are applied by the caller; this kernel returns the
    # PRE-o-proj attention. The gate is applied here when the caller supplies it or its weight
    # (see ``gate`` / ``q_gate_weight``); otherwise the caller applies it.

Design notes:
- It uses seq-major I/O and is specialized to the audio geometry. The flash/QK-norm/RoPE
  helpers follow the video megakernel's (``attention_ltx2``).
- No online-softmax rescale is needed: the full [Tq, S] score row of a query tile is kept in
  SBUF, which bounds the KV span S of one call.
- Dq_model (query hidden) and Dkv_model (context hidden) may differ (A2V: Q=video 4096,
  KV=audio 2048; V2A: Q=audio 2048, KV=video 4096; text-cross: 2048/2048).
- LNC head-sharding: heads split across the ``nl.num_programs(0)`` SPMD cores so the
  two physical LNC2 cores each own half the heads (matches the audio-self head-shard).
- Gate fold + head-first output (``gate`` / ``head_first_out``): with the gate applied
  outside and a seq-major return, the caller must gate the output and then flip it to the
  [H, D, S] layout of a BNdS o-projection -- which materializes the gated tensor in HBM and
  reads it straight back one instruction later. The two-core barrier ordering that
  write-then-read is exposed idle between this kernel and the o-proj. Folding the gate into
  the PV divide and emitting head-first removes the flip, the round-trip, and the barrier.
- In-kernel gate PROJECTION (``q_gate_weight``): the gate's own input is the AdaLN-modulated
  query, so while the projection stays outside, the caller must materialize that modulated
  activation and the ``q_adaln_*`` fold duplicates it rather than removing it. Projecting the
  gate here -- with gamma folded into the gate weight and beta into its bias -- is what lets
  ``hidden_q`` be the RAW hidden and the modulated tensor never exist.

This copy has no ``audio_cross_kv_prologue`` kernel. That kernel projected the K|V shard of a
rank and all-gathered it, for a call of this kernel with ``kv_projected``. Nothing in the plugin
calls it. See vllm_omni_neuron/kernels/ltx2/nkilib_ltx2/__init__.py.

This copy of output_projection_cte has no BNdS path. Thus no o-projection in this copy reads
the [H, D, S] output of ``head_first_out``.
"""

from __future__ import annotations

import os
from typing import Optional

# Read the V-stationary opt-in ONCE at import time (module level, NOT inside the @nki.jit body --
# the NKI parser frontend rejects os.environ.get() in a kernel body; the tracer frontend accepts
# it). Each run is a fresh process, so the import-time read picks up that run's env.
_PV_VSTATIONARY_ENV = os.environ.get("LTX2_ACX_PV_VSTATIONARY") == "1"

# WIDE V-stationary PV opt-in (mutually independent of _PV_VSTATIONARY_ENV; if both set, WIDE wins).
# The naive per-unit V-stationary above deletes the bhs_out output nc_transpose but reloads a full
# d_head-wide V as the STATIONARY operand once PER (t-tile, head) unit -- and V[head] is identical
# across all of a head's t-tiles, so that is num_t_tiles-fold redundant LDWEIGHTS, which can cost as
# much as the deleted transpose saves. This WIDE path instead processes a head OUTER of
# its t-tiles: it stages ALL the head's t-tiles' pre-normalized, transposed probs into one wide
# [kv, T] buffer, then runs the PV as a handful of V-stationary matmuls whose MOVING operand is the
# full query axis (up to gemm_moving_fmax=512 wide). V[head, kv-sub] is then loaded as weights ONCE
# per (head, kv-sub, query-chunk) instead of once per (t-tile, head, kv-sub) -- mirroring
# attention_cte's _pv_large_tile_impl, which is V-stationary + wide-Q-moving and issues no output
# transpose. Default OFF => byte-identical; only active under use_tuned_flash (d_head>=P_TILE, or
# LTX2_ACX_WIDE_D64=1) and head_first_out, so the plain-flash and seq-major paths never see it.
_PV_WIDE_ENV = os.environ.get("LTX2_ACX_PV_WIDE") == "1"

# Q projection straight into SBUF, skipping the q_hbm round-trip (see the q_sb allocation below).
_Q_SBUF_ENV = os.environ.get("LTX2_ACX_QSBUF") == "1"

# Fused K|V projection straight into SBUF (same idea as _Q_SBUF_ENV, on the K|V side).
_KV_SBUF_ENV = os.environ.get("LTX2_ACX_KVSBUF") == "1"
# Allow the TUNED (and hence WIDE) flash schedule at d_head < 128 (by default only d_head >= 128 takes
# it). The audio window is DMA-bound at small shapes, but at the LTX-2 model shapes the d_head=64
# sites are latency-bound with tiny per-unit matmuls, which is what the wide schedule amortizes, so
# the opt-in can help there.
_WIDE_D64_ENV = os.environ.get("LTX2_ACX_WIDE_D64") == "1"
# Size the head-transpose PSUM batch by the DST DTYPE rather than assuming fp32 words: a 2KB PSUM
# bank holds 1024 bf16 elements, not 512, so a bf16 destination fits twice as many heads per tile
# (one drain for all 8 heads instead of two).
_XPOSE_G2X_ENV = os.environ.get("LTX2_ACX_XPOSE_G2X") == "1"

# LTX2_ACX_PROBST_BATCH=G (default 8): drain G probs-transpose PSUM sub-tiles in ONE wide tensor_copy
# instead of one narrow copy per KV tile. See the comment in _flash_pv. G=8 is one full 2KB bf16 PSUM
# bank. Bit-identical -- it only reduces the number of drain instructions.
# Set LTX2_ACX_PROBST_BATCH=1 for one drain per KV tile.
_PROBST_BATCH = max(1, int(os.environ.get("LTX2_ACX_PROBST_BATCH", "8")))

# Fold the per-head output gate into the PV output scale instead of into the softmax reciprocal.
# _flash_pv normalizes with tensor_scalar(pv_ps * recip), and nisa.tensor_scalar takes a SECOND
# per-partition operand for free -- so passing gate_col as operand1 applies (pv * recip) * gate in
# the SAME instruction and deletes the separate [Sq,1] tensor_tensor(recip, gate) entirely.
# Reassociates one fp32 multiply ((r*g)*pv -> (pv*r)*g), so it is NOT bit-identical -- the same
# caveat _flash_pv already documents for folding the gate into the divide at all.
_GATE_IN_SCALE_ENV = os.environ.get("LTX2_ACX_GATE_IN_SCALE") == "1"

import nki
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl
from nki.collectives import ReplicaGroup

from ...core.utils.kernel_assert import kernel_assert
from ...core.utils.kernel_helpers import div_ceil
from ...core.utils.allocator import create_auto_alloc_manager
from ...core.utils.stream_shuffle_broadcast import stream_shuffle_broadcast
from ...core.utils.logging import get_logger
from ...core.qkv.qkv import qkv
from ...core.utils.common_types import QKVOutputLayout, NormType

# Hardware tile limits
P_TILE = nl.tile_size.pmax              # partition (contraction) dim tile (128)
F_TILE = min(nl.tile_size.gemm_moving_fmax, 512)
SQ_TILE = nl.tile_size.pmax             # sequence Q-tile (partition dim, <= 128)
SKV_TILE = nl.tile_size.pmax            # sequence KV-tile for flash attention (partition dim, <= 128)


def _transpose_heads_batched(dst_3d, src_sb, rows: int, d_head: int, n_heads: int):
    """Transpose ``n_heads`` [rows, d_head] head slices of ``src_sb`` into ``dst_3d`` [d_head, n, rows].

    ``nc_transpose`` runs on the (spare-capacity) Tensor engine, but every result must be
    drained PSUM->SBUF by a ``tensor_copy`` on the Vector engine, which here already carries
    RMS-norm and RoPE. Issuing one NARROW [d_head, rows] drain per head made the drain count
    scale with the head count. Instead transpose the whole head block into ONE contiguous
    [d_head, n_heads, rows] PSUM tile and drain it in a SINGLE wide copy -- n_heads-fold fewer
    Vector instructions for the same bytes. Bit-identical: same transposed values, same dtype.

    Two constraints bound the batch size. A PSUM bank holds 2KB per partition = 512 fp32
    words, so at most ``512 // rows`` heads fit in one tile. And bf16 PSUM sub-tile writes must
    be 4-byte (even-element) aligned, so odd ``rows`` cannot be sub-tiled at all -- those tiles
    fall back to one transpose + one narrow drain per head (the same instruction count as
    before, just no batching win).
    """
    if rows % 2 != 0:
        for k in range(n_heads):
            hb = k * d_head
            t_ps = nl.ndarray((d_head, rows), dtype=dst_3d.dtype, buffer=nl.psum)
            nisa.nc_transpose(t_ps[:d_head, :rows], src_sb[:rows, hb:hb + d_head])
            nisa.tensor_copy(dst_3d[:d_head, k, :rows], t_ps[:d_head, :rows])
        return
    psum_words = 512
    if _XPOSE_G2X_ENV and (dst_3d.dtype == nl.bfloat16 or dst_3d.dtype == nl.float16):
        psum_words = 1024
    group = max(1, min(n_heads, psum_words // rows))
    for g0 in range(0, n_heads, group):
        g = min(group, n_heads - g0)
        t_ps = nl.ndarray((d_head, g, rows), dtype=dst_3d.dtype, buffer=nl.psum)
        for k in range(g):
            hb = (g0 + k) * d_head
            nisa.nc_transpose(t_ps[:d_head, k, :rows], src_sb[:rows, hb:hb + d_head])
        nisa.tensor_copy(dst_3d[:d_head, g0:g0 + g, :rows], t_ps[:d_head, :g, :rows])


def _apply_rms_norm_tiled(out_sb, x_sb, gamma_sb, sqsum_sb, eps_bias_sb, S: int, inner: int,
                          inv_inner_full: float, sbm, col_off: int = 0, col_width: int = None):
    """out = x * rsqrt(sqsum * inv_inner_full + eps) * gamma. sqsum_sb None => fold local sumsq.

    The rsqrt scale is a per-token scalar and gamma is per-column, so the output multiply is
    column-independent: with LNC head-sharding (n_prgs>1) each core only needs its own head
    columns [col_off, col_off+col_width) downstream (RoPE + cast read only that block), so we
    apply the scale/gamma over just that window -- bit-identical, but halving the dominant
    Vector work on-device. The sum-of-squares (RMS denominator) is still over the FULL inner
    (all heads); under TP it is supplied externally so no local reduction runs here at all.

    gamma_sb is the caller's [P_TILE, inner] tile with gamma ALREADY broadcast across all 128
    partitions (qg_sb/kg_sb). Since S <= P_TILE, we read gamma_sb[:S, cols] directly instead of
    re-materializing a per-call (S, inner) fp32 broadcast scratch (that full-width alloc + its
    dma_copy/stream_shuffle_broadcast add SBUF pressure that spills to
    qGpSimdSpillReload0 and stalls GpSimd at kernel entry). The per-token rsqrt scale and the
    per-column gamma multiply are then FUSED into one scalar_tensor_tensor -- (x * scale) * gamma
    at ~one tensor_tensor's latency -- halving the RMS-norm output Vector op count. Bit-identical:
    same fp32 math, gamma_sb is already the broadcast tile.
    """
    if col_width is None:
        col_width = inner
    if sqsum_sb is None:
        sqsum_sb = sbm.alloc_stack((S, 1), dtype=nl.float32)
        x_sq_scratch = sbm.alloc_stack((S, inner), dtype=nl.float32)
        nisa.activation(
            dst=x_sq_scratch[:S, :inner], op=nl.square, data=x_sb[:S, :inner],
            reduce_op=nl.add, reduce_res=sqsum_sb[:S, :1], reduce_cmd=nisa.reduce_cmd.reset_reduce,
        )
    nisa.activation(
        dst=sqsum_sb[:S, :1], op=nl.rsqrt, data=sqsum_sb[:S, :1],
        bias=eps_bias_sb[:S, :1], scale=inv_inner_full,
    )
    for free_off in range(col_off, col_off + col_width, F_TILE):
        f_sz = min(F_TILE, col_off + col_width - free_off)
        nisa.scalar_tensor_tensor(
            dst=out_sb[:S, free_off:free_off + f_sz], data=x_sb[:S, free_off:free_off + f_sz],
            op0=nl.multiply, operand0=sqsum_sb[:S, :1],
            op1=nl.multiply, operand1=gamma_sb[:S, free_off:free_off + f_sz],
        )


def _apply_split_rope_block(dst_sb, src_sb, cos_pk, sin_pk, tmp3, S: int, num_heads: int,
                            d_head: int, h_start: int, heads: int):
    """Vectorized split RoPE over a CONTIGUOUS block of ``heads`` heads at once.

    Replaces the per-head 6-op inner loop (6 narrow d_half-wide tensor_tensor ops per head)
    with 6 WIDE ops covering the whole head block, cutting RoPE instruction count by
    ``heads`` x. The kernel is instruction-count/latency bound, not throughput bound, so
    fewer/wider ops is the win even at constant element throughput.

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


def _row_to_column(dst_col, src_row_sb, n_chunks: int):
    """[1, n_chunks*P_TILE] SBUF row -> [P_TILE, n_chunks] column-major SBUF tile, on the PE.

    Turns a per-model-dim parameter ROW (AdaLN gamma / beta, laid out along the free axis) into a
    tile whose PARTITION axis is the model dim -- the axis the gate weight contracts over. That is
    what lets the AdaLN modulate fold into the gate WEIGHT (a per-partition scale) instead of
    needing a [tokens, D_model] partition broadcast of gamma, which is only expressible via DMA
    and would cost more than the modulate it replaces. Runs once per kernel invocation:
    ``n_chunks`` [1, 128] -> [128, 1] ``nc_transpose``es on the PE, ~free.
    """
    for c in range(n_chunks):
        # nc_transpose (gen3+) requires dst.dtype == data.dtype.
        ps = nl.ndarray((P_TILE, 1), dtype=src_row_sb.dtype, buffer=nl.psum)
        nisa.nc_transpose(ps[:P_TILE, :1], src_row_sb[0:1, c * P_TILE:(c + 1) * P_TILE])
        nisa.tensor_copy(dst_col[:P_TILE, c:c + 1], ps[:P_TILE, :1])


def _gate_logits_tile(dst_sb, x_sb, wg_sb, gb_bc_sb, r_col, rows: int, n_chunks: int,
                      h_start: int, n_heads_out: int, sbm):
    """gate = 2 * sigmoid(r * (x @ Wg') + b') for one t-tile, into ``dst_sb`` [rows, n_heads_out].

    ``x_sb`` is the RAW (un-modulated) query hidden [rows, n_chunks*P_TILE]; ``wg_sb``
    [P_TILE, n_chunks, num_heads] is the gate weight ALREADY pre-scaled by the AdaLN gamma;
    ``gb_bc_sb`` is the partition-broadcast effective bias (gate bias + ``beta @ Wg``); ``r_col``
    [rows, 1] is the per-token RMS reciprocal (None when the caller pre-modulated, i.e. no AdaLN
    fold). See the ``q_gate_weight`` docstring for why the modulate factors out this way.

    x must be transposed to put the model dim on the partition (contraction) axis; that is the
    only non-trivial work here. The matmuls are ``n_chunks`` accumulating [P_TILE, rows] x
    [P_TILE, num_heads] products -- the gate projection is only ``num_heads`` columns wide, so the
    whole thing is ~1/64th of the flops of the expanded [D_model, inner] matmul torch runs.
    """
    sbm.open_scope(name="gate-proj")
    xT_blk = sbm.alloc_stack((P_TILE, n_chunks, rows), dtype=x_sb.dtype)
    _transpose_heads_batched(xT_blk, x_sb, rows, P_TILE, n_chunks)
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


def _flash_scores(sc, qT_res, KT_res_h, d_head: int, Sq: int, S_full: int, neg_scale: float, rowmin):
    """PE-only: scores = Q^T @ K, drained into the SBUF score row ``sc`` as ``neg_scale``*scores.

    The drain is a ``tensor_scalar_reduce``, which applies the scale AND a free-axis reduction in one
    pass, so it also lands each block's minimum in ``rowmin[:, blk]`` -- exactly the softmax bias.
    That deletes a whole full-width elementwise pass over [Sq, S_full] downstream: the separate
    row-max ``tensor_reduce``, which is throughput-bound on Vector at ~1 element/cycle/lane and
    would be a third of the flash window's elementwise work.

    Exact, not approximate: ``neg_scale`` is -scale and the reduce is MIN, and since x -> -scale*x is
    monotonically DECREASING with fp32 rounding monotone and sign-symmetric,
    min_j round(-scale*s_j) == round(-scale*max_j s_j). The exp then runs with scale=-1.0 on the
    negated row, and -1.0 * round(-scale*s) == round(scale*s) exactly, so the probs and row_sum are
    bit-identical to a rowmax + (*-scale) + exp(*scale) chain.

    Per-block minima go to their own column (reset_reduce every block) and are combined by one tiny
    reduce in ``_softmax_bias_from_rowmin`` -- deliberately NOT by chaining reduce_cmd across
    instructions, because the Vector accumulator registers are shared and the software pipeline
    interleaves units.
    """
    KV_BLOCK = F_TILE
    num_kv_blocks = div_ceil(S_full, KV_BLOCK)
    for blk in range(num_kv_blocks):
        blk_start = blk * KV_BLOCK
        blk_sz = min(KV_BLOCK, S_full - blk_start)
        sc_ps = nl.ndarray((Sq, blk_sz), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(sc_ps[:Sq, :blk_sz], qT_res[:d_head, :Sq], KT_res_h[:d_head, blk_start:blk_start + blk_sz])
        nisa.tensor_scalar_reduce(
            dst=sc[:Sq, blk_start:blk_start + blk_sz], data=sc_ps[:Sq, :blk_sz],
            op0=nl.multiply, operand0=neg_scale,
            reduce_op=nl.minimum, reduce_res=rowmin[:Sq, blk:blk + 1],
            reduce_cmd=nisa.reduce_cmd.reset_reduce,
        )


def _softmax_bias_from_rowmin(rowmin, Sq: int, S_full: int, sbm):
    """Combine ``_flash_scores``' per-block minima into the single [Sq,1] softmax bias.

    The drain already produced min(-scale*scores) per KV block, which IS -scale*rowmax for that
    block. With one block the column is the answer and NO instruction runs at all; with several,
    one tiny [Sq, num_blocks] reduce (a handful of elements per partition) finishes it.
    """
    nb = div_ceil(S_full, F_TILE)
    if nb == 1:
        return rowmin[:Sq, 0:1]
    neg = sbm.alloc_stack((Sq, 1), dtype=nl.float32)
    nisa.tensor_reduce(dst=neg[:Sq, :1], op=nl.minimum, data=rowmin[:Sq, :nb], axis=1)
    return neg


def _flash_softmax(sc_bf, row_sum, sc, Sq: int, S_full: int, sbm, rowmin, nsm_out=None):
    """Vector/scalar-only softmax: probs = exp(scale*sc - scale*rowmax); row_sum = sum(probs).

    ``sc`` already holds -scale*scores and ``rowmin`` its per-block minima (see ``_flash_scores``),
    so scale=-1.0 undoes the drain's negation exactly and no row-max pass is needed here.
    """
    sbm.open_scope(name="flash-softmax")
    neg_scale_max = _softmax_bias_from_rowmin(rowmin, Sq, S_full, sbm)
    if nsm_out is not None:
        # SP-partial exports this rank's softmax shift (-scale*rowmax) so the cross-rank merge can
        # rescale each partial by exp(m_r - max_r m_r). Otherwise purely internal to this function.
        nisa.tensor_copy(nsm_out[:Sq, :1], neg_scale_max[:Sq, :1])
    nisa.activation(
        dst=sc_bf[:Sq, :S_full], op=nl.exp, data=sc[:Sq, :S_full],
        bias=neg_scale_max[:Sq, :1], scale=-1.0,
        reduce_op=nl.add, reduce_res=row_sum[:Sq, :1], reduce_cmd=nisa.reduce_cmd.reset_reduce,
    )
    sbm.close_scope()


def _scale_pv_out(dst, pv_ps, recip, gate_col, Sq: int, d_head: int):
    """dst = pv_ps * recip [* gate_col], on the partition axis, in ONE tensor_scalar.

    ``nisa.tensor_scalar`` takes two per-partition operands, so the optional gate rides the same
    instruction as the softmax divide (see ``_GATE_IN_SCALE_ENV``) instead of needing its own
    [Sq,1] tensor_tensor into ``recip``.
    """
    if gate_col == None:
        nisa.tensor_scalar(dst=dst[:Sq, :d_head], data=pv_ps[:Sq, :d_head],
                           op0=nl.multiply, operand0=recip[:Sq, :1], engine=nisa.vector_engine)
    else:
        nisa.tensor_scalar(dst=dst[:Sq, :d_head], data=pv_ps[:Sq, :d_head],
                           op0=nl.multiply, operand0=recip[:Sq, :1],
                           op1=nl.multiply, operand1=gate_col[:Sq, :1], engine=nisa.vector_engine)


def _pv_finish(out_sb, pv_ps, row_sum, gate_col, d_head: int, Sq: int, sbm, bhs_out: bool,
               sp_partial: bool = False):
    """Shared PV epilogue: normalize by row_sum (folding the gate), then emit seq-major or head-first.

    ``sp_partial`` emits the UNNORMALIZED numerator instead: no divide by row_sum, but the gate is still
    applied (see below). Used by the SP-partial V2A path, where each sp rank attends only over its OWN
    K|V shard and the partials are merged across ranks afterwards (max-aware flash merge). Normalizing
    here would be wrong -- the divide must happen once, after the merge. The caller exports ``row_sum``
    and the softmax shift (``-scale*rowmax``, see _softmax_bias_from_rowmin) so the merge can rescale.
    """
    if sp_partial:
        # KEEP the gate, skip ONLY the 1/row_sum. The gate is a per-(token, head) scalar that is
        # IDENTICAL on every sp rank (the query is full on all of them) and the cross-rank merge is
        # linear in the numerator, so gating each partial == gating the merged result. Dropping it here
        # would silently lose the gate; deferring it would force the caller to re-derive the in-kernel
        # gate projection.
        num_sb = sbm.alloc_stack((Sq, d_head), dtype=out_sb.dtype)
        if gate_col is not None:
            _scale_pv_out(num_sb, pv_ps, gate_col, None, Sq, d_head)
        else:
            nisa.tensor_copy(num_sb[:Sq, :d_head], pv_ps[:Sq, :d_head])
        if bhs_out:
            # nc_transpose needs an SBUF stationary operand; pv_ps is PSUM, so transpose num_sb (the
            # normal path likewise only transposes after _scale_pv_out has landed in SBUF).
            oT_ps = nl.ndarray((d_head, Sq), dtype=out_sb.dtype, buffer=nl.psum)
            nisa.nc_transpose(oT_ps[:d_head, :Sq], num_sb[:Sq, :d_head])
            nisa.tensor_copy(out_sb[:d_head, :Sq], oT_ps[:d_head, :Sq])
        else:
            nisa.tensor_copy(out_sb[:Sq, :d_head], num_sb[:Sq, :d_head])
        return
    recip = sbm.alloc_stack((Sq, 1), dtype=nl.float32)
    nisa.reciprocal(recip[:Sq, :1], row_sum[:Sq, :1])
    scale_gate = gate_col if (_GATE_IN_SCALE_ENV and gate_col is not None) else None
    if gate_col is not None and scale_gate == None:
        nisa.tensor_tensor(recip[:Sq, :1], recip[:Sq, :1], gate_col[:Sq, :1], op=nl.multiply)
    if bhs_out:
        scaled = sbm.alloc_stack((Sq, d_head), dtype=out_sb.dtype)
        _scale_pv_out(scaled, pv_ps, recip, scale_gate, Sq, d_head)
        oT_ps = nl.ndarray((d_head, Sq), dtype=out_sb.dtype, buffer=nl.psum)
        nisa.nc_transpose(oT_ps[:d_head, :Sq], scaled[:Sq, :d_head])
        nisa.tensor_copy(out_sb[:d_head, :Sq], oT_ps[:d_head, :Sq])
    else:
        _scale_pv_out(out_sb, pv_ps, recip, scale_gate, Sq, d_head)


def _flash_pv(out_sb, sc_bf, row_sum, V_all, v_head_off: int, v_stride: int, d_head: int, Sq: int, S_full: int, sbm,
              bhs_out: bool = False, gate_col=None, probs_transpose_dma: bool = False,
              sp_partial: bool = False):
    """DMA/PE PV phase: out = (probs @ V) / row_sum, optionally * gate.

    V is read from the shared per-core resident buffer ``V_all`` (all this core's heads
    coalesced), at this head's free-dim offset ``v_head_off`` with per-s-tile stride
    ``v_stride`` (= my_inner), so the caller loads V with one [ssz, my_inner] DMA per s-tile
    instead of one tiny [ssz, d_head] DMA per (s-tile, head).

    PV contracts the KV(S) axis, which ``nc_matmul`` requires on the PARTITION of both
    operands. V is resident as [kv, d_head] (kv on partition) already; softmax emits probs
    as [Sq, kv] (kv on FREE), so probs must be relaid to [kv, Sq] before the matmul -- there
    is no matmul that contracts two free axes, so transposing V instead would not remove
    this relayout, and producing transposed scores would move the softmax row-reduce onto
    the partition axis. So the per-KV-tile probs transpose is structural; the only choice is
    which ENGINE runs it:

    - ``probs_transpose_dma=False`` (default; d_head=64 AUDIO): ``nc_transpose`` on the Tensor
      Engine + a Vector ``tensor_copy`` PSUM->SBUF drain. The audio window is DMA-bound, so
      keeping the transpose OFF the DMA engine is faster there.
    - ``probs_transpose_dma=True`` (d_head=128 VIDEO cross): ``dma_transpose`` on the DMA
      Engine -- mirrors attention_cte's exp_sb->exp_tp_sb relayout. The video window is
      TENSOR-bound, so the nc_transpose form would load its matmul-ops onto the exact binding
      engine; moving the transpose to DMA leaves the PV matmul as the only PE op per KV tile
      and removes the Vector drain entirely. Bit-identical either way: same probs values, same
      dtype (dma_transpose requires src.dtype==dst.dtype, satisfied since both are V_all.dtype),
      same contraction order.

    Output layout. The PV matmul always produces [Sq, d_head] (sequence on partition), and
    the per-token row_sum divide is applied there as a single [Sq,1] ``tensor_scalar``.
    ``bhs_out`` then flips the scaled tile to [d_head, Sq] with one PE ``nc_transpose``,
    which is what lets the caller return [num_heads, d_head, T] -- the layout that a BNdS
    o-projection loads -- so the pre-o-proj attention needs no seq<->head-first
    flip on the way out. Same probs, same V, same contraction order, same single cast to
    ``out_sb``'s dtype as the seq-major path, so the two paths agree bit-for-bit.

    ``gate_col`` [Sq, 1] is the optional per-token gate for THIS head (already 2*sigmoid'd
    by the caller). The gate and the softmax denominator are both per-(token, head)
    scalars, so the gate folds into the reciprocal -- one [Sq,1] multiply, no extra pass
    over the [d_head, Sq] output. Note this applies the gate to the fp32 PSUM value before
    the output cast, whereas an external multiply gates the already-rounded output, so the
    fused result is slightly MORE accurate (not bit-identical).
    """
    sbm.open_scope(name="flash-pv")
    num_kv_tiles = div_ceil(S_full, SKV_TILE)
    pv_ps = nl.ndarray((Sq, d_head), dtype=nl.float32, buffer=nl.psum)
    # Multi-buffer probsT: a single reused alloc_stack address forces every transpose to
    # wait (WAR) for the previous iteration's matmul to finish reading probsT, serializing the
    # whole PV loop on GpSimd semaphore waits. Rotate over several
    # distinct buffers so the transposes pipeline ahead of the accumulating matmuls.
    NBUF = 4
    # BATCHED PSUM DRAIN (_PROBST_BATCH > 1). The per-KV-tile probs transpose is structural, but its
    # PSUM->SBUF drain is NOT: at [Sq=128, 128] bf16 each drain moves only 128 elements per partition,
    # so the fixed per-instruction cost is a large part of each drain. So
    # transpose G tiles into ONE [SKV_TILE, G, Sq] PSUM tile and drain the whole thing in a SINGLE
    # wide copy -- the same trick _transpose_heads_batched already uses for the head transposes.
    # G tiles' worth of bf16 PSUM is G*256 B per partition, so G=8 is exactly one 2KB PSUM bank.
    # Bit-identical: same nc_transposes, same values, same dtype, same matmul operands and
    # accumulate order -- only the number of drain instructions changes.
    _pb = _PROBST_BATCH if not probs_transpose_dma else 1
    # The batched drain puts sub-tile j of the PSUM tile at byte 2 * j * Sq (bf16). A PSUM
    # access must be 4-byte aligned, so an odd Sq (for example 43 audio tokens at 41 frames)
    # uses the drain of one KV tile at a time. The two drains give the same values.
    if _pb > 1 and num_kv_tiles > 1 and S_full % SKV_TILE == 0 and Sq % 2 == 0:
        probsT_grp = [None] * NBUF
        for _nb in range(NBUF):
            probsT_grp[_nb] = sbm.alloc_stack((SKV_TILE, _pb, Sq), dtype=V_all.dtype)
        _ng = 0
        for g0 in range(0, num_kv_tiles, _pb):
            g = min(_pb, num_kv_tiles - g0)
            pT_ps = nl.ndarray((SKV_TILE, _pb, Sq), dtype=V_all.dtype, buffer=nl.psum)
            for j in range(g):
                st = (g0 + j) * SKV_TILE
                nisa.nc_transpose(pT_ps[:SKV_TILE, j, :Sq], sc_bf[:Sq, st:st + SKV_TILE])
            pbuf = probsT_grp[_ng % NBUF]
            nisa.tensor_copy(pbuf[:SKV_TILE, :g, :Sq], pT_ps[:SKV_TILE, :g, :Sq])
            for j in range(g):
                sub = g0 + j
                vbase = sub * v_stride + v_head_off
                nisa.nc_matmul(pv_ps[:Sq, :d_head], pbuf[:SKV_TILE, j, :Sq],
                               V_all[:SKV_TILE, vbase:vbase + d_head], accumulate=(sub != 0))
            _ng = _ng + 1
        _pv_finish(out_sb, pv_ps, row_sum, gate_col, d_head, Sq, sbm, bhs_out, sp_partial=sp_partial)
        sbm.close_scope()
        return
    probsT_buf = [None] * NBUF
    for _nb in range(NBUF):
        probsT_buf[_nb] = sbm.alloc_stack((SKV_TILE, Sq), dtype=V_all.dtype)
    for sub in range(num_kv_tiles):
        sub_start = sub * SKV_TILE
        sub_sz = min(SKV_TILE, S_full - sub_start)
        probsT = probsT_buf[sub % NBUF]
        if probs_transpose_dma:
            # DMA-engine transpose of the probs sub-tile [Sq, sub_sz] -> [sub_sz, Sq]. Keeps
            # the Tensor Engine (the binding engine at d_head=128) free of transpose matmul-ops
            # and adds no Vector drain (dma_transpose writes SBUF directly, no PSUM).
            #
            # dge_mode=none: pre-stage the transpose's DMA descriptors in HBM at NEFF build
            # time instead of generating them inline on GpSimd at runtime. The default
            # (dge_mode=unknown) lowers this SBUF->SBUF transpose to SWDGE, where GpSimd emits
            # the scatter descriptors AS PART OF each issued op and semaphore-syncs with the DMA
            # queue -- one GpSimd WRITE + evt_wait per dma_transpose. Over a model forward that is
            # thousands of serialized GpSimd descriptor-gen ops, which leave the other engines idle.
            # none removes GpSimd from the runtime path entirely; the descriptor
            # data-movement, transposed values, dtype and element order are unchanged, so this is
            # bit-identical. Mirrors mlp_tkg_rmsnorm's dma_transpose(dge_mode=none).
            nisa.dma_transpose(probsT[:sub_sz, :Sq], sc_bf[:Sq, sub_start:sub_start + sub_sz],
                               dge_mode=nisa.dge_mode.none)
        else:
            # nc_transpose (PE): transpose the probs sub-tile [Sq, sub_sz] -> [sub_sz, Sq] on the
            # Tensor Engine instead of the DMA engine. nc_transpose writes PSUM and (gen3+)
            # requires dst.dtype == input.dtype, so the PSUM dst matches sc_bf's dtype; the
            # tensor_copy lands it in the SBUF probsT that the PV matmul then reads.
            pT_ps = nl.ndarray((SKV_TILE, Sq), dtype=V_all.dtype, buffer=nl.psum)
            nisa.nc_transpose(pT_ps[:sub_sz, :Sq], sc_bf[:Sq, sub_start:sub_start + sub_sz])
            nisa.tensor_copy(probsT[:sub_sz, :Sq], pT_ps[:sub_sz, :Sq])
        vbase = sub * v_stride + v_head_off
        nisa.nc_matmul(pv_ps[:Sq, :d_head], probsT[:sub_sz, :Sq],
                       V_all[:sub_sz, vbase:vbase + d_head],
                       accumulate=(sub != 0))
    if sp_partial:
        # The per-tile loop above runs whenever the batched-drain path does not. Under sp_partial
        # that is one tile (S_full <= SKV_TILE), a ragged last tile (S_full % SKV_TILE != 0, e.g. the
        # V2A SP shards of 8160 / 3520 video tokens), an odd Sq, or _pb == 1
        # (LTX2_ACX_PROBST_BATCH=1, d_head >= 128).
        # Its epilogue below always divides by row_sum, so hand off to the shared _pv_finish epilogue
        # here, as the batched path does. Otherwise the numerator comes out normalized and the
        # cross-rank merge divides by the row sum a second time.
        _pv_finish(out_sb, pv_ps, row_sum, gate_col, d_head, Sq, sbm, bhs_out, sp_partial=True)
        sbm.close_scope()
        return
    recip = sbm.alloc_stack((Sq, 1), dtype=nl.float32)
    nisa.reciprocal(recip[:Sq, :1], row_sum[:Sq, :1])
    # _GATE_IN_SCALE_ENV: carry the gate as the output tensor_scalar's SECOND per-partition operand
    # instead of pre-multiplying it into recip, deleting this [Sq,1] tensor_tensor outright.
    scale_gate = gate_col if (_GATE_IN_SCALE_ENV and gate_col is not None) else None
    if gate_col is not None and scale_gate == None:
        # Fold the gate into the softmax denominator: both are per-token scalars, so
        # (pv / row_sum) * gate == pv * (gate / row_sum) -- one extra [Sq,1] multiply
        # instead of a second full pass over the output tile.
        nisa.tensor_tensor(recip[:Sq, :1], recip[:Sq, :1], gate_col[:Sq, :1], op=nl.multiply)
    if bhs_out:
        # Scale on the PARTITION axis (one tensor_scalar, same as the seq-major path), then flip
        # the small scaled [Sq, d_head] tile to [d_head, Sq] on the PE.
        #
        # PERF: this deliberately does NOT use the V-stationary operand swap to get [d_head, Sq]
        # straight out of PSUM. That layout puts the per-token scale on the FREE axis, where
        # tensor_scalar broadcasts the wrong way, so it would need a [Sq,1] -> [1,Sq] dma_transpose +
        # stream_shuffle_broadcast to d_head partitions + a full [d_head, Sq] tensor_tensor. That
        # chain would cost many tiny GpSimd DMAs (a [Sq,1] fp32 transpose is structurally 4 bytes
        # per partition), plus Vector STREAM_SHUFFLEs and full-tile Vector TENSOR_TENSORs for
        # every (t-tile, head) unit, all to move ONE scalar per token. Scaling first and
        # transposing the result instead is one tensor_scalar + one nc_transpose on the
        # (unsaturated) PE.
        scaled = sbm.alloc_stack((Sq, d_head), dtype=out_sb.dtype)
        _scale_pv_out(scaled, pv_ps, recip, scale_gate, Sq, d_head)
        # nc_transpose writes PSUM and (gen3+) needs dst.dtype == data.dtype.
        oT_ps = nl.ndarray((d_head, Sq), dtype=out_sb.dtype, buffer=nl.psum)
        nisa.nc_transpose(oT_ps[:d_head, :Sq], scaled[:Sq, :d_head])
        nisa.tensor_copy(out_sb[:d_head, :Sq], oT_ps[:d_head, :Sq])
    else:
        _scale_pv_out(out_sb, pv_ps, recip, scale_gate, Sq, d_head)
    sbm.close_scope()


def _tuned_flash_softmax(sc_bf, scT, row_sum, sc, Sq: int, S_full: int, sbm, rowmin,
                         fold_recip: bool = False, gate_col=None, scT_qoff: int = 0):
    """Tuned (d_head>=P_TILE video-cross) softmax that ALSO relays the probs to [kv, Sq].

    This is the port of attention_cte's schedule: the probs->probsT relayout that the PV matmul
    needs (PV contracts the KV axis on the PARTITION of both operands) is done HERE, in the
    softmax/exp stage, exactly like attention_cte's ``_exp_impl`` produces ``exp_tp_sb`` beside
    ``exp_sb``. Because the flash loop runs this stage ONE pipeline step ahead of PV (see the
    caller), the transpose for unit i+1 overlaps the PV matmul for unit i, so PV is left with the
    single ``nc_matmul`` as its only Tensor-engine op -- matching attention_cte's tp_out PV, which
    reads already-transposed probs and issues no per-tile transpose. The plain-flash path (the
    d_head<P_TILE default) keeps the transpose inside ``_flash_pv``.

    Numerically identical to the d_head>=P_TILE ``_flash_softmax`` + ``_flash_pv`` pair:
    same exp (bf16, written to the double-buffered ``sc_bf``, the ``exp_sb`` analog), same
    rowmax/rowsum, same ``dma_transpose`` (dge_mode=none) of the probs into ``scT`` (the
    ``exp_tp_sb`` analog) -- only the STAGE the transpose runs in changes, which is pure scheduling.

    ``fold_recip`` (V-stationary PV path, bhs_out video-cross): after the exp, fold the per-token
    softmax reciprocal (and, if given, ``gate_col``) INTO the probs on the PARTITION axis (one
    [Sq,1]-broadcast ``tensor_scalar`` over the [Sq, S_full] probs) BEFORE the transpose. This is
    what lets the PV matmul run V-stationary and emit the head-first [d_head, Sq] output DIRECTLY
    (no post-scale, no output ``nc_transpose``): the normalization that _flash_pv applies on the
    output's partition axis is instead applied here on the probs' partition axis, where the
    per-token scalar broadcasts natively. Mathematically identical -- (probs/rowsum)@V ==
    (probs@V)/rowsum -- differing only in that the scale rounds into the bf16 probs before the
    PV accumulate rather than the fp32 PSUM after (within bf16 tolerance, same as _flash_pv's
    gate-into-recip note).

    sc_bf : [SQ_TILE, num_s_tiles*SKV_TILE] persistent double-buffered probs (KV on free).
    scT   : [SKV_TILE, num_s_tiles, SQ_TILE] transposed-probs buffer (KV on partition, per s-tile).

    ``scT_qoff`` (WIDE V-stationary path): write this t-tile's transposed probs at query-column
    offset ``scT_qoff`` in a WIDE scT [SKV_TILE, num_s_tiles, T] buffer that accumulates ALL of a
    head's t-tiles, so the V-stationary PV can stream the full query axis (up to gemm_moving_fmax)
    as ONE moving operand and load V as stationary ONCE per (head, kv-sub). Default 0 =>
    byte-identical single-t-tile placement.
    """
    sbm.open_scope(name="tuned-flash-softmax")
    # See _flash_scores: the drain already carried the -scale multiply and the per-block minima, so
    # the row-max pass is gone and scale=-1.0 undoes the negation exactly.
    neg_scale_max = _softmax_bias_from_rowmin(rowmin, Sq, S_full, sbm)
    nisa.activation(
        dst=sc_bf[:Sq, :S_full], op=nl.exp, data=sc[:Sq, :S_full],
        bias=neg_scale_max[:Sq, :1], scale=-1.0,
        reduce_op=nl.add, reduce_res=row_sum[:Sq, :1], reduce_cmd=nisa.reduce_cmd.reset_reduce,
    )
    if fold_recip:
        # Fold recip(row_sum) [* gate] into the probs on the partition axis before the transpose,
        # so the V-stationary PV emits normalized [d_head, Sq] with no output transpose/scale.
        recip = sbm.alloc_stack((Sq, 1), dtype=nl.float32)
        nisa.reciprocal(recip[:Sq, :1], row_sum[:Sq, :1])
        if gate_col is not None:
            nisa.tensor_tensor(recip[:Sq, :1], recip[:Sq, :1], gate_col[:Sq, :1], op=nl.multiply)
        nisa.tensor_scalar(dst=sc_bf[:Sq, :S_full], data=sc_bf[:Sq, :S_full], op0=nl.multiply,
                           operand0=recip[:Sq, :1], engine=nisa.vector_engine)
    # Relay probs [Sq, S_full] -> [kv, Sq] on the DMA engine (dge_mode=none pre-stages the
    # descriptors at NEFF build time; see _flash_pv). Mirrors attention_cte's exp_sb->exp_tp_sb.
    num_kv_tiles = div_ceil(S_full, SKV_TILE)
    for sub in range(num_kv_tiles):
        sub_start = sub * SKV_TILE
        sub_sz = min(SKV_TILE, S_full - sub_start)
        nisa.dma_transpose(scT[:sub_sz, sub, scT_qoff:scT_qoff + Sq],
                           sc_bf[:Sq, sub_start:sub_start + sub_sz],
                           dge_mode=nisa.dge_mode.none)
    sbm.close_scope()


def _tuned_flash_pv(out_sb, scT, row_sum, V_all, v_head_off: int, v_stride: int, d_head: int,
                    Sq: int, S_full: int, sbm, bhs_out: bool = False, gate_col=None,
                    v_stationary: bool = False):
    """Tuned (d_head>=P_TILE video-cross) PV: probs are ALREADY transposed (scT) by the softmax
    stage, so this issues ONLY the PV ``nc_matmul`` per KV tile -- no transpose, no Vector drain.

    This is what improves the schedule: with the transpose lifted into the prior stage, the PV
    matmuls are the only Tensor-engine ops here and pack tightly under the LDWEIGHTS shadow,
    matching attention_cte's ``_pv_large_tile_impl`` (which likewise reads pre-transposed
    ``exp_tp_sb`` and only matmuls). Same matmul operands, contraction order, divide, gate fold,
    and (bhs_out) output transpose as ``_flash_pv``; only the transpose's STAGE moved, so the
    result is bit-identical to the plain d_head>=P_TILE path.

    Output layout matches ``_flash_pv`` exactly: seq-major [Sq, d_head], or head-first [d_head, Sq]
    under ``bhs_out`` (one PE ``nc_transpose`` of the scaled tile). ``gate_col`` folds the per-token
    gate into the softmax reciprocal.

    ``v_stationary`` (requires ``bhs_out`` and that the softmax stage already folded
    recip[*gate] into the probs via ``fold_recip=True``): swap the PV matmul operands so V is the
    stationary operand and the pre-normalized transposed probs stream, producing the head-first
    [d_head, Sq] output DIRECTLY out of PSUM. This DELETES the ``bhs_out`` output ``nc_transpose``
    (and its Vector drain and the output tensor_scalar) -- one fewer PE transpose per (t-tile,head)
    unit on the TENSOR-bound binding engine. Mathematically identical to the transpose path:
    out[d, q] = sum_kv V[kv, d] * probsT_norm[kv, q] = ((probs/rowsum)@V)^T, i.e. exactly the
    [d_head, Sq] the transpose path builds. The normalization moved from the output's partition
    axis (post-matmul) to the probs' partition axis (pre-transpose, in _tuned_flash_softmax); the
    only numeric difference is the scale rounds into bf16 probs before the accumulate rather than
    the fp32 PSUM after (within bf16 tolerance). NOTE: this swap alone does not widen the moving
    free dim beyond Sq<=128 per unit -- the LDWEIGHTS-amortizing N-widen (streaming one head's
    queries for ALL t-tiles) is ``_wide_flash_pv`` (LTX2_ACX_PV_WIDE); this path only deletes the
    output transpose from the PE.
    """
    sbm.open_scope(name="tuned-flash-pv")
    num_kv_tiles = div_ceil(S_full, SKV_TILE)
    if v_stationary:
        # V-stationary: probs already carry recip[*gate] (folded in _tuned_flash_softmax), so the
        # swapped matmul emits normalized head-first [d_head, Sq] straight from PSUM -- no output
        # transpose, no post-scale.
        pv_ps = nl.ndarray((d_head, Sq), dtype=nl.float32, buffer=nl.psum)
        for sub in range(num_kv_tiles):
            sub_start = sub * SKV_TILE
            sub_sz = min(SKV_TILE, S_full - sub_start)
            vbase = sub * v_stride + v_head_off
            nisa.nc_matmul(pv_ps[:d_head, :Sq], V_all[:sub_sz, vbase:vbase + d_head],
                           scT[:sub_sz, sub, :Sq], accumulate=(sub != 0))
        nisa.tensor_copy(out_sb[:d_head, :Sq], pv_ps[:d_head, :Sq])
        sbm.close_scope()
        return
    pv_ps = nl.ndarray((Sq, d_head), dtype=nl.float32, buffer=nl.psum)
    for sub in range(num_kv_tiles):
        sub_start = sub * SKV_TILE
        sub_sz = min(SKV_TILE, S_full - sub_start)
        vbase = sub * v_stride + v_head_off
        nisa.nc_matmul(pv_ps[:Sq, :d_head], scT[:sub_sz, sub, :Sq],
                       V_all[:sub_sz, vbase:vbase + d_head], accumulate=(sub != 0))
    recip = sbm.alloc_stack((Sq, 1), dtype=nl.float32)
    nisa.reciprocal(recip[:Sq, :1], row_sum[:Sq, :1])
    scale_gate = gate_col if (_GATE_IN_SCALE_ENV and gate_col is not None) else None
    if gate_col is not None and scale_gate == None:
        # Fold the per-token gate into the denominator (both are per-(token,head) scalars).
        nisa.tensor_tensor(recip[:Sq, :1], recip[:Sq, :1], gate_col[:Sq, :1], op=nl.multiply)
    if bhs_out:
        # Scale on the partition axis, then flip [Sq, d_head] -> [d_head, Sq] on the PE (same as
        # _flash_pv's bhs_out path).
        scaled = sbm.alloc_stack((Sq, d_head), dtype=out_sb.dtype)
        _scale_pv_out(scaled, pv_ps, recip, scale_gate, Sq, d_head)
        oT_ps = nl.ndarray((d_head, Sq), dtype=out_sb.dtype, buffer=nl.psum)
        nisa.nc_transpose(oT_ps[:d_head, :Sq], scaled[:Sq, :d_head])
        nisa.tensor_copy(out_sb[:d_head, :Sq], oT_ps[:d_head, :Sq])
    else:
        _scale_pv_out(out_sb, pv_ps, recip, scale_gate, Sq, d_head)
    sbm.close_scope()


def _wide_flash_pv(out_hf, scT_wide, V_all, v_head_off: int, v_stride: int, d_head: int,
                   T_total: int, S_full: int, sbm):
    """WIDE V-stationary PV for ONE head across ALL its t-tiles at once, into ``out_hf`` [d_head, T].

    ``scT_wide`` [SKV_TILE, num_s_tiles, T_total] holds this head's PRE-NORMALIZED transposed probs
    for the whole query axis (all t-tiles), produced by ``_tuned_flash_softmax(..., fold_recip=True,
    scT_qoff=t0)``. The PV then runs exactly like attention_cte's ``_pv_large_tile_impl``: V is the
    STATIONARY operand [kv-sub, d_head] (loaded as weights ONCE per kv-sub) and the probs stream as
    the MOVING operand over the full query axis, up to ``gemm_moving_fmax`` (512) columns per matmul.

    Why this beats both the transpose path and the naive per-unit V-stationary at d_head=128:

    - vs the default ``bhs_out`` transpose path: that path issues, per (t-tile,head) unit on the
      TENSOR-bound PE, a PV matmul PLUS an output [Sq,d]->[d,Sq] ``nc_transpose`` (its own LDWEIGHTS
      + a Vector drain). This path deletes the output transpose entirely -- V-stationary emits
      [d_head, q] straight from PSUM.
    - vs the naive per-unit V-stationary (``_tuned_flash_pv(v_stationary=True)``): that reloads a
      full d_head-wide V as the stationary operand once per (t-tile, head) -- and V[head] is
      identical across a head's t-tiles, so it is num_t_tiles-fold redundant LDWEIGHTS. Here
      V[head, kv-sub] is loaded ONCE and all t-tiles' queries stream through
      it as one wide moving operand, so LDWEIGHTS is amortized over the full query axis.

    LDWEIGHTS accounting per head (T~T_total queries, S_full kv, d_head cols, moving cap 512):
      transpose path : num_kv_sub PV weight-loads + num_t_tiles output-transpose weight-loads.
      naive V-stat   : num_t_tiles * num_kv_sub V weight-loads.
      WIDE (this)    : num_kv_sub * ceil(T_total/512) V weight-loads, no output transpose.
    At S_full<=512 (num_kv_sub<=4) and T_total<=512 that is num_kv_sub loads per head vs
    num_t_tiles*(num_kv_sub+1) for the transpose path -- strictly fewer PE weight-loads.

    Bit-exact w.r.t. the naive V-stationary path (same operands, same accumulate order, same
    pre-folded probs); differs from the transpose path only by the fold-into-bf16-probs rounding
    already documented on ``_tuned_flash_pv``/``fold_recip`` (within bf16 tolerance).
    """
    sbm.open_scope(name="wide-flash-pv")
    num_kv_tiles = div_ceil(S_full, SKV_TILE)
    # Moving free dim (query axis) is capped by the PSUM/gemm moving fmax; chunk T over it.
    Q_CHUNK = F_TILE
    for q0 in range(0, T_total, Q_CHUNK):
        qn = min(Q_CHUNK, T_total - q0)
        pv_ps = nl.ndarray((d_head, qn), dtype=nl.float32, buffer=nl.psum)
        for sub in range(num_kv_tiles):
            sub_start = sub * SKV_TILE
            sub_sz = min(SKV_TILE, S_full - sub_start)
            vbase = sub * v_stride + v_head_off
            # stationary = V[kv-sub, d_head] (loaded once), moving = probsT[kv-sub, q-chunk].
            nisa.nc_matmul(pv_ps[:d_head, :qn], V_all[:sub_sz, vbase:vbase + d_head],
                           scT_wide[:sub_sz, sub, q0:q0 + qn], accumulate=(sub != 0))
        nisa.tensor_copy(out_hf[:d_head, q0:q0 + qn], pv_ps[:d_head, :qn])
    sbm.close_scope()


def _wide_fill_head(head_idx: int, buf, num_t_tiles: int, t_sizes, num_heads: int, h_start: int,
                    S: int, scale: float, qT_res, KT_res, gate_res, have_gate: bool,
                    sc_buf, scbf_buf, rsum_buf, d_head: int, sbm, rmin_buf):
    """Score+softmax ALL of one head's t-tiles into the head's wide transposed-probs buffer ``buf``.

    Fills ``buf`` [SKV_TILE, num_s_tiles, T] at query-column offset ``tt*SQ_TILE`` for each t-tile
    with the PRE-NORMALIZED (recip[*gate] folded) transposed probs, so the head's single wide
    V-stationary PV can then stream the whole query axis. sc_buf/scbf_buf/rsum_buf are the shared
    rotating score/probs/rowsum scratch (consumed by the transpose immediately, so they are free for
    the next head's fill). Called one head ahead of that head's PV in the caller, so these
    DMA-transpose + Scalar-exp ops overlap the prior head's PV on the (tensor-bound) PE.
    """
    for tt in range(num_t_tiles):
        t0 = tt * SQ_TILE
        tsz = t_sizes[tt]
        rmin = rmin_buf[tt % 3]
        _flash_scores(sc_buf[tt % 3], qT_res[tt * num_heads + head_idx], KT_res[head_idx],
                      d_head, tsz, S, neg_scale=-scale, rowmin=rmin)
        gcol = (gate_res[tt][:tsz, (head_idx - h_start):(head_idx - h_start) + 1]
                if have_gate else None)
        _tuned_flash_softmax(scbf_buf[tt % 2], buf, rsum_buf[tt % 2], sc_buf[tt % 3],
                             tsz, S, sbm, rmin, fold_recip=True, gate_col=gcol, scT_qoff=t0)


@nki.jit
def audio_cross_attention_ltx2(
    hidden_q: nl.ndarray,    # [B, T, Dq_model]   query input (caller pre-modulated)
    hidden_kv: nl.ndarray,   # [B, S, Dkv_model]  context input (caller pre-modulated)
    w_q: nl.ndarray,         # [Dq_model, inner]       query proj (per-rank, column-parallel)
    w_kv: nl.ndarray,        # [Dkv_model, 2*inner]    fused K|V proj (per-rank, column-parallel)
    q_gamma: nl.ndarray,     # [1, inner]
    k_gamma: nl.ndarray,     # [1, inner]
    w_o: nl.ndarray,         # [inner, Dq_model]   (accepted for parity; o-proj NOT applied here)
    num_heads: int,
    d_head: int,
    eps: float = 1e-6,
    scale: Optional[float] = None,
    q_cos: Optional[nl.ndarray] = None,  # Q split-RoPE cache [num_heads, T, d_head//2] OR [T, num_heads, d_head//2] (None => no Q RoPE)
    q_sin: Optional[nl.ndarray] = None,
    k_cos: Optional[nl.ndarray] = None,  # K split-RoPE cache [num_heads, S, d_head//2] OR [S, num_heads, d_head//2] (None => no K RoPE)
    k_sin: Optional[nl.ndarray] = None,
    q_bias: Optional[nl.ndarray] = None,  # [1, inner]
    k_bias: Optional[nl.ndarray] = None,  # [1, inner]
    v_bias: Optional[nl.ndarray] = None,  # [1, inner]
    tp_size: int = 1,
    replica_group: Optional[ReplicaGroup] = None,
    tp_ranks: Optional[tuple] = None,  # tuple of global TP ranks; if given, ReplicaGroup is built in-kernel (Dynamo-safe)
    kv_projected: Optional[nl.ndarray] = None,  # [B, S, 2*inner] pre-projected K|V (skip in-kernel KV proj)
    # SP-PARTIAL: attend over only THIS rank's K|V shard and return the UNNORMALIZED numerator plus the
    # two softmax statistics, for a cross-rank max-aware merge by the caller. Pass this rank's LOCAL
    # shard as kv_projected (so S == S_shard and no gather happens) with sp_size=1. The caller then
    # gathers the small per-rank partials instead of the full K|V.
    sp_partial: bool = False,
    # IN-KERNEL SHARD-PROJECT + ALL-GATHER (the K/V fold). When sp_size > 1 AND hidden_kv is this
    # rank's LOCAL sequence shard, the kernel projects only its own shard and all-gathers the
    # PROJECTED K|V -- the same math as projecting outside and gathering, without a separate GEMM
    # on the critical path. Requires sp_replica_group or sp_ranks.
    sp_size: int = 1,
    sp_replica_group: Optional[ReplicaGroup] = None,
    sp_ranks: Optional[tuple] = None,  # tuple of global SP ranks; builds sp_replica_group in-kernel (Dynamo-safe)
    k_sqsum_partial: Optional[nl.ndarray] = None,  # [B, S, 1] this rank's partial K sum-of-squares (skip in-kernel reload)
    gate: Optional[nl.ndarray] = None,  # [B, T, inner] per-head output gate, ALREADY 2*sigmoid(logits) (None => caller gates)
    head_first_out: bool = False,  # True -> return [num_heads, d_head, T] (head-first)
    # In-kernel gate PROJECTION (mutually exclusive with ``gate``): compute the per-head gate here
    # from the query hidden instead of taking it precomputed. COMPACT layout: one column per head.
    q_gate_weight: Optional[nl.ndarray] = None,  # [Dq_model, num_heads]
    q_gate_bias: Optional[nl.ndarray] = None,    # [1, num_heads]
    # AdaLN input modulation folded into the projections' fused norm. Both are ALREADY
    # (1 + scale) and shift respectively -- see the docstring.
    q_adaln_gamma: Optional[nl.ndarray] = None,   # [1, Dq_model]
    q_adaln_beta: Optional[nl.ndarray] = None,    # [1, Dq_model]
    q_in_scale: Optional[nl.ndarray] = None,      # [1, Dq_model] per-input-channel scale on the Q projection (NO_NORM only)
    kv_adaln_gamma: Optional[nl.ndarray] = None,  # [1, Dkv_model]
    kv_adaln_beta: Optional[nl.ndarray] = None,   # [1, Dkv_model]
    # PURE-AFFINE (NO rms) context modulate: hidden_kv * gamma + shift over the model dim, applied
    # before the KV projection. Distinct from kv_adaln_* -- the video cross-attention prompt
    # modulate is v_context * (1 + scale) + shift with NO normalization. gamma is ALREADY (1+scale).
    kv_affine_gamma: Optional[nl.ndarray] = None,  # [1, Dkv_model]
    kv_affine_shift: Optional[nl.ndarray] = None,  # [1, Dkv_model]
    adaln_eps: Optional[float] = None,  # RMS-norm epsilon for the AdaLN norm (None => eps)
) -> nl.ndarray:
    """LTX-2 AUDIO cross-attention sublayer for a single TP rank (PRE o-proj).

    Seq-major I/O: query in [B, T, Dq_model]. See module docstring. Specialized to the audio
    geometry (d_head=64, num_heads=32, inner=2048); d_head up to 128 (the video text-cross
    shape) is also supported.

    Output: [B, T, inner] by default; [num_heads, d_head, T] under ``head_first_out``, which
    is what a BNdS o-projection loads, so the caller needs no seq->head-first permute. Note
    ``head_first_out`` requires B == 1 (the o-proj consumer is single-batch) and, because it
    writes disjoint head planes, does NOT need the heads packed per t-tile.

    ``gate`` folds the caller's per-head output gate into the flash PV divide. Passing it is
    what makes ``head_first_out`` worth taking: with the gate applied externally, the gated
    result would have to round-trip SBUF -> HBM -> SBUF between this kernel and the o-proj,
    and the two-core barrier that orders that round-trip is exposed idle on the critical path.

    AdaLN input modulation (``q_adaln_gamma``/``q_adaln_beta``, ``kv_adaln_*``) folds
    ``rms_norm(hidden) * (1 + scale) + shift`` into the projection's fused norm rather than
    having the caller materialize a modulated activation first. Pass gamma ALREADY as
    ``1 + scale``: it is a single [1, D] row, so the add is ~free on the caller and keeping it
    out of here avoids a per-invocation kernel pass. When these are omitted the projections run
    NO_NORM and the caller is expected to have pre-modulated ``hidden_q``/``hidden_kv``.

    Why fold instead of running a standalone modulate kernel: the modulation is elementwise over
    the model dim, so as its own op it is layout-polymorphic and free at the boundary, but as its
    own KERNEL it pins a seq-major [S, D] signature and the graph must physically relayout the
    payload around it, with HBM->HBM transposes that cost far more than the elementwise
    arithmetic. Folded here it costs nothing extra: qkv_cte already applies gamma and beta in ONE
    ``tensor_scalar`` after its input transpose, where both operands index the PARTITION axis --
    so there is no boundary relayout, no partition broadcast, and the normalized activation is
    never written to HBM at all.

    Note the KV fold is only available when this kernel actually projects KV; under
    ``kv_projected`` the caller has already projected (and must therefore have already modulated)
    the context, so ``kv_adaln_*`` must be omitted.

    ``q_gate_weight``/``q_gate_bias`` move the gate PROJECTION in here (mutually exclusive with a
    precomputed ``gate``). This is what makes the AdaLN fold above actually pay: the caller's gate
    is ``2*sigmoid(x_mod @ Wg + b)`` where ``x_mod`` is the AdaLN-modulated query, so as long as the
    gate lives outside, the caller must materialize ``x_mod`` for it and the fold DUPLICATES the
    modulate instead of removing it. With both in here, ``hidden_q`` is the RAW hidden and the
    modulated activation is never materialized anywhere.

    Weight layout is COMPACT [Dq_model, num_heads] -- one column per head. The model's expanded gate
    weight [Dq_model, inner] repeats each head's column ``d_head`` times, which makes the torch matmul
    64x wider than the information it carries; the caller passes a ``[:, ::d_head]`` view (or the
    pre-expansion parameter) instead.

    Why this does not need the modulated x. With ``g = 1 + scale`` (``q_adaln_gamma``),
    ``s = shift`` (``q_adaln_beta``) and ``r`` the per-token RMS reciprocal:

        x_mod @ Wg + b = ((x * r) * g + s) @ Wg + b = r * (x @ (g[:, None] * Wg)) + (s @ Wg + b)

    so gamma folds into the WEIGHT (a per-partition scale on a [Dq_model, num_heads] tile, done
    once per invocation), beta folds into the BIAS (a [1, num_heads] row, one small matmul), and
    only the per-token ``r`` -- which the projection's fused norm already had to compute -- is
    applied per token. No [T, Dq_model] modulated tensor and no partition broadcast of gamma.
    ``r`` is recomputed here from the raw hidden rather than read out of ``qkv_cte`` (which does not
    expose it): one [tsz, Dq_model] square-and-reduce, the same op the norm runs internally.
    """
    B, T, Dq_model = hidden_q.shape
    _, S_in, Dkv_model = hidden_kv.shape
    # SHARD-PROJECT fold: when sp_size > 1 and kv_projected is NOT supplied, hidden_kv is this
    # rank's LOCAL sequence shard, so its length is S_full/sp_size. EVERY downstream use of S means
    # the FULL gathered KV span -- the RoPE cache test at ``k_rope_seq_major``, the kv_hbm/sqsum
    # allocations, num_s_tiles, the flash KV loop bounds. Deriving S from the shard would not
    # crash; it would SILENTLY read the wrong RoPE positions (the seq-major test would fail against
    # a full-length k_cos and fall back to a head-major access pattern whose stride is computed
    # from the wrong S). So resolve S_full HERE, once, before anything reads it.
    fold_kv_shard = sp_size > 1 and kv_projected is None
    S_shard = S_in
    S = S_in * sp_size if fold_kv_shard else S_in
    inner = num_heads * d_head
    inner_full = inner * tp_size
    if scale is None:
        scale = 1.0 / (d_head ** 0.5)
    fp32 = nl.float32
    out_dtype = hidden_q.dtype
    use_tp = tp_size > 1
    do_q_rope = q_cos is not None
    do_k_rope = k_cos is not None

    # RoPE-cache layout auto-detect. HEAD-MAJOR [num_heads, seq, dhh] (shape[0]==num_heads):
    # each core reads its contiguous head block as one single-head dhh run per (seq, head),
    # so the read is segment-bound on the exposed K-prep path. SEQ-MAJOR
    # [seq, num_heads, dhh] (shape[0]==seq, shape[1]==num_heads) makes this core's owned heads
    # physically contiguous within each seq-row, so the per-seq-row read coalesces
    # heads_per_core*dhh into ONE run, which is much faster. The kernel supports BOTH: it
    # picks the .ap() by shape, so a caller that keeps the head-major cache gets the same
    # result (no silent transposed-cache corruption), and a caller that emits seq-major gets
    # the faster read.
    q_rope_seq_major = do_q_rope and q_cos.shape[0] == T and q_cos.shape[1] == num_heads
    k_rope_seq_major = do_k_rope and k_cos.shape[0] == S and k_cos.shape[1] == num_heads

    # ---- input validation ----
    kernel_assert(B >= 1, f"[LTX2 AudioCross] B must be >= 1, got {B}.")
    kernel_assert(
        sp_size >= 1, f"[LTX2 AudioCross] sp_size must be >= 1, got {sp_size}."
    )
    kernel_assert(
        sp_size == 1 or kv_projected is None,
        "[LTX2 AudioCross] sp_size > 1 and kv_projected are mutually exclusive: either the caller "
        "pre-projected AND gathered the K|V (kv_projected, sp_size=1 from the kernel's view), or "
        "the kernel projects this rank's shard and gathers it (sp_size>1). Passing both is "
        "ambiguous about whether hidden_kv is a shard or the full sequence.",
    )
    kernel_assert(
        not fold_kv_shard or B == 1,
        "[LTX2 AudioCross] the KV shard fold requires B == 1: the all_gather views [B, S, *] as "
        "2-D with S leading (HBM collectives must use collective_dim=0), which only concatenates "
        "along the sequence for a single batch.",
    )
    kernel_assert(d_head <= P_TILE, f"[LTX2 AudioCross] d_head must be <= {P_TILE}, got {d_head}.")
    kernel_assert(d_head % 2 == 0, f"[LTX2 AudioCross] d_head must be even for split RoPE, got {d_head}.")
    if replica_group is None and tp_ranks is not None:
        replica_group = ncc.ReplicaGroup([list(tp_ranks)])
    # Same Dynamo-safe path for the SP group: an opaque ReplicaGroup cannot cross the
    # allow_in_graph HOP boundary, so callers pass plain ints and it is built here.
    if sp_replica_group is None and sp_ranks is not None:
        sp_replica_group = ncc.ReplicaGroup([list(sp_ranks)])
    # Checked AFTER the in-kernel build above -- asserting before it would reject the
    # Dynamo-safe sp_ranks form, which is the only form the model layer can pass.
    kernel_assert(
        not fold_kv_shard or sp_replica_group != None,
        "[LTX2 AudioCross] sp_replica_group or sp_ranks is required when sp_size > 1 without "
        "kv_projected (the kernel projects its own KV shard and must all-gather it).",
    )
    kernel_assert(not use_tp or replica_group is not None,
                  "[LTX2 AudioCross] replica_group or tp_ranks required when tp_size > 1.")
    # w_q is [Dq_model, inner], or [Dq_model, inner + num_heads] when the caller has folded the
    # compact gate weight onto it (see gate_fused_in_wq below).
    kernel_assert(w_q.shape == (Dq_model, inner) or w_q.shape == (Dq_model, inner + num_heads),
                  f"[LTX2 AudioCross] w_q must be [Dq_model, inner] = {(Dq_model, inner)} or, with "
                  f"the gate folded in, {(Dq_model, inner + num_heads)}, got {w_q.shape}.")
    # w_kv (and hence Dkv_model) is only consumed by the in-kernel KV projection. In the
    # kv_projected fast path that projection is skipped and hidden_kv is never read for data --
    # so the caller may pass the already-gathered kv_projected AS hidden_kv (Dkv_model becomes
    # 2*inner), avoiding a redundant full-S raw-context all-gather on the critical path. Only
    # assert the w_kv contract when the kernel actually projects KV.
    if kv_projected is None:
        kernel_assert(w_kv.shape == (Dkv_model, 2 * inner),
                      f"[LTX2 AudioCross] w_kv must be [Dkv_model, 2*inner] = {(Dkv_model, 2 * inner)}, got {w_kv.shape}.")
    kernel_assert(q_gamma.shape == (1, inner) and k_gamma.shape == (1, inner),
                  f"[LTX2 AudioCross] q/k_gamma must be [1, inner] = {(1, inner)}.")
    # GATE FOLDED INTO THE QUERY WEIGHT (detected by shape, like the RoPE-layout auto-detect above).
    # The gate is a second projection of the SAME query hidden by a [Dq_model, num_heads] weight, so
    # appending those columns to w_q makes both ride ONE matmul over ONE read of hidden_q -- deleting
    # the separate gate pass entirely: its full re-read of the raw hidden, its Dq_model/128
    # xT nc_transposes per t-tile, and its own RMS reduce. The algebra is exact, not approximate:
    # qkv_cte's fused RMS_NORM already scales the input by r and gamma and adds beta, so the extra
    # columns come out as (r*x*gamma + beta) @ Wg + b -- precisely what _gate_logits_tile computes
    # via its gamma-into-weight / beta-into-bias factorization. A caller that has NOT fused runs the
    # separate-gate path unchanged.
    gate_fused_in_wq = w_q.shape[1] == inner + num_heads
    gate_in_kernel = q_gate_weight is not None or gate_fused_in_wq
    have_gate = gate is not None or gate_in_kernel
    if gate is not None:
        kernel_assert(gate.shape == (B, T, inner),
                      f"[LTX2 AudioCross] gate must be [B, T, inner] = {(B, T, inner)}, got {gate.shape}.")
    kernel_assert(gate is None or not gate_in_kernel,
                  "[LTX2 AudioCross] gate and q_gate_weight are mutually exclusive -- pass the "
                  "precomputed gate OR project it in-kernel, not both.")
    if gate_fused_in_wq:
        kernel_assert(q_gate_weight == None and q_gate_bias == None,
                      "[LTX2 AudioCross] w_q carries the fused gate columns, so q_gate_weight / "
                      "q_gate_bias must be None -- pass the gate ONE way, not both.")
        kernel_assert(q_bias == None or q_bias.shape == (1, inner + num_heads),
                      f"[LTX2 AudioCross] with the gate fused into w_q, q_bias must carry the gate "
                      f"bias too: [1, inner + num_heads] = {(1, inner + num_heads)}, got "
                      f"{q_bias.shape if q_bias != None else None}.")
    if gate_in_kernel and not gate_fused_in_wq:
        kernel_assert(q_gate_weight.shape == (Dq_model, num_heads),
                      f"[LTX2 AudioCross] q_gate_weight must be COMPACT [Dq_model, num_heads] = "
                      f"{(Dq_model, num_heads)}, got {q_gate_weight.shape}. The checkpoint's "
                      f"expanded [Dq_model, inner] form repeats each head's column d_head times; "
                      f"pass a [:, ::d_head] view.")
        # The gate matmul contracts over the model dim on the partition axis, in exact P_TILE
        # chunks (the transpose helper batches full [rows, P_TILE] slices).
        kernel_assert(Dq_model % P_TILE == 0,
                      f"[LTX2 AudioCross] q_gate_weight requires Dq_model % {P_TILE} == 0, got {Dq_model}.")
        kernel_assert(num_heads <= P_TILE,
                      f"[LTX2 AudioCross] q_gate_weight requires num_heads <= {P_TILE}, got {num_heads}.")
        if q_gate_bias is not None:
            kernel_assert(q_gate_bias.shape == (1, num_heads),
                          f"[LTX2 AudioCross] q_gate_bias must be [1, num_heads] = {(1, num_heads)}, "
                          f"got {q_gate_bias.shape}.")
    kernel_assert(q_gate_bias is None or gate_in_kernel,
                  "[LTX2 AudioCross] q_gate_bias requires q_gate_weight.")
    kernel_assert(not head_first_out or B == 1,
                  f"[LTX2 AudioCross] head_first_out requires B == 1, got B={B}.")

    # ---- AdaLN fold validation ----
    fuse_q_adaln = q_adaln_gamma is not None
    fuse_kv_adaln = kv_adaln_gamma is not None
    adaln_eps_v = eps if adaln_eps is None else adaln_eps
    if fuse_q_adaln:
        kernel_assert(q_adaln_gamma.shape == (1, Dq_model),
                      f"[LTX2 AudioCross] q_adaln_gamma must be [1, Dq_model] = {(1, Dq_model)}, got {q_adaln_gamma.shape}.")
        if q_adaln_beta is not None:
            kernel_assert(q_adaln_beta.shape == (1, Dq_model),
                          f"[LTX2 AudioCross] q_adaln_beta must be [1, Dq_model] = {(1, Dq_model)}, got {q_adaln_beta.shape}.")
    kernel_assert(q_adaln_beta is None or fuse_q_adaln,
                  "[LTX2 AudioCross] q_adaln_beta requires q_adaln_gamma (beta alone is not a norm).")
    if fuse_kv_adaln:
        kernel_assert(kv_projected is None,
                      "[LTX2 AudioCross] kv_adaln_* cannot be fused under kv_projected -- the caller "
                      "already projected KV, so it must modulate before projecting.")
        kernel_assert(kv_adaln_gamma.shape == (1, Dkv_model),
                      f"[LTX2 AudioCross] kv_adaln_gamma must be [1, Dkv_model] = {(1, Dkv_model)}, got {kv_adaln_gamma.shape}.")
        if kv_adaln_beta is not None:
            kernel_assert(kv_adaln_beta.shape == (1, Dkv_model),
                          f"[LTX2 AudioCross] kv_adaln_beta must be [1, Dkv_model] = {(1, Dkv_model)}, got {kv_adaln_beta.shape}.")
    kernel_assert(kv_adaln_beta is None or fuse_kv_adaln,
                  "[LTX2 AudioCross] kv_adaln_beta requires kv_adaln_gamma (beta alone is not a norm).")
    fuse_kv_affine = kv_affine_gamma is not None
    if fuse_kv_affine:
        kernel_assert(kv_projected is None,
                      "[LTX2 AudioCross] kv_affine_* cannot be fused under kv_projected -- the caller "
                      "already projected KV, so it must modulate before projecting.")
        kernel_assert(not fuse_kv_adaln,
                      "[LTX2 AudioCross] kv_affine_* and kv_adaln_* are mutually exclusive -- a context "
                      "stream is either affine-modulated or rms-modulated, not both.")
        kernel_assert(kv_affine_gamma.shape == (1, Dkv_model),
                      f"[LTX2 AudioCross] kv_affine_gamma must be [1, Dkv_model] = {(1, Dkv_model)}, got {kv_affine_gamma.shape}.")
        if kv_affine_shift is not None:
            kernel_assert(kv_affine_shift.shape == (1, Dkv_model),
                          f"[LTX2 AudioCross] kv_affine_shift must be [1, Dkv_model] = {(1, Dkv_model)}, got {kv_affine_shift.shape}.")
    kernel_assert(kv_affine_shift is None or fuse_kv_affine,
                  "[LTX2 AudioCross] kv_affine_shift requires kv_affine_gamma.")

    # Pre-o-proj attention. Default is seq-major [B, T, inner]. head_first_out emits
    # [num_heads, d_head, T] instead -- the [H, D, S] layout that a BNdS o-projection loads.
    if head_first_out:
        out_hbm = nl.ndarray((num_heads, d_head, T), dtype=out_dtype, buffer=nl.shared_hbm)
    else:
        out_hbm = nl.ndarray((B, T, inner), dtype=out_dtype, buffer=nl.shared_hbm)
    # SP-partial statistics, one column per (query row, HEAD) -- each head has its own scores, so a
    # [T,1] export would silently merge heads. Each is [B, T, num_heads] fp32, tiny next to the full
    # K|V gather that sp_partial replaces.
    rsum_hbm = None
    nsm_hbm = None
    if sp_partial:
        rsum_hbm = nl.ndarray((B, T, num_heads), dtype=fp32, buffer=nl.shared_hbm,
                              name="ltx2_acx_sp_rsum")
        nsm_hbm = nl.ndarray((B, T, num_heads), dtype=fp32, buffer=nl.shared_hbm,
                             name="ltx2_acx_sp_nsm")
    inv_inner_full = 1.0 / inner_full

    sbm = create_auto_alloc_manager(logger=get_logger("ltx2-audio-cross-attn"))
    sbm.open_scope(name="ltx2-audio-cross-attn")

    # gamma resident for the whole kernel, broadcast across partitions.
    qg_sb = sbm.alloc_stack((P_TILE, inner), dtype=fp32)
    kg_sb = sbm.alloc_stack((P_TILE, inner), dtype=fp32)
    nisa.dma_copy(dst=qg_sb[0:1, :inner], src=q_gamma)
    nisa.dma_copy(dst=kg_sb[0:1, :inner], src=k_gamma)
    stream_shuffle_broadcast(qg_sb[0:1, :inner], qg_sb)
    stream_shuffle_broadcast(kg_sb[0:1, :inner], kg_sb)
    eps_bias_sb = sbm.alloc_stack((P_TILE, 1), dtype=fp32)
    nisa.memset(eps_bias_sb[:P_TILE, :1], value=eps)

    # ---- in-kernel gate projection: once-per-invocation weight/bias prep ----
    # Wg' = gamma[:, None] * Wg   and   b' = beta @ Wg + b, so the per-token AdaLN modulate never
    # has to be materialized (see the docstring's algebra). Both are tiny: Wg' is
    # [Dq_model, num_heads] and b' is [1, num_heads].
    wg_sb = None
    gb_bc_sb = None
    adaln_eps_bias_sb = None
    n_gchunks = 0
    if gate_in_kernel and not gate_fused_in_wq:
        n_gchunks = Dq_model // P_TILE
        if fuse_q_adaln:
            adaln_eps_bias_sb = sbm.alloc_stack((P_TILE, 1), dtype=fp32)
            nisa.memset(adaln_eps_bias_sb[:P_TILE, :1], value=adaln_eps_v)
        # [P_TILE, n_chunks, num_heads]: model dim on the partition axis, chunk-major, so the
        # matmul reads wg_sb[:, c, :] directly against the transposed hidden chunk.
        wg_sb = sbm.alloc_stack((P_TILE, n_gchunks, num_heads), dtype=out_dtype)
        for c in range(n_gchunks):
            nisa.dma_copy(dst=wg_sb[:P_TILE, c, :num_heads],
                          src=q_gate_weight[c * P_TILE:(c + 1) * P_TILE, 0:num_heads])
        # Effective bias row b' = beta @ Wg + b, broadcast across partitions once. This MUST be
        # computed before the gamma scale below: in ``x_mod @ Wg = r * (x @ (gamma*Wg)) + beta @ Wg``
        # the beta term contracts against the RAW weight -- gamma already multiplied beta's own
        # operand when the caller formed shift, so scaling Wg here too applies it twice.
        gb_bc_sb = sbm.alloc_stack((P_TILE, num_heads), dtype=fp32)
        if fuse_q_adaln and q_adaln_beta is not None:
            # beta @ Wg contracts over the model dim: beta as a [P_TILE, 1] column per chunk is
            # the stationary operand, Wg the moving one -> a [1, num_heads] PSUM row.
            # dtype must MATCH wg_sb: nc_matmul rejects a mixed fp32/bf16 operand pair, and the
            # weight it contracts against is already out_dtype, so nothing is lost by casting here.
            bcol = sbm.alloc_stack((P_TILE, n_gchunks), dtype=out_dtype)
            brow_f32 = sbm.alloc_stack((1, Dq_model), dtype=fp32)
            brow = sbm.alloc_stack((1, Dq_model), dtype=out_dtype)
            nisa.dma_copy(dst=brow_f32[0:1, :Dq_model], src=q_adaln_beta)
            nisa.tensor_copy(brow[0:1, :Dq_model], brow_f32[0:1, :Dq_model])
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

        if fuse_q_adaln:
            # Wg' = gamma * Wg, gamma as a COLUMN per chunk (model dim on partitions) so it is a
            # per-partition scale. Applied AFTER b' above, which needs the unscaled weight.
            gcol = sbm.alloc_stack((P_TILE, n_gchunks), dtype=fp32)
            grow = sbm.alloc_stack((1, Dq_model), dtype=fp32)
            nisa.dma_copy(dst=grow[0:1, :Dq_model], src=q_adaln_gamma)
            _row_to_column(gcol, grow, n_gchunks)
            for c in range(n_gchunks):
                nisa.tensor_scalar(dst=wg_sb[:P_TILE, c, :num_heads], data=wg_sb[:P_TILE, c, :num_heads],
                                   op0=nl.multiply, operand0=gcol[:P_TILE, c:c + 1])

    have_qb = q_bias is not None
    have_kb = k_bias is not None
    have_vb = v_bias is not None

    # ===== Stage 1: projections. =====
    # FLOPS-PARITY FAST PATH (kv_projected): under SP the V2A site's KV=video is
    # sequence-sharded. Naively gathering the RAW hidden context and projecting the FULL
    # sequence in-kernel makes every SP rank recompute the same [S_full, Dkv] @ w_kv
    # projection -> sp_size x redundant FLOPs (the reference projects the LOCAL shard then
    # gathers the PROJECTED K|V). When the caller supplies the already-projected+gathered
    # K|V here, skip the in-kernel KV projection entirely. QK-norm (over inner) and split
    # RoPE are per-token and commute with the sequence concat, so the math is identical.
    have_kv_proj = kv_projected is not None
    # Q PROJECTION -> SBUF. The projection's output tiles are already in SBUF when qkv_cte stores
    # them; writing them to q_hbm only for the Q prep below to read them straight back costs a full
    # round-trip (write + read) plus the write-all-then-read-all ordering it forces between the two
    # stages. Hand qkv() a [128, num_t_tiles, inner] SBUF destination instead -- the token axis is
    # already tiled by 128 on both sides (SQ_TILE == P_TILE), so tile tt lines up exactly with the
    # q_2d[t0:t0+tsz] slice it replaces.
    # LNC=2 keeps the HBM path: qkv_cte shards S across cores there, so each core would hold only
    # its own token half of an SBUF output while the flash loop below needs every token.
    # With the gate folded in, the projection emits num_heads extra trailing columns (the gate
    # logits) beside the inner query columns.
    q_out_w = inner + num_heads if gate_fused_in_wq else inner
    q_sb = None
    if _Q_SBUF_ENV and nl.num_programs(0) == 1:
        q_sb = sbm.alloc_stack((P_TILE, div_ceil(T, SQ_TILE), q_out_w), dtype=out_dtype)
    q_hbm = None
    if q_sb == None:
        q_hbm = nl.ndarray((B, T, q_out_w), dtype=out_dtype, buffer=nl.shared_hbm, name="ltx2_acx_q")
    kv_shard_hbm = None
    kv_sb = None
    kv_hbm = None
    if have_kv_proj:
        kernel_assert(kv_projected.shape == (B, S, 2 * inner),
                      f"[LTX2 AudioCross] kv_projected must be [B, S, 2*inner] = {(B, S, 2 * inner)}, got {kv_projected.shape}.")
        kv_hbm = kv_projected
    else:
        # K|V PROJECTION -> SBUF, for the same reason as q_sb above. Excluded when the shard fold is
        # on (the all_gather is an HBM collective) and under LNC=2 (qkv_cte shards S per core).
        if _KV_SBUF_ENV and not fold_kv_shard and nl.num_programs(0) == 1:
            kv_sb = sbm.alloc_stack((P_TILE, div_ceil(S, SKV_TILE), 2 * inner), dtype=out_dtype)
        if kv_sb == None:
            kv_hbm = nl.ndarray((B, S, 2 * inner), dtype=out_dtype, buffer=nl.shared_hbm, name="ltx2_acx_kv")
        if fold_kv_shard:
            # The projection writes this rank's shard here; the all_gather below concatenates the
            # sp_size shards into kv_hbm along the SEQUENCE axis. Projecting the shard (not the
            # gathered full sequence) is what keeps the projection FLOPs at exactly 1.0x. Gathering
            # the RAW context BEFORE the kernel instead would make the kernel's S already S_full,
            # so every rank would re-project the whole sequence: sp_size-x redundant projection
            # FLOPs.
            kv_shard_hbm = nl.ndarray((B, S_shard, 2 * inner), dtype=out_dtype,
                                      buffer=nl.shared_hbm, name="ltx2_acx_kv_shard")

    # When the caller supplies this rank's partial K sum-of-squares (computed once, alongside
    # kv_projected, from the LOCAL video shard before the gather), the kernel does NOT reload
    # K from HBM to recompute it, which removes the kv-sqsum reload pass.
    have_k_sqsum = k_sqsum_partial is not None
    q_sqsum_hbm = None
    k_sqsum_hbm = None
    k_sqsum_shard_hbm = None
    if use_tp:
        q_sqsum_hbm = nl.ndarray((B, T, 1), dtype=fp32, buffer=nl.shared_hbm, name="ltx2_acx_q_sqsum")
        if have_k_sqsum:
            kernel_assert(k_sqsum_partial.shape == (B, S, 1),
                          f"[LTX2 AudioCross] k_sqsum_partial must be [B, S, 1] = {(B, S, 1)}, got {k_sqsum_partial.shape}.")
            k_sqsum_hbm = k_sqsum_partial
        elif fold_kv_shard:
            # Under the shard fold the projection produces the sqsum for its OWN shard rows, so the
            # buffer is shard-length and rides the same all_gather as the K|V (sum-over-inner and
            # sequence-concat commute, so gathering the per-row partial sums is exact).
            k_sqsum_shard_hbm = nl.ndarray((B, S_shard, 1), dtype=fp32, buffer=nl.shared_hbm,
                                           name="ltx2_acx_k_sqsum_shard")
            k_sqsum_hbm = nl.ndarray((B, S, 1), dtype=fp32, buffer=nl.shared_hbm, name="ltx2_acx_k_sqsum")
        else:
            k_sqsum_hbm = nl.ndarray((B, S, 1), dtype=fp32, buffer=nl.shared_hbm, name="ltx2_acx_k_sqsum")

    num_t_tiles = div_ceil(T, SQ_TILE)
    num_s_tiles = div_ceil(S, SKV_TILE)

    # Flash-PV probs-transpose engine selection (see _flash_pv). The probs->probsT relayout is
    # structural (PV contracts KV on the partition axis), so the only choice is which engine
    # runs it. At d_head=64 (audio) the flash window is DMA-bound, so the transpose stays on the
    # Tensor Engine (nc_transpose, the faster form there). At d_head>=128 (video
    # cross) the window is TENSOR-bound -- the per-KV-tile nc_transpose adds num_t_tiles*num_s_tiles
    # matmul-ops onto the binding engine -- so route it to the DMA engine, mirroring attention_cte's
    # exp_tp relayout. This keeps the audio path on the Tensor Engine while removing the
    # d_head=128 probs transpose from the Tensor Engine.
    pv_transpose_dma = d_head >= P_TILE

    # Flash schedule selection. At d_head>=P_TILE (video text-cross) the window is TENSOR-bound,
    # so route through the TUNED flash that mirrors attention_cte's tp_out online-softmax schedule:
    # the probs->probsT relayout is lifted OUT of the PV stage into the softmax stage (which runs
    # one pipeline step ahead), so the PV matmuls are the only Tensor-engine ops per unit and pack
    # densely under the LDWEIGHTS shadow, with no per-KV-tile transpose on the PV critical path.
    # At d_head<P_TILE (audio) the flash window is DMA-bound and the plain
    # _flash_scores/_flash_softmax/_flash_pv path fits it better, so it stays the default there
    # (LTX2_ACX_WIDE_D64=1 opts d_head<P_TILE into the tuned path).
    use_tuned_flash = d_head >= P_TILE or _WIDE_D64_ENV
    kernel_assert(not sp_partial or not use_tuned_flash,
                  "[LTX2 AudioCross] sp_partial is implemented only for the plain flash path "
                  "(d_head < P_TILE and no LTX2_ACX_WIDE_D64); the tuned/wide PV variants normalize "
                  "inline.")
    kernel_assert(not sp_partial or have_kv_proj,
                  "[LTX2 AudioCross] sp_partial requires kv_projected = this rank's LOCAL K|V shard "
                  "(so S is the shard length and no all_gather runs).")

    # V-STATIONARY PV widen (opt-in, default OFF => byte-identical). Only meaningful under the tuned
    # flash + head-first output: swaps the PV matmul operands so V is stationary and the
    # pre-normalized probs stream, emitting head-first [d_head, Sq] straight from PSUM. This DELETES
    # the bhs_out output nc_transpose from the TENSOR-bound binding engine (the one un-amortized PE
    # transpose per unit). Requires the softmax stage to fold recip[*gate] into the probs first
    # (fold_recip). Opt-in through LTX2_ACX_PV_VSTATIONARY=1; the plain-flash path (the d_head<P_TILE
    # default) and the non-head-first paths never see it.
    #
    # WIDE V-stationary (LTX2_ACX_PV_WIDE) is the amortized form: it deletes the SAME output
    # transpose but ALSO collapses the per-unit V LDWEIGHTS (the cost that can cancel the naive
    # swap's gain) by processing a head OUTER of its t-tiles -- V[head, kv-sub] loaded once, all t-tiles'
    # queries streamed as one wide moving operand (see _wide_flash_pv). When both env flags are set,
    # WIDE wins (it strictly dominates the per-unit swap). Same gating: tuned flash + head-first only.
    pv_wide = use_tuned_flash and head_first_out and _PV_WIDE_ENV
    pv_v_stationary = use_tuned_flash and head_first_out and _PV_VSTATIONARY_ENV and not pv_wide

    qkv_bias_kv = None
    if (have_kb or have_vb) and not have_kv_proj:
        qkv_bias_kv = nl.ndarray((1, 2 * inner), dtype=out_dtype, buffer=nl.shared_hbm, name="ltx2_acx_kvbias")
        if have_kb:
            nisa.dma_copy(dst=qkv_bias_kv[:, 0:inner], src=k_bias)
        if have_vb:
            nisa.dma_copy(dst=qkv_bias_kv[:, inner:2 * inner], src=v_bias)

    # ---- PURE-AFFINE context pre-modulate (NO rms): kv_in = hidden_kv * gamma + shift ----
    # The KV projection below runs NO_NORM, so the affine modulate cannot ride the projection's
    # fused norm (there is none) the way kv_adaln_* does. Instead materialize the modulated context
    # once into a scratch HBM buffer and project THAT. Elementwise over the model dim, so it tiles
    # over S with gamma/shift broadcast across the partition (token) axis. Context S is small
    # (prompt length), so this is a short pass; it is exact -- (hidden_kv*gamma + shift) @ w_kv.
    kv_proj_input = hidden_kv
    if fuse_kv_affine and not have_kv_proj:
        # This pre-pass rewrites hidden_kv, so it is sized by the INPUT length (S_shard), not the
        # gathered S -- under the shard fold hidden_kv holds only this rank's rows and looping to
        # S would read past its end.
        kv_in_hbm = nl.ndarray((B, S_shard, Dkv_model), dtype=out_dtype, buffer=nl.shared_hbm, name="ltx2_acx_kv_in")
        sbm.open_scope(name="kv-affine")
        kva_g = sbm.alloc_stack((P_TILE, Dkv_model), dtype=fp32)
        nisa.dma_copy(dst=kva_g[0:1, :Dkv_model], src=kv_affine_gamma)
        stream_shuffle_broadcast(kva_g[0:1, :Dkv_model], kva_g)
        kva_s = None
        if kv_affine_shift is not None:
            kva_s = sbm.alloc_stack((P_TILE, Dkv_model), dtype=fp32)
            nisa.dma_copy(dst=kva_s[0:1, :Dkv_model], src=kv_affine_shift)
            stream_shuffle_broadcast(kva_s[0:1, :Dkv_model], kva_s)
        for _b in range(B):
            for st in range(div_ceil(S_shard, SKV_TILE)):
                s0 = st * SKV_TILE
                ssz = min(SKV_TILE, S_shard - s0)
                kv_ld = sbm.alloc_stack((ssz, Dkv_model), dtype=fp32)
                nisa.dma_copy(dst=kv_ld[:ssz, :Dkv_model], src=hidden_kv[_b, s0:s0 + ssz, :Dkv_model])
                nisa.tensor_tensor(kv_ld[:ssz, :Dkv_model], kv_ld[:ssz, :Dkv_model],
                                   kva_g[:ssz, :Dkv_model], op=nl.multiply)
                if kva_s is not None:
                    nisa.tensor_tensor(kv_ld[:ssz, :Dkv_model], kv_ld[:ssz, :Dkv_model],
                                       kva_s[:ssz, :Dkv_model], op=nl.add)
                nisa.dma_copy(dst=kv_in_hbm[_b, s0:s0 + ssz, :Dkv_model], src=kv_ld[:ssz, :Dkv_model])
        sbm.close_scope()
        kv_proj_input = kv_in_hbm

    qkv_bias_q = q_bias if have_qb else None
    # Passed explicitly, not via **kwargs -- the NKI parser frontend rejects keyword expansion.
    # The tracer frontend accepts it.
    sbm.open_scope(name="qproj")
    qkv(
        input=hidden_q,
        fused_qkv_weights=w_q,
        output_layout=QKVOutputLayout.BSD,
        bias=qkv_bias_q,
        # RMS_NORM + a beta is the AFFINE RMS form (no mean subtraction) -- i.e. exactly the AdaLN
        # modulate, absorbed into the projection's existing gamma-apply.
        fused_norm_type=(NormType.RMS_NORM if fuse_q_adaln else NormType.NO_NORM),
        gamma_norm_weights=q_adaln_gamma,
        layer_norm_bias=q_adaln_beta,
        norm_eps=(adaln_eps_v if fuse_q_adaln else eps),
        input_channel_scale=(None if fuse_q_adaln else q_in_scale),
        # Fused gate: I = inner + num_heads. Declare those trailing columns explicitly rather than
        # dropping the head args -- q_squared_sum_out (live whenever tp_size > 1) REQUIRES d_head /
        # num_q_heads / num_kv_heads, and its column range keys off q_dim, not I.
        d_head=d_head,
        num_q_heads=num_heads,
        num_kv_heads=0,
        extra_output_cols=(num_heads if gate_fused_in_wq else 0),
        output_hbm=q_hbm,
        store_output_in_sbuf=(q_sb != None),
        output_sbuf=q_sb,
        sbm=sbm,
        use_auto_allocation=True,
        q_squared_sum_out=(q_sqsum_hbm if use_tp else None),
    )
    sbm.close_scope()
    if not have_kv_proj:
        sbm.open_scope(name="kvproj")
        qkv(
            input=kv_proj_input,
            fused_qkv_weights=w_kv,
            output_layout=QKVOutputLayout.BSD,
            bias=qkv_bias_kv,
            fused_norm_type=(NormType.RMS_NORM if fuse_kv_adaln else NormType.NO_NORM),
            gamma_norm_weights=kv_adaln_gamma,
            layer_norm_bias=kv_adaln_beta,
            norm_eps=(adaln_eps_v if fuse_kv_adaln else eps),
            d_head=d_head,
            num_q_heads=0,
            num_kv_heads=num_heads,
            # Shard fold: project INTO the shard buffer, then all_gather into kv_hbm below.
            output_hbm=(kv_shard_hbm if fold_kv_shard else kv_hbm),
            store_output_in_sbuf=(kv_sb != None),
            output_sbuf=kv_sb,
            sbm=sbm,
            use_auto_allocation=True,
            k_squared_sum_out=(
                (k_sqsum_shard_hbm if fold_kv_shard else k_sqsum_hbm) if use_tp else None
            ),
        )
        sbm.close_scope()
        if fold_kv_shard:
            # Gather the PROJECTED shards along the sequence axis. The K sqsum is gathered by a
            # second all_gather (the dtypes differ, see below). Both use collective_dim=0 on a 2-D
            # view. Mirrors attention_ltx2's non-ring SP K/V all_gather path, which likewise
            # projects locally and gathers after.
            sbm.open_scope(name="kvgather")
            # ncc.all_gather on HBM tensors REQUIRES collective_dim=0 ("collective_dim=1 is
            # currently not supported for HBM tensors"), so view the [B, S, *] buffers as 2-D
            # [S, *] with the sequence axis leading. The shard fold asserts B == 1 (see input
            # validation), so this reshape is a pure view. attention_ltx2's SP gather
            # does the same thing for the same reason.
            _kv_src = kv_shard_hbm.reshape((B * S_shard, 2 * inner))
            _kv_dst = kv_hbm.reshape((B * S, 2 * inner))
            # TWO SEPARATE all_gathers, NOT one coalesced call: a coalesced ncc.all_gather
            # requires every tensor to share a dtype ("assertion failed: All tensors must have the
            # same dtype"), and the K|V buffer is out_dtype (bf16) while the sqsum is fp32 (it
            # feeds an rsqrt). Coalescing them still compiles when tp_size == 1 -- the sqsum branch
            # is dead there -- so only a TP case catches the mistake.
            ncc.all_gather(
                srcs=[_kv_src],
                dsts=[_kv_dst],
                replica_group=sp_replica_group,
                collective_dim=0,
            )
            if use_tp and k_sqsum_shard_hbm != None:
                ncc.all_gather(
                    srcs=[k_sqsum_shard_hbm.reshape((B * S_shard, 1))],
                    dsts=[k_sqsum_hbm.reshape((B * S, 1))],
                    replica_group=sp_replica_group,
                    collective_dim=0,
                )
            sbm.close_scope()
    elif use_tp and not have_k_sqsum:
        # Fast path: KV already projected by caller, but no partial K sum-of-squares supplied.
        # Reload K from HBM to compute this rank's partial sum-of-squares for the TP all-reduce.
        # (When k_sqsum_partial IS supplied, this whole region is skipped -- the caller computed
        # it once from the local video shard.)
        sbm.open_scope(name="kv-sqsum")
        for _b in range(B):
            for st in range(div_ceil(S, SKV_TILE)):
                s0 = st * SKV_TILE
                ssz = min(SKV_TILE, S - s0)
                k_ld = sbm.alloc_stack((ssz, inner), dtype=fp32)
                nisa.dma_copy(dst=k_ld[:ssz, :inner], src=kv_hbm[_b, s0:s0 + ssz, 0:inner])
                # reduce_res must target SBUF (not HBM): reduce into an SBUF tile then DMA to
                # k_sqsum_hbm, as _apply_rms_norm_tiled does. (Writing
                # reduce_res straight to shared_hbm fails MLIR verification on the backend.)
                k_ss = sbm.alloc_stack((ssz, 1), dtype=fp32)
                nisa.activation(
                    dst=k_ld[:ssz, :inner], op=nl.square, data=k_ld[:ssz, :inner],
                    reduce_op=nl.add, reduce_res=k_ss[:ssz, :1],
                    reduce_cmd=nisa.reduce_cmd.reset_reduce,
                )
                nisa.dma_copy(dst=k_sqsum_hbm[_b, s0:s0 + ssz, :1], src=k_ss[:ssz, :1])
        sbm.close_scope()

    if nl.num_programs(0) == 2:
        # q_sb is None here (the SBUF path is LNC=1 only), so q_hbm is always live.
        nisa.core_barrier(q_hbm, (0, 1))
        # kv_hbm is an EXTERNAL input in the kv_projected fast path (fully materialized before
        # the kernel), so there is no cross-core production to synchronize -- only barrier it
        # when the kernel itself produced it via the in-kernel KV projection.
        if not have_kv_proj:
            # kv_sb is None here (SBUF path is LNC=1 only), so kv_hbm is live.
            nisa.core_barrier(kv_hbm, (0, 1))
        if use_tp:
            nisa.core_barrier(q_sqsum_hbm, (0, 1))
            # k_sqsum_hbm is external (fully materialized before the kernel) in the supplied-partial
            # fast path, so there is no cross-core production to synchronize.
            if not have_k_sqsum:
                nisa.core_barrier(k_sqsum_hbm, (0, 1))

    # ===== Stage 2: TP all_reduce of partial sum-of-squares (Q over T, K over S). =====
    q_sqsum_red = None
    k_sqsum_red = None
    if use_tp:
        q_sqsum_red = nl.ndarray((B, T, 1), dtype=fp32, buffer=nl.shared_hbm, name="ltx2_acx_q_sqsum_dst")
        k_sqsum_red = nl.ndarray((B, S, 1), dtype=fp32, buffer=nl.shared_hbm, name="ltx2_acx_k_sqsum_dst")
        ncc.all_reduce(dsts=[q_sqsum_red], srcs=[q_sqsum_hbm], op=nl.add, replica_group=replica_group)
        ncc.all_reduce(dsts=[k_sqsum_red], srcs=[k_sqsum_hbm], op=nl.add, replica_group=replica_group)

    # ---- LNC head-sharding across SPMD cores. ----
    n_prgs = nl.num_programs(0)
    prg_id = nl.program_id(0)
    heads_per_core = num_heads // n_prgs
    h_start = prg_id * heads_per_core
    h_end = h_start + heads_per_core
    my_inner = (h_end - h_start) * d_head
    out_off = h_start * d_head

    for b in range(B):
        sbm.open_scope(name="batch")
        kv_2d = kv_hbm[b] if kv_sb == None else None  # [S, 2*inner]; None on the SBUF path
        q_2d = q_hbm[b] if q_sb == None else None   # [T, inner]; None on the SBUF path

        # ===== Stage 3: K prep -> resident KT_res[h] [d_head, S]; V resident V_all. =====
        # V_all holds ALL of this core's heads' V, coalesced: for s-tile st, the
        # [st*my_inner : st*my_inner+my_inner] free-dim block is kv_2d's V columns for this
        # core's contiguous head range [inner+out_off : inner+out_off+my_inner]. This replaces
        # the per-(s-tile, head) tiny [ssz, d_head] DMA with ONE [ssz, my_inner] DMA per s-tile
        # (num_s_tiles*heads_per_core -> num_s_tiles DMAs).
        # KT is allocated as ONE [d_head, heads_per_core, S] tile rather than heads_per_core
        # separate [d_head, S] tiles, so the batched PSUM->SBUF transpose drain below
        # (_transpose_heads_batched) has a contiguous destination for the whole head block.
        # KT_res[h] stays a per-head [d_head, S] view, so the flash score matmul is unchanged.
        V_all = sbm.alloc_stack((P_TILE, num_s_tiles * my_inner), dtype=out_dtype)
        KT_blk = sbm.alloc_stack((d_head, heads_per_core, S), dtype=out_dtype)
        KT_res = [None] * num_heads
        for _h in range(h_start, h_end):
            KT_res[_h] = KT_blk[:, _h - h_start, :]

        for st in range(num_s_tiles):
            s0 = st * SKV_TILE
            ssz = min(SKV_TILE, S - s0)
            if kv_sb != None:
                nisa.tensor_copy(V_all[:ssz, st * my_inner:st * my_inner + my_inner],
                                 kv_sb[:ssz, st, inner + out_off:inner + out_off + my_inner])
            else:
                nisa.dma_copy(dst=V_all[:ssz, st * my_inner:st * my_inner + my_inner],
                              src=kv_2d[s0:s0 + ssz, inner + out_off:inner + out_off + my_inner])

        for st in range(num_s_tiles):
            s0 = st * SKV_TILE
            ssz = min(SKV_TILE, S - s0)
            sbm.open_scope(name="k-prep")
            k_tile = sbm.alloc_stack((ssz, inner), dtype=fp32)
            if kv_sb != None:
                nisa.tensor_copy(k_tile[:ssz, :inner], kv_sb[:ssz, st, 0:inner])
            else:
                nisa.dma_copy(dst=k_tile[:ssz, :inner], src=kv_2d[s0:s0 + ssz, 0:inner])
            kn_tile = sbm.alloc_stack((ssz, inner), dtype=fp32)
            k_sqsum_sb = None
            if use_tp:
                k_sqsum_sb = sbm.alloc_stack((ssz, 1), dtype=fp32)
                nisa.dma_copy(dst=k_sqsum_sb[:ssz, :1], src=k_sqsum_red[b, s0:s0 + ssz, :1])
            _apply_rms_norm_tiled(kn_tile, k_tile, kg_sb, k_sqsum_sb, eps_bias_sb, ssz, inner,
                                  inv_inner_full, sbm, col_off=out_off, col_width=my_inner)

            if do_k_rope:
                # Per-head cos/sin are position*head-distinct, but this core's heads are
                # CONTIGUOUS in the cache [num_heads, S, d_half]. Load them for all heads in ONE
                # strided DMA (permute the cache view to [ssz, heads, d_half]) instead of one
                # tiny DMA per head, then apply RoPE for the whole head block in 6 WIDE ops.
                dhh = d_head // 2
                cos_pk = sbm.alloc_stack((ssz, heads_per_core, dhh), dtype=fp32)
                sin_pk = sbm.alloc_stack((ssz, heads_per_core, dhh), dtype=fp32)
                rope_tmp = sbm.alloc_stack((ssz, heads_per_core * dhh), dtype=fp32)
                # Read this core's contiguous head block into cos_pk/sin_pk[seq, head, dhh]
                # in ONE strided DMA. Two cache layouts (auto-detected above):
                #   HEAD-MAJOR [num_heads, S, dhh] (strides [S*dhh, dhh, 1]): head-axis stride
                #     is S*dhh, so the innermost contiguous run is a single head's dhh (64 B)
                #     -> the read is segment-bound.
                #   SEQ-MAJOR  [S, num_heads, dhh] (strides [num_heads*dhh, dhh, 1]): this
                #     core's heads are contiguous within a seq-row, so [head, dhh] fuse into
                #     ONE heads_per_core*dhh run per row, which is much faster.
                if k_rope_seq_major:
                    kc_ap = [[num_heads * dhh, ssz], [dhh, heads_per_core], [1, dhh]]
                    kc_off = (s0 * num_heads + h_start) * dhh
                else:
                    kc_ap = [[dhh, ssz], [S * dhh, heads_per_core], [1, dhh]]
                    kc_off = (h_start * S + s0) * dhh
                nisa.dma_copy(dst=cos_pk[:ssz, :, :], src=k_cos.ap(pattern=kc_ap, offset=kc_off))
                nisa.dma_copy(dst=sin_pk[:ssz, :, :], src=k_sin.ap(pattern=kc_ap, offset=kc_off))
                _apply_split_rope_block(k_tile, kn_tile,
                                        cos_pk.reshape((ssz, heads_per_core * dhh)),
                                        sin_pk.reshape((ssz, heads_per_core * dhh)), rope_tmp,
                                        ssz, num_heads, d_head, h_start, heads_per_core)
            else:
                nisa.tensor_copy(k_tile[:ssz, out_off:out_off + my_inner],
                                 kn_tile[:ssz, out_off:out_off + my_inner])

            # Coalesce the per-head fp32->bf16 cast into ONE wide cast over this core's whole
            # head block [ssz, my_inner], then dma_transpose each head from a slice. This cuts
            # heads_per_core narrow Vector casts down to one wide cast per s-tile (bit-identical).
            kr_bf_all = sbm.alloc_stack((ssz, my_inner), dtype=out_dtype)
            nisa.tensor_copy(kr_bf_all[:ssz, :my_inner], k_tile[:ssz, out_off:out_off + my_inner])
            # nc_transpose (Tensor Engine) replaces dma_transpose: moves each head's
            # [ssz, d_head] -> [d_head, ssz] transpose off the DMA engine onto the PE.
            # nc_transpose writes PSUM and (gen3+) requires dst.dtype == input.dtype, so
            # the PSUM dst is bf16 to match kr_bf_all. The whole head block is transposed into
            # one PSUM tile and drained by a SINGLE wide Vector copy (see
            # _transpose_heads_batched). Bit-identical: pure data movement, same bf16 values.
            _transpose_heads_batched(KT_blk[:, :, s0:s0 + ssz], kr_bf_all, ssz, d_head, heads_per_core)
            sbm.close_scope()

        # ===== Stage 4a: Q prep -> resident qT_res[t_tile][h] [d_head, Tq]. =====
        qT_res = [None] * (num_t_tiles * num_heads)
        qT_blk = [None] * num_t_tiles
        t_sizes = [0] * num_t_tiles
        for tt in range(num_t_tiles):
            t0 = tt * SQ_TILE
            tsz = min(SQ_TILE, T - t0)
            t_sizes[tt] = tsz
            # One [d_head, heads_per_core, tsz] tile per t-tile (contiguous drain target), with
            # per-head [d_head, tsz] views for the flash score matmul -- same as KT above.
            qT_blk[tt] = sbm.alloc_stack((d_head, heads_per_core, tsz), dtype=out_dtype)
            for _h in range(h_start, h_end):
                qT_res[tt * num_heads + _h] = qT_blk[tt][:, _h - h_start, :]

            sbm.open_scope(name="q-prep")
            q_tile = sbm.alloc_stack((tsz, inner), dtype=fp32)
            if q_sb != None:
                # Already on-core: an SBUF->SBUF copy that also does the bf16->fp32 widen (the HBM
                # path's DMA does it otherwise), with no descriptors and no wait on the HBM store.
                nisa.tensor_copy(q_tile[:tsz, :inner], q_sb[:tsz, tt, :inner])
            else:
                nisa.dma_copy(dst=q_tile[:tsz, :inner], src=q_2d[t0:t0 + tsz, 0:inner])
            qn_tile = sbm.alloc_stack((tsz, inner), dtype=fp32)
            q_sqsum_sb = None
            if use_tp:
                q_sqsum_sb = sbm.alloc_stack((tsz, 1), dtype=fp32)
                nisa.dma_copy(dst=q_sqsum_sb[:tsz, :1], src=q_sqsum_red[b, t0:t0 + tsz, :1])
            _apply_rms_norm_tiled(qn_tile, q_tile, qg_sb, q_sqsum_sb, eps_bias_sb, tsz, inner,
                                  inv_inner_full, sbm, col_off=out_off, col_width=my_inner)

            if do_q_rope:
                dhh = d_head // 2
                cos_pk = sbm.alloc_stack((tsz, heads_per_core, dhh), dtype=fp32)
                sin_pk = sbm.alloc_stack((tsz, heads_per_core, dhh), dtype=fp32)
                rope_tmp = sbm.alloc_stack((tsz, heads_per_core * dhh), dtype=fp32)
                # Same head-major vs seq-major auto-detect as K-rope (see Stage-3 comment).
                if q_rope_seq_major:
                    qc_ap = [[num_heads * dhh, tsz], [dhh, heads_per_core], [1, dhh]]
                    qc_off = (t0 * num_heads + h_start) * dhh
                else:
                    qc_ap = [[dhh, tsz], [T * dhh, heads_per_core], [1, dhh]]
                    qc_off = (h_start * T + t0) * dhh
                nisa.dma_copy(dst=cos_pk[:tsz, :, :], src=q_cos.ap(pattern=qc_ap, offset=qc_off))
                nisa.dma_copy(dst=sin_pk[:tsz, :, :], src=q_sin.ap(pattern=qc_ap, offset=qc_off))
                _apply_split_rope_block(q_tile, qn_tile,
                                        cos_pk.reshape((tsz, heads_per_core * dhh)),
                                        sin_pk.reshape((tsz, heads_per_core * dhh)), rope_tmp,
                                        tsz, num_heads, d_head, h_start, heads_per_core)
            else:
                nisa.tensor_copy(q_tile[:tsz, out_off:out_off + my_inner],
                                 qn_tile[:tsz, out_off:out_off + my_inner])

            qr_bf_all = sbm.alloc_stack((tsz, my_inner), dtype=out_dtype)
            nisa.tensor_copy(qr_bf_all[:tsz, :my_inner], q_tile[:tsz, out_off:out_off + my_inner])
            # Batched nc_transpose (PE) + single wide drain, same as K prep above.
            _transpose_heads_batched(qT_blk[tt], qr_bf_all, tsz, d_head, heads_per_core)
            sbm.close_scope()

        # ===== Stage 4b: 3-stage software-pipelined flash SDPA over (T-tile, head). Scores [Tq, S]. =====
        n_units = num_t_tiles * heads_per_core
        unit_tt = [0] * n_units
        unit_head = [0] * n_units
        u = 0
        for tt in range(num_t_tiles):
            for head_idx in range(h_start, h_end):
                unit_tt[u] = tt
                unit_head[u] = head_idx
                u = u + 1

        # Per-head output gate for this core's heads. The gate is per-(token, head) -- the
        # checkpoint expands [query_dim, heads] to [query_dim, inner] by repeating each head's
        # column d_head times -- so only ONE column per head carries information. Read those
        # heads_per_core columns for the whole t-tile in one strided DMA (stride d_head) rather
        # than a d_head-fold-redundant full [tsz, my_inner] read, then cast once.
        #
        # PERF NOTE: the stride-d_head gather below is descriptor-bound, not byte-bound -- it needs
        # one DMA descriptor PER ELEMENT, so it moves far fewer bytes per ns than the wide DMAs
        # beside it. Do not replace it with a contiguous [tsz, my_inner] read + per-head
        # compute-engine column extraction: that wide read costs about the same latency per
        # instruction while it moves 64x the bytes, and this DMA is already fully hidden behind
        # other engine work (no exposed DMA wait), so there is no time to recover. The extra
        # per-head casts would also add Vector work, so the net result is slower.
        # Keep the strided gather.
        gate_res = [None] * num_t_tiles
        if gate_fused_in_wq:
            # The gate logits already came out of the Q projection as its trailing columns, with the
            # AdaLN modulate applied by the projection's own fused norm. All that is left is
            # 2*sigmoid on THIS core's heads -- no second hidden read, no transpose, no matmul.
            for tt in range(num_t_tiles):
                tsz_g = t_sizes[tt]
                t0_g = tt * SQ_TILE
                gate_res[tt] = sbm.alloc_stack((tsz_g, heads_per_core), dtype=fp32)
                sbm.open_scope(name="gate-from-qproj")
                gl = sbm.alloc_stack((tsz_g, heads_per_core), dtype=fp32)
                gcol0 = inner + h_start
                if q_sb != None:
                    nisa.tensor_copy(gl[:tsz_g, :heads_per_core],
                                     q_sb[:tsz_g, tt, gcol0:gcol0 + heads_per_core])
                else:
                    nisa.dma_copy(dst=gl[:tsz_g, :heads_per_core],
                                  src=q_2d[t0_g:t0_g + tsz_g, gcol0:gcol0 + heads_per_core])
                nisa.activation(dst=gate_res[tt][:tsz_g, :heads_per_core], op=nl.sigmoid,
                                data=gl[:tsz_g, :heads_per_core])
                nisa.tensor_scalar(dst=gate_res[tt][:tsz_g, :heads_per_core],
                                   data=gate_res[tt][:tsz_g, :heads_per_core],
                                   op0=nl.multiply, operand0=2.0)
                sbm.close_scope()
        elif gate_in_kernel:
            # Project the gate here from the RAW query hidden. Only this core's heads are needed
            # (the gate multiplies this core's output), so the matmul is heads_per_core columns wide.
            for tt in range(num_t_tiles):
                tsz_g = t_sizes[tt]
                t0_g = tt * SQ_TILE
                gate_res[tt] = sbm.alloc_stack((tsz_g, heads_per_core), dtype=fp32)
                sbm.open_scope(name="gate-input")
                xg = sbm.alloc_stack((tsz_g, Dq_model), dtype=out_dtype)
                nisa.dma_copy(dst=xg[:tsz_g, :Dq_model], src=hidden_q[b, t0_g:t0_g + tsz_g, :Dq_model])
                r_col = None
                if fuse_q_adaln:
                    # Per-token RMS reciprocal over the MODEL dim (not sharded, so no all-reduce).
                    r_col = sbm.alloc_stack((tsz_g, 1), dtype=fp32)
                    xsq = sbm.alloc_stack((tsz_g, Dq_model), dtype=fp32)
                    nisa.activation(
                        dst=xsq[:tsz_g, :Dq_model], op=nl.square, data=xg[:tsz_g, :Dq_model],
                        reduce_op=nl.add, reduce_res=r_col[:tsz_g, :1],
                        reduce_cmd=nisa.reduce_cmd.reset_reduce,
                    )
                    nisa.activation(dst=r_col[:tsz_g, :1], op=nl.rsqrt, data=r_col[:tsz_g, :1],
                                    bias=adaln_eps_bias_sb[:tsz_g, :1], scale=1.0 / Dq_model)
                _gate_logits_tile(gate_res[tt], xg, wg_sb, gb_bc_sb, r_col, tsz_g, n_gchunks,
                                  h_start, heads_per_core, sbm)
                sbm.close_scope()
        elif have_gate:
            for tt in range(num_t_tiles):
                tsz_g = t_sizes[tt]
                gate_res[tt] = sbm.alloc_stack((tsz_g, heads_per_core), dtype=fp32)
                g_raw = sbm.alloc_stack((tsz_g, heads_per_core), dtype=gate.dtype)
                nisa.dma_copy(dst=g_raw[:tsz_g, :heads_per_core],
                              src=gate.ap(pattern=[[inner, tsz_g], [d_head, heads_per_core]],
                                          offset=(b * T + tt * SQ_TILE) * inner + out_off))
                nisa.tensor_copy(gate_res[tt][:tsz_g, :heads_per_core], g_raw[:tsz_g, :heads_per_core])

        # Seq-major output stages each t-tile's heads into a packed [tsz, my_inner] tile so the
        # HBM write is one wide DMA. head_first_out writes disjoint [d_head, tsz] head planes
        # straight to out_hbm, so no packing buffer is needed.
        attn_res = [None] * num_t_tiles
        if not head_first_out:
            for tt in range(num_t_tiles):
                attn_res[tt] = sbm.alloc_stack((t_sizes[tt], my_inner), dtype=out_dtype)
        sc_buf = [
            sbm.alloc_stack((SQ_TILE, num_s_tiles * SKV_TILE), dtype=fp32),
            sbm.alloc_stack((SQ_TILE, num_s_tiles * SKV_TILE), dtype=fp32),
            sbm.alloc_stack((SQ_TILE, num_s_tiles * SKV_TILE), dtype=fp32),
        ]
        scbf_buf = [
            sbm.alloc_stack((SQ_TILE, num_s_tiles * SKV_TILE), dtype=out_dtype),
            sbm.alloc_stack((SQ_TILE, num_s_tiles * SKV_TILE), dtype=out_dtype),
        ]
        rsum_buf = [
            sbm.alloc_stack((SQ_TILE, 1), dtype=fp32),
            sbm.alloc_stack((SQ_TILE, 1), dtype=fp32),
        ]
        # Softmax shift (-scale*rowmax) per unit, exported only under sp_partial. Same depth-2 rotation
        # as rsum_buf so BOTH are read at index i%2 at the PV site, where tt/head_idx are unambiguous --
        # that avoids having to index the stats by the pipeline's i+1 softmax lookahead.
        nsm_buf = None
        if sp_partial:
            nsm_buf = [
                sbm.alloc_stack((SQ_TILE, 1), dtype=fp32),
                sbm.alloc_stack((SQ_TILE, 1), dtype=fp32),
            ]
        # Per-KV-block minima produced by the score drain (see _flash_scores), consumed by the softmax
        # one pipeline step later, so this rotates over the SAME depth as sc_buf. One column per score
        # block (num_kv_blocks = ceil(S / F_TILE)), i.e. at most 4 elements per partition.
        _n_scblk = div_ceil(S, F_TILE)
        rmin_buf = [
            sbm.alloc_stack((SQ_TILE, _n_scblk), dtype=fp32),
            sbm.alloc_stack((SQ_TILE, _n_scblk), dtype=fp32),
            sbm.alloc_stack((SQ_TILE, _n_scblk), dtype=fp32),
        ]
        # Tuned (d_head>=P_TILE video-cross) path only: double-buffered transposed-probs. The
        # softmax stage produces scT here (one step ahead of PV, matching attention_cte's exp_tp_sb),
        # so the PV stage issues only its matmul. Allocated ONLY under use_tuned_flash, so the plain
        # flash path (the d_head<P_TILE default) does not pay for these buffers.
        scT_buf = None
        if use_tuned_flash and not pv_wide:
            # align=32: these are dma_transpose DESTINATIONS, and the compiler requires the
            # transpose output AP offset (buffer base + slice offset) to be 32B aligned. Without it
            # the base can land off-alignment and the compile fails with
            # "XBar transpose output offset needs to be 32B aligned" -- shape-dependent, so it
            # surfaces only at some geometries. Mirrors qkv_cte's align=32 on its DMA-transpose bufs.
            scT_buf = [
                sbm.alloc_stack((SKV_TILE, num_s_tiles, SQ_TILE), dtype=out_dtype, align=32),
                sbm.alloc_stack((SKV_TILE, num_s_tiles, SQ_TILE), dtype=out_dtype, align=32),
            ]

        # WIDE V-stationary path (pv_wide): process a head OUTER of its t-tiles. Each head owns a
        # wide transposed-probs buffer [SKV_TILE, num_s_tiles, T] holding ALL its t-tiles' probs, so
        # the head's PV is a single V-stationary sweep whose moving operand is the full query axis.
        # Double-buffer over heads so head h+1's fill (DMA-transpose + exp, off the PE) overlaps head
        # h's wide PV (the only PE work). This deletes the per-unit output nc_transpose AND amortizes
        # V LDWEIGHTS over the whole query axis, the two costs of the naive per-unit swap. Only
        # allocated under pv_wide so every other path's allocator state is unchanged.
        if pv_wide:
            # The probs relayout that fills this buffer is a dma_transpose, and the compiler
            # requires its DESTINATION offset to be 32B aligned ("XBar transpose output offset needs
            # to be 32B aligned"). The per-s-tile stride here IS the last dim, so a T that is not a
            # multiple of 16 bf16 elements (= 32B) puts sub*T off alignment and the COMPILE fails --
            # e.g. T=1554, which does exactly that. Pad the stride only; every slice
            # below still uses the true T / t_sizes, so the padding is never read or written.
            T_wide = ((T + 15) // 16) * 16
            scTw_buf = [
                sbm.alloc_stack((SKV_TILE, num_s_tiles, T_wide), dtype=out_dtype, align=32),
                sbm.alloc_stack((SKV_TILE, num_s_tiles, T_wide), dtype=out_dtype, align=32),
            ]
            # NOTE: the NKI parser frontend rejects `list(range(...))` (got range), so iterate the
            # plain int bounds directly. The tracer frontend accepts it. h_start/h_end are Python
            # ints at trace time.
            n_hw = h_end - h_start
            if n_hw > 0:
                _wide_fill_head(h_start, scTw_buf[0], num_t_tiles, t_sizes, num_heads, h_start, S,
                                scale, qT_res, KT_res, gate_res, have_gate,
                                sc_buf, scbf_buf, rsum_buf, d_head, sbm, rmin_buf=rmin_buf)
            for hi in range(n_hw):
                if hi + 1 < n_hw:
                    _wide_fill_head(h_start + hi + 1, scTw_buf[(hi + 1) % 2], num_t_tiles, t_sizes,
                                    num_heads, h_start, S, scale, qT_res, KT_res, gate_res,
                                    have_gate, sc_buf, scbf_buf, rsum_buf, d_head, sbm,
                                    rmin_buf=rmin_buf)
                head_idx = h_start + hi
                local_o = (head_idx - h_start) * d_head
                head_hf = sbm.alloc_stack((d_head, T), dtype=out_dtype)
                _wide_flash_pv(head_hf, scTw_buf[hi % 2], V_all, local_o, my_inner, d_head, T, S, sbm)
                nisa.dma_copy(dst=out_hbm[head_idx, :d_head, 0:T], src=head_hf[:d_head, 0:T])
            sbm.close_scope()  # batch
            continue

        # prologue
        if n_units > 0:
            t0u = unit_tt[0]
            h0 = unit_head[0]
            _flash_scores(sc_buf[0], qT_res[t0u * num_heads + h0], KT_res[h0], d_head, t_sizes[t0u], S,
                          neg_scale=-scale, rowmin=rmin_buf[0])
        if n_units > 1:
            t1u = unit_tt[1]
            h1 = unit_head[1]
            _flash_scores(sc_buf[1 % 3], qT_res[t1u * num_heads + h1], KT_res[h1], d_head, t_sizes[t1u], S,
                          neg_scale=-scale, rowmin=rmin_buf[1 % 3])
        if n_units > 0:
            if use_tuned_flash:
                _sm_g0 = (gate_res[unit_tt[0]][:t_sizes[unit_tt[0]],
                                               (unit_head[0] - h_start):(unit_head[0] - h_start) + 1]
                          if (pv_v_stationary and have_gate) else None)
                _tuned_flash_softmax(scbf_buf[0], scT_buf[0], rsum_buf[0], sc_buf[0],
                                     t_sizes[unit_tt[0]], S, sbm, rmin_buf[0],
                                     fold_recip=pv_v_stationary, gate_col=_sm_g0)
            else:
                _flash_softmax(scbf_buf[0], rsum_buf[0], sc_buf[0], t_sizes[unit_tt[0]], S, sbm,
                               rmin_buf[0], nsm_out=(nsm_buf[0] if sp_partial else None))
        for i in range(n_units):
            if i + 2 < n_units:
                tj = unit_tt[i + 2]
                hj = unit_head[i + 2]
                _flash_scores(sc_buf[(i + 2) % 3], qT_res[tj * num_heads + hj], KT_res[hj],
                              d_head, t_sizes[tj], S, neg_scale=-scale, rowmin=rmin_buf[(i + 2) % 3])
            if i + 1 < n_units:
                if use_tuned_flash:
                    _sm_g = (gate_res[unit_tt[i + 1]][:t_sizes[unit_tt[i + 1]],
                                                      (unit_head[i + 1] - h_start):(unit_head[i + 1] - h_start) + 1]
                             if (pv_v_stationary and have_gate) else None)
                    _tuned_flash_softmax(scbf_buf[(i + 1) % 2], scT_buf[(i + 1) % 2],
                                         rsum_buf[(i + 1) % 2], sc_buf[(i + 1) % 3],
                                         t_sizes[unit_tt[i + 1]], S, sbm, rmin_buf[(i + 1) % 3],
                                         fold_recip=pv_v_stationary, gate_col=_sm_g)
                else:
                    _flash_softmax(scbf_buf[(i + 1) % 2], rsum_buf[(i + 1) % 2], sc_buf[(i + 1) % 3],
                                   t_sizes[unit_tt[i + 1]], S, sbm, rmin_buf[(i + 1) % 3],
                                   nsm_out=(nsm_buf[(i + 1) % 2] if sp_partial else None))
            tt = unit_tt[i]
            head_idx = unit_head[i]
            tsz = t_sizes[tt]
            local_o = (head_idx - h_start) * d_head
            local_h = head_idx - h_start
            gate_col = gate_res[tt][:tsz, local_h:local_h + 1] if have_gate else None
            t0 = tt * SQ_TILE
            if head_first_out:
                # Head on the partition axis: heads cannot stack there (my_inner > 128), so write
                # each head's [d_head, tsz] plane directly to its own out_hbm slice.
                head_out = sbm.alloc_stack((d_head, tsz), dtype=out_dtype)
                if use_tuned_flash:
                    # V-stationary: recip[*gate] already folded into the probs by the softmax stage,
                    # so PV re-folds nothing (gate_col=None) and emits [d_head, tsz] with no transpose.
                    _tuned_flash_pv(head_out, scT_buf[i % 2], rsum_buf[i % 2], V_all, local_o,
                                    my_inner, d_head, tsz, S, sbm, bhs_out=True,
                                    gate_col=(None if pv_v_stationary else gate_col),
                                    v_stationary=pv_v_stationary)
                else:
                    _flash_pv(head_out, scbf_buf[i % 2], rsum_buf[i % 2], V_all, local_o, my_inner,
                              d_head, tsz, S, sbm, bhs_out=True, gate_col=gate_col,
                              probs_transpose_dma=pv_transpose_dma, sp_partial=sp_partial)
                nisa.dma_copy(dst=out_hbm[head_idx, :d_head, t0:t0 + tsz],
                              src=head_out[:d_head, :tsz])
                if sp_partial:
                    # Unit i's stats, read at i%2 exactly like the row_sum the PV above consumed.
                    nisa.dma_copy(dst=rsum_hbm[b, t0:t0 + tsz, head_idx:head_idx + 1],
                                  src=rsum_buf[i % 2][:tsz, :1])
                    nisa.dma_copy(dst=nsm_hbm[b, t0:t0 + tsz, head_idx:head_idx + 1],
                                  src=nsm_buf[i % 2][:tsz, :1])
            else:
                head_out = sbm.alloc_stack((tsz, d_head), dtype=out_dtype)
                if use_tuned_flash:
                    _tuned_flash_pv(head_out, scT_buf[i % 2], rsum_buf[i % 2], V_all, local_o,
                                    my_inner, d_head, tsz, S, sbm, gate_col=gate_col)
                else:
                    _flash_pv(head_out, scbf_buf[i % 2], rsum_buf[i % 2], V_all, local_o, my_inner,
                              d_head, tsz, S, sbm, gate_col=gate_col,
                              probs_transpose_dma=pv_transpose_dma, sp_partial=sp_partial)
                if sp_partial:
                    nisa.dma_copy(dst=rsum_hbm[b, t0:t0 + tsz, head_idx:head_idx + 1],
                                  src=rsum_buf[i % 2][:tsz, :1])
                    nisa.dma_copy(dst=nsm_hbm[b, t0:t0 + tsz, head_idx:head_idx + 1],
                                  src=nsm_buf[i % 2][:tsz, :1])
                nisa.tensor_copy(attn_res[tt][:tsz, local_o:local_o + d_head], head_out[:tsz, :d_head])
                if head_idx == h_end - 1:
                    nisa.dma_copy(dst=out_hbm[b, t0:t0 + tsz, out_off:out_off + my_inner],
                                  src=attn_res[tt][:tsz, :my_inner])
        sbm.close_scope()  # batch

    sbm.close_scope()  # top
    if sp_partial:
        # (unnormalized numerator, row_sum, -scale*rowmax). The caller all-gathers these across the SP
        # group and merges: m_r = -nsm_r ; M = max_r m_r ; w_r = exp(m_r - M) ;
        # out = (sum_r num_r*w_r) / (sum_r rsum_r*w_r). Any per-head gate is already in num_r.
        return out_hbm, rsum_hbm, nsm_hbm
    return out_hbm
