# SPDX-License-Identifier: Apache-2.0
"""Head-first FeedForward kernels for the LTX-2 video and audio FFN.

This file is a modified copy of ``vllm_neuron/functional/hf_ffn.py`` of vllm-neuron at commit
``7a134e1ed2``. ``wrap_nki`` comes from ``nki_hop_compat`` of this package, and
``stream_shuffle_broadcast`` comes from the ``nkilib`` of the Neuron SDK. The ``LTX2_*`` tuning
variables of the source file are constants here. Above ``_FP8_FFN_TILE_MIN_S`` tokens, the fp8
FFN uses one token-tiled call on each platform.

The kernels compute out = GELU_tanh(x @ W_in + b_in) @ W_out. The model applies the RMS norm and
the AdaLN modulate to x before the call. proj_in runs head-first ([D, S], D on the partition axis),
so it contracts D with no PE identity-matmul transpose. proj_out contracts FF on the partition axis
and writes a seq-major [S, D] output directly:
  proj_in  W_in  [D, FF]  contract D  -> h [FF, S]   (D on partition)
  proj_out W_out [FF, D]  contract FF -> o [S,  D]   (FF on partition)

Entry points: bf16 (_hf_ffn_nonorm_sm_ffshard through hf_ffn_proj) and fp8 (the *_fp8n and
*_fp8n_t kernels through hf_ffn_proj_fp8n). Each LNC core runs proj_in on one half of FF (one half
of the W_in DMA), and the kernel adds the two [S, D] partials.

TP: W_in is column-parallel (this rank owns FF = inner_dim//tp columns). W_out is row-parallel
(this rank contracts its FF shard into an [S, D] partial). The entry points return this partial.
The model does the all-reduce over the TP group, and it adds b_out, applies the gate and does the
residual add.
"""

import nki
import nki.isa as nisa
import nki.language as nl
import torch
from nkilib.core.utils.stream_shuffle_broadcast import stream_shuffle_broadcast
from torch import Tensor

from vllm_omni_neuron.kernels.nki_hop_compat import wrap_nki

P = 128
S_MOV = 512

# How the kernels fetch the FFN weights. The two settings below change only the fetch and not the
# math, so the output is bit-exact.
#
# dge_mode=none: static DMA descriptors. With the default (unknown), the compiler assigns software
# DGE on the GpSimd queue. This disables the DMA prefetch, and the Tensor engine then waits for the
# descriptors.
#
# W_out hoist (bf16 W_out only, in _proj_out_dfree_ffrange): load the whole FF shard of W_out for this
# core into SBUF one time. Each descriptor then spans a full D row, in place of a new read of a
# 512-wide D block for each output block. The hoist costs n_ff_local*D elements per SBUF partition in
# addition to the activation and h tiles. Thus _WHOIST_MAX_ELEM caps it, and a shape over the cap keeps
# the per-block reads. At the LTX-2 shapes with TP4, the cap admits the audio FFN (8 x 2048) and not
# the video FFN (16 x 4096). A cap of 65536 also admits the video FFN, but the SBUF pressure then makes
# the step slower.
_DGE_MODE = nisa.dge_mode.none
_WHOIST_MAX_ELEM = 32768


# The ff-shard entry adds the [S,D] partials of the two cores with DMA adds after a core barrier. One
# reduce at the end (2 x 6.3MB read + 6.3MB write per core at the video shape) runs while all engines
# are idle. It also delays the TP all-reduce. Thus the kernel reduces the partial in column phases. It
# starts each phase when both cores finish the proj_out column blocks of that phase. Thus each phase
# overlaps the remaining matmuls, and only the last phase is exposed. The phases end at blocks
# n-5, n-3 and n-1 of the n 512-wide output blocks, so the last phase is one block. A shape with fewer
# than 6 blocks (the audio FFN) keeps one reduce, which is small there. The output is the same as with
# one reduce, because the adds and their order do not change.
def _reduce_phase_ends(n_dfree):
    """Return the phase ends of the partial reduce, in 512-wide output column blocks.

    The result is ``[0, n - 5, n - 3, n - 1, n]`` for ``n >= 6`` blocks, else ``[0, n]``.
    """
    ends = [0]
    if n_dfree >= 6:
        ends.append(n_dfree - 5)
        ends.append(n_dfree - 3)
        ends.append(n_dfree - 1)
    ends.append(n_dfree)
    return ends


# Token chunking of the bf16 FFN kernel (nonorm, seq-major output, ff-shard). The kernel keeps x [D, S]
# and h [FF/2, S] in SBUF for all S tokens of one call. Above about 1536 tokens these do not fit. The
# compiler then spills them to HBM, which makes the FFN much slower. This occurs at 1920x1088 with SP4
# (8160 tokens per rank).
# An input of at most _BF16_FFN_ONE_CALL_S tokens uses one call (768x512 at SP4 is 1536 tokens).
# The code splits a longer input into equal chunks of at most _BF16_FFN_CHUNK_S tokens. Each token is
# independent, so the output does not change. At 8160 tokens, chunks of about 1024 tokens give the
# fastest step. The source file reads LTX2_BF16_FFN_MAX_S to override both values. This copy uses
# the defaults.
_BF16_FFN_ONE_CALL_S = 1536
_BF16_FFN_CHUNK_S = 1024
# Largest token count per call of the single-call fp8 FFN kernel. The kernel is much slower above about
# 3k tokens per call, and 8160 tokens in one call do not fit in SBUF.
_FP8_FFN_MAX_S = 2048
# Above _FP8_FFN_TILE_MIN_S tokens, the fp8 FFN runs one token-tiled kernel call
# (_hf_ffn_nonorm_sm_ffshard_fp8n_t) with blocks of at most _FP8_FFN_TILE_S tokens, in place of
# separate token-chunk calls. The output does not change. The source file uses the tiled call only
# on trn3 above 4096 tokens. On the native backend, the chunk calls are much slower than one call,
# and they change the video. The tiled call does not change the video. Thus this copy uses the
# tiled call on each platform above _FP8_FFN_MAX_S tokens, and it does not use the fp8 chunk calls.
_FP8_FFN_TILE_S = 2048
_FP8_FFN_TILE_MIN_S = _FP8_FFN_MAX_S


# The e4m3 maximum on trn2 is 240 (torch float8_e4m3fn has 448). The bit patterns agree below 240, so
# the code scales each tensor that goes into the kernel to |x| <= 240. The @nki.jit bodies read it
# at module scope.
_FP8_MAX = 240.0
F_BLK = 512  # FF-block width for COALESCED weight DMA (1024B contiguous/row vs 256B for 128-tiles)


def _proj_in_coalesced_local(fb, local_blk, xn, w_in_hf, b_in_col, h_res, Ss, n_dtiles, n_stiles):
    """Compute the global FF block ``fb`` of h = GELU_tanh(xn @ W_in + b_in) into the local
    block ``local_blk`` of ``h_res`` (FF shard).

    The function reads W_in and the bias at the global FF offsets of ``fb``. ``h_res`` holds
    only the FF tiles of this core. Each descriptor reads a 512-wide FF span of W_in (1024
    contiguous bytes for each row), so the load needs 4 times fewer descriptors than 128-wide
    tiles. The matmuls read 128-wide FF slices of the resident block.
    """
    fp32 = nl.float32
    fb0 = fb * F_BLK
    fbsz = min(F_BLK, w_in_hf.shape[1] - fb0)
    n_ff_sub = (fbsz + P - 1) // P
    w_wide = nl.ndarray((P, n_dtiles, fbsz), dtype=w_in_hf.dtype, buffer=nl.sbuf)
    for dt in range(n_dtiles):
        nisa.dma_copy(
            dst=w_wide[:P, dt, :fbsz],
            src=w_in_hf[dt * P : dt * P + P, fb0 : fb0 + fbsz],
            dge_mode=_DGE_MODE,
        )
    for fs in range(n_ff_sub):
        fl = fs * P
        gft = fb * (F_BLK // P) + fs  # GLOBAL FF tile (for bias)
        lft = local_blk * (F_BLK // P) + fs  # LOCAL h_res tile
        bi = nl.ndarray((P, 1), dtype=fp32, buffer=nl.sbuf)
        nisa.dma_copy(dst=bi[:P, :1], src=b_in_col[gft * P : gft * P + P, :1], dge_mode=_DGE_MODE)
        for st in range(n_stiles):
            s0 = st * S_MOV
            ssz = min(S_MOV, Ss - s0)
            acc = nl.ndarray((P, ssz), dtype=fp32, buffer=nl.psum)
            for dt in range(n_dtiles):
                nisa.nc_matmul(
                    acc[:P, :ssz],
                    w_wide[:P, dt, fl : fl + P],
                    xn[:P, dt, s0 : s0 + ssz],
                    accumulate=(dt != 0),
                )
            nisa.activation(
                dst=h_res[:P, lft, s0 : s0 + ssz],
                op=nl.gelu_apprx_tanh,
                data=acc[:P, :ssz],
                bias=bi[:P, :1],
                scale=1.0,
            )


def _proj_in_fp8_local(fb, local_blk, x8, w_in8, b_in_col, deq_col, h_res, Ss, n_dtiles, n_stiles):
    """fp8 proj_in for GLOBAL FF block `fb` into LOCAL h_res block `local_blk` (ff-shard).

    Both operands are e4m3, and each matmul runs in double_row mode. This mode contracts two 128-row K
    tiles per instruction, which is the 2x fp8 rate of the Tensor engine. The operands have the layout
    [128, 2, M|N] with the pair of K tiles on the middle axis. This is the [P, n_dtiles, *] layout,
    sliced 2 tiles at a time. The dequant (per-FF-row weight scale times the per-tensor activation
    scale) is a per-partition vector here (FF is the partition axis of acc). Thus the `scale` of the
    GELU activation applies it at no extra cost.
    """
    fp32 = nl.float32
    fb0 = fb * F_BLK
    fbsz = min(F_BLK, w_in8.shape[1] - fb0)
    n_ff_sub = (fbsz + P - 1) // P
    n_pair = n_dtiles // 2
    w8 = nl.ndarray((P, n_dtiles, fbsz), dtype=w_in8.dtype, buffer=nl.sbuf)
    for dt in range(n_dtiles):
        nisa.dma_copy(
            dst=w8[:P, dt, :fbsz],
            src=w_in8[dt * P : dt * P + P, fb0 : fb0 + fbsz],
            dge_mode=_DGE_MODE,
        )
    for fs in range(n_ff_sub):
        fl = fs * P
        gft = fb * (F_BLK // P) + fs
        lft = local_blk * (F_BLK // P) + fs
        bi = nl.ndarray((P, 1), dtype=fp32, buffer=nl.sbuf)
        nisa.dma_copy(dst=bi[:P, :1], src=b_in_col[gft * P : gft * P + P, :1], dge_mode=_DGE_MODE)
        dq = nl.ndarray((P, 1), dtype=fp32, buffer=nl.sbuf)
        nisa.dma_copy(dst=dq[:P, :1], src=deq_col[gft * P : gft * P + P, :1], dge_mode=_DGE_MODE)
        for st in range(n_stiles):
            s0 = st * S_MOV
            ssz = min(S_MOV, Ss - s0)
            acc = nl.ndarray((P, ssz), dtype=fp32, buffer=nl.psum)
            for j in range(n_pair):
                nisa.nc_matmul(
                    acc[:P, :ssz],
                    w8[:P, 2 * j : 2 * j + 2, fl : fl + P],
                    x8[:P, 2 * j : 2 * j + 2, s0 : s0 + ssz],
                    perf_mode=nisa.matmul_perf_mode.double_row,
                    accumulate=(j != 0),
                )
            nisa.activation(
                dst=h_res[:P, lft, s0 : s0 + ssz],
                op=nl.gelu_apprx_tanh,
                data=acc[:P, :ssz],
                bias=bi[:P, :1],
                scale=dq[:P, :1],
            )


def _ffshard_reduce(part, out, r_lo, r_hi, c0, c1):
    """Write part[0] + part[1] to out[r_lo:r_hi, c0:c1] with the DMA engines.

    A core barrier first makes sure that both cores wrote these columns of their partials.
    """
    nisa.core_barrier(part, (0, 1))
    for r0 in range(r_lo, r_hi, P):
        rn = min(P, r_hi - r0)
        nisa.dma_compute(
            dst=out[r0 : r0 + rn, c0:c1],
            srcs=[part[0, r0 : r0 + rn, c0:c1], part[1, r0 : r0 + rn, c0:c1]],
            reduce_op=nl.add,
        )


def _proj_out_dfree_ffrange(h_src, w_out_hf, out, Ss, Dd, ft_lo, ft_hi, red=None):
    """Seq-major output over a contiguous FF range [ft_lo,ft_hi): out[S,D] = h[:, FF range] @ W_out[FF range, :].
    h_src holds the FF tiles of this core at local indices 0.. (n_ftiles/2 tiles). w_out_hf is the full
    [FF,D], so the function indexes its global FF rows (ft_lo..ft_hi). The result is a full [S,D]
    partial, and the entry kernel adds the partials of the two cores. If red is set, the function also
    reduces each phase except the last. Full D free axis."""
    fp32 = nl.float32
    n_smt = (Ss + P - 1) // P
    n_dfree = (Dd + S_MOV - 1) // S_MOV
    n_ff_local = ft_hi - ft_lo
    # Whole FF-shard of W_out resident when it fits the SBUF budget (see _WHOIST_MAX_ELEM).
    w_full = None
    if n_ff_local * Dd <= _WHOIST_MAX_ELEM:
        w_full = nl.ndarray((P, n_ff_local, Dd), dtype=w_out_hf.dtype, buffer=nl.sbuf)
        for j in range(n_ff_local):
            nisa.dma_copy(
                dst=w_full[:P, j, :Dd],
                src=w_out_hf[(ft_lo + j) * P : (ft_lo + j) * P + P, 0:Dd],
                dge_mode=_DGE_MODE,
            )
    for df in range(n_dfree):
        d0 = df * S_MOV
        dsz = min(S_MOV, Dd - d0)
        w_res = None
        if w_full is None:
            w_res = nl.ndarray((P, n_ff_local, dsz), dtype=w_out_hf.dtype, buffer=nl.sbuf)
            for j in range(n_ff_local):
                gft = ft_lo + j
                nisa.dma_copy(
                    dst=w_res[:P, j, :dsz], src=w_out_hf[gft * P : gft * P + P, d0 : d0 + dsz]
                )
        for smt in range(n_smt):
            s0 = smt * P
            ssz = min(P, Ss - s0)
            acc = nl.ndarray((ssz, dsz), dtype=fp32, buffer=nl.psum)
            for j in range(n_ff_local):
                # h_src holds this core's FF-shard at LOCAL index j
                _wj = w_full[:P, j, d0 : d0 + dsz] if w_full is not None else w_res[:P, j, :dsz]
                nisa.nc_matmul(
                    acc[:ssz, :dsz],
                    h_src[:P, j, s0 : s0 + ssz],
                    _wj,
                    accumulate=(j != 0),
                )
            o = nl.ndarray((ssz, dsz), dtype=out.dtype, buffer=nl.sbuf)
            nisa.tensor_copy(o[:ssz, :dsz], acc[:ssz, :dsz])
            nisa.dma_copy(dst=out[s0 : s0 + ssz, d0 : d0 + dsz], src=o[:ssz, :dsz])
        # red = (part, out, r_lo, r_hi, phase ends): reduce a phase as soon as its last block is written.
        if red is not None:
            for _k in range(1, len(red[4]) - 1):
                if red[4][_k] == df + 1:
                    _ffshard_reduce(
                        red[0], red[1], red[2], red[3], red[4][_k - 1] * S_MOV, (df + 1) * S_MOV
                    )


def _proj_gelu_proj(xn, w_in_hf, w_out_hf, b_in_col, out, Dd, Ss, FF, red=None):
    """h = GELU_tanh(xn@W_in + b_in); out = h@W_out. It runs inline in the _hf_ffn_nonorm_sm_ffshard trace.

    The kernel runs with 2 programs (grid=(2,)). Each core computes proj_in only for its FF half of h,
    with half the W_in DMA and half the proj_in compute. Its proj_out then contracts only that FF half
    into a full seq-major [S, D] partial in out, and the entry kernel adds the partials.
    """
    n_dtiles = (Dd + P - 1) // P
    n_stiles = (Ss + S_MOV - 1) // S_MOV
    # FF shard: each core computes only its half of the FF blocks (half the W_in DMA and half of
    # proj_in). Its proj_out over that FF half then writes a full [S, D] partial to out.
    # `out` is the per-program 2D slice [S, D] of the caller (part[p]).
    # n_fblk must be even (FF is a multiple of 2*F_BLK). The code does not check it.
    n_fblk = (FF + F_BLK - 1) // F_BLK
    blk_per = F_BLK // P  # FF-tiles per block (4)
    p = nl.program_id(0)
    half_fblk = n_fblk // 2
    n_ff_local = half_fblk * blk_per
    h_res = nl.ndarray((P, n_ff_local, Ss), dtype=xn.dtype, buffer=nl.sbuf)
    for j in range(half_fblk):
        fb = p * half_fblk + j  # this core's global FF block
        _proj_in_coalesced_local(fb, j, xn, w_in_hf, b_in_col, h_res, Ss, n_dtiles, n_stiles)
    ft_lo = p * n_ff_local
    _proj_out_dfree_ffrange(h_res, w_out_hf, out, Ss, Dd, ft_lo, ft_lo + n_ff_local, red=red)


@nki.jit
def _hf_ffn_nonorm_sm_ffshard(x_hf, w_in_hf, w_out_hf, b_in_col):
    # FF shard, seq-major output: each LNC core computes only its FF half of proj_in (half the W_in DMA
    # and half the proj_in compute). Its proj_out over that FF half writes a full [S, D] partial to
    # part[p]. After a core barrier, the DMA engines add the two partials (dma_compute add), and each
    # core reduces half of the rows. Thus out is the final [S, D], and torch needs no separate
    # [2, S, D] -> [S, D] add.
    Dd, Ss = x_hf.shape
    _, FF = w_in_hf.shape
    n_dtiles = (Dd + P - 1) // P
    part = nl.ndarray(
        (2, Ss, Dd), dtype=x_hf.dtype, buffer=nl.shared_hbm, name="hf_ffn_ffshard_part"
    )
    out = nl.ndarray((Ss, Dd), dtype=x_hf.dtype, buffer=nl.shared_hbm)
    xn = nl.ndarray((P, n_dtiles, Ss), dtype=x_hf.dtype, buffer=nl.sbuf)
    for dt in range(n_dtiles):
        nisa.dma_copy(dst=xn[:P, dt, :Ss], src=x_hf[dt * P : dt * P + P, :Ss], dge_mode=_DGE_MODE)
    p = nl.program_id(0)
    band = (Ss + 1) // 2
    r_lo = p * band
    r_hi = min(r_lo + band, Ss)
    # Reduce phase ends in 512-wide output column blocks (see _reduce_phase_ends).
    n_dfree = (Dd + S_MOV - 1) // S_MOV
    ends = _reduce_phase_ends(n_dfree)
    red = None
    if len(ends) > 2:
        red = (part, out, r_lo, r_hi, ends)
    _proj_gelu_proj(xn, w_in_hf, w_out_hf, b_in_col, part[p], Dd, Ss, FF, red=red)
    _ffshard_reduce(part, out, r_lo, r_hi, ends[-2] * S_MOV, Dd)
    return out


def _proj_out_fp8_tok(h8, w_out8, sw_bc, tok_hbm, out, Ss, Dd, ft_lo, n_ff_local, red=None, so=0):
    """Compute the fp8 proj_out with one scale for each token of h.

    The tokens are on the partition axis of ``acc``, so the token scale is a vector on the
    partition axis. The weight scale of each D column is a row on the free axis. One
    scalar_tensor_tensor on the PSUM eviction applies the two scales, in one Vector pass.
    """
    fp32 = nl.float32
    n_smt = (Ss + P - 1) // P
    n_dfree = (Dd + S_MOV - 1) // S_MOV
    n_pair = n_ff_local // 2
    tok = nl.ndarray((P, n_smt), dtype=fp32, buffer=nl.sbuf)
    for smt in range(n_smt):
        s0 = smt * P
        ssz = min(P, Ss - s0)
        nisa.dma_copy(dst=tok[:ssz, smt : smt + 1], src=tok_hbm[so + s0 : so + s0 + ssz, 0:1])
    for df in range(n_dfree):
        d0 = df * S_MOV
        dsz = min(S_MOV, Dd - d0)
        w8 = nl.ndarray((P, n_ff_local, dsz), dtype=w_out8.dtype, buffer=nl.sbuf)
        for j in range(n_ff_local):
            gft = ft_lo + j
            nisa.dma_copy(
                dst=w8[:P, j, :dsz],
                src=w_out8[gft * P : gft * P + P, d0 : d0 + dsz],
                dge_mode=_DGE_MODE,
            )
        for smt in range(n_smt):
            s0 = smt * P
            ssz = min(P, Ss - s0)
            acc = nl.ndarray((ssz, dsz), dtype=fp32, buffer=nl.psum)
            for j in range(n_pair):
                nisa.nc_matmul(
                    acc[:ssz, :dsz],
                    h8[:P, 2 * j : 2 * j + 2, s0 : s0 + ssz],
                    w8[:P, 2 * j : 2 * j + 2, :dsz],
                    perf_mode=nisa.matmul_perf_mode.double_row,
                    accumulate=(j != 0),
                )
            o = nl.ndarray((ssz, dsz), dtype=out.dtype, buffer=nl.sbuf)
            nisa.scalar_tensor_tensor(
                dst=o[:ssz, :dsz],
                data=acc[:ssz, :dsz],
                op0=nl.multiply,
                operand0=tok[:ssz, smt : smt + 1],
                op1=nl.multiply,
                operand1=sw_bc[:ssz, d0 : d0 + dsz],
            )
            nisa.dma_copy(dst=out[so + s0 : so + s0 + ssz, d0 : d0 + dsz], src=o[:ssz, :dsz])
        # Phased partial reduce, as in _proj_out_dfree_ffrange (see _reduce_phase_ends).
        if red is not None:
            for _k in range(1, len(red[4]) - 1):
                if red[4][_k] == df + 1:
                    _ffshard_reduce(
                        red[0], red[1], red[2], red[3], red[4][_k - 1] * S_MOV, (df + 1) * S_MOV
                    )


@nki.jit
def _hf_ffn_nonorm_sm_ffshard_fp8n(x8_hf, w_in8, w_out8, b_in_col, deq_col, w_out_sc):
    # The fp8 FFN (the source file LTX2_FFN_FP8=4): both projections in fp8 double_row, with a per-token
    # scale on h (the proj_out input). FF is the contraction axis of proj_out, so a per-token scale factors
    # out of the sum, and the PSUM eviction applies it. The bound is the L2 norm of the token over the FF
    # rows of this core. This is >= the max |h| of the token, so no value clips. The PE adds the squares
    # with ones-vector matmuls, which is faster than a GpSimd cross-partition max per FF tile. A typical |h|
    # is then near 240/sqrt(FF_local), well inside the normal range of e4m3, where the 3-bit relative
    # precision applies.
    Dd, Ss = x8_hf.shape
    adt = nl.bfloat16
    _, FF = w_in8.shape
    fp32 = nl.float32
    n_dtiles = (Dd + P - 1) // P
    n_stiles = (Ss + S_MOV - 1) // S_MOV
    part = nl.ndarray((2, Ss, Dd), dtype=adt, buffer=nl.shared_hbm, name="hf_ffn_fp8n_part")
    out = nl.ndarray((Ss, Dd), dtype=adt, buffer=nl.shared_hbm)
    tok_hbm = nl.ndarray((2, Ss, 1), dtype=fp32, buffer=nl.shared_hbm, name="hf_ffn_fp8n_tok")
    x8 = nl.ndarray((P, n_dtiles, Ss), dtype=w_in8.dtype, buffer=nl.sbuf)
    # x8_hf is already scaled and cast to e4m3, so the load moves half the bytes and needs no
    # conversion pass.
    for dt in range(n_dtiles):
        nisa.dma_copy(dst=x8[:P, dt, :Ss], src=x8_hf[dt * P : dt * P + P, :Ss], dge_mode=_DGE_MODE)
    p = nl.program_id(0)
    n_fblk = (FF + F_BLK - 1) // F_BLK
    blk_per = F_BLK // P
    half_fblk = n_fblk // 2
    n_ff_local = half_fblk * blk_per
    h_res = nl.ndarray((P, n_ff_local, Ss), dtype=adt, buffer=nl.sbuf)
    for j in range(half_fblk):
        _proj_in_fp8_local(
            p * half_fblk + j, j, x8, w_in8, b_in_col, deq_col, h_res, Ss, n_dtiles, n_stiles
        )
    ones = nl.ndarray((P, 1), dtype=adt, buffer=nl.sbuf)
    nisa.memset(ones[:P, :1], value=1.0)
    ss_ps = []
    for c in range(n_stiles):
        ss_ps.append(nl.ndarray((1, min(S_MOV, Ss - c * S_MOV)), dtype=fp32, buffer=nl.psum))
    for k in range(n_ff_local):
        hsq = nl.ndarray((P, Ss), dtype=adt, buffer=nl.sbuf)
        nisa.tensor_tensor(hsq[:P, :Ss], h_res[:P, k, :Ss], h_res[:P, k, :Ss], op=nl.multiply)
        for c in range(n_stiles):
            s0 = c * S_MOV
            sz = min(S_MOV, Ss - s0)
            nisa.nc_matmul(
                ss_ps[c][0:1, :sz], ones[:P, 0:1], hsq[:P, s0 : s0 + sz], accumulate=(k != 0)
            )
    rmax = nl.ndarray((1, Ss), dtype=fp32, buffer=nl.sbuf)
    for c in range(n_stiles):
        s0 = c * S_MOV
        sz = min(S_MOV, Ss - s0)
        nisa.activation(dst=rmax[0:1, s0 : s0 + sz], op=nl.sqrt, data=ss_ps[c][0:1, :sz])
    # 3% headroom covers the bf16 rounding of h^2; the floor keeps an all-zero token finite
    nisa.tensor_scalar(
        dst=rmax[0:1, :Ss],
        data=rmax[0:1, :Ss],
        op0=nl.multiply,
        operand0=1.03,
        op1=nl.maximum,
        operand1=1e-6,
    )
    rinv = nl.ndarray((P, Ss), dtype=fp32, buffer=nl.sbuf)
    nisa.activation(dst=rinv[0:1, :Ss], op=nl.reciprocal, data=rmax[0:1, :Ss], scale=1.0 / _FP8_MAX)
    stream_shuffle_broadcast(rinv[0:1, :Ss], rinv)
    h8 = nl.ndarray((P, n_ff_local, Ss), dtype=w_out8.dtype, buffer=nl.sbuf)
    for k in range(n_ff_local):
        nisa.tensor_tensor(h8[:P, k, :Ss], h_res[:P, k, :Ss], rinv[:P, :Ss], op=nl.multiply)
    # per-token dequant (bound/240), staged through HBM as an [S, 1] column for the eviction
    tdq = nl.ndarray((1, Ss), dtype=fp32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=tdq[0:1, :Ss], data=rmax[0:1, :Ss], op0=nl.multiply, operand0=1.0 / _FP8_MAX
    )
    nisa.dma_copy(dst=tok_hbm[p].reshape((1, Ss)), src=tdq[0:1, :Ss])
    sw_bc = nl.ndarray((P, Dd), dtype=fp32, buffer=nl.sbuf)
    nisa.dma_copy(dst=sw_bc[0:1, :Dd], src=w_out_sc[0:1, 0:Dd])
    stream_shuffle_broadcast(sw_bc[0:1, :Dd], sw_bc)
    band = (Ss + 1) // 2
    r_lo = p * band
    r_hi = min(r_lo + band, Ss)
    # Same phased partial reduce as the bf16 entry (see _reduce_phase_ends).
    n_dfree = (Dd + S_MOV - 1) // S_MOV
    ends = _reduce_phase_ends(n_dfree)
    red = None
    if len(ends) > 2:
        red = (part, out, r_lo, r_hi, ends)
    _proj_out_fp8_tok(
        h8, w_out8, sw_bc, tok_hbm[p], part[p], Ss, Dd, p * n_ff_local, n_ff_local, red=red
    )
    _ffshard_reduce(part, out, r_lo, r_hi, ends[-2] * S_MOV, Dd)
    return out


@nki.jit
def _hf_ffn_nonorm_sm_ffshard_fp8n_t(x8_hf, w_in8, w_out8, b_in_col, deq_col, w_out_sc):
    # Token-tiled form of _hf_ffn_nonorm_sm_ffshard_fp8n (the input is already e4m3). The single-call kernel
    # keeps x8, h_res, h8 and the per-token vectors for all tokens in SBUF. It is slow above about 3k tokens
    # per rank, and 8160 tokens do not fit. Here one call loops over token blocks of at most _FP8_FFN_TILE_S
    # tokens. Each block runs proj_in, the per-token h scale and proj_out as the single call does. The blocks
    # write into the shared full-S partials, so the values do not change. The FF-shard reduce runs once, after
    # the last block (its phased part overlaps the proj_out of the last block).
    Dd, Ss = x8_hf.shape
    adt = nl.bfloat16
    _, FF = w_in8.shape
    fp32 = nl.float32
    n_dtiles = (Dd + P - 1) // P
    part = nl.ndarray((2, Ss, Dd), dtype=adt, buffer=nl.shared_hbm, name="hf_ffn_fp8nt_part")
    out = nl.ndarray((Ss, Dd), dtype=adt, buffer=nl.shared_hbm)
    tok_hbm = nl.ndarray((2, Ss, 1), dtype=fp32, buffer=nl.shared_hbm, name="hf_ffn_fp8nt_tok")
    p = nl.program_id(0)
    n_fblk = (FF + F_BLK - 1) // F_BLK
    blk_per = F_BLK // P
    half_fblk = n_fblk // 2
    n_ff_local = half_fblk * blk_per
    sw_bc = nl.ndarray((P, Dd), dtype=fp32, buffer=nl.sbuf)
    nisa.dma_copy(dst=sw_bc[0:1, :Dd], src=w_out_sc[0:1, 0:Dd])
    stream_shuffle_broadcast(sw_bc[0:1, :Dd], sw_bc)
    ones = nl.ndarray((P, 1), dtype=adt, buffer=nl.sbuf)
    nisa.memset(ones[:P, :1], value=1.0)
    band = (Ss + 1) // 2
    r_lo = p * band
    r_hi = min(r_lo + band, Ss)
    n_dfree = (Dd + S_MOV - 1) // S_MOV
    ends = _reduce_phase_ends(n_dfree)
    n_tb = (Ss + _FP8_FFN_TILE_S - 1) // _FP8_FFN_TILE_S
    _tc = -(-(-(-Ss // n_tb)) // 16) * 16  # block size: a multiple of 16 for double_row
    for tb in range(n_tb):
        t0 = min(tb * _tc, Ss)
        t1 = min((tb + 1) * _tc, Ss)
        Sb = t1 - t0
        n_stiles = (Sb + S_MOV - 1) // S_MOV
        x8 = nl.ndarray((P, n_dtiles, Sb), dtype=w_in8.dtype, buffer=nl.sbuf)
        for dt in range(n_dtiles):
            nisa.dma_copy(
                dst=x8[:P, dt, :Sb], src=x8_hf[dt * P : dt * P + P, t0:t1], dge_mode=_DGE_MODE
            )
        h_res = nl.ndarray((P, n_ff_local, Sb), dtype=adt, buffer=nl.sbuf)
        for j in range(half_fblk):
            _proj_in_fp8_local(
                p * half_fblk + j, j, x8, w_in8, b_in_col, deq_col, h_res, Sb, n_dtiles, n_stiles
            )
        ss_ps = []
        for c in range(n_stiles):
            ss_ps.append(nl.ndarray((1, min(S_MOV, Sb - c * S_MOV)), dtype=fp32, buffer=nl.psum))
        for k in range(n_ff_local):
            hsq = nl.ndarray((P, Sb), dtype=adt, buffer=nl.sbuf)
            nisa.tensor_tensor(hsq[:P, :Sb], h_res[:P, k, :Sb], h_res[:P, k, :Sb], op=nl.multiply)
            for c in range(n_stiles):
                s0 = c * S_MOV
                sz = min(S_MOV, Sb - s0)
                nisa.nc_matmul(
                    ss_ps[c][0:1, :sz], ones[:P, 0:1], hsq[:P, s0 : s0 + sz], accumulate=(k != 0)
                )
        rmax = nl.ndarray((1, Sb), dtype=fp32, buffer=nl.sbuf)
        for c in range(n_stiles):
            s0 = c * S_MOV
            sz = min(S_MOV, Sb - s0)
            nisa.activation(dst=rmax[0:1, s0 : s0 + sz], op=nl.sqrt, data=ss_ps[c][0:1, :sz])
        nisa.tensor_scalar(
            dst=rmax[0:1, :Sb],
            data=rmax[0:1, :Sb],
            op0=nl.multiply,
            operand0=1.03,
            op1=nl.maximum,
            operand1=1e-6,
        )
        rinv = nl.ndarray((P, Sb), dtype=fp32, buffer=nl.sbuf)
        nisa.activation(
            dst=rinv[0:1, :Sb], op=nl.reciprocal, data=rmax[0:1, :Sb], scale=1.0 / _FP8_MAX
        )
        stream_shuffle_broadcast(rinv[0:1, :Sb], rinv)
        h8 = nl.ndarray((P, n_ff_local, Sb), dtype=w_out8.dtype, buffer=nl.sbuf)
        for k in range(n_ff_local):
            nisa.tensor_tensor(h8[:P, k, :Sb], h_res[:P, k, :Sb], rinv[:P, :Sb], op=nl.multiply)
        tdq = nl.ndarray((1, Sb), dtype=fp32, buffer=nl.sbuf)
        nisa.tensor_scalar(
            dst=tdq[0:1, :Sb], data=rmax[0:1, :Sb], op0=nl.multiply, operand0=1.0 / _FP8_MAX
        )
        nisa.dma_copy(dst=tok_hbm[p].reshape((1, Ss))[0:1, t0:t1], src=tdq[0:1, :Sb])
        red = None
        if tb == n_tb - 1 and len(ends) > 2:
            red = (part, out, r_lo, r_hi, ends)
        _proj_out_fp8_tok(
            h8,
            w_out8,
            sw_bc,
            tok_hbm[p],
            part[p],
            Sb,
            Dd,
            p * n_ff_local,
            n_ff_local,
            red=red,
            so=t0,
        )
    _ffshard_reduce(part, out, r_lo, r_hi, ends[-2] * S_MOV, Dd)
    return out


_WRAPPED_NONORM_SM_FFSHARD = wrap_nki(_hf_ffn_nonorm_sm_ffshard)


def _fp8_col_quant(w: Tensor) -> tuple[Tensor, Tensor]:
    """Quantize ``w`` to e4m3 with one scale for each column. Return (w8, col_scale [1, N] fp32).

    The function uses the device arithmetic. It multiplies amax by the fp32 reciprocal of the
    e4m3 max to get the scale, and it multiplies the weight by the reciprocal of the scale.
    Thus the host and the device give the same bits. A divide on the host gives different
    scales.
    """
    inv_max = torch.tensor(1.0 / _FP8_MAX, dtype=torch.float32, device=w.device)
    sc = (w.float().abs().amax(dim=0, keepdim=True) * inv_max).clamp(min=1e-12)
    return (w.float() * torch.reciprocal(sc)).to(torch.float8_e4m3fn), sc


def ffn_fp8_pack(w_in: Tensor) -> tuple[Tensor, Tensor]:
    """Quantize W_in [D, FF] to e4m3 at load time, with one scale for each FF column.

    Return (w8 [D, FF] fp8, col_scale [FF, 1] fp32).
    """
    w8, sc = _fp8_col_quant(w_in)  # sc [1, FF]
    return w8, sc.reshape(-1, 1).contiguous()


_WRAPPED_NONORM_SM_FFSHARD_FP8N = wrap_nki(_hf_ffn_nonorm_sm_ffshard_fp8n)
_WRAPPED_NONORM_SM_FFSHARD_FP8NT = wrap_nki(_hf_ffn_nonorm_sm_ffshard_fp8n_t)


def ffn_fp8_pack_out(w_out: Tensor) -> tuple[Tensor, Tensor]:
    """Quantize W_out [FF, D] to e4m3 at load time, with one scale for each D column.

    Return (w8 [FF, D] fp8, col_scale [1, D] fp32).
    """
    w8, sc = _fp8_col_quant(w_out)  # sc [1, D]
    return w8, sc.contiguous()


def hf_ffn_proj_fp8n(
    x: Tensor, w_in8: Tensor, w_in_sc: Tensor, w_out8: Tensor, w_out_sc: Tensor, b_in: Tensor
) -> Tensor:
    """Both projections fp8, h scaled per token (see _hf_ffn_nonorm_sm_ffshard_fp8n)."""
    FF = w_in8.shape[1]
    # Reduce over explicit dims. A dim-less .amax() lowers to a full-shape tensor on this backend.
    # |x| and max are exact in bf16, so take the max before the fp32 cast: the same value, half the bytes.
    amax = x.abs().amax(dim=-1, keepdim=True).amax(dim=-2, keepdim=True).float().clamp(min=1e-12)
    x_inv = (_FP8_MAX / amax).reshape(1, 1)
    deq = (w_in_sc / x_inv).contiguous()
    b_in_col = b_in.reshape(FF, 1).float()

    def _hf(s0, s1):
        # Quantize x to e4m3 in torch (the source file LTX2_FFN_FP8_XPRE), in the transpose that
        # builds the head-first [D, s] rows [s0, s1). The fp8 kernel then loads half the bytes and
        # skips its per-D-tile ACT conversion.
        xr = (x[0][s0:s1].float() * x_inv).to(w_in8.dtype)
        return xr.transpose(0, 1).contiguous()

    S = x.shape[1]
    # The single-call kernel keeps all tokens of x in SBUF ([128, D/128, S]). It is slow above about
    # 3k tokens, and 8160 tokens (1920x1088 at SP4) do not fit (NCC_INLA001). Thus an input of more
    # than _FP8_FFN_TILE_MIN_S tokens runs through the token-tiled kernel. x_inv is global and h has a
    # per-token scale, so the values do not change.
    if S > _FP8_FFN_TILE_MIN_S:
        o = _WRAPPED_NONORM_SM_FFSHARD_FP8NT[2](
            x8_hf=_hf(0, S),
            w_in8=w_in8,
            w_out8=w_out8,
            b_in_col=b_in_col,
            deq_col=deq,
            w_out_sc=w_out_sc,
        )
        return o.unsqueeze(0)
    o = _WRAPPED_NONORM_SM_FFSHARD_FP8N[2](
        x8_hf=_hf(0, S),
        w_in8=w_in8,
        w_out8=w_out8,
        b_in_col=b_in_col,
        deq_col=deq,
        w_out_sc=w_out_sc,
    )
    return o.unsqueeze(0)


def hf_ffn_proj(x: Tensor, w_in: Tensor, w_out: Tensor, b_in: Tensor) -> Tensor:
    """x [B,S,D] seq-major, with the RMS norm and the AdaLN modulate already applied -> the proj_out
    partial [B,S,D]. The caller does the all-reduce and adds b_out. b_in is [1,FF].

    proj_in is head-first and sharded on FF over the two LNC cores, so each core does half the W_in
    DMA and half of proj_in. proj_out writes a seq-major [S,D], and the kernel adds the two partials.
    """
    B, S, D = x.shape
    _, FF = w_in.shape
    outs = []
    x_list = torch.unbind(x, dim=0)
    b_in_col = b_in.reshape(FF, 1)
    for b in range(B):
        xb = x_list[b]  # [S, D]
        x_hf = xb.transpose(0, 1).contiguous()  # [D, S] head-first
        # Above _BF16_FFN_ONE_CALL_S tokens the kernel's SBUF buffers do not fit (see _BF16_FFN_CHUNK_S).
        # Each token is independent, so run equal token chunks and concatenate.
        n_ch = 1 if S <= _BF16_FFN_ONE_CALL_S else -(-S // _BF16_FFN_CHUNK_S)
        bounds = [S * i // n_ch for i in range(n_ch + 1)]
        o_sd = (
            torch.cat(
                [
                    _WRAPPED_NONORM_SM_FFSHARD[2](
                        x_hf=x_hf[:, s0:s1].contiguous(),
                        w_in_hf=w_in,
                        w_out_hf=w_out,
                        b_in_col=b_in_col,
                    )
                    for s0, s1 in zip(bounds[:-1], bounds[1:])
                ],
                dim=0,
            )
            if n_ch > 1
            else _WRAPPED_NONORM_SM_FFSHARD[2](
                x_hf=x_hf, w_in_hf=w_in, w_out_hf=w_out, b_in_col=b_in_col
            )
        )  # [S,D]
        outs.append(o_sd.unsqueeze(0))  # FF-shard partials already summed in-kernel
    return torch.cat(outs, dim=0)
