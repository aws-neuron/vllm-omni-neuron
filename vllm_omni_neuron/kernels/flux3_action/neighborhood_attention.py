# SPDX-License-Identifier: Apache-2.0
"""FLUX.3 Action VAE 2-D neighborhood attention (NATTEN ``na2d``: kernel 5, stride 1, clamped windows) as one NKI
kernel over q | k | v rows.

Per query tile of ``rows x cols`` tokens and its key block, with keys on partitions and no transposes between the
two matmuls::

    Sᵀ = K_blockᵀ·Q + Aᵀ·B        # [keys, queries] fp32 PSUM; A·B adds -32768 outside each query's window
    P  = exp(Sᵀ / 8)              # fp32 (bf16 with pv_bf16); the QK RMSNorm bounds the logits by 8: no row max
    [O | l] += P·[V_block | 1]    # [queries, 65], summed over key chunks of at most 128 keys
    O = O / l

``A`` (``[rows + cols, keys]``, one per border class of the tile) and ``B`` (``[rows + cols, queries]``, the
one-hot query row and column) come from :func:`na_tiling.na_masks`. Q, K and V of the program's rows are transposed
once to ``[head_dim, tokens]`` in SBUF. The Tensor engine takes one free dimension per matmul operand, so each
query tile and key chunk is first copied out of that 2-D window into a contiguous tile; the key chunk's V is
transposed back from its copy. The engines run their queues in program order, so the kernel is software
pipelined: each chunk's scores, exp and V copy are issued ``LOOKAHEAD`` chunks ahead of its PV matmul, from small
rotating buffer pools; the Scalar engine runs only the exps. Scores, exp, PV and
the sums are fp32 like the reference attention; ``pv_bf16`` feeds P and V to the PV matmul in bf16 instead.
"""

import nki
import nki.isa as nisa
import nki.language as nl

from .na_tiling import HEAD_DIM, na_plan

P_MAX = 128
PSUM_BANK_F32 = 512
BAND_TOKENS_MAX = 16384
BAND_BYTES_DOUBLE = 96 * 1024
LOOKAHEAD = 2


def _program_rows(row_tiles, heads: int, width: int, n_prog: int, prog: int):
    """This program's heads and row tiles: the heads split evenly when they divide and one head's whole grid
    fits ``BAND_TOKENS_MAX``, else every head over a contiguous share of the row tiles."""
    tokens = (row_tiles[-1][2] + row_tiles[-1][3]) * width
    if heads % n_prog == 0 and tokens <= BAND_TOKENS_MAX:
        per = heads // n_prog
        return list(range(prog * per, (prog + 1) * per)), list(row_tiles)
    per = -(-len(row_tiles) // n_prog)
    return list(range(heads)), list(row_tiles[prog * per : (prog + 1) * per])


@nki.jit
def na2d_kernel(
    qkv,
    mask_a,
    mask_b,
    height: int,
    width: int,
    heads: int,
    tile_rows: int,
    tile_cols: int,
    tile_class: tuple,
    pv_bf16: bool = False,
):
    """``qkv`` ``[H*W, 3*heads*64]`` (q | k | v heads, RMS-normalized and rotated q and k) -> ``[H*W, heads*64]``.
    The softmax weights and V enter the PV matmul in fp32, or in bf16 with ``pv_bf16``.

    Args:
        mask_a: ``[rows + cols, classes, key_rows_max * key_cols]`` bf16 window masks (``na_masks``).
        mask_b: ``[rows + cols, rows * cols]`` bf16 one-hot query row and column.
        tile_class: per row tile, per column tile, the index into ``mask_a``'s class axis.
    """
    d = HEAD_DIM
    width3 = 3 * heads * d
    row_tiles, col_tiles, key_cols = na_plan(height, width, tile_rows, tile_cols)
    e_rows, n_cls, kb_max = mask_a.shape
    out = nl.ndarray((height * width, heads * d), dtype=qkv.dtype, buffer=nl.shared_hbm)

    n_prog = nl.num_programs(axes=0) if nl.program_ndim() != 0 else 1
    prog = nl.program_id(0) if nl.program_ndim() != 0 else 0
    my_heads, my_rows = _program_rows(row_tiles, heads, width, n_prog, prog)
    if len(my_rows) == 0:
        return out
    band0 = min(kr0 for _, _, kr0, _ in my_rows)
    band1 = max(kr0 + kr for _, _, kr0, kr in my_rows)
    band_tokens = (band1 - band0) * width

    a_sb = nl.ndarray((e_rows, n_cls, kb_max), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=a_sb, src=mask_a)
    b_sb = nl.ndarray((e_rows, tile_rows * tile_cols), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=b_sb, src=mask_b)
    pv_dtype = nl.bfloat16 if pv_bf16 else nl.float32
    bf16, f32, sbuf, psum = nl.bfloat16, nl.float32, nl.sbuf, nl.psum

    def pool(n, shape, dtype, buffer=sbuf):
        return [nl.ndarray(shape, dtype=dtype, buffer=buffer) for _ in range(n)]

    sets = 2 if 3 * band_tokens * 2 * 2 <= BAND_BYTES_DOUBLE else 1
    bands = [pool(3, (d, band_tokens), bf16) for _ in range(sets)]
    tok_pool = pool(2, (P_MAX, 3, d), bf16)
    q_pool = pool(2, (d, P_MAX), bf16)
    k_pool = pool(2, (d, P_MAX), bf16)
    vt_pool = pool(2, (d, P_MAX), bf16)
    p_pool = pool(LOOKAHEAD + 2, (P_MAX, P_MAX), pv_dtype)
    v_pool = pool(LOOKAHEAD + 2, (P_MAX, d + 1), pv_dtype)
    for buf in v_pool:
        nisa.memset(dst=buf[:, d : d + 1], value=1.0)
    r_pool = pool(2, (P_MAX, 1), f32)
    os_pool = pool(3, (P_MAX, d), bf16)
    s_pool = pool(2, (P_MAX, PSUM_BANK_F32), f32, psum)
    t_pool = pool(2, (P_MAX, 2 * PSUM_BANK_F32), bf16, psum)
    o_pool = pool(2, (P_MAX, PSUM_BANK_F32), f32, psum)

    chunk_rows = P_MAX // key_cols
    jobs = []
    for hi, h in enumerate(my_heads):
        for r0, rows, kr0, key_rows in my_rows:
            ti = row_tiles.index((r0, rows, kr0, key_rows))
            for tj, (c0, kc0) in enumerate(col_tiles):
                chunks = [
                    (a, min(a + chunk_rows, key_rows)) for a in range(0, key_rows, chunk_rows)
                ]
                for ci, (a, b) in enumerate(chunks):
                    jobs.append(
                        (hi, h, r0, rows, kr0, tile_class[ti][tj], c0, kc0, ci, len(chunks), a, b)
                    )

    def prologue(hi, h):
        """This head's q, k and v rows of the band, transposed to ``[head_dim, tokens]``."""
        qt, kt, vt = bands[hi % sets]
        for n, t in enumerate(range(0, band_tokens, P_MAX)):
            m = min(P_MAX, band_tokens - t)
            tok = tok_pool[n % 2]
            nisa.dma_copy(
                dst=tok[0:m, :, :],
                src=qkv.ap(
                    pattern=[[width3, m], [heads * d, 3], [1, d]],
                    offset=(band0 * width + t) * width3 + h * d,
                ),
            )
            for j, dst in enumerate((qt, kt, vt)):
                ps = t_pool[(n * 3 + j) % 2]
                nisa.nc_transpose(dst=ps[0:d, 0:m], data=tok[0:m, j, :])
                nisa.tensor_copy(dst=dst[:, t : t + m], src=ps[0:d, 0:m], engine=nisa.vector_engine)

    def scores(n, job, q_sb):
        """Stage 1 of chunk ``n``: copy K and V of the key window, scores plus mask, exp, V back to keys-major."""
        hi, h, r0, rows, kr0, cls, c0, kc0, ci, n_ci, a, b = job
        qt, kt, vt = bands[hi % sets]
        nq, nk = rows * tile_cols, (b - a) * key_cols
        window = [[band_tokens, d], [width, b - a], [1, key_cols]]
        k_off = (kr0 - band0 + a) * width + kc0
        k_sb = k_pool[n % 2]
        nisa.tensor_copy(
            dst=k_sb[:, 0:nk], src=kt.ap(pattern=window, offset=k_off), engine=nisa.gpsimd_engine
        )
        v_t_sb = vt_pool[n % 2]
        nisa.tensor_copy(
            dst=v_t_sb[:, 0:nk], src=vt.ap(pattern=window, offset=k_off), engine=nisa.gpsimd_engine
        )
        s_ps = s_pool[n % 2]
        nisa.nc_matmul(
            dst=s_ps[0:nk, 0:nq], stationary=k_sb[:, 0:nk], moving=q_sb[:, 0:nq], accumulate=False
        )
        nisa.nc_matmul(
            dst=s_ps[0:nk, 0:nq],
            stationary=a_sb[:, cls, a * key_cols : b * key_cols],
            moving=b_sb[:, 0:nq],
            accumulate=True,
        )
        p_sb = p_pool[n % len(p_pool)]
        nisa.activation(dst=p_sb[0:nk, 0:nq], op=nl.exp, data=s_ps[0:nk, 0:nq], scale=d**-0.5)
        v_ps = t_pool[n % 2]
        nisa.nc_transpose(dst=v_ps[0:nk, 0:d], data=v_t_sb[:, 0:nk])
        v_sb = v_pool[n % len(v_pool)]
        nisa.tensor_copy(dst=v_sb[0:nk, 0:d], src=v_ps[0:nk, 0:d], engine=nisa.vector_engine)

    def accumulate(n, job, t):
        """Stage 2 of chunk ``n`` (tile ``t``): ``[O | l] += P·[V | 1]``; after the tile's last chunk, normalize and
        store its rows."""
        hi, h, r0, rows, kr0, cls, c0, kc0, ci, n_ci, a, b = job
        nq, nk = rows * tile_cols, (b - a) * key_cols
        o_ps = o_pool[t % 2]
        nisa.nc_matmul(
            dst=o_ps[0:nq, 0 : d + 1],
            stationary=p_pool[n % len(p_pool)][0:nk, 0:nq],
            moving=v_pool[n % len(v_pool)][0:nk, 0 : d + 1],
            accumulate=ci > 0,
        )
        if ci < n_ci - 1:
            return
        recip = r_pool[t % 2]
        nisa.reciprocal(dst=recip[0:nq, :], data=o_ps[0:nq, d : d + 1])
        o_sb = os_pool[t % len(os_pool)]
        nisa.tensor_scalar(
            dst=o_sb[0:nq, :],
            data=o_ps[0:nq, 0:d],
            op0=nl.multiply,
            operand0=recip[0:nq, :],
            engine=nisa.vector_engine,
        )
        for i in range(rows):
            tok0 = (r0 + i) * width + c0
            nisa.dma_copy(
                dst=out[tok0 : tok0 + tile_cols, h * d : (h + 1) * d],
                src=o_sb[i * tile_cols : (i + 1) * tile_cols, :],
            )

    pending = []
    tile = -1
    q_sb = None
    for n, job in enumerate(jobs):
        hi, h, r0, rows, kr0, cls, c0, kc0, ci, n_ci, a, b = job
        if ci == 0:
            tile += 1
            if n == 0 or jobs[n - 1][0] != hi:
                prologue(hi, h)
            qt = bands[hi % sets][0]
            q_sb = q_pool[tile % 2]
            nisa.tensor_copy(
                dst=q_sb[:, 0 : rows * tile_cols],
                src=qt.ap(
                    pattern=[[band_tokens, d], [width, rows], [1, tile_cols]],
                    offset=(r0 - band0) * width + c0,
                ),
                engine=nisa.gpsimd_engine,
            )
        scores(n, job, q_sb)
        pending.append((n, job, tile))
        if len(pending) > LOOKAHEAD:
            accumulate(*pending.pop(0))
    for item in pending:
        accumulate(*item)
    return out
