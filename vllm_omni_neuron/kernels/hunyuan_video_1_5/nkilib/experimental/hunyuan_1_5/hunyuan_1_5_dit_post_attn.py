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
Hunyuan 1.5 DiT Post-Attention Kernel (CTE)

Fuses one stream of a double-stream block's post-attention path -- output projection, gated
residual, adaLN, MLP and the second gated residual -- into one kernel, with both tensor-parallel
all-reduces fused in.

Limitations:
* LNC=2 only. Each physical core owns half of the hidden dim, and the two cores exchange the
    LayerNorm statistics and fc1's partial sums with nisa.sendrecv(), so there is no single-core path.
* TP >= 4 at Hunyuan 1.5's dims (H = 2048, mlp_ratio = 4). All weights stay resident in SBUF for
    the whole kernel, and at lower TP they do not fit; such shapes are refused at trace time.
* H must be a multiple of 1024, so each core takes whole 512-wide hidden tiles.
* Tuned for long sequences, S >= ~1900 tokens per rank.

Design:
* The o_proj and MLP weights, the biases and the modulation vectors are prefetched to SBUF once,
    at the start of the kernel.
* Each core tiles the sequence onto the partition dim, so hidden is the free dim and LayerNorm can
    use nisa.bn_stats() / nisa.bn_aggr().
* Both all-reduces run SBUF to SBUF, saving the HBM round trips at the cost of SBUF capacity.
* The gates are folded into the o_proj / fc2 weights and biases, so every PSUM eviction is a plain
    copy that can alternate between the Vector and Scalar engines.
* The residual stream x + attn_gate * o_proj stays fp32 between the two residual adds, so the
    LayerNorm reads it and the MLP residual adds to it unrounded; the block output is rounded once,
    by the MLP residual add. The o_proj all-reduce still moves activation-dtype data.
"""

import nki
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl

from ...core.utils.allocator import sizeinbytes
from ...core.utils.kernel_assert import kernel_assert
from ...experimental import neurotile as nt

# Token tiles per pipeline buffer, and so the o_proj all-reduce granularity: 4 x 128 = 512 tokens.
_BUFFER_TILES = 4
# Token tiles per attention-output DMA block.
_ATTN_BLOCK_TILES = 4
# MLP sub-buffers per buffer: each sub-buffer's fc2 all-reduce overlaps the next one's compute.
_MLP_SUB_BUFFERS = 2
# Rotating o_proj staging buffers (activation dtype): i+1 (o_proj GEMM) and i (all-reduce operand, read by the
# residual add before buffer i+2's o_proj).
_STAGING_BUFFERS = 2
# Rotating fp32 hidden-state buffers: i-1 (LayerNorm and MLP residual) and i.
_HIDDEN_BUFFERS = 2
# Elements bn_stats writes per tile: (count, mean, var*count) as three fp32 pairs.
_BN_STATS_TRIPLE = 6
_EVICT_ENGINES = (nisa.engine.vector, nisa.engine.scalar)


@nki.jit
def hunyuan_1_5_dit_post_attn(
    attention_output: nl.NkiTensor,  # [H/TP, S]
    o_proj_weights: nl.NkiTensor,  # [H/TP, H]
    o_proj_bias: nl.NkiTensor,  # [1, H], pre-divided by TP
    attn_gate: nl.NkiTensor,  # [1, H]
    x: nl.NkiTensor,  # [S, H]
    mlp_fc1_weights: nl.NkiTensor,  # [H, I/TP]
    mlp_fc2_weights: nl.NkiTensor,  # [I/TP, H]
    mlp_shift: nl.NkiTensor,  # [128, H/128] fp32
    mlp_scale: nl.NkiTensor,  # [128, H/128] fp32
    mlp_gate: nl.NkiTensor,  # [1, H]
    mlp_fc1_bias: nl.NkiTensor,  # [128, (I/TP)/128] fp32
    mlp_fc2_bias: nl.NkiTensor,  # [1, H], pre-divided by TP
    replica_groups: tuple,
    ln_eps: float,
) -> nl.NkiTensor:
    """
    Post-attention path of one stream of a Hunyuan 1.5 DiT double-stream block.

        x = x + attn_gate * (o_proj(attention_output) + o_proj_bias)
        x = x + mlp_gate * mlp(adaln(x, mlp_shift, mlp_scale))

    where adaln(x, shift, scale) = layer_norm(x) * (1 + scale) + shift, LayerNorm with no learned
    affine, and mlp(z) = fc2(gelu_tanh(fc1(z) + fc1_bias)) + fc2_bias.

    Dimensions:
        S: Tokens of this rank, batch and sequence flattened
        H: Hidden size
        TP: Tensor-parallel degree, len(replica_groups[0])
        I: MLP intermediate size, H * mlp_ratio

    Args:
        attention_output (nl.NkiTensor): [H/TP, S], this rank's attention output (its heads *
            head_dim channels), transposed
        o_proj_weights (nl.NkiTensor): [H/TP, H], this rank's input rows of the output projection
        o_proj_bias (nl.NkiTensor): [1, H], pre-divided by TP
        attn_gate (nl.NkiTensor): [1, H], the attention branch's output gate
        x (nl.NkiTensor): [S, H], the block's input hidden states
        mlp_fc1_weights (nl.NkiTensor): [H, I/TP], this rank's output columns of fc1
        mlp_fc2_weights (nl.NkiTensor): [I/TP, H], this rank's input rows of fc2
        mlp_shift (nl.NkiTensor): [128, H/128] fp32, adaLN shift, channel j * 128 + p at [p, j]
        mlp_scale (nl.NkiTensor): [128, H/128] fp32, adaLN scale, same layout
        mlp_gate (nl.NkiTensor): [1, H], the MLP branch's output gate
        mlp_fc1_bias (nl.NkiTensor): [128, (I/TP)/128] fp32, same layout as mlp_shift
        mlp_fc2_bias (nl.NkiTensor): [1, H], pre-divided by TP
        replica_groups (tuple): The TP groups, one tuple of int ranks per group. Plain ints, not a
            ReplicaGroup, since that has no torch.compile proxy
        ln_eps (float): epsilon of the affine-free LayerNorm (the model's norm2 eps)

        The [1, H] vectors must be in the activation dtype.

    Returns:
        out (nl.NkiTensor): [S, H], the block's updated hidden states

    Pseudocode:
        # A buffer is _BUFFER_TILES token tiles, num_buffers = ceil(S / (128 * _BUFFER_TILES)).
        # Stage i overlaps buffer i's o_proj all-reduce with buffer i-1's MLP. Two activation-dtype staging
        # buffers rotate for o_proj (i+1 GEMM, i all-reduce) and two fp32 hidden buffers for h (i-1, i).
        for i in range(num_buffers):
            staged[i] = attention_output[i].T @ o_proj_weights + o_proj_bias  # attn_gate folded in, activation dtype
            has_prev_buffer = i > 0
            if has_prev_buffer:
                h[i - 1] = x[i - 1] + staged[i - 1]      # fp32: the DMA adds x as it loads the all-reduced output
                normed = layer_norm(h[i - 1])            # statistics exchanged with the peer core
            all_reduce(staged[i])                        # o_proj TP reduction
            if has_prev_buffer:
                for j in range(_MLP_SUB_BUFFERS):        # sub-buffer j of buffer i-1
                    z = modulate(transpose(normed[j]), mlp_shift, mlp_scale)
                    a = gelu_tanh(fc1(z) + fc1_bias)     # fc1 partial sums exchanged with the peer core
                    y[j] = fc2(a) + fc2_bias             # mlp_gate folded in
                    all_reduce(y[j])                     # fc2 TP reduction, overlaps sub-buffer j+1
                    out[j - 1] = h[i - 1][j - 1] + y[j - 1]  # the one rounding of the residual stream
        # The last buffer's residual add, LayerNorm and MLP follow, with no all-reduce to overlap.
    """
    _validate_inputs(
        attention_output=attention_output,
        o_proj_weights=o_proj_weights,
        o_proj_bias=o_proj_bias,
        attn_gate=attn_gate,
        x=x,
        mlp_fc1_weights=mlp_fc1_weights,
        mlp_fc2_weights=mlp_fc2_weights,
        mlp_shift=mlp_shift,
        mlp_scale=mlp_scale,
        mlp_gate=mlp_gate,
        mlp_fc1_bias=mlp_fc1_bias,
        mlp_fc2_bias=mlp_fc2_bias,
        replica_groups=replica_groups,
    )

    TILE_P = nl.tile_size.pmax  # 128, the partition dim: o_proj contraction, MLP channels
    TILE_S = nl.tile_size.gemm_stationary_fmax  # 128, token tile: stationary free -> output partitions
    TILE_H = nl.tile_size.gemm_moving_fmax  # 512, hidden tile: moving free -> output free

    S = attention_output.shape[1]
    H = o_proj_weights.shape[1]
    I_tp = mlp_fc1_weights.shape[1]
    out_dtype = attention_output.dtype
    replica_group = ncc.ReplicaGroup(replica_groups)
    mlp_tiles = I_tp // TILE_P

    # Each physical core owns a contiguous half of the hidden dim.
    core = nl.program_id(axis=0)
    peer_core = 1 - core
    hidden_tiles = (H // TILE_H) // nl.num_programs(axes=0)  # this core's TILE_H-wide tiles
    first_hidden_tile = core * hidden_tiles
    hidden_per_core = hidden_tiles * TILE_H
    hidden_lo = first_hidden_tile * TILE_H
    hidden_p_tiles = hidden_per_core // TILE_P  # the same hidden channels in TILE_P-wide tiles

    # ---- prefetch everything before the first GEMM -------------------------------------------
    attn_gate_row, mlp_shift_columns, mlp_scale_columns, mlp_gate_row = _load_modulation_vectors(
        attn_gate=attn_gate,
        mlp_shift=mlp_shift,
        mlp_scale=mlp_scale,
        mlp_gate=mlp_gate,
        hidden_lo=hidden_lo,
        hidden_per_core=hidden_per_core,
        first_column=hidden_lo // TILE_P,
        columns=hidden_p_tiles,
    )
    o_proj_bias_row, fc1_bias_columns, fc2_bias_row = _load_biases(
        o_proj_bias=o_proj_bias,
        fc1_bias=mlp_fc1_bias,
        fc2_bias=mlp_fc2_bias,
        hidden_lo=hidden_lo,
        hidden_per_core=hidden_per_core,
    )

    # [1, 128] of ones: the stationary operand of every K=1 matmul that broadcasts a row over the
    # token partitions. nc_matmul will not mix fp32 with bf16, so it is in the activation dtype.
    ones_row = nl.ndarray((1, TILE_S), dtype=out_dtype, buffer=nl.sbuf, name="ones_row")
    nisa.memset(dst=ones_row, value=1.0, name="ones_row_set")

    o_proj_weight_tiles, fc1_weights, fc2_weights = _prefetch_weights(
        o_proj_weights=o_proj_weights,
        fc1_weights=mlp_fc1_weights,
        fc2_weights=mlp_fc2_weights,
        core=core,
        hidden_tiles=hidden_tiles,
        hidden_p_tiles=hidden_p_tiles,
        mlp_tiles=mlp_tiles,
    )
    _fold_gates(
        o_proj_weight_tiles=o_proj_weight_tiles,
        fc2_weights=fc2_weights,
        o_proj_bias_row=o_proj_bias_row,
        fc2_bias_row=fc2_bias_row,
        attn_gate_row=attn_gate_row,
        mlp_gate_row=mlp_gate_row,
        ones_row=ones_row,
        hidden_tiles=hidden_tiles,
        mlp_tiles=mlp_tiles,
        dtype=out_dtype,
    )

    # ---- the output and the rotating SBUF buffers ---------------------------------------------
    out = nl.ndarray((S, H), dtype=out_dtype, buffer=nl.shared_hbm, name="out")

    buffer_stride = hidden_per_core  # one token tile's hidden run inside a buffer
    buffer_width = _BUFFER_TILES * buffer_stride

    # staging_buffers hold o_proj's output, the all-reduce operand; after the all-reduce they are only read.
    # hidden_buffers hold x + o_proj. fp32, so the residual stream is rounded once, by the MLP residual
    # add: rounding x + o_proj to the activation dtype would add one rounding of the residual stream per block,
    # which the compiled unfused path does not have.
    staging_buffers, hidden_buffers = [], []
    for slot in range(_STAGING_BUFFERS):
        staging_buffers.append(
            nl.ndarray((TILE_S, buffer_width), dtype=out_dtype, buffer=nl.sbuf, name=f"staging_buffer_{slot}")
        )
    for slot in range(_HIDDEN_BUFFERS):
        hidden_buffers.append(
            nl.ndarray((TILE_S, buffer_width), dtype=nl.float32, buffer=nl.sbuf, name=f"hidden_buffer_{slot}")
        )

    # Memset once for the last buffer's OOB tail, on GpSimd -- the least busy engine in this kernel.
    for slot in range(_STAGING_BUFFERS):
        nisa.memset(dst=staging_buffers[slot], value=0.0, engine=nisa.engine.gpsimd, name=f"staging_buffer_{slot}_zero")
    for slot in range(_HIDDEN_BUFFERS):
        nisa.memset(dst=hidden_buffers[slot], value=0.0, engine=nisa.engine.gpsimd, name=f"hidden_buffer_{slot}_zero")

    sub_buffer_tiles = nt.ceiling_div(_BUFFER_TILES, _MLP_SUB_BUFFERS)
    sub_buffer_width = sub_buffer_tiles * buffer_stride
    # The LayerNorm output and the block output get their own buffers, so no all-reduced SBUF buffer
    # is written right after its all-reduce (the staging buffers are only read; mlp_out is only read).
    normed = nl.ndarray((TILE_S, buffer_width), dtype=out_dtype, buffer=nl.sbuf, name="normed")
    out_sub_a = nl.ndarray((TILE_S, sub_buffer_width), dtype=out_dtype, buffer=nl.sbuf, name="out_sub_a")
    out_sub_b = nl.ndarray((TILE_S, sub_buffer_width), dtype=out_dtype, buffer=nl.sbuf, name="out_sub_b")
    # The two fc2 output sub-buffers _mlp() rotates between.
    mlp_out_a = nl.ndarray((TILE_S, sub_buffer_width), dtype=out_dtype, buffer=nl.sbuf, name="mlp_out_a")
    mlp_out_b = nl.ndarray((TILE_S, sub_buffer_width), dtype=out_dtype, buffer=nl.sbuf, name="mlp_out_b")
    nisa.memset(dst=mlp_out_a, value=0.0, engine=nisa.engine.gpsimd, name="mlp_out_a_zero")
    nisa.memset(dst=mlp_out_b, value=0.0, engine=nisa.engine.gpsimd, name="mlp_out_b_zero")
    # The modulated LayerNorm output, [hidden, tokens], one tile per TILE_P hidden channels.
    transposed = []
    for hidden_tile in range(hidden_p_tiles):
        transposed.append(
            nl.ndarray(
                (TILE_P, sub_buffer_tiles * TILE_S), dtype=out_dtype, buffer=nl.sbuf, name=f"transposed_f{hidden_tile}"
            )
        )
    # fc1's output [I/TP, tokens] and the peer core's partial sums of it, MLP tile m at columns
    # [m * sub_buffer_tiles * 128, ...). One buffer each, so the exchange is a single sendrecv.
    fc1_partial = nl.ndarray(
        (TILE_P, mlp_tiles * sub_buffer_tiles * TILE_S), dtype=out_dtype, buffer=nl.sbuf, name="fc1_partial"
    )
    fc1_peer = nl.ndarray(
        (TILE_P, mlp_tiles * sub_buffer_tiles * TILE_S), dtype=out_dtype, buffer=nl.sbuf, name="fc1_peer"
    )

    # ---- the pipeline, see the Pseudocode section ---------------------------------------------
    token_tiles_total = nt.ceiling_div(S, TILE_S)
    attn_blocks, attn_block_first_token_tiles = _attention_output_blocks(attention_output=attention_output)

    # Buffer i, the one being filled by o_proj.
    buffer_index = 0
    buffer_token_tiles = 0
    buffer_token_widths = []
    buffer_first_token_tile = 0
    evict_engine_counter = 0
    # Buffer i-1, finished once buffer i is full. prev_tag is None while there is no buffer i-1.
    prev_token_tiles, prev_token_widths, prev_first_token_tile, prev_tag = 0, None, 0, None

    for block_index in range(len(attn_blocks)):
        attn_block = attn_blocks[block_index]
        block_first_token_tile = attn_block_first_token_tiles[block_index]
        # oob_mode.skip alone, no oob_value: passing oob_value makes neurotile memset the WHOLE
        # destination first
        if attn_block.is_remainder:
            attn_block = attn_block.load(oob_mode=nisa.oob_mode.skip)
        else:
            attn_block = attn_block.load()

        block_token_tiles = min(_ATTN_BLOCK_TILES, token_tiles_total - block_first_token_tile)
        for token_tile_in_block in range(block_token_tiles):
            token_tile = block_first_token_tile + token_tile_in_block
            token_width = min(TILE_S, S - token_tile * TILE_S)
            tag = f"buffer{buffer_index}_t{buffer_token_tiles}"

            evict_engine_counter = _o_proj_token_tile(
                attn_block=attn_block,
                token_tile_in_block=token_tile_in_block,
                token_width=token_width,
                o_proj_weight_tiles=o_proj_weight_tiles,
                o_proj_bias_row=o_proj_bias_row,
                ones_row=ones_row,
                dst=staging_buffers[buffer_index % _STAGING_BUFFERS],
                dst_column=buffer_token_tiles * buffer_stride,
                evict_engine_counter=evict_engine_counter,
                tag=tag,
            )
            buffer_token_tiles += 1
            buffer_token_widths.append(token_width)

            if _buffer_is_full(
                buffer_token_tiles=buffer_token_tiles,
                is_last_token_tile=(token_tile + 1) == token_tiles_total,
            ):
                if prev_tag != None:
                    _residual_add_and_norm(
                        hidden_buffer=hidden_buffers[(buffer_index - 1) % _HIDDEN_BUFFERS],
                        staging_buffer=staging_buffers[(buffer_index - 1) % _STAGING_BUFFERS],
                        normed=normed,
                        x=x,
                        first_row=prev_first_token_tile * TILE_S,
                        hidden_lo=hidden_lo,
                        buffer_token_tiles=prev_token_tiles,
                        token_widths=prev_token_widths,
                        hidden_tiles=hidden_tiles,
                        tile_free=TILE_H,
                        peer_core=peer_core,
                        stride=buffer_stride,
                        tag=prev_tag,
                        ln_eps=ln_eps,
                    )

                # Buffer i's o_proj all-reduce, overlapping buffer i-1's MLP below.
                _all_reduce_in_place(
                    buffer=staging_buffers[buffer_index % _STAGING_BUFFERS],
                    replica_group=replica_group,
                    width=buffer_token_tiles * buffer_stride,
                )

                if prev_tag != None:
                    _mlp(
                        hidden_buffer=hidden_buffers[(buffer_index - 1) % _HIDDEN_BUFFERS],
                        normed=normed,
                        mlp_active=mlp_out_a,
                        mlp_passive=mlp_out_b,
                        fc1_partial=fc1_partial,
                        fc1_peer=fc1_peer,
                        transposed=transposed,
                        buffer_token_tiles=prev_token_tiles,
                        token_widths=prev_token_widths,
                        hidden_tiles=hidden_tiles,
                        hidden_p_tiles=hidden_p_tiles,
                        mlp_tiles=mlp_tiles,
                        tile_free=TILE_H,
                        mlp_shift_columns=mlp_shift_columns,
                        mlp_scale_columns=mlp_scale_columns,
                        fc1_bias_columns=fc1_bias_columns,
                        fc2_bias_row=fc2_bias_row,
                        ones_row=ones_row,
                        peer_core=peer_core,
                        stride=buffer_stride,
                        out=out,
                        first_token_tile=prev_first_token_tile,
                        first_hidden_tile=first_hidden_tile,
                        tag=prev_tag,
                        fc1_weights=fc1_weights,
                        fc2_weights=fc2_weights,
                        replica_group=replica_group,
                        out_sub_a=out_sub_a,
                        out_sub_b=out_sub_b,
                    )

                prev_token_tiles = buffer_token_tiles
                prev_token_widths = buffer_token_widths
                prev_first_token_tile = buffer_first_token_tile
                prev_tag = f"buffer{buffer_index}"

                buffer_index += 1
                buffer_first_token_tile += buffer_token_tiles
                buffer_token_tiles = 0
                # Rebound rather than cleared: prev_token_widths still refers to the old list.
                buffer_token_widths = []

    # The last buffer, with no all-reduce left to overlap.
    if prev_tag != None:
        _residual_add_and_norm(
            hidden_buffer=hidden_buffers[(buffer_index - 1) % _HIDDEN_BUFFERS],
            staging_buffer=staging_buffers[(buffer_index - 1) % _STAGING_BUFFERS],
            normed=normed,
            x=x,
            first_row=prev_first_token_tile * TILE_S,
            hidden_lo=hidden_lo,
            buffer_token_tiles=prev_token_tiles,
            token_widths=prev_token_widths,
            hidden_tiles=hidden_tiles,
            tile_free=TILE_H,
            peer_core=peer_core,
            stride=buffer_stride,
            tag=prev_tag,
            ln_eps=ln_eps,
        )
        _mlp(
            hidden_buffer=hidden_buffers[(buffer_index - 1) % _HIDDEN_BUFFERS],
            normed=normed,
            mlp_active=mlp_out_a,
            mlp_passive=mlp_out_b,
            fc1_partial=fc1_partial,
            fc1_peer=fc1_peer,
            transposed=transposed,
            buffer_token_tiles=prev_token_tiles,
            token_widths=prev_token_widths,
            hidden_tiles=hidden_tiles,
            hidden_p_tiles=hidden_p_tiles,
            mlp_tiles=mlp_tiles,
            tile_free=TILE_H,
            mlp_shift_columns=mlp_shift_columns,
            mlp_scale_columns=mlp_scale_columns,
            fc1_bias_columns=fc1_bias_columns,
            fc2_bias_row=fc2_bias_row,
            ones_row=ones_row,
            peer_core=peer_core,
            stride=buffer_stride,
            out=out,
            first_token_tile=prev_first_token_tile,
            first_hidden_tile=first_hidden_tile,
            tag=prev_tag,
            fc1_weights=fc1_weights,
            fc2_weights=fc2_weights,
            replica_group=replica_group,
            out_sub_a=out_sub_a,
            out_sub_b=out_sub_b,
        )

    return out


def _validate_inputs(
    attention_output: nl.NkiTensor,
    o_proj_weights: nl.NkiTensor,
    o_proj_bias: nl.NkiTensor,
    attn_gate: nl.NkiTensor,
    x: nl.NkiTensor,
    mlp_fc1_weights: nl.NkiTensor,
    mlp_fc2_weights: nl.NkiTensor,
    mlp_shift: nl.NkiTensor,
    mlp_scale: nl.NkiTensor,
    mlp_gate: nl.NkiTensor,
    mlp_fc1_bias: nl.NkiTensor,
    mlp_fc2_bias: nl.NkiTensor,
    replica_groups: tuple,
) -> None:
    """Check every shape, dtype and launch precondition, including the SBUF budget."""
    TILE_P = nl.tile_size.pmax
    TILE_H = nl.tile_size.gemm_moving_fmax

    H_tp, S = attention_output.shape
    h_tp_from_weights, H = o_proj_weights.shape
    tp = len(replica_groups[0])
    kernel_assert(
        H_tp == h_tp_from_weights, f"contraction mismatch: act H/TP={H_tp} vs weight H/TP={h_tp_from_weights}"
    )
    kernel_assert(H_tp % TILE_P == 0, f"H/TP={H_tp} must be a multiple of {TILE_P}")
    kernel_assert(H % TILE_H == 0, f"H={H} must be a multiple of {TILE_H}")
    kernel_assert(tuple(x.shape) == (S, H), f"x must be [S, H] = [{S}, {H}]; got {tuple(x.shape)}")
    kernel_assert(
        H_tp * tp == H,
        (
            f"o_proj is RowwiseParallel, so H/TP * TP = H: got H/TP={H_tp}, H={H} and groups of {tp} ranks "
            f"(expected H/TP={H // tp})"
        ),
    )
    out_dtype = attention_output.dtype
    for row_vector in (o_proj_bias, attn_gate, mlp_gate, mlp_fc2_bias):
        kernel_assert(
            tuple(row_vector.shape) == (1, H),
            f"per-output-channel vectors must be [1, {H}] ROWS here; got {tuple(row_vector.shape)}",
        )
        kernel_assert(
            row_vector.dtype == out_dtype,
            f"[1, H] rows must be the activation dtype ({out_dtype}); got {row_vector.dtype}",
        )

    n_cores = nl.num_programs(axes=0)
    kernel_assert(n_cores == 2, f"hunyuan_1_5_dit_post_attn requires LNC=2; got {n_cores} program(s)")
    hidden_tiles_total = H // TILE_H
    kernel_assert(
        hidden_tiles_total % n_cores == 0, f"{hidden_tiles_total} hidden tiles must split across {n_cores} cores"
    )

    I_tp = mlp_fc1_weights.shape[1]
    kernel_assert(
        tuple(mlp_fc1_weights.shape) == (H, I_tp),
        f"fc1 must be [H, I/TP] = [{H}, I/TP]; got {tuple(mlp_fc1_weights.shape)}",
    )
    kernel_assert(
        tuple(mlp_fc2_weights.shape) == (I_tp, H),
        f"fc2 must be [I/TP, H] = [I/TP, {H}]; got {tuple(mlp_fc2_weights.shape)}",
    )
    kernel_assert(I_tp % TILE_P == 0, f"I/TP={I_tp} must be a multiple of {TILE_P}")

    # Spelled out rather than looped: the NKI parser rejects a `for a, b in ...` target.
    kernel_assert(
        tuple(mlp_shift.shape) == (TILE_P, H // TILE_P),
        f"mlp_shift must be a [{TILE_P}, {H // TILE_P}] COLUMN; got {tuple(mlp_shift.shape)}",
    )
    kernel_assert(
        tuple(mlp_scale.shape) == (TILE_P, H // TILE_P),
        f"mlp_scale must be a [{TILE_P}, {H // TILE_P}] COLUMN; got {tuple(mlp_scale.shape)}",
    )
    kernel_assert(
        tuple(mlp_fc1_bias.shape) == (TILE_P, I_tp // TILE_P),
        f"fc1_bias must be a [{TILE_P}, {I_tp // TILE_P}] COLUMN; got {tuple(mlp_fc1_bias.shape)}",
    )

    kernel_assert(_MLP_SUB_BUFFERS >= 1, f"_MLP_SUB_BUFFERS={_MLP_SUB_BUFFERS} must be at least 1")
    kernel_assert(
        _BUFFER_TILES % _ATTN_BLOCK_TILES == 0,
        f"_ATTN_BLOCK_TILES={_ATTN_BLOCK_TILES} must divide _BUFFER_TILES={_BUFFER_TILES}",
    )

    _assert_fits_in_sbuf(
        attention_output=attention_output,
        o_proj_weights=o_proj_weights,
        o_proj_bias=o_proj_bias,
        attn_gate=attn_gate,
        mlp_fc1_weights=mlp_fc1_weights,
        mlp_shift=mlp_shift,
        mlp_scale=mlp_scale,
        mlp_gate=mlp_gate,
        mlp_fc1_bias=mlp_fc1_bias,
        mlp_fc2_bias=mlp_fc2_bias,
        tp=tp,
    )


def _assert_fits_in_sbuf(
    attention_output: nl.NkiTensor,
    o_proj_weights: nl.NkiTensor,
    o_proj_bias: nl.NkiTensor,
    attn_gate: nl.NkiTensor,
    mlp_fc1_weights: nl.NkiTensor,
    mlp_shift: nl.NkiTensor,
    mlp_scale: nl.NkiTensor,
    mlp_gate: nl.NkiTensor,
    mlp_fc1_bias: nl.NkiTensor,
    mlp_fc2_bias: nl.NkiTensor,
    tp: int,
) -> None:
    """Refuse a shape whose working set cannot fit SBUF."""
    TILE_P = nl.tile_size.pmax
    TILE_H = nl.tile_size.gemm_moving_fmax

    H_tp = attention_output.shape[0]
    H = o_proj_weights.shape[1]
    I_tp = mlp_fc1_weights.shape[1]
    n_cores = nl.num_programs(axes=0)

    hidden_per_core = H // n_cores
    hidden_tiles = hidden_per_core // TILE_H
    hidden_p_tiles = hidden_per_core // TILE_P
    h_tp_tiles = H_tp // TILE_P
    mlp_tiles = I_tp // TILE_P
    sub_buffer_tiles = nt.ceiling_div(_BUFFER_TILES, _MLP_SUB_BUFFERS)
    buffer_width = _BUFFER_TILES * hidden_per_core

    act = sizeinbytes(attention_output.dtype)
    fp32 = sizeinbytes(nl.float32)

    resident = act * (
        hidden_tiles * h_tp_tiles * TILE_H  # o_proj, this core's hidden half
        + hidden_p_tiles * I_tp  # fc1, split by input rows across the cores
        + mlp_tiles * hidden_tiles * TILE_H  # fc2, split by output columns like o_proj
    )
    rotating = act * (
        _STAGING_BUFFERS * buffer_width  # staging_buffers
        + buffer_width  # normed, the LayerNorm output
        + 4 * sub_buffer_tiles * hidden_per_core  # mlp_out_a / mlp_out_b and out_sub_a / out_sub_b
        + hidden_p_tiles * sub_buffer_tiles * TILE_P  # transposed
        + 2 * mlp_tiles * sub_buffer_tiles * TILE_P  # fc1_partial / fc1_peer
        + h_tp_tiles * TILE_P * _ATTN_BLOCK_TILES  # one attention-output block
    )
    vectors = act * (
        (o_proj_bias.shape[1] + attn_gate.shape[1] + mlp_gate.shape[1] + mlp_fc2_bias.shape[1]) // n_cores
        + 2 * hidden_per_core  # the two gate broadcasts, prologue only
        + 2 * TILE_P
    ) + fp32 * (
        _HIDDEN_BUFFERS * buffer_width  # hidden_buffers
        + 2 * (mlp_shift.shape[1] // n_cores)  # mlp_shift, mlp_scale
        + mlp_scale.shape[1] // n_cores  # and 1 + mlp_scale
        + mlp_fc1_bias.shape[1]  # fc1 bias, per MLP channel, so every core holds all of it
        + _BUFFER_TILES * (2 * _BN_STATS_TRIPLE * hidden_tiles + 4)  # LN stats, moments, rstd, shift
    )

    total = resident + rotating + vectors
    budget = nl.tile_size.total_available_sbuf_size
    kernel_assert(
        total <= budget,
        (
            f"SBUF working set is {total} B/partition against {budget} B available, at H={H}, H/TP={H_tp}, "
            f"I/TP={I_tp}, tp={tp}, {act}-byte activations: {resident} B prefetched weights + "
            f"{rotating} B rotating buffers + {vectors} B vectors. Raise TP or narrow the MLP; raising "
            f"_MLP_SUB_BUFFERS from {_MLP_SUB_BUFFERS} shrinks transposed, fc1_partial and fc1_peer at "
            f"the cost of narrower fc1 matmuls."
        ),
    )


def _load_modulation_vectors(
    attn_gate: nl.NkiTensor,
    mlp_shift: nl.NkiTensor,
    mlp_scale: nl.NkiTensor,
    mlp_gate: nl.NkiTensor,
    hidden_lo: int,
    hidden_per_core: int,
    first_column: int,
    columns: int,
) -> tuple[nl.NkiTensor, list[nl.NkiTensor], list[nl.NkiTensor], nl.NkiTensor]:
    """Load this core's slice of the gates, as rows, and of mlp_shift / 1 + mlp_scale, as [P, 1] columns.

    The gates are applied along the free axis, so they stay rows and are folded into the weights.
    adaLN modulation is applied after the transpose, where hidden is on the partition axis, so
    shift and scale are per-partition tensor_scalar operands, which must be fp32.
    """
    TILE_P = nl.tile_size.pmax
    attn_gate_row = nl.load(attn_gate[:, hidden_lo : hidden_lo + hidden_per_core])
    mlp_gate_row = nl.load(mlp_gate[:, hidden_lo : hidden_lo + hidden_per_core])
    shift = nl.load(mlp_shift[:, first_column : first_column + columns], dtype=nl.float32)
    scale = nl.load(mlp_scale[:, first_column : first_column + columns], dtype=nl.float32)
    scale_plus_one = nl.ndarray((TILE_P, columns), dtype=nl.float32, buffer=nl.sbuf, name="mlp_scale_plus_one")
    nisa.tensor_scalar(dst=scale_plus_one, data=scale, op0=nl.add, operand0=1.0, name="mlp_scale_add_one")
    shift_columns, scale_columns = [], []
    for tile_index in range(columns):
        shift_columns.append(shift[:, tile_index : tile_index + 1])
        scale_columns.append(scale_plus_one[:, tile_index : tile_index + 1])
    return attn_gate_row, shift_columns, scale_columns, mlp_gate_row


def _load_biases(
    o_proj_bias: nl.NkiTensor,
    fc1_bias: nl.NkiTensor,
    fc2_bias: nl.NkiTensor,
    hidden_lo: int,
    hidden_per_core: int,
) -> tuple[nl.NkiTensor, list[nl.NkiTensor], nl.NkiTensor]:
    """Load this core's slice of the o_proj / fc2 bias rows, and all of fc1's bias as [P, 1] columns."""
    o_proj_row = nl.load(o_proj_bias[:, hidden_lo : hidden_lo + hidden_per_core])
    fc2_row = nl.load(fc2_bias[:, hidden_lo : hidden_lo + hidden_per_core])
    fc1 = nl.load(fc1_bias, dtype=nl.float32)
    fc1_columns = []
    for tile_index in range(fc1_bias.shape[1]):
        fc1_columns.append(fc1[:, tile_index : tile_index + 1])
    return o_proj_row, fc1_columns, fc2_row


def _prefetch_weights(
    o_proj_weights: nl.NkiTensor,
    fc1_weights: nl.NkiTensor,
    fc2_weights: nl.NkiTensor,
    core: int,
    hidden_tiles: int,
    hidden_p_tiles: int,
    mlp_tiles: int,
) -> tuple[list[list[nl.NkiTensor]], nt.NDSlice, nt.NDSlice]:
    """Load this core's share of the o_proj, fc1 and fc2 weights into SBUF.

    o_proj and fc2 are split by output (hidden) column across the cores, fc1 by input (hidden) row.
    o_proj is loaded one hidden tile per DMA so the first matmul waits only on its own tile.

    Returns:
        o_proj_weight_tiles: [hidden_tile][h_tp_tile] -> [128, 512] moving operands
        fc1_weights: block of [128, 128] tiles, indexed [hidden_p_tile, mlp_tile]
        fc2_weights: block of [128, 512] tiles, indexed [mlp_tile, hidden_tile]
    """
    TILE_P = nl.tile_size.pmax
    TILE_H = nl.tile_size.gemm_moving_fmax
    h_tp_tiles = o_proj_weights.shape[0] // TILE_P
    first_hidden_tile = core * hidden_tiles

    o_proj_blocks = nt.blocks(o_proj_weights, tile_size=(TILE_P, TILE_H), block_size=(h_tp_tiles, 1))
    o_proj_weight_tiles = []
    for hidden_tile in range(first_hidden_tile, first_hidden_tile + hidden_tiles):
        o_proj_block = o_proj_blocks[0, hidden_tile].load()
        k_tiles = []
        for k_tile in range(h_tp_tiles):
            k_tiles.append(o_proj_block[k_tile, 0].data)
        o_proj_weight_tiles.append(k_tiles)

    fc1_block = nt.blocks(fc1_weights, tile_size=(TILE_P, TILE_P), block_size=(hidden_p_tiles, mlp_tiles))[
        core, 0
    ].load()
    fc2_block = nt.blocks(fc2_weights, tile_size=(TILE_P, TILE_H), block_size=(mlp_tiles, hidden_tiles))[0, core].load()
    return o_proj_weight_tiles, fc1_block, fc2_block


def _fold_gates(
    o_proj_weight_tiles: list[list[nl.NkiTensor]],
    fc2_weights: nt.NDSlice,
    o_proj_bias_row: nl.NkiTensor,
    fc2_bias_row: nl.NkiTensor,
    attn_gate_row: nl.NkiTensor,
    mlp_gate_row: nl.NkiTensor,
    ones_row: nl.NkiTensor,
    hidden_tiles: int,
    mlp_tiles: int,
    dtype: nki.dtype,
) -> None:
    """Multiply attn_gate into o_proj's weights and bias, and mlp_gate into fc2's, in place.

    This keeps the gate multiply off the PSUM evictions, which can then be plain tensor_copy
    instructions alternating between ScalarE and VectorE, instead of VectorE-only tensor_tensor.
    """
    TILE_H = nl.tile_size.gemm_moving_fmax
    width = hidden_tiles * TILE_H
    attn_gate_bcast = _broadcast_row(
        row=attn_gate_row,
        width=width,
        tile_free=TILE_H,
        ones_row=ones_row,
        tag="attn_gate",
        dtype=dtype,
    )
    for hidden_tile in range(hidden_tiles):
        for k_tile in range(len(o_proj_weight_tiles[hidden_tile])):
            nisa.tensor_tensor(
                dst=o_proj_weight_tiles[hidden_tile][k_tile],
                data1=o_proj_weight_tiles[hidden_tile][k_tile],
                data2=attn_gate_bcast[:, hidden_tile * TILE_H : (hidden_tile + 1) * TILE_H],
                op=nl.multiply,
                engine=nisa.engine.vector,
                name=f"oproj_w_fold_gate_f{hidden_tile}_k{k_tile}",
            )
    mlp_gate_bcast = _broadcast_row(
        row=mlp_gate_row,
        width=width,
        tile_free=TILE_H,
        ones_row=ones_row,
        tag="mlp_gate",
        dtype=dtype,
    )
    for mlp_tile in range(mlp_tiles):
        for hidden_tile in range(hidden_tiles):
            nisa.tensor_tensor(
                dst=fc2_weights[mlp_tile, hidden_tile].data,
                data1=fc2_weights[mlp_tile, hidden_tile].data,
                data2=mlp_gate_bcast[:, hidden_tile * TILE_H : (hidden_tile + 1) * TILE_H],
                op=nl.multiply,
                engine=nisa.engine.vector,
                name=f"fc2_w_fold_gate_m{mlp_tile}_f{hidden_tile}",
            )
    nisa.tensor_tensor(
        dst=o_proj_bias_row,
        data1=o_proj_bias_row,
        data2=attn_gate_row,
        op=nl.multiply,
        engine=nisa.engine.vector,
        name="oproj_bias_times_gate",
    )
    nisa.tensor_tensor(
        dst=fc2_bias_row,
        data1=fc2_bias_row,
        data2=mlp_gate_row,
        op=nl.multiply,
        engine=nisa.engine.vector,
        name="fc2_bias_times_gate",
    )


def _broadcast_row(
    row: nl.NkiTensor, width: int, tile_free: int, ones_row: nl.NkiTensor, tag: str, dtype: nki.dtype
) -> nl.NkiTensor:
    """Broadcast a [1, width] SBUF row to [128, width] with K=1 matmuls, ones[1, 128].T @ row."""
    out = nl.ndarray((nl.tile_size.pmax, width), dtype=dtype, buffer=nl.sbuf, name=f"{tag}_bcast")
    for col in range(0, width, tile_free):
        cols = min(tile_free, width - col)
        pool = nt.psum_pool(tile_size=(nl.tile_size.pmax, tile_free), grid=(1, 1))
        bcast_psum = pool[0, 0].data[:, :cols]
        nisa.nc_matmul(
            dst=bcast_psum, stationary=ones_row, moving=row[:, col : col + cols], name=f"{tag}_bcast_mm_c{col}"
        )
        nisa.tensor_copy(
            dst=out[:, col : col + cols], src=bcast_psum, engine=nisa.engine.vector, name=f"{tag}_bcast_evict_c{col}"
        )
    return out


def _attention_output_blocks(attention_output: nl.NkiTensor) -> tuple[list[nt.NDSlice], list[int]]:
    """Split [H/TP, S] into DMA blocks of _ATTN_BLOCK_TILES token tiles.

    Returns two parallel lists, the blocks and each block's first token tile, rather than a list
    of pairs: the NKI parser rejects tuple unpacking in a for target.
    """
    TILE_P = nl.tile_size.pmax
    TILE_S = nl.tile_size.gemm_stationary_fmax
    seq_len = attention_output.shape[1]
    views = nt.tiles(attention_output, tile_size=(TILE_P, TILE_S * _ATTN_BLOCK_TILES))
    blocks, first_token_tiles = [], []
    for first_token_tile in range(0, nt.ceiling_div(seq_len, TILE_S), _ATTN_BLOCK_TILES):
        blocks.append(views[:, first_token_tile // _ATTN_BLOCK_TILES])
        first_token_tiles.append(first_token_tile)
    return blocks, first_token_tiles


def _o_proj_token_tile(
    attn_block: nt.NDSlice,
    token_tile_in_block: int,
    token_width: int,
    o_proj_weight_tiles: list[list[nl.NkiTensor]],
    o_proj_bias_row: nl.NkiTensor,
    ones_row: nl.NkiTensor,
    dst: nl.NkiTensor,
    dst_column: int,
    evict_engine_counter: int,
    tag: str,
) -> int:
    """o_proj of one token tile into dst[:token_width, dst_column:], for this core's hidden tiles.

    The token tile is the stationary operand, so the output lands as [tokens, hidden]. The bias is
    added by one more accumulating K=1 matmul, ones.T @ bias_row, keeping the eviction a plain copy.

    Returns:
        The eviction-engine counter, advanced by one per hidden tile.
    """
    TILE_S = nl.tile_size.gemm_stationary_fmax
    TILE_H = nl.tile_size.gemm_moving_fmax
    hidden_tiles = len(o_proj_weight_tiles)
    attn_column = token_tile_in_block * TILE_S
    # One PSUM tile per hidden tile, all live at once so no matmul waits on another's eviction.
    psum_bank = nt.psum_pool(tile_size=(TILE_S, TILE_H), grid=(hidden_tiles, 1))
    for hidden_tile in range(hidden_tiles):
        o_proj_psum = psum_bank[hidden_tile, 0].data[:token_width]
        weight_k_tiles = o_proj_weight_tiles[hidden_tile]
        for k_tile in range(len(weight_k_tiles)):
            nisa.nc_matmul(
                dst=o_proj_psum,
                stationary=attn_block[k_tile].data[:, attn_column : attn_column + token_width],
                moving=weight_k_tiles[k_tile],
                accumulate=(k_tile > 0),
                name=f"{tag}_gemm_f{hidden_tile}_k{k_tile}",
            )
        nisa.nc_matmul(
            dst=o_proj_psum,
            stationary=ones_row[:, :token_width],
            moving=o_proj_bias_row[:, hidden_tile * TILE_H : (hidden_tile + 1) * TILE_H],
            accumulate=True,
            name=f"{tag}_bias_f{hidden_tile}",
        )
        column = dst_column + hidden_tile * TILE_H
        nisa.tensor_copy(
            dst=dst[:token_width, column : column + TILE_H],
            src=o_proj_psum,
            engine=_EVICT_ENGINES[evict_engine_counter % len(_EVICT_ENGINES)],
            name=f"{tag}_evict_f{hidden_tile}",
        )
        evict_engine_counter += 1
    return evict_engine_counter


def _buffer_is_full(buffer_token_tiles: int, is_last_token_tile: bool) -> bool:
    """Whether the buffer being filled by o_proj is complete and ready for its all-reduce."""
    return buffer_token_tiles == _BUFFER_TILES or is_last_token_tile


def _all_reduce_in_place(buffer: nl.NkiTensor, replica_group: ncc.ReplicaGroup, width: int) -> None:
    """TP all-reduce of buffer[:, :width], in place."""
    src = buffer[:, :width]
    ncc.all_reduce(srcs=[src], dsts=[src], replica_group=replica_group, op=nl.add)


def _residual_add_and_norm(
    hidden_buffer: nl.NkiTensor,
    staging_buffer: nl.NkiTensor,
    normed: nl.NkiTensor,
    x: nl.NkiTensor,
    first_row: int,
    hidden_lo: int,
    buffer_token_tiles: int,
    token_widths: list[int],
    hidden_tiles: int,
    tile_free: int,
    peer_core: int,
    stride: int,
    tag: str,
    ln_eps: float,
) -> None:
    """hidden_buffer = x + the all-reduced o_proj output in staging_buffer, in fp32, then
    normed = layer_norm(hidden_buffer) over the full hidden dim.

    staging_buffer is only read here, never written: its all-reduce may still be serving a peer."""
    _load_reduced_plus_x(
        hidden_buffer=hidden_buffer,
        reduced=staging_buffer,
        x=x,
        first_row=first_row,
        hidden_lo=hidden_lo,
        buffer_token_tiles=buffer_token_tiles,
        token_widths=token_widths,
        stride=stride,
        tag=tag,
    )
    _layer_norm(
        hidden_buffer=hidden_buffer,
        normed=normed,
        buffer_token_tiles=buffer_token_tiles,
        token_widths=token_widths,
        hidden_tiles=hidden_tiles,
        tile_free=tile_free,
        peer_core=peer_core,
        stride=stride,
        tag=tag,
        ln_eps=ln_eps,
    )


def _load_reduced_plus_x(
    hidden_buffer: nl.NkiTensor,
    reduced: nl.NkiTensor,
    x: nl.NkiTensor,
    first_row: int,
    hidden_lo: int,
    buffer_token_tiles: int,
    token_widths: list[int],
    stride: int,
    tag: str,
) -> None:
    """hidden_buffer = the all-reduced o_proj output in `reduced` + the buffer's tokens of x, in fp32.

    The DMA engines add in fp32 as they load, so the sum is not rounded to the activation dtype.
    """
    rows = hidden_buffer.shape[0]
    for token_tile in range(buffer_token_tiles):
        width = token_widths[token_tile]
        column = token_tile * stride
        row = first_row + token_tile * rows
        nisa.dma_compute(
            dst=hidden_buffer[:width, column : column + stride],
            srcs=[
                reduced[:width, column : column + stride],
                x[row : row + width, hidden_lo : hidden_lo + stride],
            ],
            reduce_op=nl.add,
            name=f"{tag}_residual_add_t{token_tile}",
        )


def _layer_norm(
    hidden_buffer: nl.NkiTensor,
    normed: nl.NkiTensor,
    buffer_token_tiles: int,
    token_widths: list[int],
    hidden_tiles: int,
    tile_free: int,
    peer_core: int,
    stride: int,
    tag: str,
    ln_eps: float,
) -> nl.NkiTensor:
    """LayerNorm over the full hidden dim with bn_stats/bn_aggr, into `normed`."""
    TILE_P = nl.tile_size.pmax
    triples = _BN_STATS_TRIPLE * hidden_tiles
    for token_tile in range(buffer_token_tiles):
        width = token_widths[token_tile]
        stats = nl.ndarray(
            (TILE_P, 2 * triples), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_ln_stats_t{token_tile}"
        )
        for hidden_tile in range(hidden_tiles):
            column = token_tile * stride + hidden_tile * tile_free
            nisa.bn_stats(
                dst=stats[:width, hidden_tile * _BN_STATS_TRIPLE : (hidden_tile + 1) * _BN_STATS_TRIPLE],
                data=hidden_buffer[:width, column : column + tile_free],
                name=f"{tag}_ln_bn_stats_t{token_tile}_f{hidden_tile}",
            )
        # Each core holds half the hidden dim, so the cores swap their halves' statistics.
        nisa.sendrecv(
            src=stats[:, :triples],
            dst=stats[:, triples:],
            send_to_rank=peer_core,
            recv_from_rank=peer_core,
            pipe_id=0,
            dma_engine=nisa.dma_engine.gpsimd_dma,
            name=f"{tag}_ln_stats_sendrecv_t{token_tile}",
        )
        moments = nl.ndarray((TILE_P, 2), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_ln_moments_t{token_tile}")
        nisa.bn_aggr(dst=moments[:width], data=stats[:width], name=f"{tag}_ln_bn_aggr_t{token_tile}")
        # rstd = rsqrt(var + eps), shift = -mean * rstd
        rstd = nl.ndarray((TILE_P, 1), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_ln_rstd_t{token_tile}")
        shift = nl.ndarray((TILE_P, 1), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_ln_shift_t{token_tile}")
        nisa.activation(
            dst=rstd[:width], op=nl.rsqrt, data=moments[:width, 1:2], bias=ln_eps, name=f"{tag}_ln_rsqrt_t{token_tile}"
        )
        nisa.scalar_tensor_tensor(
            dst=shift[:width],
            data=moments[:width, 0:1],
            op0=nl.multiply,
            operand0=-1.0,
            op1=nl.multiply,
            operand1=rstd[:width],
            name=f"{tag}_ln_shift_calc_t{token_tile}",
        )
        for hidden_tile in range(hidden_tiles):
            column = token_tile * stride + hidden_tile * tile_free
            nisa.tensor_scalar(
                dst=normed[:width, column : column + tile_free],
                data=hidden_buffer[:width, column : column + tile_free],
                op0=nl.multiply,
                operand0=rstd[:width],
                op1=nl.add,
                operand1=shift[:width],
                engine=nisa.engine.vector,
                name=f"{tag}_ln_normalize_t{token_tile}_f{hidden_tile}",
            )
    return normed


def _tile_fc1_weights_compute(loaded: nt.NDSlice, hidden_p_tiles: int, mlp_tiles: int) -> list[list[nl.NkiTensor]]:
    """fc1's STATIONARY operands: entry [m][h] is weight tile (h, m)."""
    per_mlp_tile = []
    for mlp_tile in range(mlp_tiles):
        hidden_group = []
        for hidden_tile in range(hidden_p_tiles):
            hidden_group.append(loaded[hidden_tile, mlp_tile].data)
        per_mlp_tile.append(hidden_group)
    return per_mlp_tile


def _tile_buffer_fc1_compute(
    transposed: list[nl.NkiTensor], hidden_p_tiles: int, token_width: int
) -> list[nl.NkiTensor]:
    """fc1's MOVING operands: one [128 hidden, tokens] tile of `transposed` per hidden tile."""
    tiles = []
    for hidden_tile in range(hidden_p_tiles):
        tiles.append(transposed[hidden_tile][:, :token_width])
    return tiles


def _mlp(
    hidden_buffer: nl.NkiTensor,
    normed: nl.NkiTensor,
    mlp_active: nl.NkiTensor,
    mlp_passive: nl.NkiTensor,
    fc1_partial: nl.NkiTensor,
    fc1_peer: nl.NkiTensor,
    transposed: list[nl.NkiTensor],
    buffer_token_tiles: int,
    token_widths: list[int],
    hidden_tiles: int,
    hidden_p_tiles: int,
    mlp_tiles: int,
    tile_free: int,
    mlp_shift_columns: list[nl.NkiTensor],
    mlp_scale_columns: list[nl.NkiTensor],
    fc1_bias_columns: list[nl.NkiTensor],
    fc2_bias_row: nl.NkiTensor,
    ones_row: nl.NkiTensor,
    peer_core: int,
    stride: int,
    out: nl.NkiTensor,
    first_token_tile: int,
    first_hidden_tile: int,
    tag: str,
    fc1_weights: nt.NDSlice,
    fc2_weights: nt.NDSlice,
    replica_group: ncc.ReplicaGroup,
    out_sub_a: nl.NkiTensor,
    out_sub_b: nl.NkiTensor,
) -> None:
    """hidden_buffer + mlp_gate * mlp(modulate(normed)) for one buffer, rounded to the output dtype into
    out_sub_a / out_sub_b, then stored to `out`. The fp32 hidden_buffer is rounded by that one add; the
    all-reduced fc2 outputs in mlp_active / mlp_passive are only read.

    The buffer is split into _MLP_SUB_BUFFERS sub-buffers of token tiles. Each sub-buffer's fc2
    output goes to mlp_active, and mlp_active / mlp_passive swap so that its fc2 all-reduce overlaps
    the next sub-buffer's compute; its residual add and store are deferred by one sub-buffer.

    Per sub-buffer:
      1. Transpose normed back to [hidden, tokens] (nc_transpose into PSUM) and apply the adaLN
         modulation on the eviction, where shift / scale are per-partition operands.
      2. fc1 -> [I/TP, tokens], partial over this core's hidden half; exchange the partial sums with
         the peer core, then add them, the bias and gelu.
      3. fc2 -> [tokens, hidden] + bias, the hidden buffer's layout, partial over TP.
    """
    TILE_P = nl.tile_size.pmax
    mlp_stride = fc1_partial.shape[1] // mlp_tiles

    sub_tiles = nt.ceiling_div(buffer_token_tiles, _MLP_SUB_BUFFERS)
    sub_first, sub_counts = [], []
    for first_tile in range(0, buffer_token_tiles, sub_tiles):
        sub_first.append(first_tile)
        sub_counts.append(min(sub_tiles, buffer_token_tiles - first_tile))

    # The previous sub-buffer, whose fc2 all-reduce is in flight and whose residual add is pending.
    pending_buffer, pending_column, pending_width = None, 0, 0

    for sub in range(len(sub_first)):
        first_tile = sub_first[sub]
        n_tiles = sub_counts[sub]
        sub_tag = f"{tag}_s{sub}"
        widths, sub_tokens = [], 0
        for tile_in_sub in range(n_tiles):
            widths.append(token_widths[first_tile + tile_in_sub])
            sub_tokens += token_widths[first_tile + tile_in_sub]

        # ---- 1. transpose + adaLN modulation
        for hidden_tile in range(hidden_p_tiles):
            transpose_pool = nt.psum_pool(tile_size=(TILE_P, tile_free), grid=(1, 1), dtype=normed.dtype)
            column = 0
            for tile_in_sub in range(n_tiles):
                width = widths[tile_in_sub]
                buffer_tile = first_tile + tile_in_sub
                nisa.nc_transpose(
                    dst=transpose_pool[0, 0].data[:, column : column + width],
                    data=normed[
                        :width,
                        buffer_tile * stride + hidden_tile * TILE_P : buffer_tile * stride + (hidden_tile + 1) * TILE_P,
                    ],
                    engine=nisa.engine.tensor,
                    name=f"{sub_tag}_mlp_transpose_f{hidden_tile}_t{tile_in_sub}",
                )
                column += width
            # modulate(z) = z * (1 + scale) + shift
            nisa.tensor_scalar(
                dst=transposed[hidden_tile][:, :sub_tokens],
                data=transpose_pool[0, 0].data[:, :sub_tokens],
                op0=nl.multiply,
                operand0=mlp_scale_columns[hidden_tile],
                op1=nl.add,
                operand1=mlp_shift_columns[hidden_tile],
                engine=nisa.engine.vector,
                name=f"{sub_tag}_mlp_modulate_f{hidden_tile}",
            )

        # ---- 2. fc1, contracting this core's hidden tiles only
        moving = _tile_buffer_fc1_compute(
            transposed=transposed,
            hidden_p_tiles=hidden_p_tiles,
            token_width=sub_tokens,
        )
        stationary_by_mlp_tile = _tile_fc1_weights_compute(
            loaded=fc1_weights,
            hidden_p_tiles=hidden_p_tiles,
            mlp_tiles=mlp_tiles,
        )
        for mlp_tile in range(mlp_tiles):
            fc1_pool = nt.psum_pool(tile_size=(TILE_P, tile_free), grid=(1, 1))
            fc1_psum = fc1_pool[0, 0].data[:, :sub_tokens]
            for hidden_tile in range(hidden_p_tiles):
                nisa.nc_matmul(
                    dst=fc1_psum,
                    stationary=stationary_by_mlp_tile[mlp_tile][hidden_tile],
                    moving=moving[hidden_tile],
                    accumulate=(hidden_tile > 0),
                    name=f"{sub_tag}_fc1_m{mlp_tile}_k{hidden_tile}",
                )
            nisa.tensor_copy(
                dst=fc1_partial[:, mlp_tile * mlp_stride : mlp_tile * mlp_stride + sub_tokens],
                src=fc1_psum,
                engine=_EVICT_ENGINES[mlp_tile % len(_EVICT_ENGINES)],
                name=f"{sub_tag}_fc1_evict_m{mlp_tile}",
            )

        nisa.sendrecv(
            src=fc1_partial,
            dst=fc1_peer,
            send_to_rank=peer_core,
            recv_from_rank=peer_core,
            pipe_id=1,
            name=f"{sub_tag}_fc1_sendrecv",
        )
        for mlp_tile in range(mlp_tiles):
            # fc1 = (peer + bias) + mine. The bias is per MLP channel, i.e. per partition here.
            span = slice(mlp_tile * mlp_stride, mlp_tile * mlp_stride + sub_tokens)
            nisa.scalar_tensor_tensor(
                dst=fc1_partial[:, span],
                data=fc1_peer[:, span],
                op0=nl.add,
                operand0=fc1_bias_columns[mlp_tile],
                op1=nl.add,
                operand1=fc1_partial[:, span],
                name=f"{sub_tag}_fc1_merge_m{mlp_tile}",
            )
            nisa.activation(
                dst=fc1_partial[:, span],
                op=nl.gelu_apprx_tanh,
                data=fc1_partial[:, span],
                name=f"{sub_tag}_mlp_gelu_m{mlp_tile}",
            )

        # ---- 3. fc2 into mlp_active. fc1's output is STATIONARY (tokens -> output partitions) and
        # fc2's weight is MOVING (hidden -> output free), so no second transpose is needed.
        column = 0
        for tile_in_sub in range(n_tiles):
            width = widths[tile_in_sub]
            for hidden_tile in range(hidden_tiles):
                fc2_pool = nt.psum_pool(tile_size=(TILE_P, tile_free), grid=(1, 1))
                fc2_psum = fc2_pool[0, 0].data[:width]
                for mlp_tile in range(mlp_tiles):
                    nisa.nc_matmul(
                        dst=fc2_psum,
                        stationary=fc1_partial[
                            :, mlp_tile * mlp_stride + column : mlp_tile * mlp_stride + column + width
                        ],
                        moving=fc2_weights[mlp_tile, hidden_tile].data,
                        accumulate=(mlp_tile > 0),
                        name=f"{sub_tag}_fc2_t{tile_in_sub}_f{hidden_tile}_k{mlp_tile}",
                    )
                nisa.nc_matmul(
                    dst=fc2_psum,
                    stationary=ones_row[:, :width],
                    moving=fc2_bias_row[:, hidden_tile * tile_free : (hidden_tile + 1) * tile_free],
                    accumulate=True,
                    name=f"{sub_tag}_fc2_bias_t{tile_in_sub}_f{hidden_tile}",
                )
                nisa.tensor_copy(
                    dst=mlp_active[
                        :width,
                        tile_in_sub * stride + hidden_tile * tile_free : tile_in_sub * stride
                        + (hidden_tile + 1) * tile_free,
                    ],
                    src=fc2_psum,
                    engine=_EVICT_ENGINES[(tile_in_sub + hidden_tile) % len(_EVICT_ENGINES)],
                    name=f"{sub_tag}_fc2_evict_t{tile_in_sub}_f{hidden_tile}",
                )
            column += width

        mlp_active, mlp_passive = mlp_passive, mlp_active
        sub_buffer_width = n_tiles * stride
        # This sub-buffer's fc2 all-reduce.
        _all_reduce_in_place(buffer=mlp_passive, replica_group=replica_group, width=sub_buffer_width)

        # The previous sub-buffer's residual add and store.
        if pending_buffer != None:
            pending_out = out_sub_a if (sub - 1) % 2 == 0 else out_sub_b
            nisa.tensor_tensor(
                dst=pending_out[:, :pending_width],
                data1=hidden_buffer[:, pending_column : pending_column + pending_width],
                data2=pending_buffer[:, :pending_width],
                op=nl.add,
                engine=nisa.engine.vector,
                name=f"{tag}_mlp_gate_residual_s{sub - 1}",
            )

            _store_sub_buffer(
                sub_buffer=pending_out,
                out=out,
                first_buffer_tile=sub_first[sub - 1],
                n_tiles=sub_counts[sub - 1],
                token_widths=token_widths,
                first_token_tile=first_token_tile,
                first_hidden_tile=first_hidden_tile,
                hidden_tiles=hidden_tiles,
                tile_free=tile_free,
                stride=stride,
                tile_p=TILE_P,
                tag=tag,
            )
        pending_buffer = mlp_passive
        pending_column = first_tile * stride
        pending_width = sub_buffer_width

    # The last sub-buffer's residual add and store.
    last_sub = len(sub_first) - 1
    last_out = out_sub_a if last_sub % 2 == 0 else out_sub_b
    nisa.tensor_tensor(
        dst=last_out[:, :pending_width],
        data1=hidden_buffer[:, pending_column : pending_column + pending_width],
        data2=pending_buffer[:, :pending_width],
        op=nl.add,
        engine=nisa.engine.vector,
        name=f"{tag}_mlp_gate_residual_drain",
    )
    _store_sub_buffer(
        sub_buffer=last_out,
        out=out,
        first_buffer_tile=sub_first[last_sub],
        n_tiles=sub_counts[last_sub],
        token_widths=token_widths,
        first_token_tile=first_token_tile,
        first_hidden_tile=first_hidden_tile,
        hidden_tiles=hidden_tiles,
        tile_free=tile_free,
        stride=stride,
        tile_p=TILE_P,
        tag=tag,
    )


def _store_sub_buffer(
    sub_buffer: nl.NkiTensor,
    out: nl.NkiTensor,
    first_buffer_tile: int,
    n_tiles: int,
    token_widths: list[int],
    first_token_tile: int,
    first_hidden_tile: int,
    hidden_tiles: int,
    tile_free: int,
    stride: int,
    tile_p: int,
    tag: str,
) -> None:
    """Store one sub-buffer's token tiles to `out`, one dma_copy per token tile; `sub_buffer` holds the first at
    column 0."""
    for tile_in_sub in range(n_tiles):
        token_tile_in_buffer = first_buffer_tile + tile_in_sub
        width = token_widths[token_tile_in_buffer]
        first_row = (first_token_tile + token_tile_in_buffer) * tile_p
        nisa.dma_copy(
            dst=out[
                first_row : first_row + width,
                first_hidden_tile * tile_free : (first_hidden_tile + hidden_tiles) * tile_free,
            ],
            src=sub_buffer[:width, tile_in_sub * stride : tile_in_sub * stride + stride],
            name=f"{tag}_store_t{token_tile_in_buffer}",
        )
