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

"""Float (non-quantized) bf16/fp16/fp32 projection for output projection CTE kernel.

This copy has no BNdS or BNSd attention layout and no head_gate. The LTX-2 output projection
does not use these paths. A call that needs one of them fails in a kernel_assert. See
vllm_omni_neuron/kernels/ltx2/nkilib_ltx2/__init__.py.
"""

from typing import List, Optional

import nki.isa as nisa
import nki.language as nl

from ...utils.common_types import OProjAttentionLayout
from ...utils.kernel_assert import kernel_assert
from .output_projection_cte_parameters import P_MAX, TilingConfig
from .output_projection_cte_tensor_io import (
    load_bias,
    load_float_weights,
    load_out_gate,
    load_input_tensor_float_transposed,
)


def perform_float_projection(
    attention_hbm: nl.NkiTensor,
    weight_hbm: nl.NkiTensor,
    bias_hbm: Optional[nl.NkiTensor],
    out_hbm: nl.NkiTensor,
    cfg: TilingConfig,
    prg_id: int,
    attention_layout: OProjAttentionLayout,
    out_s_offset: int = 0,
    out_gate_hbm: Optional[nl.NkiTensor] = None,
    head_gate_hbm: Optional[nl.NkiTensor] = None,
) -> None:
    """
    Perform float (non-quantized) output projection: out = attention @ weight + bias.

    Handles standard bf16/fp16/fp32 matmul path without quantization.

    Tiling Strategy:
        Input: [B, S, N, D] tiled on S with tile_size=512, subtile_size=128
        Weight: [N, D, H] tiled on H with tile_size based on SBUF budget
        Output: [B, S, H] written per s_subtile

        Memory Budget:
        - Weight SBUF: n_size * d_size * h_block_size * dtype_size <= 10MB
        - Attention SBUF: n_size * d_size * s_tile_size * dtype_size
        - Result SBUF: P_MAX * h_block_size * dtype_size per subtile

    Args:
        attention_hbm (nl.NkiTensor): [B, S, N, D] (BSNd), Input attention tensor in HBM.
            This copy has no BNdS or BNSd path.
        weight_hbm (nl.NkiTensor): [N, D, H], Weight tensor in HBM (reshaped in main kernel).
        bias_hbm (Optional[nl.NkiTensor]): [1, H], Optional bias tensor in HBM.
        out_hbm (nl.NkiTensor): [B, S, H], Output tensor in HBM to write results.
        cfg (TilingConfig): Tiling configuration with dimension sizes.
        prg_id (int): Program ID for LNC sharding.
        attention_layout (OProjAttentionLayout): Dimension order of ``attention_hbm``. This
            copy supports only BSNd. A DMA transpose on load gives the D-on-partition layout.
        out_s_offset (int): Row offset into ``out_hbm``'s S dimension. Lets a caller
            project one S chunk of a longer sequence into the right slice of a shared
            result tensor; ``out_hbm``'s S dimension may be larger than ``cfg.s_size``.
        out_gate_hbm (Optional[nl.NkiTensor]): [1, H], per-output-channel gate folded into the
            weight and bias tiles: ``out = out_gate * (attention @ weight + bias)``.
        head_gate_hbm (Optional[nl.NkiTensor]): This copy has no head_gate path. A value
            other than None fails in a kernel_assert.

    Returns:
        None: Writes results to out tensor.

    Notes:
        - Iterates h_blocks in outer loop to limit SBUF usage for weights.
        - Reloads attention scores for each h_block.
    """
    weight_hbm = weight_hbm.reshape((cfg.n_size, cfg.d_size, cfg.h_size))

    attn_tp = attention_layout == OProjAttentionLayout.BNdS
    heads_outer = attention_layout == OProjAttentionLayout.BNSd

    # Head packing is a pure reshape when N and D are adjacent: [N, D, S] folds N into D
    # directly, and [S, N, D] keeps them adjacent so the trailing N*D split is free. In
    # [N, S, D] (BNSd) they are separated by S. This copy has no BNSd loader.
    if cfg.group_size > 1 and not heads_outer:
        if attn_tp:
            attention_hbm = attention_hbm.reshape((cfg.b_size, cfg.n_size, cfg.d_size, cfg.s_size))
        else:
            attention_hbm = attention_hbm.reshape((cfg.b_size, cfg.s_size, cfg.n_size, cfg.d_size))

    if attn_tp:
        s_dim = 2
    elif heads_outer:
        s_dim = 1
    else:
        s_dim = 0

    if attn_tp:
        kernel_assert(
            False,
            "This copy of output_projection_cte has no BNdS path, but attention_layout is BNdS or None. "
            "The LTX-2 output projection uses the BSNd layout. Set attention_layout to BSNd.",
        )
    elif heads_outer:
        kernel_assert(
            False,
            "This copy of output_projection_cte has no BNSd path, but attention_layout is BNSd. "
            "The LTX-2 output projection uses the BSNd layout. Set attention_layout to BSNd.",
        )
    else:
        load_attention = load_input_tensor_float_transposed


    for h_block_idx in range(cfg.h_tile.tile_count):
        h_start = cfg.h_sharded_size * prg_id + h_block_idx * cfg.h_tile.tile_size
        curr_h_block_size = cfg.h_tile.get_tile_bound(h_block_idx)

        weight_view = weight_hbm.slice(dim=2, start=h_start, end=h_start + curr_h_block_size)
        w_sbuf = load_float_weights(weight_view=weight_view, cfg=cfg, weight_dtype=weight_hbm.dtype)

        # Output-gate fold (e.g. an AdaLN output gate): scale the weight by the per-H gate along its
        # free (H) axis. out_gate is [1, H] on the projection output; the weight tile is
        # [d_size, h_block], so a gate broadcast over the d_size partition axis is a transpose-free
        # free-axis multiply. Done once per h_block -> amortized across every batch/S tile that
        # reuses the weight, unlike scaling the [N*D, H] weight in HBM before each call.
        out_gate_view = None
        if out_gate_hbm != None:
            out_gate_view = out_gate_hbm.slice(dim=1, start=h_start, end=h_start + curr_h_block_size)
            gate_sbuf = load_out_gate(out_gate_view=out_gate_view, cfg=cfg, partition_size=cfg.d_size)
            for head_idx in range(cfg.n_size):
                nisa.tensor_tensor(
                    w_sbuf[head_idx][: cfg.d_size, :curr_h_block_size],
                    w_sbuf[head_idx][: cfg.d_size, :curr_h_block_size],
                    gate_sbuf[: cfg.d_size, :curr_h_block_size],
                    nl.multiply,
                )

        bias_sbuf = None
        if bias_hbm != None:
            bias_view = bias_hbm.slice(dim=1, start=h_start, end=h_start + curr_h_block_size)
            bias_sbuf = load_bias(bias_view=bias_view, cfg=cfg)
            # out = g*(attn@w + b) = attn@(w*g) + b*g with g = out_gate -> the bias carries the gate too.
            # bias_sbuf is [P_MAX, h_block]; scale it along the free (H) axis by the same gate,
            # broadcast over the P_MAX partition axis.
            if out_gate_hbm != None:
                P_MAX = nl.tile_size.pmax
                gate_bias = load_out_gate(out_gate_view=out_gate_view, cfg=cfg, partition_size=P_MAX)
                nisa.tensor_tensor(
                    bias_sbuf[:P_MAX, :curr_h_block_size],
                    bias_sbuf[:P_MAX, :curr_h_block_size],
                    gate_bias[:P_MAX, :curr_h_block_size],
                    nl.multiply,
                )

        # Plain nested loops, NOT a `tiles` list + tuple-unpack: the NKI parser frontend rejects
        # `for a, b in tiles:` ("expecting simple variable"). The tracer frontend, which the
        # Lite compile path uses by default, accepts both forms.
        for batch_idx in range(cfg.b_size):
            for s_block_idx in range(cfg.s_tile.tile_count):
                s_start = s_block_idx * cfg.s_tile.tile_size
                curr_s_tile_size = cfg.s_tile.get_tile_bound(s_block_idx)
                attention_view = attention_hbm.select(dim=0, index=batch_idx).slice(
                    dim=s_dim, start=s_start, end=s_start + curr_s_tile_size
                )
                # Narrow to this call's S chunk first, so every s_start below stays local to
                # the chunk and the rest of the kernel is unaware of the offset.
                output_view = (
                    out_hbm.select(dim=0, index=batch_idx)
                    .slice(dim=0, start=out_s_offset, end=out_s_offset + cfg.s_size)
                    .slice(dim=1, start=h_start, end=h_start + curr_h_block_size)
                )

                attention_sb = load_attention(
                    attention_view=attention_view,
                    cfg=cfg,
                    target_dtype=weight_hbm.dtype,
                )

                if head_gate_hbm != None:
                    kernel_assert(
                        False,
                        "This copy of output_projection_cte has no head_gate path, but head_gate is set. "
                        "LTX-2 applies the per-head gate before the output projection. Set head_gate to None.",
                    )

                _process_batch_tile(
                    attention_sb=attention_sb,
                    output_view=output_view,
                    w_sbuf=w_sbuf,
                    bias_sbuf=bias_sbuf,
                    s_block_idx=s_block_idx,
                    h_block_idx=h_block_idx,
                    cfg=cfg,
                    attention_dtype=attention_hbm.dtype,
                )


def _process_batch_tile(
    attention_sb: List[nl.NkiTensor],
    output_view: nl.NkiTensor,
    w_sbuf: List[nl.NkiTensor],
    bias_sbuf: Optional[nl.NkiTensor],
    s_block_idx: int,
    h_block_idx: int,
    cfg: TilingConfig,
    attention_dtype,
) -> None:
    """
    Process a single batch tile for one h_block: computes attention @ weight + bias.

    Args:
        attention_sb (List[nl.NkiTensor]): [n_size][d_size, s_block_size], SBUF Attention tiles
        output_view (NkiTensor): View of output tensor for current batch/h_block [S, h_block_size].
        w_sbuf (List[nl.NkiTensor]): List of weight tensors in SBUF (one per head).
        bias_sbuf (Optional[nl.NkiTensor]): Bias tensor in SBUF.
        s_block_idx (int): Current S block index.
        h_block_idx (int): Current H block index.
        cfg (TilingConfig): Tiling configuration.
        attention_dtype: Attention tensor dtype.

    Returns:
        None: Writes results to output tensor via output_view.
    """
    curr_h_block_size = cfg.h_tile.get_tile_bound(h_block_idx)
    s_start = s_block_idx * cfg.s_tile.tile_size

    # Step 1: Compute matmul and add bias
    result_sb = _compute_matmul_add_bias(
        attention_sb=attention_sb,
        w_sbuf=w_sbuf,
        bias_sbuf=bias_sbuf,
        s_block_idx=s_block_idx,
        h_block_idx=h_block_idx,
        curr_h_block_size=curr_h_block_size,
        attention_dtype=attention_dtype,
        cfg=cfg,
    )

    # Step 2: Write results to output
    _write_results_to_output(
        result_sb=result_sb,
        output_view=output_view,
        s_start=s_start,
        s_block_idx=s_block_idx,
        curr_h_block_size=curr_h_block_size,
        cfg=cfg,
    )


def _compute_matmul_add_bias(
    attention_sb: List[nl.NkiTensor],
    w_sbuf: List[nl.NkiTensor],
    bias_sbuf: Optional[nl.NkiTensor],
    s_block_idx: int,
    h_block_idx: int,
    curr_h_block_size: int,
    attention_dtype,
    cfg: TilingConfig,
) -> List[nl.NkiTensor]:
    """
    Compute matmul across heads and add bias.

    Args:
        attention_sb (List[nl.NkiTensor]): Attention tensors in SBUF.
        w_sbuf (List[nl.NkiTensor]): Weight tensors in SBUF.
        bias_sbuf (Optional[nl.NkiTensor]): Bias tensor in SBUF.
        s_block_idx (int): Current S block index.
        h_block_idx (int): Current H block index.
        curr_h_block_size (int): Current H block size.
        attention_dtype: Data type for output.
        cfg (TilingConfig): Tiling configuration.

    Returns:
        List[nl.NkiTensor]: Result tensors in SBUF after matmul and bias addition.
    """
    result_sb = []
    for s_subtile_idx in range(cfg.s_tile.subtile_dim_info.tile_count):
        result_sb.append(nl.ndarray((P_MAX, curr_h_block_size), dtype=attention_dtype, buffer=nl.sbuf))

    for s_subtile_idx in range(cfg.s_tile.subtile_dim_info.tile_count):
        s_subtile_start = cfg.s_tile.get_local_subtile_start(s_subtile_idx)
        curr_s_subtile_size = cfg.s_tile.get_local_subtile_bound(s_block_idx, s_subtile_idx)
        if curr_s_subtile_size <= 0:
            break
        num_h_subtiles = cfg.h_tile.get_actual_subtile_num(h_block_idx)
        for h_subtile_idx in range(num_h_subtiles):
            h_subtile_start = cfg.h_tile.get_local_subtile_start(h_subtile_idx)
            curr_h_subtile_size = cfg.h_tile.get_local_subtile_bound(h_block_idx, h_subtile_idx)
            if (
                curr_h_subtile_size <= 0
            ):  # pragma: no branch - dead arc: loop bound is get_actual_subtile_num (exact ceil), so every subtile has size >= 1
                break

            res_psum = nl.ndarray(
                (curr_s_subtile_size, curr_h_subtile_size),
                dtype=nl.float32,
                buffer=nl.psum,
            )

            # Accumulate matmul across all heads
            for head_idx in range(cfg.n_size):
                attention_slice = attention_sb[head_idx][
                    : cfg.d_size,
                    s_subtile_start : s_subtile_start + curr_s_subtile_size,
                ]
                weight_slice = w_sbuf[head_idx][
                    : cfg.d_size,
                    h_subtile_start : h_subtile_start + curr_h_subtile_size,
                ]
                nisa.nc_matmul(
                    res_psum[:curr_s_subtile_size, :curr_h_subtile_size],
                    attention_slice,
                    weight_slice,
                )

            # Add bias or copy result
            h_indices = h_subtile_idx * cfg.h_tile.subtile_dim_info.tile_size
            if bias_sbuf != None:
                nisa.tensor_tensor(
                    result_sb[s_subtile_idx][:curr_s_subtile_size, nl.ds(h_indices, curr_h_subtile_size)],
                    res_psum[:curr_s_subtile_size, :curr_h_subtile_size],
                    bias_sbuf[:curr_s_subtile_size, nl.ds(h_indices, curr_h_subtile_size)],
                    nl.add,
                )
            else:
                nisa.tensor_copy(
                    result_sb[s_subtile_idx][:curr_s_subtile_size, nl.ds(h_indices, curr_h_subtile_size)],
                    res_psum[:curr_s_subtile_size, :curr_h_subtile_size],
                    engine=nisa.scalar_engine if s_subtile_idx % 2 == 0 else nisa.vector_engine,
                )

    return result_sb


def _write_results_to_output(
    result_sb: List[nl.NkiTensor],
    output_view: nl.NkiTensor,
    s_start: int,
    s_block_idx: int,
    curr_h_block_size: int,
    cfg: TilingConfig,
) -> None:
    """
    Write result tensors to output HBM.

    Args:
        result_sb (List[nl.NkiTensor]): Result tensors in SBUF.
        output_view (NkiTensor): View of output tensor.
        s_start (int): Start offset in S dimension.
        s_block_idx (int): Current S block index.
        curr_h_block_size (int): Current H block size.
        cfg (TilingConfig): Tiling configuration.
    """
    for s_subtile_idx in range(cfg.s_tile.subtile_dim_info.tile_count):
        curr_s_subtile_size = cfg.s_tile.get_local_subtile_bound(s_block_idx, s_subtile_idx)
        if curr_s_subtile_size <= 0:
            break
        s_offset = s_start + s_subtile_idx * P_MAX

        out_subtile_view = output_view.slice(dim=0, start=s_offset, end=s_offset + curr_s_subtile_size)
        nisa.dma_copy(out_subtile_view, result_sb[s_subtile_idx][:curr_s_subtile_size, :curr_h_block_size])
