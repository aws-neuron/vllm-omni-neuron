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

"""Tensor I/O operations for output projection CTE kernel including weights, biases, and gates.

This copy has only the loaders of the float path with the BSNd attention layout. The LTX-2
output projection does not use the other loaders. See
vllm_omni_neuron/kernels/ltx2/nkilib_ltx2/__init__.py.
"""

from typing import List

import nki.isa as nisa
import nki.language as nl

from .output_projection_cte_parameters import TilingConfig


def load_bias(
    bias_view: nl.NkiTensor,
    cfg: TilingConfig,
) -> nl.NkiTensor:
    """
    Load bias into SBUF and broadcast to [P_MAX, h_block_size].

    Uses broadcast on the HBM tensor and loads directly into the
    broadcasted array for better DMA utilization.

    Args:
        bias_view (NkiTensor): View of bias tensor [1, curr_h_block_size] for current h_block.
        cfg (TilingConfig): Tiling configuration.

    Returns:
        nl.NkiTensor: [P_MAX, h_block_size], Broadcasted bias tensor in SBUF.

    Notes:
        - If curr_h_block_size < h_block_size, tensor contains garbage at end.
        - DMA operations only use valid elements.
    """
    P_MAX = nl.tile_size.pmax
    curr_h_block_size = bias_view.shape[1]

    # Broadcast bias_view from [1, curr_h_block_size] to [P_MAX, curr_h_block_size]
    broadcasted_bias_view = bias_view.broadcast(dim=0, size=P_MAX)

    bias_sb = nl.ndarray(
        (P_MAX, cfg.h_tile.tile_size),
        dtype=bias_view.dtype,
        buffer=nl.sbuf,
    )
    nisa.dma_copy(dst=bias_sb[:P_MAX, :curr_h_block_size], src=broadcasted_bias_view)

    return bias_sb


def load_out_gate(
    out_gate_view: nl.NkiTensor,
    cfg: TilingConfig,
    partition_size: int,
) -> nl.ndarray:
    """
    Load an output gate into SBUF and broadcast to [partition_size, h_block_size].

    The gate multiplies the projection OUTPUT (H axis). Broadcasting it across the
    partition axis lets a single tensor_tensor multiply scale a [*, h_block] tile along
    its free (H) axis -- no transpose. Used to scale both the weight tile (partition
    axis = d_size) and the bias tile (partition axis = P_MAX). Applied once per h_block,
    so the cost amortizes across every batch/S tile that reuses the weight.

    Args:
        out_gate_view (nl.NkiTensor): View of gate tensor [1, curr_h_block_size] for current h_block.
        cfg (TilingConfig): Tiling configuration.
        partition_size (int): Number of partitions to broadcast across (d_size for the
            weight tile, P_MAX for the bias tile).

    Returns:
        nl.ndarray: [partition_size, h_tile.tile_size], Broadcasted gate tensor in SBUF.

    Notes:
        - If curr_h_block_size < h_block_size, tensor contains garbage at end.
    """
    curr_h_block_size = out_gate_view.shape[1]

    # Broadcast gate from [1, curr_h_block_size] to [partition_size, curr_h_block_size]
    broadcasted_gate_view = out_gate_view.broadcast(dim=0, size=partition_size)

    gate_sb = nl.ndarray(
        (partition_size, cfg.h_tile.tile_size),
        dtype=out_gate_view.dtype,
        buffer=nl.sbuf,
    )
    nisa.dma_copy(dst=gate_sb[:partition_size, :curr_h_block_size], src=broadcasted_gate_view)

    return gate_sb


def load_input_tensor_float_transposed(
    attention_view: nl.NkiTensor,
    cfg: TilingConfig,
    target_dtype=None,
) -> List[nl.NkiTensor]:
    """
    Load attention for the float path from the untransposed [S, N, D] layout, producing
    D-on-partition SBUF tiles [d_size, s] for each packed head.

    N and D are adjacent here, so the view flattens to [S, N*D] and each packed head is one
    contiguous [S, d_size] column band, loaded by a single transpose.

    Args:
        attention_view (NkiTensor): View of attention for current batch/s_block
            [curr_s_tile_size, n_size, d_size].
        cfg (TilingConfig): Tiling configuration.
        target_dtype: Target dtype for tensor. If None, uses attention_view.dtype.

    Returns:
        List[nl.NkiTensor]: [n_size][d_size, s_block_size], Attention tensors in SBUF.
    """
    curr_s_tile_size = attention_view.shape[0]
    dtype = target_dtype if target_dtype != None else attention_view.dtype
    attention_sb = []

    # [S, N, D] -> [S, N*D]: heads become contiguous column bands of width d_size.
    flat_view = attention_view.reshape((curr_s_tile_size, cfg.n_size * cfg.d_size))

    for head_idx in range(cfg.n_size):
        attention_tensor = nl.ndarray(
            (cfg.d_size, cfg.s_tile.tile_size),
            dtype=dtype,
            buffer=nl.sbuf,
        )
        d_start = head_idx * cfg.d_size
        head_view = flat_view.slice(dim=1, start=d_start, end=d_start + cfg.d_size)
        # One transpose covers the whole S tile: the <=128 limit is on src's minor axis (D),
        # and S lands on dst's free axis, which is unconstrained.
        nisa.dma_transpose(dst=attention_tensor[: cfg.d_size, :curr_s_tile_size], src=head_view)
        attention_sb.append(attention_tensor)

    return attention_sb


def load_float_weights(
    weight_view: nl.NkiTensor,
    cfg: TilingConfig,
    weight_dtype=nl.bfloat16,
) -> List[nl.NkiTensor]:
    """
    Load weights into SBUF for float (non-quantized) projection.

    Args:
        weight_view (NkiTensor): View of weight tensor [N, D, curr_h_block_size] for current h_block.
        cfg (TilingConfig): Tiling configuration.
        weight_dtype: Data type for weight tensor.

    Returns:
        List[nl.NkiTensor]: [n_size][d_size, h_block_size], Weight tensors in SBUF.

    Notes:
        - If curr_h_block_size < h_block_size, tensors contain garbage at end.
        - DMA operations only use valid elements.
    """
    curr_h_block_size = weight_view.shape[2]
    w_sbuf = []

    for head_idx in range(cfg.n_size):
        w_tensor = nl.ndarray(
            (cfg.d_size, cfg.h_tile.tile_size),
            dtype=weight_dtype,
            buffer=nl.sbuf,
        )
        head_weight_view = weight_view.select(dim=0, index=head_idx)
        nisa.dma_copy(w_tensor[:, :curr_h_block_size], head_weight_view)
        w_sbuf.append(w_tensor)

    return w_sbuf
