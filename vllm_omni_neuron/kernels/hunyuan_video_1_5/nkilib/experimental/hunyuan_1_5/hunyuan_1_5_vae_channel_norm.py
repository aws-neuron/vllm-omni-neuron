# SPDX-License-Identifier: Apache-2.0
"""Channel-axis RMS norm with per-channel gain, then SiLU, for the HunyuanVideo-1.5 VAE decoder.

Computes ``silu(HunyuanVideo15RMS_norm(x))`` (``x / ||x||_C * sqrt(C) * gamma``, the norm taken over
channels) on a ``[1, C, T, H, W]`` activation viewed as ``[C, T*H*W]``.
"""

import nki
import nki.isa as nisa
import nki.language as nl

from ...core.utils.kernel_assert import kernel_assert
from ...core.utils.kernel_helpers import get_verified_program_sharding_info

# Columns of fp32 in one 2 KiB PSUM bank: the free size of one matmul output.
_PSUM_BANK_WIDTH = 512
# Matmuls (PSUM banks) per DMA chunk.
_BANKS_PER_CHUNK = 4
# Added to the mean square before rsqrt. It keeps the rsqrt input inside ScalarE's valid range
# [2^-87, 2^97], which excludes 0, so an all-zero column gives 0 (upstream clamps the norm itself at
# 1e-12 instead); negligible for any non-degenerate column.
_MEAN_SQUARE_EPSILON = 1e-24


@nki.jit
def channel_rms_norm_silu(x: nl.NkiTensor, gamma: nl.NkiTensor) -> nl.NkiTensor:
    """Return ``silu(x / ||x|| * sqrt(C) * gamma)``, with ``||x||`` over each column's channels.

    Args:
        x: ``[C, N]`` activation in HBM; ``C`` at most 128 or a multiple of 128.
        gamma: ``[C, 1]`` per-channel gain.

    Returns:
        ``[C, N]`` in ``x``'s dtype.
    """
    # Channels lie on the partition axis; work is split along N across the LNC programs.
    C, N = x.shape
    P = nl.tile_size.pmax
    kernel_assert(C <= P or C % P == 0, f"C={C} must be at most {P} or a multiple of {P}")
    kernel_assert(tuple(gamma.shape) == (C, 1), f"gamma must be [{C}, 1], got {tuple(gamma.shape)}")
    partitions = min(C, P)
    channel_tiles = (C + P - 1) // P
    out = nl.ndarray((C, N), dtype=x.dtype, buffer=nl.shared_hbm)
    _, num_programs, program_id = get_verified_program_sharding_info(
        "channel_rms_norm_silu", (0, 1)
    )

    ones = nl.ndarray((partitions, partitions), dtype=nl.float32, buffer=nl.sbuf, name="ones")
    nisa.memset(dst=ones, value=1.0)
    eps_bias = nl.ndarray((partitions, 1), dtype=nl.float32, buffer=nl.sbuf, name="eps_bias")
    nisa.memset(dst=eps_bias, value=_MEAN_SQUARE_EPSILON)
    gains = []
    for channel_tile in range(channel_tiles):
        gain_in = nl.ndarray(
            (partitions, 1), dtype=gamma.dtype, buffer=nl.sbuf, name=f"gain_in{channel_tile}"
        )
        nisa.dma_copy(
            dst=gain_in, src=gamma[channel_tile * partitions : (channel_tile + 1) * partitions, :]
        )
        gain_fp32 = nl.ndarray(
            (partitions, 1), dtype=nl.float32, buffer=nl.sbuf, name=f"gain_fp32_{channel_tile}"
        )
        nisa.tensor_copy(dst=gain_fp32, src=gain_in)
        gains.append(gain_fp32)

    # Per partition, a chunk holds x and its fp32 square for every channel tile, plus one fp32
    # inverse-RMS row; fewer banks per chunk keep that bounded as C grows.
    banks = min(_BANKS_PER_CHUNK, max(1, 2 * _BANKS_PER_CHUNK // channel_tiles))
    chunk_width = _PSUM_BANK_WIDTH * banks
    num_chunks = (N + chunk_width - 1) // chunk_width
    chunks_per_program = (num_chunks + num_programs - 1) // num_programs
    first = program_id * chunks_per_program
    stop = min(num_chunks, first + chunks_per_program)
    for chunk_index in range(first, stop):
        start = chunk_index * chunk_width
        width = min(chunk_width, N - start)
        # 1. Square each channel tile in fp32 (VectorE).
        x_tiles = []
        squares = []
        for channel_tile in range(channel_tiles):
            x_tile = nl.ndarray(
                (partitions, chunk_width),
                dtype=x.dtype,
                buffer=nl.sbuf,
                name=f"x{chunk_index}_{channel_tile}",
            )
            nisa.dma_copy(
                dst=x_tile[:, :width],
                src=x[
                    channel_tile * partitions : (channel_tile + 1) * partitions,
                    start : start + width,
                ],
            )
            square = nl.ndarray(
                (partitions, chunk_width),
                dtype=nl.float32,
                buffer=nl.sbuf,
                name=f"sq{chunk_index}_{channel_tile}",
            )
            nisa.tensor_tensor(
                dst=square[:, :width],
                data1=x_tile[:, :width],
                data2=x_tile[:, :width],
                op=nl.multiply,
            )
            x_tiles.append(x_tile)
            squares.append(square)
        # 2. Sum the squares over channels on the PE: ones[C, C]^T @ square also broadcasts the sum
        # to every partition, and accumulating over channel tiles extends it past 128 channels.
        inverse_rms = nl.ndarray(
            (partitions, chunk_width), dtype=nl.float32, buffer=nl.sbuf, name=f"inv{chunk_index}"
        )
        for bank in range((width + _PSUM_BANK_WIDTH - 1) // _PSUM_BANK_WIDTH):
            bank_start = bank * _PSUM_BANK_WIDTH
            bank_width = min(_PSUM_BANK_WIDTH, width - bank_start)
            sum_of_squares = nl.ndarray(
                (partitions, _PSUM_BANK_WIDTH),
                dtype=nl.float32,
                buffer=nl.psum,
                name=f"acc{chunk_index}_{bank}",
            )
            for channel_tile in range(channel_tiles):
                nisa.nc_matmul(
                    dst=sum_of_squares[:, :bank_width],
                    stationary=ones,
                    moving=squares[channel_tile][:, bank_start : bank_start + bank_width],
                    is_stationary_onezero=True,
                    accumulate=(channel_tile > 0),
                )
            # rsqrt(sum / C + eps) = sqrt(C) / ||x||: the norm and the sqrt(C) gain in one eviction.
            nisa.activation(
                dst=inverse_rms[:, bank_start : bank_start + bank_width],
                op=nl.rsqrt,
                data=sum_of_squares[:, :bank_width],
                bias=eps_bias,
                scale=1.0 / C,
            )
        # 3. Normalise in fp32 into the spent square buffer (VectorE), then apply the gain as the
        # activation's scale and SiLU back into the x tile (ScalarE), so the result rounds to x's
        # dtype only once.
        for channel_tile in range(channel_tiles):
            normalized = squares[channel_tile]
            nisa.tensor_tensor(
                dst=normalized[:, :width],
                data1=x_tiles[channel_tile][:, :width],
                data2=inverse_rms[:, :width],
                op=nl.multiply,
            )
            nisa.activation(
                dst=x_tiles[channel_tile][:, :width],
                op=nl.silu,
                data=normalized[:, :width],
                scale=gains[channel_tile],
            )
            nisa.dma_copy(
                dst=out[
                    channel_tile * partitions : (channel_tile + 1) * partitions,
                    start : start + width,
                ],
                src=x_tiles[channel_tile][:, :width],
            )
    return out
