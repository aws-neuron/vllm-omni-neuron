# SPDX-License-Identifier: Apache-2.0
"""Static query tiling and window-mask tables of the FLUX.3 Action VAE neighborhood-attention kernel (no NKI
import, so the host side and CPU tests can build them)."""

import torch

HEAD_DIM = 64
KERNEL = 5
MASK = -32768.0


def na_supported(height: int, width: int, tile_cols: int) -> bool:
    """Whether :func:`na_plan` tiles a ``height x width`` grid: whole ``tile_cols``-wide column tiles and a
    full window on each axis."""
    return width % tile_cols == 0 and min(height, width) >= KERNEL


def na_plan(height: int, width: int, tile_rows: int, tile_cols: int):
    """Row tiles ``(r0, rows, kr0, key_rows)``, column tiles ``(c0, kc0)`` and the key-block width of an
    ``height x width`` grid; the key block of a tile covers every window of its queries."""
    if not na_supported(height, width, tile_cols):
        raise ValueError(f"grid {height}x{width} does not take {tile_cols}-wide tiles")
    key_cols = min(tile_cols + KERNEL - 1, width)
    row_tiles = []
    for r0 in range(0, height, tile_rows):
        rows = min(tile_rows, height - r0)
        key_rows = min(rows + KERNEL - 1, height)
        row_tiles.append((r0, rows, min(max(r0 - KERNEL // 2, 0), height - key_rows), key_rows))
    col_tiles = [
        (c0, min(max(c0 - KERNEL // 2, 0), width - key_cols)) for c0 in range(0, width, tile_cols)
    ]
    return row_tiles, col_tiles, key_cols


def _window_ok(n: int, q0: int, nq: int, k0: int, nk: int) -> torch.Tensor:
    """``[nq, nk]`` bool: key ``k0 + j`` lies in the clamped window of query ``q0 + i`` on an axis of ``n``."""
    start = (torch.arange(q0, q0 + nq) - KERNEL // 2).clamp(0, n - KERNEL)[:, None]
    key = torch.arange(k0, k0 + nk)[None, :]
    if bool(((start < k0) | (start + KERNEL > k0 + nk)).any()):
        raise ValueError(f"key block {k0}+{nk} misses a window of queries {q0}+{nq}")
    return (key >= start) & (key < start + KERNEL)


def na_masks(height: int, width: int, tile_rows: int, tile_cols: int, dtype=torch.bfloat16):
    """``(mask_a [rows + cols, classes, key_rows_max * key_cols], mask_b [rows + cols, rows * cols], tile_class)``.

    ``mask_b`` row ``i < rows`` is 1 for the queries of tile row ``i``, row ``rows + j`` for tile column ``j``.
    ``mask_a`` row ``i`` is ``MASK`` for the keys outside tile row ``i``'s row window, row ``rows + j`` for the
    keys outside column ``j``'s column window, so ``mask_aᵀ·mask_b`` is 0 inside a query's window and at most
    ``MASK`` outside. ``tile_class[ti][tj]`` indexes the class axis for row tile ``ti`` and column tile ``tj``.
    """
    row_tiles, col_tiles, key_cols = na_plan(height, width, tile_rows, tile_cols)
    e_rows = tile_rows + tile_cols
    kb_max = max(kr for *_, kr in row_tiles) * key_cols
    classes: dict = {}
    tables = []
    tile_class = []
    for r0, rows, kr0, key_rows in row_tiles:
        row_ok = _window_ok(height, r0, rows, kr0, key_rows)
        per_row = []
        for c0, kc0 in col_tiles:
            col_ok = _window_ok(width, c0, tile_cols, kc0, key_cols)
            key = (rows, key_rows, row_ok.numpy().tobytes(), col_ok.numpy().tobytes())
            if key not in classes:
                a = torch.zeros(e_rows, key_rows, key_cols)
                a[:rows] = torch.where(row_ok, 0.0, MASK)[:, :, None]
                a[tile_rows:] = torch.where(col_ok, 0.0, MASK)[:, None, :]
                table = torch.zeros(e_rows, kb_max)
                table[:, : key_rows * key_cols] = a.reshape(e_rows, -1)
                classes[key] = len(tables)
                tables.append(table)
            per_row.append(classes[key])
        tile_class.append(tuple(per_row))
    q = torch.arange(tile_rows * tile_cols)
    mask_b = torch.cat(
        [
            (q[None, :] // tile_cols == torch.arange(tile_rows)[:, None]),
            (q[None, :] % tile_cols == torch.arange(tile_cols)[:, None]),
        ]
    )
    mask_a = torch.stack(tables, dim=1)
    return mask_a.to(dtype), mask_b.to(dtype), tuple(tile_class)
