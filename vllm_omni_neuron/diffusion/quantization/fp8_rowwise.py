# SPDX-License-Identifier: Apache-2.0
"""Row-wise FP8 checkpoint weights, as the FLUX.3 Action FP8r packages store them: an e4m3fn ``[out, in]``
``<key>`` with one fp32 scale per output row in ``<key>_scale``, read as ``weight.float() * scale[:, None]``.

A checkpoint's OCP e4m3fn reaches 448. Trainium2's e4m3 reaches 240 and has the same bit patterns below 240, so
:func:`to_trn2_e4m3` halves each row that holds a larger value and doubles that row's scale."""

from __future__ import annotations

import torch

from vllm_omni_neuron.diffusion.quantization.comfy_fp8_checkpoint import (
    FP8_DTYPE_STR,
    read_safetensors_header,
)

SCALE_SUFFIX = "_scale"
TRN2_E4M3_MAX = 240.0
UNQUANTIZED_DTYPES = ("BF16", "F16", "F32")


def scaled_weight_keys(path: str) -> set[str]:
    """Keys of the FP8 weights in the ``.safetensors`` file at ``path``; empty for an unquantized checkpoint.

    Raises:
        ValueError: a tensor has a dtype other than BF16, F16, F32 or F8_E4M3, or an FP8 weight has no fp32
            ``<key>_scale`` with one value per row.
    """
    header = read_safetensors_header(path)
    other = sorted(
        k for k, v in header.items() if v["dtype"] not in (FP8_DTYPE_STR, *UNQUANTIZED_DTYPES)
    )
    if other:
        raise ValueError(
            f"{path}: unsupported tensor dtypes, e.g. {other[0]} ({header[other[0]]['dtype']})"
        )
    keys = {k for k, v in header.items() if v["dtype"] == FP8_DTYPE_STR}
    for key in sorted(keys):
        scale = header.get(f"{key}{SCALE_SUFFIX}")
        rows = header[key]["shape"][:1]
        if (
            scale is None
            or scale["dtype"] != "F32"
            or scale["shape"] != rows
            or len(header[key]["shape"]) != 2
        ):
            raise ValueError(
                f"{path}: FP8 weight {key} has no fp32 row scale {key}{SCALE_SUFFIX} of shape {rows}"
            )
    return keys


def dequantize_rows(weight: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype = torch.bfloat16):
    """``weight.float() * scale[:, None]`` in ``dtype`` for FP8 rows ``weight`` and their scales."""
    return (weight.float() * scale.float()[:, None]).to(dtype)


class RowScaledSlice:
    """A safetensors slice of an FP8 ``[out, in]`` weight that reads as :func:`dequantize_rows` in ``dtype``;
    an index takes a row slice and optionally a column slice, as the bf16 weight loaders index."""

    def __init__(self, weight, scale, dtype: torch.dtype = torch.bfloat16):
        self.weight = weight
        self.scale = scale
        self.dtype = dtype

    def get_shape(self):
        return self.weight.get_shape()

    def __getitem__(self, key):
        rows = key[0] if isinstance(key, tuple) else key
        if not isinstance(rows, slice):
            raise TypeError(f"RowScaledSlice takes a row slice, not {rows!r}")
        return dequantize_rows(self.weight[key], self.scale[rows], self.dtype)


def to_trn2_e4m3(weight: torch.Tensor, scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """FP8 rows ``weight`` ``[out, in]`` and their ``[out]`` scales -> the Trainium2 e4m3 bytes (uint8) and the
    fp32 scales of the same values: a row whose largest magnitude is above 240 is halved and its scale doubled.
    Halving is exact for magnitudes of at least 2^-5; a smaller one rounds to the nearest e4m3."""
    values = weight.float()
    over = values.abs().amax(dim=1) > TRN2_E4M3_MAX
    values = torch.where(over[:, None], values * 0.5, values)
    scale = scale.float()
    return values.to(torch.float8_e4m3fn).view(torch.uint8), torch.where(over, scale * 2, scale)
