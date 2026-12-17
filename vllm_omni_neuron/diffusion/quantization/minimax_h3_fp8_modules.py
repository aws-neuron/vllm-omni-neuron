# SPDX-License-Identifier: Apache-2.0
"""MiniMax-H3 DiT leaves for vLLM-Omni's online FP8 (``quantization="fp8"``) on Trn3.

The weights load from the BF16 checkpoint and quantize as they load: FP8 with one FP32 scale per
output column, packed [K / 4, N, 4] with lane j of row p holding K = 4 p + j. Under SP the BF16
leaves' FGCC branches run these weights on the MXFP8 kernels, which quantize the activations in
MX blocks of 32; elsewhere the projections run QKV CTE's ROW_MX path, the activations quantized
per row. Norms, RoPE, attention and the biases stay BF16.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    get_weight_loader,
    set_weight_loader,
)

from vllm_omni_neuron.diffusion.models.minimax_h3.minimax_h3_transformer import (
    MiniMaxH3AdaLayerNormModulation,
    MiniMaxH3Attention,
    MiniMaxH3SwiGLU,
    _load_qkv_kernel,
)

FP8_DTYPE = torch.float8_e4m3fn
_FP8_MAX = torch.finfo(FP8_DTYPE).max
# Contraction values per 32-bit MX word.
_X4 = 4
# The QKV kernel's head width; its projections pad their output columns to it.
_HEAD_DIM = 128
# Its LNC 2 row split needs whole four-row groups.
_ROW_ALIGNMENT = 4


def quantize_columns(weight: torch.Tensor, columns: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``weight`` [K, N] as ``([K / 4, columns, 4]`` FP8, ``[1, columns]`` FP32 dequant scales),
    one scale per output column; columns past N are zero."""
    contraction, width = weight.shape
    w = F.pad(weight.float(), (0, columns - width))
    scale = (w.abs().amax(dim=0) / _FP8_MAX).clamp(min=torch.finfo(torch.float32).tiny)
    codes = (w / scale).clamp(-_FP8_MAX, _FP8_MAX).to(FP8_DTYPE)
    # Through bytes: CPU torch builds lack an FP8 transpose.
    packed = codes.view(torch.uint8).reshape(contraction // _X4, _X4, columns).transpose(1, 2)
    return packed.contiguous().view(FP8_DTYPE), scale.reshape(1, columns)


def _convert(module: nn.Module, name: str, transposed: bool = False) -> None:
    """Replace ``module``'s BF16 weight ``name`` ([K, N], or [N, K] when ``transposed``) with its
    FP8 form and a ``<name minus weight>scale``, both quantized from what the BF16 weight's loader
    loads. Registered last, so a module's bias stays the first parameter, whose dtype callers that
    cast to a module's parameter dtype read."""
    bf16 = module._parameters.pop(name)
    base = get_weight_loader(bf16)
    width, contraction = bf16.shape if transposed else bf16.shape[::-1]
    columns = math.ceil(width / _HEAD_DIM) * _HEAD_DIM

    def load(slices, rank):
        weight = base.load(slices, rank)
        return quantize_columns(weight.t() if transposed else weight, columns)

    weight = nn.Parameter(
        torch.empty(contraction // _X4, columns, _X4, dtype=FP8_DTYPE), requires_grad=False
    )
    set_weight_loader(weight, SafetensorsWeightLoader(transform=lambda s, r: load(s, r)[0]))
    scale = nn.Parameter(torch.empty(1, columns, dtype=torch.float32), requires_grad=False)
    set_weight_loader(scale, SafetensorsWeightLoader(transform=lambda s, r: load(s, r)[1]))
    module.register_parameter(name, weight)
    scale_name = name.removesuffix("weight") + "scale"
    # The BF16 leaves hold None there.
    module.__dict__.pop(scale_name, None)
    module.register_parameter(scale_name, scale)


def row_mx_linear(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """``x @ W`` for BF16 ``x`` [..., K] and a converted ``W``: ``x``'s rows quantized per row, the
    matmul on QKV CTE's ROW_MX path. Returns [..., columns] BF16."""
    from vllm_omni_neuron.diffusion.quantization.row_mx_kernels import (
        row_mx_qkv_proj,
        row_quantize_packed,
    )
    from vllm_omni_neuron.kernels.minimax_h3.nkilib.core.qkv.qkv import SEQLEN_THRESHOLD_FOR_QKV_CTE

    columns = weight.shape[1]
    lead = x.shape[:-1]
    x = x.reshape(1, -1, x.shape[-1])
    rows = x.shape[1]
    # Shorter inputs would route to QKV TKG, which is not vendored.
    padded = max(rows, SEQLEN_THRESHOLD_FOR_QKV_CTE + 1)
    padded = math.ceil(padded / _ROW_ALIGNMENT) * _ROW_ALIGNMENT
    if padded != rows:
        x = F.pad(x, (0, 0, 0, padded - rows))
    out = row_mx_qkv_proj(
        row_quantize_packed(x),
        weight,
        scale,
        x.new_zeros(1, columns),
        num_heads=columns // _HEAD_DIM,
        head_dim=_HEAD_DIM,
        num_kv_heads=0,
        load_kernel=_load_qkv_kernel,
    )
    return out[:, :rows].reshape(*lead, columns)


class MiniMaxH3AttentionFP8(MiniMaxH3Attention):
    """``MiniMaxH3Attention`` with FP8 Q/K/V and output projections."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # NF's QKV kernel is BF16; without it the SP gate can take the MXFP8 FGCC kernel.
        self._use_nf_qkv_proj = False
        _convert(self, "qkv_proj_weight")
        _convert(self, "o_proj_weight")

    def _qkv(self, hidden_states):
        return row_mx_linear(hidden_states, self.qkv_proj_weight, self.qkv_proj_scale)

    def _o_proj(self, attn):
        # d-major [B, N, D, S] -> token-major [B, S, N * D].
        return row_mx_linear(attn.flatten(1, 2).mT, self.o_proj_weight, self.o_proj_scale)


class MiniMaxH3SwiGLUFP8(MiniMaxH3SwiGLU):
    """``MiniMaxH3SwiGLU`` with FP8 gate, up and down projections."""

    def __init__(self, dim: int, ffn_dim: int):
        super().__init__(dim, ffn_dim)
        for name in ("gate_proj_weight", "up_proj_weight", "down_proj_weight"):
            _convert(self, name)

    def _mlp(self, x):
        gate = row_mx_linear(x, self.gate_proj_weight, self.gate_proj_scale)
        up = row_mx_linear(x, self.up_proj_weight, self.up_proj_scale)
        return row_mx_linear(F.silu(gate) * up, self.down_proj_weight, self.down_proj_scale)


class MiniMaxH3AdaLayerNormModulationFP8(MiniMaxH3AdaLayerNormModulation):
    """``MiniMaxH3AdaLayerNormModulation`` with an FP8 projection."""

    def __init__(self, time_embed_dim: int, hidden_size: int):
        super().__init__(time_embed_dim, hidden_size)
        _convert(self, "weight")

    def local(self, temb: torch.Tensor) -> torch.Tensor:
        out = row_mx_linear(F.silu(temb).to(self.bias.dtype), self.weight, self.scale)
        return out[..., : self.bias.shape[0]] + self.bias


class MiniMaxH3LinearFP8(nn.Linear):
    """``nn.Linear`` with an FP8 weight (``context_embedder``, ``norm_out.linear``)."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__(in_features, out_features)
        _convert(self, "weight", transposed=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return row_mx_linear(x, self.weight, self.scale)[..., : self.out_features] + self.bias
