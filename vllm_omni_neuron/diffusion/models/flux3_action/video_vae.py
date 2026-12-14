# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Black Forest Labs. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""FLUX.3 Action video VAE encoder: single-frame port of flux-action ``EncoderSwin3D`` +
``ViTNorm.encode`` with exact tiled neighborhood attention, compiled as one Neuron graph."""

import os

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

from vllm_omni_neuron.diffusion.models.flux3_action import processing
from vllm_omni_neuron.diffusion.models.flux3_action.processing import CANVAS_HW
from vllm_omni_neuron.kernels.kernel_choice import record_kernel_choice

Z_DIM = 96
EMBED_DIM = 256
DEPTHS = (1, 4, 8, 8)
TEMPORAL = (False, False, True, True)
PATCH = 4
HEAD_DIM = 64
KERNEL = 5
ROPE_BASE = 256.0
NORM_EPS = 1e-5
INV_FREQ_KEY = "model.encoder.features.0.0.attn.rope.inv_freq"
NA_TILES = {(136, 184): (2, 46), (68, 92): (4, 23), (34, 46): (2, 46), (17, 23): (17, 23)}
SPLIT_STAGES = 2
VAE_ENCODER_COMPILER_ARGS = (
    "--model-type=unet-inference",
    "--auto-cast=none",
    "--internal-max-instruction-limit=15000000",
    "-O1",
    "--hbm-scratchpad-page-size=2048",
    "--internal-hlo2tensorizer-options=--hierarchy-splitter=false --layers-per-module=0",
)


def split_rows(height: int) -> int:
    """Canvas rows each of two chips encodes through the first ``SPLIT_STAGES`` stages: half the
    canvas plus the window halo, rounded up to 32; ``height`` when that saves nothing."""
    halo = sum(DEPTHS[s] * (KERNEL // 2) * (PATCH << s) for s in range(SPLIT_STAGES))
    return min(-(-(height // 2 + halo) // 32) * 32, height)


def _block_starts(n: int, tile: int, kernel: int) -> tuple[list[int], int]:
    """First index of the key block of every query tile on one axis, and the block length."""
    span = min(tile + kernel - 1, n)
    return [min(max(t * tile - kernel // 2, 0), n - span) for t in range(n // tile)], span


def neighborhood_bias(height: int, width: int, tile: tuple[int, int], kernel: int = KERNEL):
    """Additive fp32 mask ``[H/th, W/tw, th*tw, bh*bw]``: 0 where a key is in the query's window."""

    def axis(n: int, t: int) -> torch.Tensor:
        starts, span = _block_starts(n, t, kernel)
        query = torch.arange(n).reshape(n // t, t, 1)
        key = (torch.tensor(starts)[:, None] + torch.arange(span))[:, None, :]
        lo = (query - kernel // 2).clamp(0, n - kernel)
        return (key >= lo) & (key < lo + kernel)

    rows, cols = axis(height, tile[0]), axis(width, tile[1])
    allowed = rows[:, None, :, None, :, None] & cols[None, :, None, :, None, :]
    allowed = allowed.reshape(rows.shape[0], cols.shape[0], tile[0] * tile[1], -1)
    return torch.zeros(allowed.shape, dtype=torch.float32).masked_fill(
        ~allowed, torch.finfo(torch.float32).min
    )


def _key_blocks(x: torch.Tensor, tile: tuple[int, int], kernel: int) -> torch.Tensor:
    """``[B, H, W, N, D]`` -> ``[B, H/th, W/tw, N, bh*bw, D]``: the keys around every query tile."""
    b, h, w, n, d = x.shape
    rows, bh = _block_starts(h, tile[0], kernel)
    cols, bw = _block_starts(w, tile[1], kernel)
    x = torch.stack([x[:, r : r + bh] for r in rows], dim=1)
    x = torch.stack([x[:, :, :, c : c + bw] for c in cols], dim=2)
    return x.permute(0, 1, 2, 5, 3, 4, 6).reshape(b, len(rows), len(cols), n, bh * bw, d)


def neighborhood_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    tile: tuple[int, int],
    bias: torch.Tensor,
    kernel: int = KERNEL,
) -> torch.Tensor:
    """NATTEN ``na2d`` (stride 1, no dilation) over ``[B, H, W, N, D]`` -> ``[B, H, W, N*D]``; ``q`` and ``k``
    must be RMS-normalized without affine, which bounds every scaled logit by sqrt(head_dim) = 8, so exp needs no row max.

    Args:
        q: Queries; ``k``, ``v`` have the same shape. ``tile`` must divide ``(H, W)``.
        bias: ``neighborhood_bias(H, W, tile, kernel)`` on the device of ``q``.
    """
    b, h, w, n, d = q.shape
    th, tw = tile
    qt = (q * d**-0.5).reshape(b, h // th, th, w // tw, tw, n, d).permute(0, 1, 3, 5, 2, 4, 6)
    qt = qt.reshape(b, h // th, w // tw, n, th * tw, d)
    keys = _key_blocks(k, tile, kernel).float().transpose(-1, -2)
    weights = torch.exp(torch.matmul(qt.float(), keys) + bias[:, :, None])
    out = torch.matmul(weights, _key_blocks(v, tile, kernel).float())
    out = out / weights.sum(dim=-1, keepdim=True)
    out = out.to(q.dtype).reshape(b, h // th, w // tw, n, th, tw, d)
    return out.permute(0, 1, 4, 2, 5, 3, 6).reshape(b, h, w, n * d)


def rope_tables(
    height: int, width: int, inv_freq: torch.Tensor, dtype: torch.dtype, row_offset: int = 0
):
    """Rotate-half ``(cos, sin)`` ``[H, W, 1, head_dim]`` of frame 0, as ``RotaryPositionEmbedding3D``, for
    grid rows ``row_offset ..``."""
    rows, cols = torch.meshgrid(
        torch.arange(row_offset, row_offset + height, dtype=torch.float32),
        torch.arange(width, dtype=torch.float32),
        indexing="ij",
    )
    zero = torch.zeros_like(rows)
    pos = torch.stack([zero, rows, cols, zero], dim=-1)
    freqs = (pos[..., None] * inv_freq.float()).reshape(height, width, 1, -1)
    freqs = torch.cat([freqs, freqs], dim=-1)
    return freqs.cos().to(dtype), freqs.sin().to(dtype)


def _rms_norm(x: torch.Tensor) -> torch.Tensor:
    """``nn.RMSNorm(head_dim, eps=1e-5, elementwise_affine=False)`` with fp32 statistics."""
    h = x.float()
    return (h * torch.rsqrt(h.square().mean(-1, keepdim=True) + NORM_EPS)).to(x.dtype)


def _rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate-half RoPE in the activation dtype."""
    x1, x2 = x.chunk(2, dim=-1)
    return x * cos + torch.cat([-x2, x1], dim=-1) * sin


class _LayerNorm(nn.LayerNorm):
    """LayerNorm with fp32 statistics and affine, cast back to the input dtype."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w, b = self.weight.float(), self.bias.float()
        return F.layer_norm(x.float(), self.normalized_shape, w, b, self.eps).to(x.dtype)


class _Grid(nn.Module):
    """RoPE tables and neighborhood mask of one ``(H, W)`` token grid (non-persistent buffers); a row band of a
    larger grid starting at ``row_offset`` takes that grid's ``tile`` when the tile rows divide the band."""

    def __init__(
        self,
        height: int,
        width: int,
        dtype: torch.dtype,
        tile: tuple[int, int] | None = None,
        row_offset: int = 0,
    ):
        super().__init__()
        self.height, self.width, self.dtype, self.row_offset = height, width, dtype, row_offset
        tile = tile or NA_TILES.get((height, width), (height, width))
        self.tile = (height, width) if height % tile[0] or row_offset % tile[0] else tile
        bias = neighborhood_bias(height, width, self.tile)
        self.register_buffer("bias", bias, persistent=False)
        empty = torch.empty(height, width, 1, HEAD_DIM, dtype=dtype)
        self.register_buffer("cos", empty, persistent=False)
        self.register_buffer("sin", empty.clone(), persistent=False)

    def set_rope(self, inv_freq: torch.Tensor) -> None:
        """Fill the RoPE tables from the checkpoint's ``inv_freq`` ``[4, head_dim / 8]``."""
        cos, sin = rope_tables(self.height, self.width, inv_freq, self.dtype, self.row_offset)
        self.cos.copy_(cos)
        self.sin.copy_(sin)


class _Attention(nn.Module):
    """``Natten3D`` on one frame: qkv, QK RMSNorm, 3-D RoPE, 2-D neighborhood attention, proj;
    under TP the qkv rows and proj columns of this rank's heads are local."""

    def __init__(self, dim: int, tp_size: int = 1, tp_group=None):
        super().__init__()
        self.tp_group = tp_group
        self.heads = dim // HEAD_DIM // tp_size
        self.qkv = nn.Linear(dim, 3 * dim // tp_size)
        self.proj = nn.Linear(dim // tp_size, dim)

    def forward(self, x: torch.Tensor, grid: _Grid) -> torch.Tensor:
        b, h, w, _ = x.shape
        q, k, v = self.qkv(x).reshape(b, h, w, 3, self.heads, HEAD_DIM).unbind(3)
        q = _rotate(_rms_norm(q), grid.cos, grid.sin)
        k = _rotate(_rms_norm(k), grid.cos, grid.sin)
        record_kernel_choice(
            "flux3_vae_neighborhood_attention",
            False,
            "masked window attention has no NKI kernel; XLA tiled key blocks",
            by_design=True,
        )
        out = neighborhood_attention(q, k, v, grid.tile, grid.bias)
        if self.tp_group is None:
            return self.proj(out)
        out = F.linear(out, self.proj.weight)
        dist.all_reduce(out, group=self.tp_group)
        return out + self.proj.bias


def glu_hidden(dim: int) -> int:
    """``GLU_MLP`` hidden width: ``8 * dim / 3`` rounded up to 64."""
    return 64 * ((int(dim * 8 / 3) + 63) // 64)


class _GLU(nn.Module):
    """``GLU_MLP``: SiLU-gated up projection; under TP the hidden channels are split over ranks."""

    def __init__(self, dim: int, tp_size: int = 1, tp_group=None):
        super().__init__()
        self.tp_group = tp_group
        hidden = glu_hidden(dim) // tp_size
        self.gate_up_proj = nn.Linear(dim, 2 * hidden, bias=False)
        self.down_proj = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
        out = self.down_proj(F.silu(gate) * up)
        if self.tp_group is not None:
            dist.all_reduce(out, group=self.tp_group)
        return out


class _SwinBlock(nn.Module):
    """Pre-norm neighborhood-attention block (``SwinTransformerBlock``) on ``[B, H, W, C]``."""

    def __init__(self, dim: int, tp_size: int = 1, tp_group=None):
        super().__init__()
        self.norm1 = _LayerNorm(dim, eps=NORM_EPS)
        self.attn = _Attention(dim, tp_size, tp_group)
        self.norm2 = _LayerNorm(dim, eps=NORM_EPS)
        self.mlp = _GLU(dim, tp_size, tp_group)

    def forward(self, x: torch.Tensor, grid: _Grid) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), grid)
        return x + self.mlp(self.norm2(x))


class _PatchMerging(nn.Module):
    """2x2 spatial merge to twice the channels (``PatchMerging``)."""

    def __init__(self, dim: int):
        super().__init__()
        self.norm = _LayerNorm(4 * dim, eps=NORM_EPS)
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, h, w, c = x.shape
        x = x.reshape(b, h // 2, 2, w // 2, 2, c).permute(0, 1, 3, 2, 4, 5)
        return self.reduction(self.norm(x.reshape(b, h // 2, w // 2, 4 * c)))


class _TemporalMerging(nn.Module):
    """``TemporalMerging`` of one frame: the frame is paired with itself and the skip mean is the frame."""

    def __init__(self, dim: int):
        super().__init__()
        self.norm = _LayerNorm(2 * dim, eps=NORM_EPS)
        self.reduction = nn.Linear(2 * dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.reduction(self.norm(torch.cat([x, x], dim=-1))) + x


class NeuronFlux3VideoVAEEncoder(nn.Module):
    """Encoder: ``[B, 3, H, W]`` canvas in [-1, 1] -> ``[B, 96, 1, H/32, W/32]`` latent;
    optionally TP over ``tp_group``, row-split over a two-rank ``split_group``."""

    def __init__(
        self,
        dtype: torch.dtype = torch.bfloat16,
        canvas_hw: tuple[int, int] = CANVAS_HW,
        tp_group=None,
        split_group=None,
    ):
        super().__init__()
        self.tp_group = tp_group
        self.tp_size = 1 if tp_group is None else dist.get_world_size(tp_group)
        self.tp_rank = 0 if tp_group is None else dist.get_rank(tp_group)
        if self.tp_size == 1:
            tp_group = self.tp_group = None
        if self.tp_size > EMBED_DIM // HEAD_DIM:
            raise ValueError(
                f"VAE TP {self.tp_size} exceeds the {EMBED_DIM // HEAD_DIM} heads of its first stage"
            )
        height, width = canvas_hw
        if height % 32 or width % 32 or min(height, width) < 32 * KERNEL:
            raise ValueError(
                f"canvas {canvas_hw} must be multiples of 32 and at least {32 * KERNEL}"
            )
        self.dtype = dtype
        self.canvas_hw = (height, width)
        with torch.device("meta"):
            features: list[nn.Module] = []
            for stage, depth in enumerate(DEPTHS):
                dim = EMBED_DIM << stage
                features.append(
                    nn.ModuleList(_SwinBlock(dim, self.tp_size, tp_group) for _ in range(depth))
                )
                if stage < len(DEPTHS) - 1:
                    features.append(_PatchMerging(dim))
                if TEMPORAL[stage]:
                    top = EMBED_DIM << (len(DEPTHS) - 1)
                    features += [_SwinBlock(top, self.tp_size, tp_group), _TemporalMerging(top)]
            self.encoder = nn.ModuleDict(
                {
                    "patch_embed": nn.ModuleDict(
                        {"proj": nn.Conv3d(3, EMBED_DIM, (1, PATCH, PATCH), (1, PATCH, PATCH))}
                    ),
                    "features": nn.ModuleList(features),
                    "proj": nn.Linear(EMBED_DIM << (len(DEPTHS) - 1), 2 * Z_DIM),
                }
            )
            self.z_normalizer = nn.Module()
            self.z_normalizer.register_buffer("running_mean", torch.zeros(Z_DIM))
            self.z_normalizer.register_buffer("running_var", torch.ones(Z_DIM))
        self.to(dtype).to_empty(device="cpu").requires_grad_(False)
        grid_hw = (height // PATCH, width // PATCH)
        self.grids = nn.ModuleList(
            _Grid(grid_hw[0] >> s, grid_hw[1] >> s, dtype) for s in range(len(DEPTHS))
        )
        rows = split_rows(height)
        if split_group is None or dist.get_world_size(split_group) != 2 or rows == height:
            split_group = None
        self.split_group = split_group
        if split_group is not None:
            part = dist.get_rank(split_group)
            start = part * (height - rows)
            self.split_grids = nn.ModuleList(
                _Grid(
                    rows // (PATCH << s),
                    grid_hw[1] >> s,
                    dtype,
                    self.grids[s].tile,
                    start // (PATCH << s),
                )
                for s in range(SPLIT_STAGES)
            )
            keep = height // (PATCH << SPLIT_STAGES) // 2
            first = part * (rows // (PATCH << SPLIT_STAGES) - keep)
            self.register_buffer(
                "split_canvas_rows", torch.arange(start, start + rows), persistent=False
            )
            self.register_buffer(
                "split_keep_rows", torch.arange(first, first + keep), persistent=False
            )
        self._graphs: dict[str, object] = {}

    def load_weights(self, path: str) -> None:
        """Load the encoder and latent statistics from ``video_vae.safetensors`` (file or its dir)."""
        if os.path.isdir(path):
            path = os.path.join(path, "video_vae.safetensors")
        stats = ("z_normalizer.running_mean", "z_normalizer.running_var")
        state = {}
        with safe_open(path, framework="pt") as f:
            for key in f.keys():
                name = key.removeprefix("model.")
                if name in stats or (
                    name.startswith("encoder.") and not name.endswith(".rope.inv_freq")
                ):
                    state[name] = self._shard(name, f.get_tensor(key))
            inv_freq = f.get_tensor(INV_FREQ_KEY).to(self.dtype)
        self.load_state_dict(state, strict=True)
        for grid in (*self.grids, *(self.split_grids if self.split_group is not None else ())):
            grid.set_rope(inv_freq)

    def _shard(self, name: str, tensor: torch.Tensor) -> torch.Tensor:
        """This rank's slice of a checkpoint tensor: qkv rows and proj columns of its heads (see
        ``_Attention``), gate/up rows and down columns of its hidden channels; the rest is replicated."""
        tp, rank = self.tp_size, self.tp_rank
        if tp == 1:
            return tensor
        if name.endswith((".attn.qkv.weight", ".attn.qkv.bias")):
            parts = tensor.reshape(3, tp, -1, *tensor.shape[1:])
            return parts[:, rank].reshape(-1, *tensor.shape[1:])
        if name.endswith(".attn.proj.weight"):
            return tensor.reshape(tensor.shape[0], tp, -1)[:, rank]
        if name.endswith(".mlp.gate_up_proj.weight"):
            parts = tensor.reshape(2, tp, -1, *tensor.shape[1:])
            return parts[:, rank].reshape(-1, *tensor.shape[1:])
        if name.endswith(".mlp.down_proj.weight"):
            return tensor.reshape(tensor.shape[0], tp, -1)[:, rank]
        return tensor

    def compile(self, *args, **kwargs):
        """Wrap the views unit in a lazily compiled fixed-shape graph."""
        from vllm_omni_neuron.diffusion.models.flux.flux_transformer import compile_unit

        self._graphs = {
            name: compile_unit(
                getattr(type(self), f"_encode_{name}"),
                f"flux3_action_vae_{name}",
                VAE_ENCODER_COMPILER_ARGS,
                *args,
                **kwargs,
            )
            for name in ("views",)
        }
        return self

    def _run(self, name: str, *inputs: torch.Tensor) -> torch.Tensor:
        device = self.encoder.proj.weight.device
        graph = self._graphs.get(name) or getattr(type(self), f"_encode_{name}")
        return graph(self, *(t.to(device) for t in inputs))

    def encode_frame(self, canvas: torch.Tensor) -> torch.Tensor:
        """``[B, 3, H, W]`` canvas in [-1, 1] -> normalized latent ``[B, 96, 1, H/32, W/32]``, eager."""
        if tuple(canvas.shape[-2:]) != self.canvas_hw:
            raise ValueError(f"canvas {tuple(canvas.shape)} does not match {self.canvas_hw}")
        return self._encode(canvas.to(self.dtype).to(self.encoder.proj.weight.device))

    def encode_views(self, wrist, left, right) -> torch.Tensor:
        """The three HWC uint8 DROID views -> video-cond tokens ``[1, 340, 96]`` on the device; the
        composite is built in the same graph as the canvas and the encoder."""
        return self._run("views", wrist, left, right)

    def _encode_views(self, wrist, left, right) -> torch.Tensor:
        """:func:`processing.compose_views_tensor`, then :meth:`_encode_tokens`."""
        return self._encode_tokens(processing.compose_views_tensor(wrist, left, right))

    def _encode_tokens(self, image: torch.Tensor) -> torch.Tensor:
        """Canvas from the composite, the encoder, then ``processing.latent_tokens``."""
        return processing.latent_tokens(
            self._encode(processing.canvas_from_image(image).to(self.dtype))
        )

    def _gather_rows(self, x: torch.Tensor) -> torch.Tensor:
        """This chip's exact rows of the stage-2 grid, all-gathered over ``split_group`` into the whole grid."""
        local = x.index_select(1, self.split_keep_rows).movedim(1, 0).contiguous()
        out = torch.empty((2 * local.shape[0], *local.shape[1:]), dtype=x.dtype, device=x.device)
        dist.all_gather_into_tensor(out, local, group=self.split_group)
        return out.movedim(0, 1)

    def _encode(self, canvas: torch.Tensor) -> torch.Tensor:
        """Patch embed, the Swin stages and merges, then ``mu`` normalized by the latent statistics."""
        split = self.split_group is not None
        if split:
            canvas = canvas.index_select(2, self.split_canvas_rows)
        b, _, height, width = canvas.shape
        h, w = height // PATCH, width // PATCH
        embed = self.encoder.patch_embed.proj
        x = canvas.reshape(b, 3, h, PATCH, w, PATCH).permute(0, 2, 4, 1, 3, 5)
        x = F.linear(x.reshape(b, h, w, -1), embed.weight.flatten(1), embed.bias)
        features, i = self.encoder.features, 0
        for stage in range(len(DEPTHS)):
            grid = self.split_grids[stage] if split and stage < SPLIT_STAGES else self.grids[stage]
            for block in features[i]:
                x = block(x, grid)
            i += 1
            if stage < len(DEPTHS) - 1:
                x = features[i](x)
                i += 1
            if split and stage == SPLIT_STAGES - 1:
                x = self._gather_rows(x)
            if TEMPORAL[stage]:
                x = features[i + 1](features[i](x, self.grids[-1]))
                i += 2
        mu = self.encoder.proj(x)[..., :Z_DIM]
        z = (mu - self.z_normalizer.running_mean) / self.z_normalizer.running_var.sqrt()
        return z.permute(0, 3, 1, 2)[:, :, None].contiguous()
