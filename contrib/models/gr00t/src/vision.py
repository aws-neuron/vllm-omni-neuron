# SPDX-License-Identifier: Apache-2.0
"""The GR00T N1.7 image encoder on Neuron: the Qwen3-VL vision tower of Cosmos-Reason2, with
tensor parallelism.

    patches [N, P, 3*2*16*16] -> patch embed (matmul) + position embedding
        -> 24 pre-norm blocks with 2D RoPE -> merger -> image tokens [N, P/4, 2048]
    blocks 5, 11, 17 -> DeepStack mergers -> [3, N, P/4, 2048]

Every image of a deployment has one patch grid, so the resampled position embedding and the RoPE
tables are constants of the graph.

Tensor parallelism: q/k/v and fc1 are column shards (attention heads, MLP width), proj and fc2 are
row shards, and an all-reduce over the TP group follows each row shard. The biases of the row
shards are added once, after the all-reduce. The embeddings, the norms and the mergers are
replicated. With ``sharded_mergers`` the mergers' fc1 are column shards and their fc2 row shards,
and one all-reduce at the end of the graph adds the four mergers' results.

Precision: the residual stream, the layer norms, RoPE, and the attention scores and softmax are
float32. The projections run in the weight dtype, and the all-reduce adds their per-rank results
in float32.
"""

from typing import Callable

import torch
from torch import nn

from .checkpoint import VISION, Gr00tCheckpoint, assign

EPS = 1e-6
ROPE_THETA = 10_000.0
#: The Qwen3-VL image processor's normalisation of a uint8 pixel ``u``: ``(u - 127.5) / 127.5``.
PIXEL_MEAN = PIXEL_STD = 127.5


def gelu_tanh(x: torch.Tensor) -> torch.Tensor:
    """``gelu(approximate="tanh")`` as a formula. libtorch_neuronx_lite replaces ``F.gelu``, and
    Dynamo cannot trace the replacement in a fullgraph compile."""
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))


def gelu(x: torch.Tensor) -> torch.Tensor:
    """Exact ``gelu`` as a formula, for the same reason."""
    return 0.5 * x * (1.0 + torch.erf(x * 0.7071067811865476))


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def bf16_rounded(inv_freq: torch.Tensor) -> torch.Tensor:
    """RoPE frequencies as vLLM-Omni's backbone holds them: it is built in bfloat16, which rounds
    these buffers, and the angles are then computed from them in float32."""
    return inv_freq.to(torch.bfloat16).to(torch.float32)


def merge_order(grid: torch.Tensor, merge: int) -> torch.Tensor:
    """``[H, W, C]`` in row-major order -> ``[H * W, C]`` in the image processor's patch order: the
    ``merge x merge`` blocks row-major, and the patches of a block row-major."""
    height, width, channels = grid.shape
    blocks = grid.reshape(height // merge, merge, width // merge, merge, channels)
    return blocks.transpose(1, 2).reshape(height * width, channels)


def position_table(pos_embed: torch.Tensor, grid: tuple[int, int], merge: int) -> torch.Tensor:
    """The learned square position table ``[side * side, C]`` resampled to ``grid`` (bilinear,
    aligned corners), ``[P, C]`` float32 in patch order."""
    side = int(pos_embed.shape[0] ** 0.5)
    table = pos_embed.to(torch.float32).t().reshape(1, -1, side, side)
    table = nn.functional.interpolate(table, size=grid, mode="bilinear", align_corners=True)
    return merge_order(table[0].permute(1, 2, 0), merge)


def rope_tables(
    grid: tuple[int, int], merge: int, head_dim: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """cos and sin ``[P, head_dim]`` (float32) of the axial 2D RoPE of ``grid``, in patch order:
    half of the head rotates with the row, half with the column."""
    rows, cols = torch.meshgrid(torch.arange(grid[0]), torch.arange(grid[1]), indexing="ij")
    positions = merge_order(torch.stack([rows, cols], dim=-1), merge).to(torch.float32)
    axis_dim = head_dim // 2
    inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, axis_dim, 2, dtype=torch.float32) / axis_dim))
    inv_freq = bf16_rounded(inv_freq)
    freqs = (positions[:, :, None] * inv_freq).reshape(positions.shape[0], axis_dim)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


class _Block(nn.Module):
    def __init__(self, width: int, mlp_dim: int, heads: int, tp: int, dtype: torch.dtype):
        super().__init__()
        self.heads = heads // tp
        self.head_dim = width // heads
        inner = self.heads * self.head_dim
        self.norm1 = nn.LayerNorm(width, eps=EPS, dtype=torch.float32)
        self.norm2 = nn.LayerNorm(width, eps=EPS, dtype=torch.float32)
        self.q_proj = nn.Linear(width, inner, dtype=dtype)
        self.k_proj = nn.Linear(width, inner, dtype=dtype)
        self.v_proj = nn.Linear(width, inner, dtype=dtype)
        self.proj = nn.Linear(inner, width, bias=False, dtype=dtype)
        self.proj_bias = nn.Parameter(torch.zeros(width, dtype=dtype))
        self.fc1 = nn.Linear(width, mlp_dim // tp, dtype=dtype)
        self.fc2 = nn.Linear(mlp_dim // tp, width, bias=False, dtype=dtype)
        self.fc2_bias = nn.Parameter(torch.zeros(width, dtype=dtype))

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, reduce: Callable):
        """x: the float32 residual stream ``[N, P, width]``; an image attends within itself."""
        batch, tokens, _ = x.shape
        dtype = self.q_proj.weight.dtype

        def heads(t):
            return t.view(batch, tokens, self.heads, self.head_dim).transpose(1, 2)

        h = self.norm1(x).to(dtype)
        q, k, v = (
            heads(self.q_proj(h)).float(),
            heads(self.k_proj(h)).float(),
            heads(self.v_proj(h)),
        )
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        scores = torch.matmul(q, k.transpose(-1, -2)) * self.head_dim**-0.5
        attn = torch.matmul(torch.softmax(scores, dim=-1).to(dtype), v)
        attn = attn.transpose(1, 2).reshape(batch, tokens, self.heads * self.head_dim)
        x = x + (reduce(self.proj(attn).float()) + self.proj_bias)
        h = self.norm2(x).to(dtype)
        return x + (reduce(self.fc2(gelu_tanh(self.fc1(h))).float()) + self.fc2_bias)


class _Merger(nn.Module):
    """A Qwen3-VL patch merger: each ``merge x merge`` block of patches -> one token of the
    language model's width. ``post_shuffle`` norms the concatenated block instead of each patch.
    With ``tp`` > 1 the merger holds this rank's columns of fc1 and rows of fc2, and its result
    is this rank's part, before the all-reduce and the bias."""

    def __init__(
        self,
        width: int,
        unit: int,
        out_width: int,
        post_shuffle: bool,
        dtype: torch.dtype,
        tp: int = 1,
    ):
        super().__init__()
        self.unit = unit
        self.post_shuffle = post_shuffle
        inner = width * unit
        self.norm = nn.LayerNorm(inner if post_shuffle else width, eps=EPS, dtype=torch.float32)
        self.fc1 = nn.Linear(inner, inner // tp, dtype=dtype)
        self.fc2 = nn.Linear(inner // tp, out_width, bias=tp == 1, dtype=dtype)
        if tp > 1:
            self.fc2_bias = nn.Parameter(torch.zeros(out_width, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, patches, width = x.shape
        shape = (batch, patches // self.unit, width * self.unit)
        x = self.norm(x.reshape(shape)) if self.post_shuffle else self.norm(x).reshape(shape)
        return self.fc2(gelu(self.fc1(x.to(self.fc1.weight.dtype)))).float()


class Qwen3VisionEncoder(nn.Module):
    """Image patches to language-model image tokens and DeepStack features, as one graph.

    ``config`` is the Qwen3-VL vision configuration and ``grid`` the patch grid (rows, columns) of
    every image. ``tp`` ranks split the heads and the MLP; ``all_reduce(x)`` adds ``x`` over them.
    ``uint8_patches`` makes the graph's input the uint8 pixels of one frame per patch, and
    ``sharded_mergers`` splits the mergers over the ranks too.
    """

    def __init__(
        self,
        config,
        grid: tuple[int, int],
        dtype: torch.dtype,
        tp: int = 1,
        tp_rank: int = 0,
        all_reduce: Callable | None = None,
        uint8_patches: bool = False,
        sharded_mergers: bool = False,
    ):
        super().__init__()
        width, heads, mlp_dim = config.hidden_size, config.num_heads, config.intermediate_size
        if heads % tp or mlp_dim % tp:
            raise ValueError(
                f"the vision tower has {heads} heads and MLP width {mlp_dim}; a TP size of {tp} "
                "does not divide them"
            )
        self.width = width
        self.grid = grid
        self.merge = config.spatial_merge_size
        self.deepstack_indexes = list(config.deepstack_visual_indexes)
        self.tp = tp
        self.tp_rank = tp_rank
        self._all_reduce = all_reduce
        self.uint8_patches = uint8_patches
        self.channels, self.frames = config.in_channels, config.temporal_patch_size
        patch_dim = config.in_channels * config.temporal_patch_size * config.patch_size**2
        self.patch_weight = nn.Parameter(torch.zeros(patch_dim, width, dtype=dtype))
        self.patch_bias = nn.Parameter(torch.zeros(width, dtype=dtype))
        self.position_embedding = nn.Parameter(
            torch.zeros(grid[0] * grid[1], width, dtype=torch.float32)
        )
        cos, sin = rope_tables(grid, self.merge, width // heads)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.blocks = nn.ModuleList(
            [_Block(width, mlp_dim, heads, tp, dtype) for _ in range(config.depth)]
        )
        unit, out_width = self.merge**2, config.out_hidden_size
        self.merger_tp = tp if sharded_mergers else 1
        self.merger = _Merger(width, unit, out_width, False, dtype, self.merger_tp)
        self.deepstack_mergers = nn.ModuleList(
            [
                _Merger(width, unit, out_width, True, dtype, self.merger_tp)
                for _ in self.deepstack_indexes
            ]
        )

    def _reduce(self, x: torch.Tensor) -> torch.Tensor:
        return x if self.tp == 1 else self._all_reduce(x)

    def _patches(self, pixels: torch.Tensor) -> torch.Tensor:
        """uint8 pixels ``[N, P, channels * patch * patch]`` -> the image processor's patches
        ``[N, P, patch_dim]``: its normalisation in float32, and the frame repeated over the
        temporal patch."""
        batch, patches, _ = pixels.shape
        x = (pixels.to(torch.float32) - PIXEL_MEAN) / PIXEL_STD
        x = x.view(batch, patches, self.channels, 1, -1).expand(-1, -1, -1, self.frames, -1)
        return x.reshape(batch, patches, -1)

    def forward(self, patches: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """patches: ``[N, P, patch_dim]`` float32 in [-1, 1], in the image processor's order ->
        image tokens ``[N, P/4, out]`` and DeepStack features ``[3, N, P/4, out]``, float32. With
        ``uint8_patches`` the input is the pixels of :meth:`_patches`."""
        if self.uint8_patches:
            patches = self._patches(patches)
        x = torch.matmul(patches.to(self.patch_weight.dtype), self.patch_weight) + self.patch_bias
        x = x.float() + self.position_embedding
        deepstack = []
        for i, block in enumerate(self.blocks):
            x = block(x, self.rope_cos, self.rope_sin, self._reduce)
            if i in self.deepstack_indexes:
                deepstack.append(self.deepstack_mergers[self.deepstack_indexes.index(i)](x))
        if self.merger_tp == 1:
            return self.merger(x), torch.stack(deepstack)
        # One all-reduce adds the four mergers' row shards; their biases follow it.
        biases = torch.stack([m.fc2_bias for m in (*self.deepstack_mergers, self.merger)])
        merged = self._reduce(torch.stack([*deepstack, self.merger(x)])) + biases[:, None, None]
        return merged[-1], merged[:-1]

    def load_weights(self, checkpoint: Gr00tCheckpoint) -> None:
        """Load this rank's shard of the vision tower."""
        rank, tp, width = self.tp_rank, self.tp, self.width
        whole = checkpoint.tensor
        state = {
            # The patch convolution has kernel == stride, so it is a matmul over the flattened
            # patches, in the filter's (channel, frame, row, column) order.
            "patch_weight": whole(VISION + "patch_embed.proj.weight")
            .reshape(width, -1)
            .t()
            .contiguous(),
            "patch_bias": whole(VISION + "patch_embed.proj.bias"),
            "position_embedding": position_table(
                whole(VISION + "pos_embed.weight"), self.grid, self.merge
            ),
        }
        mergers = [("merger.", "merger.")] + [
            (f"deepstack_merger_list.{i}.", f"deepstack_mergers.{i}.")
            for i in range(len(self.deepstack_mergers))
        ]
        for src, dst in mergers:
            src = VISION + src
            state[dst + "norm.weight"] = whole(src + "norm.weight")
            state[dst + "norm.bias"] = whole(src + "norm.bias")
            if self.merger_tp == 1:
                for name, part in (("linear_fc1", "fc1"), ("linear_fc2", "fc2")):
                    state[f"{dst}{part}.weight"] = whole(f"{src}{name}.weight")
                    state[f"{dst}{part}.bias"] = whole(f"{src}{name}.bias")
                continue
            state[dst + "fc1.weight"] = checkpoint.shard(src + "linear_fc1.weight", 0, rank, tp)
            state[dst + "fc1.bias"] = checkpoint.shard(src + "linear_fc1.bias", 0, rank, tp)
            state[dst + "fc2.weight"] = checkpoint.shard(src + "linear_fc2.weight", 1, rank, tp)
            state[dst + "fc2_bias"] = whole(src + "linear_fc2.bias")
        inner = width // tp
        for i in range(len(self.blocks)):
            src, dst = f"{VISION}blocks.{i}.", f"blocks.{i}."
            for norm in ("norm1", "norm2"):
                for part in ("weight", "bias"):
                    state[f"{dst}{norm}.{part}"] = whole(f"{src}{norm}.{part}")
            # qkv is one projection: the rows of q, then of k, then of v.
            for n, proj in enumerate(("q_proj", "k_proj", "v_proj")):
                span = (n * width + rank * inner, n * width + (rank + 1) * inner)
                for part in ("weight", "bias"):
                    state[f"{dst}{proj}.{part}"] = checkpoint.rows(f"{src}attn.qkv.{part}", *span)
            state[dst + "proj.weight"] = checkpoint.shard(src + "attn.proj.weight", 1, rank, tp)
            state[dst + "proj_bias"] = whole(src + "attn.proj.bias")
            state[dst + "fc1.weight"] = checkpoint.shard(src + "mlp.linear_fc1.weight", 0, rank, tp)
            state[dst + "fc1.bias"] = checkpoint.shard(src + "mlp.linear_fc1.bias", 0, rank, tp)
            state[dst + "fc2.weight"] = checkpoint.shard(src + "mlp.linear_fc2.weight", 1, rank, tp)
            state[dst + "fc2_bias"] = whole(src + "mlp.linear_fc2.bias")
        assign(self, state)
