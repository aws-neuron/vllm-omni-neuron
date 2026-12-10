# SPDX-License-Identifier: Apache-2.0
"""The DreamZero image encoder on Neuron: the CLIP ViT-H/14 vision tower of Wan2.1 I2V, up to its
penultimate block.

    frame [1, 3, H, W] in [-1, 1] -> preprocess (host) -> pixels [1, 3, 224, 224]
    pixels -> patch embed (matmul), class token, position embedding -> layer norm
        -> 31 pre-norm blocks -> image tokens [1, 257, 1280]

The DiT cross-attends to the output of the 31st of the 32 blocks, so the last block, the post-norm
and the head of the checkpoint are not built.

Tensor parallelism: none by default. The encoder runs once per attention window, so every rank
holds all of it and computes the same image tokens. With ``tp`` ranks, to_qkv and fc1 are column
shards (attention heads, MLP width), proj and fc2 are row shards, and an all-reduce over the TP
group follows each row shard. The biases of the row shards are added once, after the all-reduce.
The embeddings and the norms are replicated.

Precision: the residual stream, the layer norms, the attention scores and softmax, and GELU are
float32. The projections run in the weight dtype, and the all-reduce adds their per-rank results
in float32.
"""

from typing import Callable

import torch
from torch import nn

from .checkpoint import IMAGE_ENCODER, DreamZeroCheckpoint, assign

VISUAL = IMAGE_ENCODER + "model.visual."
IMAGE_SIZE = 224
PATCH_SIZE = 14
SIDE = IMAGE_SIZE // PATCH_SIZE
WIDTH = 1280
HEADS = 16
BLOCKS = 31
EPS = 1e-5
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def preprocess(image: torch.Tensor) -> torch.Tensor:
    """Host: a frame ``[1, 3, H, W]`` in [-1, 1] -> CLIP pixels ``[1, 3, 224, 224]`` float32.

    The maths of vLLM-Omni's ``DreamZeroImageEncoder.encode_image``, in the dtype of ``image`` as
    there: bicubic resize, ``x * 0.5 + 0.5``, CLIP mean and std."""
    mean = torch.tensor(CLIP_MEAN, dtype=image.dtype).view(3, 1, 1)
    std = torch.tensor(CLIP_STD, dtype=image.dtype).view(3, 1, 1)
    pixels = nn.functional.interpolate(
        image, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bicubic", align_corners=False
    )
    return pixels.mul(0.5).add(0.5).sub(mean).div(std).float()


def gelu(x: torch.Tensor) -> torch.Tensor:
    """Exact ``gelu`` as a formula. libtorch_neuronx_lite replaces ``F.gelu``, and Dynamo cannot
    trace the replacement in a fullgraph compile."""
    return 0.5 * x * (1.0 + torch.erf(x * 0.7071067811865476))


class _Block(nn.Module):
    def __init__(self, width: int, heads: int, tp: int, dtype: torch.dtype):
        super().__init__()
        self.heads = heads // tp
        self.head_dim = width // heads
        inner, hidden = self.heads * self.head_dim, 4 * width // tp
        self.norm1 = nn.LayerNorm(width, eps=EPS, dtype=torch.float32)
        self.norm2 = nn.LayerNorm(width, eps=EPS, dtype=torch.float32)
        self.to_qkv = nn.Linear(width, 3 * inner, dtype=dtype)
        self.proj = nn.Linear(inner, width, bias=tp == 1, dtype=dtype)
        self.fc1 = nn.Linear(width, hidden, dtype=dtype)
        self.fc2 = nn.Linear(hidden, width, bias=tp == 1, dtype=dtype)
        # One rank keeps the bias of a row shard in the projection; several add it once, after
        # the all-reduce.
        self.proj_bias = self.fc2_bias = None
        if tp > 1:
            self.proj_bias = nn.Parameter(torch.zeros(width, dtype=torch.float32))
            self.fc2_bias = nn.Parameter(torch.zeros(width, dtype=torch.float32))

    def forward(self, x: torch.Tensor, reduce: Callable) -> torch.Tensor:
        """x: the float32 residual stream ``[1, T, width]``; ``reduce(x, bias)`` is the result
        ``x`` of a row shard over all ranks, with its bias."""
        batch, tokens, _ = x.shape
        dtype = self.to_qkv.weight.dtype
        # to_qkv is one projection: the outputs of q, then of k, then of v.
        qkv = self.to_qkv(self.norm1(x).to(dtype))
        q, k, v = qkv.view(batch, tokens, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * self.head_dim**-0.5
        attn = torch.matmul(torch.softmax(scores, dim=-1).to(dtype), v)
        attn = attn.transpose(1, 2).reshape(batch, tokens, self.heads * self.head_dim)
        x = x + reduce(self.proj(attn).float(), self.proj_bias)
        # GELU in float32: most of its inputs are negative, where 1 + erf cancels down to a few
        # bits in bfloat16.
        h = gelu(self.fc1(self.norm2(x).to(dtype)).float())
        return x + reduce(self.fc2(h.to(dtype)).float(), self.fc2_bias)


class ClipImageEncoder(nn.Module):
    """CLIP pixels to the image tokens of the DiT's cross-attention, as one graph. ``dtype`` is
    the weight dtype of the projections. ``tp`` ranks split the heads and the MLP: ``tp_rank`` is
    this rank and ``all_reduce(x)`` adds ``x`` over them."""

    def __init__(
        self,
        dtype: torch.dtype,
        tp: int = 1,
        tp_rank: int = 0,
        all_reduce: Callable | None = None,
    ):
        super().__init__()
        if HEADS % tp:
            raise ValueError(
                f"the CLIP tower has {HEADS} heads; a TP size of {tp} does not divide them"
            )
        self.tp = tp
        self.tp_rank = tp_rank
        self._all_reduce = all_reduce
        self.patch_weight = nn.Parameter(torch.zeros(3 * PATCH_SIZE**2, WIDTH, dtype=dtype))
        self.cls_embedding = nn.Parameter(torch.zeros(1, 1, WIDTH, dtype=torch.float32))
        self.pos_embedding = nn.Parameter(torch.zeros(1, SIDE**2 + 1, WIDTH, dtype=torch.float32))
        self.pre_norm = nn.LayerNorm(WIDTH, eps=EPS, dtype=torch.float32)
        self.blocks = nn.ModuleList([_Block(WIDTH, HEADS, tp, dtype) for _ in range(BLOCKS)])

    def _reduce(self, x: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
        """The result ``x`` of a row shard, added over the ranks, plus its bias; one rank's
        projection has added the bias already."""
        return x if self.tp == 1 else self._all_reduce(x) + bias

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        """pixels: ``[1, 3, 224, 224]`` float32, from :func:`preprocess` -> image tokens
        ``[1, 257, 1280]`` float32, the class token first."""
        patches = pixels.view(1, 3, SIDE, PATCH_SIZE, SIDE, PATCH_SIZE)
        patches = patches.permute(0, 2, 4, 1, 3, 5).reshape(1, SIDE**2, -1)
        x = torch.matmul(patches.to(self.patch_weight.dtype), self.patch_weight).float()
        x = self.pre_norm(torch.cat([self.cls_embedding, x], dim=1) + self.pos_embedding)
        for block in self.blocks:
            x = block(x, self._reduce)
        return x

    def load_weights(self, checkpoint: DreamZeroCheckpoint) -> None:
        """Load this rank's shard of the blocks, and the replicated layers."""
        rank, tp = self.tp_rank, self.tp
        whole = checkpoint.tensor
        state = {
            # The patch convolution has kernel == stride and no bias, so it is a matmul over the
            # flattened patches, in the filter's (channel, row, column) order.
            "patch_weight": whole(VISUAL + "patch_embedding.weight")
            .reshape(WIDTH, -1)
            .t()
            .contiguous(),
            "cls_embedding": whole(VISUAL + "cls_embedding"),
            "pos_embedding": whole(VISUAL + "pos_embedding"),
            "pre_norm.weight": whole(VISUAL + "pre_norm.weight"),
            "pre_norm.bias": whole(VISUAL + "pre_norm.bias"),
        }
        inner = WIDTH // tp
        # to_qkv is one projection: the rows of q, then of k, then of v.
        spans = [(n * WIDTH + rank * inner, n * WIDTH + (rank + 1) * inner) for n in range(3)]
        # One rank keeps the bias of a row shard in the projection; several add it after the
        # all-reduce.
        row_bias = ".bias" if tp == 1 else "_bias"
        for i in range(len(self.blocks)):
            src, dst = f"{VISUAL}transformer.{i}.", f"blocks.{i}."
            for part in ("weight", "bias"):
                state[f"{dst}norm1.{part}"] = whole(f"{src}norm1.{part}")
                state[f"{dst}norm2.{part}"] = whole(f"{src}norm2.{part}")
                state[f"{dst}to_qkv.{part}"] = torch.cat(
                    [checkpoint.rows(f"{src}attn.to_qkv.{part}", *span) for span in spans]
                )
                state[f"{dst}fc1.{part}"] = checkpoint.shard(f"{src}mlp.0.{part}", 0, rank, tp)
            state[dst + "proj.weight"] = checkpoint.shard(src + "attn.proj.weight", 1, rank, tp)
            state[dst + "proj" + row_bias] = whole(src + "attn.proj.bias")
            state[dst + "fc2.weight"] = checkpoint.shard(src + "mlp.2.weight", 1, rank, tp)
            state[dst + "fc2" + row_bias] = whole(src + "mlp.2.bias")
        assign(self, state)
