# SPDX-License-Identifier: Apache-2.0
"""The GR00T N1.7 language model on Neuron: the first layers of the Qwen3 decoder of
Cosmos-Reason2, with tensor parallelism.

    text embeddings [1, L, W] with image tokens [N, K, W] at the image positions
        -> 16 pre-norm layers (DeepStack features added after the first 3) -> features [1, L, W]

The features are the last layer's output before the final norm, which is what the action head
reads.

Tensor parallelism: q, k, v, gate and up are column shards (query heads with their key/value
heads, MLP width), o and down are row shards, and an all-reduce over the TP group follows each
row shard.

Precision: the residual stream, the RMS norms, RoPE and the attention scores are float32. The
projections run in the weight dtype, and the all-reduce adds their per-rank results in float32.

The RoPE tables and the causal mask are computed on the host and are graph inputs.
"""

from typing import Callable

import torch
from torch import nn

from .checkpoint import LANGUAGE, Gr00tCheckpoint, assign
from .vision import bf16_rounded, rotate_half


def mrope_positions(image_token: torch.Tensor, grid: tuple[int, int]) -> torch.Tensor:
    """Qwen3-VL's (t, h, w) position ``[3, L]`` of each token of a sequence whose image tokens
    ``image_token`` (``[L]`` bool) come in runs of one merged ``grid`` (rows, columns) each.

    Text tokens count up on all three axes. The tokens of an image share one t, span the grid on h
    and w, and advance the count by the larger grid side.
    """
    rows, cols = torch.meshgrid(torch.arange(grid[0]), torch.arange(grid[1]), indexing="ij")
    tokens = grid[0] * grid[1]
    positions = torch.zeros(3, image_token.shape[0], dtype=torch.long)
    current, i = 0, 0
    while i < image_token.shape[0]:
        if image_token[i]:
            positions[0, i : i + tokens] = current
            positions[1, i : i + tokens] = current + rows.flatten()
            positions[2, i : i + tokens] = current + cols.flatten()
            current += max(grid)
            i += tokens
        else:
            positions[:, i] = current
            current += 1
            i += 1
    return positions


def mrope_tables(
    positions: torch.Tensor, head_dim: int, theta: float, sections: list[int]
) -> tuple[torch.Tensor, torch.Tensor]:
    """cos and sin ``[1, L, head_dim]`` (float32) of positions ``[3, L]``: the frequencies of the h
    and w axes interleave with those of t over the first ``3 * sections[axis]`` frequencies."""
    inv_freq = bf16_rounded(
        1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    )
    freqs = positions[:, :, None].to(torch.float32) * inv_freq
    mixed = freqs[0].clone()
    for axis in (1, 2):
        index = slice(axis, sections[axis] * 3, 3)
        mixed[:, index] = freqs[axis][:, index]
    emb = torch.cat((mixed, mixed), dim=-1)[None]
    return emb.cos(), emb.sin()


class _Layer(nn.Module):
    """One Qwen3 decoder layer: ``heads // tp`` query heads, ``kv_heads // tp`` key/value heads
    and ``mlp_dim // tp`` MLP columns of this rank."""

    def __init__(self, config, tp: int, dtype: torch.dtype):
        super().__init__()
        width, mlp_dim = config.hidden_size, config.intermediate_size
        self.eps = config.rms_norm_eps
        self.head_dim = config.head_dim
        self.heads = config.num_attention_heads // tp
        self.kv_heads = config.num_key_value_heads // tp
        self.input_norm = nn.Parameter(torch.zeros(width, dtype=torch.float32))
        self.post_attention_norm = nn.Parameter(torch.zeros(width, dtype=torch.float32))
        self.q_norm = nn.Parameter(torch.zeros(self.head_dim, dtype=torch.float32))
        self.k_norm = nn.Parameter(torch.zeros(self.head_dim, dtype=torch.float32))
        self.q_proj = nn.Linear(width, self.heads * self.head_dim, bias=False, dtype=dtype)
        self.k_proj = nn.Linear(width, self.kv_heads * self.head_dim, bias=False, dtype=dtype)
        self.v_proj = nn.Linear(width, self.kv_heads * self.head_dim, bias=False, dtype=dtype)
        self.o_proj = nn.Linear(self.heads * self.head_dim, width, bias=False, dtype=dtype)
        self.gate_proj = nn.Linear(width, mlp_dim // tp, bias=False, dtype=dtype)
        self.up_proj = nn.Linear(width, mlp_dim // tp, bias=False, dtype=dtype)
        self.down_proj = nn.Linear(mlp_dim // tp, width, bias=False, dtype=dtype)

    def _rms(self, x: torch.Tensor) -> torch.Tensor:
        """``x * rsqrt(mean(x^2) + eps)`` in float32."""
        x = x.float()
        return x * torch.rsqrt(torch.mean(torch.square(x), dim=-1, keepdim=True) + self.eps)

    def forward(self, x, cos, sin, mask, reduce: Callable):
        """x: the float32 residual stream ``[1, L, width]``; cos and sin: ``[1, L, head_dim]``; mask:
        additive ``[1, 1, L, L]`` float32."""
        batch, tokens, _ = x.shape
        dtype, groups = self.q_proj.weight.dtype, self.heads // self.kv_heads

        def heads(t, count):
            return t.view(batch, tokens, count, self.head_dim).transpose(1, 2)

        h = (self._rms(x) * self.input_norm).to(dtype)
        q = self._rms(heads(self.q_proj(h), self.heads)) * self.q_norm
        k = self._rms(heads(self.k_proj(h), self.kv_heads)) * self.k_norm
        v = heads(self.v_proj(h), self.kv_heads)
        q = q * cos[:, None] + rotate_half(q) * sin[:, None]
        k = k * cos[:, None] + rotate_half(k) * sin[:, None]
        # Each key/value head serves ``groups`` consecutive query heads.
        q = q.view(batch, self.kv_heads, groups, tokens, self.head_dim)
        scores = torch.matmul(q, k[:, :, None].transpose(-1, -2)) * self.head_dim**-0.5 + mask
        attn = torch.matmul(torch.softmax(scores, dim=-1).to(dtype), v[:, :, None])
        attn = attn.view(batch, self.heads, tokens, self.head_dim).transpose(1, 2)
        x = x + reduce(self.o_proj(attn.reshape(batch, tokens, self.heads * self.head_dim)).float())
        h = (self._rms(x) * self.post_attention_norm).to(dtype)
        mlp = self.down_proj(nn.functional.silu(self.gate_proj(h)) * self.up_proj(h))
        return x + reduce(mlp.float())


class QwenLanguageModel(nn.Module):
    """The language model over the image and text tokens of one observation.

    ``config`` is the Qwen3-VL text configuration, ``depth`` the number of layers the action head
    reads from, and ``image_starts`` the index of each image's first token in the sequence.
    ``text_rows`` makes the graph's text input the embeddings without the rows at the image
    positions, which the graph does not read.
    """

    def __init__(
        self,
        config,
        depth: int,
        image_starts: tuple[int, ...],
        dtype: torch.dtype,
        tp: int = 1,
        tp_rank: int = 0,
        all_reduce: Callable | None = None,
        text_rows: bool = False,
    ):
        super().__init__()
        heads, kv_heads, mlp_dim = (
            config.num_attention_heads,
            config.num_key_value_heads,
            config.intermediate_size,
        )
        if heads % tp or kv_heads % tp or mlp_dim % tp:
            raise ValueError(
                f"the language model has {heads} query heads, {kv_heads} key/value heads and MLP "
                f"width {mlp_dim}; a TP size of {tp} does not divide them"
            )
        self.image_starts = tuple(image_starts)
        self.text_rows = text_rows
        self.tp = tp
        self.tp_rank = tp_rank
        self._all_reduce = all_reduce
        self.layers = nn.ModuleList([_Layer(config, tp, dtype) for _ in range(depth)])

    def _reduce(self, x: torch.Tensor) -> torch.Tensor:
        return x if self.tp == 1 else self._all_reduce(x)

    def _interleave(self, text: torch.Tensor, image_tokens: torch.Tensor) -> torch.Tensor:
        """``text`` ``[1, L, W]`` with ``image_tokens`` ``[N, K, W]`` at the image positions. With
        ``text_rows``, ``text`` is ``[1, L - N * K, W]``: it has no rows at those positions."""
        pieces, end = [], 0
        for n, start in enumerate(self.image_starts):
            if self.text_rows:
                start -= n * image_tokens.shape[1]
            pieces += [text[:, end:start], image_tokens[n : n + 1]]
            end = start if self.text_rows else start + image_tokens.shape[1]
        return torch.cat([*pieces, text[:, end:]], dim=1)

    def forward(self, image_tokens, deepstack, text, cos, sin, mask):
        """image_tokens ``[N, K, W]``, deepstack ``[D, N, K, W]`` and text embeddings ``[1, L, W]``
        (float32; ``[1, L - N * K, W]`` with ``text_rows``), cos and sin ``[1, L, head_dim]`` and
        the additive mask ``[1, 1, L, L]`` (float32) -> features ``[1, L, W]`` float32."""
        x = self._interleave(text, image_tokens)
        blank = torch.zeros_like(text)
        for i, layer in enumerate(self.layers):
            x = layer(x, cos, sin, mask, self._reduce)
            if i < deepstack.shape[0]:
                x = x + self._interleave(blank, deepstack[i])
        return x

    def load_weights(self, checkpoint: Gr00tCheckpoint) -> None:
        """Load this rank's shard of the language model layers."""
        rank, tp = self.tp_rank, self.tp
        state = {}
        for i in range(len(self.layers)):
            src, dst = f"{LANGUAGE}layers.{i}.", f"layers.{i}."
            state[dst + "input_norm"] = checkpoint.tensor(src + "input_layernorm.weight")
            state[dst + "post_attention_norm"] = checkpoint.tensor(
                src + "post_attention_layernorm.weight"
            )
            state[dst + "q_norm"] = checkpoint.tensor(src + "self_attn.q_norm.weight")
            state[dst + "k_norm"] = checkpoint.tensor(src + "self_attn.k_norm.weight")
            for proj in ("q_proj", "k_proj", "v_proj"):
                state[f"{dst}{proj}.weight"] = checkpoint.shard(
                    f"{src}self_attn.{proj}.weight", 0, rank, tp
                )
            state[dst + "o_proj.weight"] = checkpoint.shard(
                src + "self_attn.o_proj.weight", 1, rank, tp
            )
            for proj in ("gate_proj", "up_proj"):
                state[f"{dst}{proj}.weight"] = checkpoint.shard(
                    f"{src}mlp.{proj}.weight", 0, rank, tp
                )
            state[dst + "down_proj.weight"] = checkpoint.shard(
                src + "mlp.down_proj.weight", 1, rank, tp
            )
        assign(self, state)
