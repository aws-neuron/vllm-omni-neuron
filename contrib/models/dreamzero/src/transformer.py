# SPDX-License-Identifier: Apache-2.0
"""The DreamZero diffusion transformer on Neuron: a causal Wan2.1 DiT over the video, action and
state tokens of one chunk, with tensor parallelism.

    latents [1, 16, F, H, W] + image condition [1, 20, F, H, W] -> video tokens [1, F * N, D]
    video tokens, action tokens [1, A, D], state token [1, 1, D]
        -> 40 blocks: self-attention with RoPE, cross-attention to the text and image tokens, FFN
        -> video velocity [1, 16, F, H, W] (head) and action velocity [1, A, action_dim]

The model is causal through its keys: the tokens of a pass attend to the frames committed earlier
in the attention window and to each other. A commit pass runs the clean latents of a frame or
chunk at timestep 0 and returns every block's keys and values of them, and the later passes of the
window take these as inputs. A window holds the first frame and ``max_chunk_size - 1`` chunks, and
a mask input hides the chunks not committed yet, so every pass has one static shape.

Tensor parallelism: q, k, v and fc1 are column shards (attention heads, FFN width), o and fc2 are
row shards, and an all-reduce over the TP group follows each row shard. The biases of the row
shards are added once, after the all-reduce. The q and k RMS norms span all heads, so the sums of
squares are all-reduced too. The embeddings, the action and state layers and the head are
replicated.

Precision: the residual stream, the norms, RoPE, GELU, and the attention scores and softmax are
float32. The projections run in the weight dtype, and the all-reduce adds their per-rank results
in float32.

The RoPE tables, the masks and the timestep modulations are computed on the host and are graph
inputs.
"""

import math
from typing import Callable

import torch
from torch import nn

from .checkpoint import TRANSFORMER, DreamZeroCheckpoint, assign

ROPE_THETA = 10_000.0
TEXT_DIM = 4096
IMAGE_DIM = 1280
#: Width of the state encoder's and the action decoder's hidden layer (``CausalWanModel``'s
#: default; the checkpoint's configuration does not set it).
ADAPTER_DIM = 1024


def gelu_tanh(x: torch.Tensor) -> torch.Tensor:
    """``gelu(approximate="tanh")`` as a formula. libtorch_neuronx_lite replaces ``F.gelu``, and
    Dynamo cannot trace the replacement in a fullgraph compile."""
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))


def gelu(x: torch.Tensor) -> torch.Tensor:
    """Exact ``gelu`` as a formula, for the same reason."""
    return 0.5 * x * (1.0 + torch.erf(x * 0.7071067811865476))


def linear(inputs: int, outputs: int, dtype: torch.dtype, bias: bool = True) -> nn.Linear:
    """An ``nn.Linear`` without the random initialisation; its weights come from the checkpoint."""
    return nn.utils.skip_init(nn.Linear, inputs, outputs, bias=bias, dtype=dtype)


def rotate_pairs(x: torch.Tensor) -> torch.Tensor:
    """``(a, b) -> (-b, a)`` on each pair of adjacent channels."""
    a, b = x.unflatten(-1, (-1, 2)).unbind(-1)
    return torch.stack((-b, a), dim=-1).flatten(-2)


def rope_tables(
    head_dim: int, grid: tuple[int, int], frames: range, registers: tuple[range, ...] = ()
) -> tuple[torch.Tensor, torch.Tensor]:
    """cos and sin ``[T, head_dim]`` (float32) of the tokens of a pass: the video tokens of the
    latent frames ``frames`` in frame, row, column order (3D axial RoPE), then one token per
    position of each range of ``registers`` (1D RoPE over the whole head: the action and state
    tokens)."""

    def freqs(dim):
        return 1.0 / (ROPE_THETA ** (torch.arange(0, dim, 2, dtype=torch.float64) / dim))

    def positions(values):
        return torch.tensor(list(values), dtype=torch.float64)

    side = 2 * (head_dim // 6)
    frame, row, col = torch.meshgrid(
        positions(frames), positions(range(grid[0])), positions(range(grid[1])), indexing="ij"
    )
    angles = torch.cat(
        [
            frame.reshape(-1, 1) * freqs(head_dim - 2 * side),
            row.reshape(-1, 1) * freqs(side),
            col.reshape(-1, 1) * freqs(side),
        ],
        dim=1,
    )
    for register in registers:
        angles = torch.cat([angles, positions(register)[:, None] * freqs(head_dim)])
    angles = angles.repeat_interleave(2, dim=1)
    return angles.cos().to(torch.float32), angles.sin().to(torch.float32)


def attend(q, keys, values, mask=None) -> torch.Tensor:
    """Attention of float32 ``q`` ``[1, heads, T, head_dim]`` over ``keys`` and ``values``
    ``[1, heads, S, head_dim]`` with an additive ``mask`` ``[1, 1, 1, S]``: ``[1, T, heads *
    head_dim]`` in the dtype of ``values``."""
    scores = torch.matmul(q, keys.transpose(-1, -2)) * q.shape[-1] ** -0.5
    if mask is not None:
        scores = scores + mask
    out = torch.matmul(torch.softmax(scores, dim=-1).to(values.dtype), values)
    return out.transpose(1, 2).flatten(2)


class _Attention(nn.Module):
    """What the self- and cross-attention share: this rank's ``heads // tp`` heads, the RMS norm
    over all heads, and the row-sharded output projection."""

    def __init__(self, dim: int, heads: int, eps: float, tp: int, dtype: torch.dtype):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.heads = heads // tp
        self.head_dim = dim // heads
        self.inner = self.heads * self.head_dim
        self.o = linear(self.inner, dim, dtype, bias=False)
        self.o_bias = nn.Parameter(torch.zeros(dim, dtype=torch.float32))

    def _norm_weight(self) -> nn.Parameter:
        return nn.Parameter(torch.zeros(self.inner, dtype=torch.float32))

    def _rms(self, x: torch.Tensor, reduce: Callable) -> torch.Tensor:
        """``x * rsqrt(mean(x^2) + eps)`` in float32, the mean over the channels of all ranks."""
        x = x.float()
        squares = reduce(torch.sum(torch.square(x), dim=-1, keepdim=True))
        return x * torch.rsqrt(squares / self.dim + self.eps)

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        """``[1, T, heads * head_dim]`` -> ``[1, heads, T, head_dim]``."""
        return x.unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2)

    def _project_out(self, attn: torch.Tensor, reduce: Callable) -> torch.Tensor:
        return reduce(self.o(attn).float()) + self.o_bias


class _SelfAttention(_Attention):
    """Self-attention of the tokens of a pass over the committed frames and themselves."""

    def __init__(self, dim: int, heads: int, eps: float, tp: int, dtype: torch.dtype):
        super().__init__(dim, heads, eps, tp, dtype)
        self.qkv = linear(dim, 3 * self.inner, dtype)
        self.norm_q = self._norm_weight()
        self.norm_k = self._norm_weight()

    def project(self, h, cos, sin, reduce: Callable):
        """h ``[1, T, dim]`` float32 -> the rotated q and k (float32) and v (weight dtype) of the
        tokens, ``[1, heads, T, head_dim]`` each."""
        q, k, v = self.qkv(h.to(self.qkv.weight.dtype)).chunk(3, dim=-1)
        q = self._split(self._rms(q, reduce) * self.norm_q)
        k = self._split(self._rms(k, reduce) * self.norm_k)
        q = q * cos + rotate_pairs(q) * sin
        k = k * cos + rotate_pairs(k) * sin
        return q, k, self._split(v)

    def forward(self, q, keys, values, mask, reduce: Callable):
        return self._project_out(attend(q, keys, values, mask), reduce)


class _CrossAttention(_Attention):
    """Cross-attention to the text tokens and to the image tokens: one softmax each, added before
    the output projection."""

    def __init__(self, dim: int, heads: int, eps: float, tp: int, dtype: torch.dtype):
        super().__init__(dim, heads, eps, tp, dtype)
        self.q = linear(dim, self.inner, dtype)
        self.k = linear(dim, self.inner, dtype)
        self.v = linear(dim, self.inner, dtype)
        self.k_img = linear(dim, self.inner, dtype)
        self.v_img = linear(dim, self.inner, dtype)
        self.norm_q = self._norm_weight()
        self.norm_k = self._norm_weight()
        self.norm_k_img = self._norm_weight()

    def keys_values(self, text, image, reduce: Callable):
        """Text ``[1, 512, dim]`` and image ``[1, 257, dim]`` tokens -> this block's text keys,
        text values, image keys and image values, ``[heads, S, head_dim]`` each (keys float32,
        values in the weight dtype)."""
        dtype = self.k.weight.dtype
        text, image = text.to(dtype), image.to(dtype)
        return (
            self._split(self._rms(self.k(text), reduce) * self.norm_k)[0],
            self._split(self.v(text))[0],
            self._split(self._rms(self.k_img(image), reduce) * self.norm_k_img)[0],
            self._split(self.v_img(image))[0],
        )

    def forward(self, h, text_k, text_v, image_k, image_v, reduce: Callable):
        dtype = self.q.weight.dtype
        q = self._split(self._rms(self.q(h.to(dtype)), reduce) * self.norm_q)
        attn = attend(q, text_k, text_v).float() + attend(q, image_k, image_v).float()
        return self._project_out(attn.to(dtype), reduce)


class _Block(nn.Module):
    """One pre-norm block. The timestep modulates the self-attention and the FFN (scale and shift
    of the normed input, gate of the output); the cross-attention has an affine norm instead."""

    def __init__(self, dim: int, ffn_dim: int, heads: int, eps: float, tp: int, dtype: torch.dtype):
        super().__init__()
        self.eps = eps
        self.self_attn = _SelfAttention(dim, heads, eps, tp, dtype)
        self.norm3 = nn.LayerNorm(dim, eps=eps, dtype=torch.float32)
        self.cross_attn = _CrossAttention(dim, heads, eps, tp, dtype)
        self.fc1 = linear(dim, ffn_dim // tp, dtype)
        self.fc2 = linear(ffn_dim // tp, dim, dtype, bias=False)
        self.fc2_bias = nn.Parameter(torch.zeros(dim, dtype=torch.float32))

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        return nn.functional.layer_norm(x, x.shape[-1:], eps=self.eps)

    def forward(self, x, mods, cos, sin, cross, history_k, history_v, mask, reduce: Callable):
        """x: the float32 residual stream ``[1, T, dim]``; mods: ``[6, T or 1, dim]``; cross: this
        block's text and image keys and values; history_k, history_v: this block's keys and values
        ``[1, heads, S, head_dim]`` of each committed segment. Returns x, and this block's keys and
        values of the tokens."""
        shift1, scale1, gate1, shift2, scale2, gate2 = mods.unbind(0)
        q, k, v = self.self_attn.project(self._norm(x) * (1 + scale1) + shift1, cos, sin, reduce)
        keys, values = torch.cat([*history_k, k], dim=2), torch.cat([*history_v, v], dim=2)
        x = x + self.self_attn(q, keys, values, mask, reduce) * gate1
        x = x + self.cross_attn(self.norm3(x), *cross, reduce)
        h = (self._norm(x) * (1 + scale2) + shift2).to(self.fc1.weight.dtype)
        h = self.fc2(gelu_tanh(self.fc1(h).float()).to(h.dtype))
        return x + (reduce(h.float()) + self.fc2_bias) * gate2, k, v


class CausalWanTransformer(nn.Module):
    """The transformer for one robot at a time.

    ``config`` is the checkpoint's action-head configuration and ``grid`` the token grid (rows,
    columns) of a latent frame. ``dtype`` is the weight dtype. ``tp`` ranks run the model
    together: ``tp_rank`` is this rank and ``all_reduce(x)`` adds ``x`` over them.
    """

    def __init__(
        self,
        config: dict,
        grid: tuple[int, int],
        dtype: torch.dtype,
        tp: int = 1,
        tp_rank: int = 0,
        all_reduce: Callable | None = None,
    ):
        super().__init__()
        dit = config["diffusion_model_cfg"]
        dim, heads, ffn_dim = dit["dim"], dit["num_heads"], dit["ffn_dim"]
        if heads % tp or ffn_dim % tp:
            raise ValueError(
                f"the transformer has {heads} heads and FFN width {ffn_dim}; a TP size of {tp} "
                "does not divide them"
            )
        self.grid = (int(grid[0]), int(grid[1]))
        self.actions = dit["num_action_per_block"]
        self.out_channels = dit["out_dim"]
        self.eps = dit["eps"]
        self.tp = tp
        self.tp_rank = tp_rank
        self._all_reduce = all_reduce
        self.patch = linear(dit["in_dim"] * 4, dim, dtype)
        self.text1 = linear(TEXT_DIM, dim, dtype)
        self.text2 = linear(dim, dim, dtype)
        self.image_norm1 = nn.LayerNorm(IMAGE_DIM, dtype=torch.float32)
        self.image_fc1 = linear(IMAGE_DIM, IMAGE_DIM, dtype)
        self.image_fc2 = linear(IMAGE_DIM, dim, dtype)
        self.image_norm2 = nn.LayerNorm(dim, dtype=torch.float32)
        self.state1 = linear(config["max_state_dim"], ADAPTER_DIM, dtype)
        self.state2 = linear(ADAPTER_DIM, dim, dtype)
        self.action1 = linear(config["action_dim"], dim, dtype)
        self.action2 = linear(2 * dim, dim, dtype)
        self.action3 = linear(dim, dim, dtype)
        self.decode1 = linear(dim, ADAPTER_DIM, dtype)
        self.decode2 = linear(ADAPTER_DIM, config["action_dim"], dtype)
        self.head = linear(dim, 4 * self.out_channels, dtype)
        self.blocks = nn.ModuleList(
            [_Block(dim, ffn_dim, heads, self.eps, tp, dtype) for _ in range(dit["num_layers"])]
        )

    def _reduce(self, x: torch.Tensor) -> torch.Tensor:
        return x if self.tp == 1 else self._all_reduce(x)

    def cross_keys(self, text, image):
        """Prompt embeddings ``[1, 512, 4096]`` and CLIP features ``[1, 257, 1280]`` (float32) ->
        every block's text keys, text values, image keys and image values, ``[layers, heads, S,
        head_dim]`` each (keys float32, values in the weight dtype)."""
        dtype = self.text1.weight.dtype
        text = self.text2(gelu_tanh(self.text1(text.to(dtype)).float()).to(dtype)).float()
        image = gelu(self.image_fc1(self.image_norm1(image).to(dtype)).float()).to(dtype)
        image = self.image_norm2(self.image_fc2(image).float())
        parts = [block.cross_attn.keys_values(text, image, self._reduce) for block in self.blocks]
        return tuple(torch.stack(part) for part in zip(*parts))

    def _tokens(self, x, y) -> torch.Tensor:
        """Latents ``[1, 16, F, H, W]`` and their image condition ``[1, 20, F, H, W]`` -> video
        tokens ``[1, F * H/2 * W/2, dim]`` float32: the patch embedding of the 2x2 patches."""
        latents = torch.cat([x, y], dim=1)
        channels, frames = latents.shape[1], latents.shape[2]
        patches = latents.view(1, channels, frames, self.grid[0], 2, self.grid[1], 2)
        patches = patches.permute(0, 2, 3, 5, 1, 4, 6).reshape(1, -1, channels * 4)
        return self.patch(patches.to(self.patch.weight.dtype)).float()

    def _blocks(self, x, mods, which, cos, sin, cross, history, mask):
        """The blocks over tokens x. mods: ``[layers, R, 6, dim]``, one row per group of tokens
        with one timestep; which: ``[T, R]`` one-hot group of each token (None when R is 1);
        cross: four ``[layers, heads, S, head_dim]``; history: the keys and values ``[layers,
        heads, S, head_dim]`` of each committed segment, alternating. Returns x and every block's
        keys and values of the tokens."""
        keys, values = [], []
        for i, block in enumerate(self.blocks):
            block_mods = mods[i].transpose(0, 1)
            if which is not None:
                block_mods = torch.matmul(which, block_mods)
            x, k, v = block(
                x,
                block_mods,
                cos,
                sin,
                tuple(c[i][None] for c in cross),
                tuple(h[i][None] for h in history[0::2]),
                tuple(h[i][None] for h in history[1::2]),
                mask,
                self._reduce,
            )
            keys.append(k[0])
            values.append(v[0])
        return x, keys, values

    def commit(self, x, y, mods, cos, sin, cross, history=(), mask=None):
        """The clean latents x ``[1, 16, F, H, W]`` of a frame or chunk at timestep 0 -> every
        block's keys (float32) and values (weight dtype) of them, ``[layers, heads, F * N,
        head_dim]``."""
        _, keys, values = self._blocks(
            self._tokens(x, y), mods, None, cos, sin, cross, history, mask
        )
        return torch.stack(keys), torch.stack(values)

    def denoise(
        self,
        x,
        y,
        actions,
        state,
        action_time,
        mods,
        head_mods,
        which,
        cos,
        sin,
        cross,
        history,
        mask,
    ):
        """One evaluation of the velocities of a chunk.

        x: noisy latents ``[1, 16, F, H, W]``; y: their image condition; actions: noisy actions
        ``[1, A, action_dim]``; state: ``[1, 1, max_state_dim]``; action_time: the action
        encoder's timestep embedding ``[dim]``; mods: ``[layers, 2, 6, dim]`` (video tokens, then
        action and state tokens); head_mods: the head's shift and scale ``[2, dim]``. All float32.
        Returns the video velocity ``[1, 16, F, H, W]`` and the action velocity ``[1, A,
        action_dim]``, float32.
        """
        dtype = self.patch.weight.dtype
        video = self._tokens(x, y)
        action = self.action1(actions.to(dtype))
        action = torch.cat([action, action_time.to(dtype).expand_as(action)], dim=-1)
        action = self.action3(nn.functional.silu(self.action2(action))).float()
        state = self.state2(torch.relu(self.state1(state.to(dtype)))).float()
        tokens = torch.cat([video, action, state], dim=1)
        tokens, _, _ = self._blocks(tokens, mods, which, cos, sin, cross, history, mask)

        count = video.shape[1]
        normed = nn.functional.layer_norm(tokens[:, :count], tokens.shape[-1:], eps=self.eps)
        patches = self.head((normed * (1 + head_mods[1]) + head_mods[0]).to(dtype)).float()
        patches = patches.view(1, -1, self.grid[0], self.grid[1], 2, 2, self.out_channels)
        velocity = patches.permute(0, 6, 1, 2, 4, 3, 5).reshape(
            1, self.out_channels, -1, 2 * self.grid[0], 2 * self.grid[1]
        )
        action = tokens[:, count : count + self.actions].to(dtype)
        return velocity, self.decode2(torch.relu(self.decode1(action))).float()

    def load_weights(self, checkpoint: DreamZeroCheckpoint) -> None:
        """Load this rank's shard of the blocks, and the replicated layers."""
        rank, tp = self.tp_rank, self.tp

        def tensor(name):
            return checkpoint.tensor(TRANSFORMER + name)

        def shard(name, dim):
            return checkpoint.shard(TRANSFORMER + name, dim, rank, tp)

        for i, block in enumerate(self.blocks):
            src = f"blocks.{i}."
            state = {
                "norm3.weight": tensor(src + "norm3.weight"),
                "norm3.bias": tensor(src + "norm3.bias"),
                "fc1.weight": shard(src + "ffn.0.weight", 0),
                "fc1.bias": shard(src + "ffn.0.bias", 0),
                "fc2.weight": shard(src + "ffn.2.weight", 1),
                "fc2_bias": tensor(src + "ffn.2.bias"),
            }
            for part in ("weight", "bias"):
                state["self_attn.qkv." + part] = torch.cat(
                    [shard(f"{src}self_attn.{proj}.{part}", 0) for proj in "qkv"]
                )
                for proj in ("q", "k", "v", "k_img", "v_img"):
                    state[f"cross_attn.{proj}.{part}"] = shard(f"{src}cross_attn.{proj}.{part}", 0)
            for attn, norms in (
                ("self_attn", ("norm_q", "norm_k")),
                ("cross_attn", ("norm_q", "norm_k", "norm_k_img")),
            ):
                state[attn + ".o.weight"] = shard(f"{src}{attn}.o.weight", 1)
                state[attn + ".o_bias"] = tensor(f"{src}{attn}.o.bias")
                for norm in norms:
                    state[f"{attn}.{norm}"] = shard(f"{src}{attn}.{norm}.weight", 0)
            assign(block, state)

        state = {}
        for dst, src in (
            ("text1", "text_embedding.0"),
            ("text2", "text_embedding.2"),
            ("image_norm1", "img_emb.proj.0"),
            ("image_fc1", "img_emb.proj.1"),
            ("image_fc2", "img_emb.proj.3"),
            ("image_norm2", "img_emb.proj.4"),
            ("head", "head.head"),
        ):
            state[dst + ".weight"] = tensor(src + ".weight")
            state[dst + ".bias"] = tensor(src + ".bias")
        # The patch embedding is a convolution with stride = kernel: a linear layer over patches.
        state["patch.weight"] = tensor("patch_embedding.weight").flatten(1)
        state["patch.bias"] = tensor("patch_embedding.bias")
        # The checkpoint has one embodiment's adapters, as W [1, in, out] and b [1, out].
        for dst, src in (
            ("state1", "state_encoder.layer1"),
            ("state2", "state_encoder.layer2"),
            ("action1", "action_encoder.W1"),
            ("action2", "action_encoder.W2"),
            ("action3", "action_encoder.W3"),
            ("decode1", "action_decoder.layer1"),
            ("decode2", "action_decoder.layer2"),
        ):
            state[dst + ".weight"] = tensor(src + ".W")[0].t().contiguous()
            state[dst + ".bias"] = tensor(src + ".b")[0]
        for name, module in self.named_children():
            if name != "blocks":
                prefix = name + "."
                assign(
                    module, {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
                )


class TimeConditioning:
    """The timestep-dependent tensors of the transformer, computed on the host in float32.

    A pass has one timestep for its video tokens and one for its action and state tokens, and a
    timestep enters the transformer only through the blocks' modulations, the head's modulation
    and the action encoder's embedding. So the sinusoidal embeddings and the timestep MLPs run
    here.
    """

    def __init__(self, checkpoint: DreamZeroCheckpoint, config: dict):
        dit = config["diffusion_model_cfg"]
        self.dim = dit["dim"]
        self.freq_dim = dit["freq_dim"]

        def tensor(name):
            return checkpoint.tensor(TRANSFORMER + name).to(torch.float32)

        self._layers = [
            (tensor(name + ".weight"), tensor(name + ".bias"))
            for name in ("time_embedding.0", "time_embedding.2", "time_projection.1")
        ]
        self._blocks = torch.stack(
            [tensor(f"blocks.{i}.modulation")[0] for i in range(dit["num_layers"])]
        )
        self._head = tensor("head.modulation")[0]

    def _embedding(self, timestep: float) -> torch.Tensor:
        """The time embedding ``[dim]`` of a timestep (0..1000)."""
        half = self.freq_dim // 2
        freqs = ROPE_THETA ** (-torch.arange(half, dtype=torch.float64) / half)
        angles = float(timestep) * freqs
        emb = torch.cat([angles.cos(), angles.sin()]).to(torch.float32)
        hidden = nn.functional.silu(nn.functional.linear(emb, *self._layers[0]))
        return nn.functional.linear(hidden, *self._layers[1])

    def blocks(self, *timesteps: float) -> torch.Tensor:
        """Every block's shifts, scales and gates ``[layers, R, 6, dim]`` for R groups of tokens at
        ``timesteps``."""
        rows = [
            nn.functional.linear(nn.functional.silu(self._embedding(t)), *self._layers[2])
            for t in timesteps
        ]
        rows = torch.stack(rows).view(len(timesteps), 6, self.dim)
        return (self._blocks[:, None] + rows).contiguous()

    def head(self, timestep: float) -> torch.Tensor:
        """The head's shift and scale ``[2, dim]`` for video tokens at ``timestep``."""
        return self._head + self._embedding(timestep)

    def action(self, timestep: float) -> torch.Tensor:
        """The action encoder's embedding ``[dim]`` of the action tokens' timestep."""
        half = self.dim // 2
        exponent = -torch.arange(half, dtype=torch.float32) * (math.log(10000.0) / half)
        freqs = float(timestep) * exponent.exp()
        return torch.cat([freqs.sin(), freqs.cos()])
