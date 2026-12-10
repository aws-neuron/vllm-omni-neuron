# SPDX-License-Identifier: Apache-2.0
"""The two Gemma backbones of pi0.5 on Neuron.

``GemmaPrefix`` (Gemma 2B, the PaliGemma language model) runs once per request on the image and
text tokens and returns the key and value of each layer:

  image tokens [C, 256, W] + text embeddings [1, T, W] -> keys, values [18, 1, C*256+T, 256]

``ActionExpert`` (Gemma 300M with AdaRMS norms) runs once per denoising step on the 50 action
tokens, attends to those keys and values, and takes one Euler step:

  x_t [1, 50, 32] -> x_t + dt * v_t

Parallelism (TP group):
  - ``GemmaPrefix``: q, gate and up are column-parallel, o and down are row-parallel, and a TP
    all-reduce follows each row-parallel projection. The single key/value head is replicated.
  - ``ActionExpert`` is replicated, so the denoising loop has no collectives.

The residual stream, the RMS norms, RoPE and the attention scores are float32. The projections
run in the weight dtype.

The RoPE tables, the attention masks and the AdaRMS modulations are computed on the host and are
graph inputs.
"""

from typing import Callable

import torch
from torch import nn

from .checkpoint import EXPERT, LANGUAGE, Pi05Checkpoint
from .vision import gelu_tanh

HEAD_DIM = 256
EPS = 1e-6
ROPE_THETA = 10_000.0


def rope_tables(position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return cos and sin ``[1, L, HEAD_DIM]`` (float32) of positions ``[1, L]``."""
    inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.float32) / HEAD_DIM))
    freqs = position_ids[:, :, None].to(torch.float32) * inv_freq[None, None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def _rms(x: torch.Tensor) -> torch.Tensor:
    """``x * rsqrt(mean(x^2) + eps)`` in float32."""
    x = x.float()
    return x * torch.rsqrt(torch.mean(torch.square(x), dim=-1, keepdim=True) + EPS)


class _Block(nn.Module):
    """The attention and MLP projections of one Gemma layer: ``heads // tp`` query heads and
    ``mlp_dim // tp`` MLP columns of this rank, and the single key/value head."""

    def __init__(self, width: int, mlp_dim: int, heads: int, tp: int, dtype: torch.dtype):
        super().__init__()
        self.heads = heads // tp
        self.q_proj = nn.Linear(width, self.heads * HEAD_DIM, bias=False, dtype=dtype)
        self.k_proj = nn.Linear(width, HEAD_DIM, bias=False, dtype=dtype)
        self.v_proj = nn.Linear(width, HEAD_DIM, bias=False, dtype=dtype)
        self.o_proj = nn.Linear(self.heads * HEAD_DIM, width, bias=False, dtype=dtype)
        self.gate_proj = nn.Linear(width, mlp_dim // tp, bias=False, dtype=dtype)
        self.up_proj = nn.Linear(width, mlp_dim // tp, bias=False, dtype=dtype)
        self.down_proj = nn.Linear(mlp_dim // tp, width, bias=False, dtype=dtype)

    @property
    def dtype(self) -> torch.dtype:
        return self.q_proj.weight.dtype

    def keys_values(self, h, cos, sin):
        """This layer's key (after RoPE, float32) and value ``[1, S, HEAD_DIM]`` of tokens ``h``."""
        k = self.k_proj(h)
        return k * cos + _rotate_half(k) * sin, self.v_proj(h)

    def attend(self, h, cos, sin, mask, k, v):
        """The attention output ``[1, S, width]`` of queries ``h`` over keys and values ``[1, K, HEAD_DIM]``,
        before the all-reduce. ``mask`` is additive, ``[1, 1, S, K]`` float32."""
        batch, tokens, _ = h.shape
        q = self.q_proj(h).view(batch, tokens, self.heads, HEAD_DIM).transpose(1, 2)
        q = q * cos[:, None] + _rotate_half(q) * sin[:, None]
        scores = torch.matmul(q, k[:, None].transpose(-1, -2)) * HEAD_DIM**-0.5 + mask
        attn = torch.matmul(torch.softmax(scores, dim=-1).to(v.dtype), v[:, None])
        return self.o_proj(attn.transpose(1, 2).reshape(batch, tokens, self.heads * HEAD_DIM))

    def mlp(self, h):
        """The MLP output of ``h``, before the all-reduce."""
        return self.down_proj(gelu_tanh(self.gate_proj(h)) * self.up_proj(h))


class _PrefixLayer(_Block):
    def __init__(self, width: int, mlp_dim: int, heads: int, tp: int, dtype: torch.dtype):
        super().__init__(width, mlp_dim, heads, tp, dtype)
        self.input_norm = nn.Parameter(torch.zeros(width, dtype=torch.float32))
        self.post_attention_norm = nn.Parameter(torch.zeros(width, dtype=torch.float32))

    def forward(self, x, cos, sin, mask, reduce: Callable):
        h = (_rms(x) * (1.0 + self.input_norm)).to(self.dtype)
        k, v = self.keys_values(h, cos, sin)
        x = x + reduce(self.attend(h, cos, sin, mask, k, v).float())
        h = (_rms(x) * (1.0 + self.post_attention_norm)).to(self.dtype)
        return x + reduce(self.mlp(h).float()), k, v


class _LastPrefixLayer(nn.Module):
    """The last prefix layer: only its key and value are used, so only they are built."""

    def __init__(self, width: int, dtype: torch.dtype):
        super().__init__()
        self.input_norm = nn.Parameter(torch.zeros(width, dtype=torch.float32))
        self.k_proj = nn.Linear(width, HEAD_DIM, bias=False, dtype=dtype)
        self.v_proj = nn.Linear(width, HEAD_DIM, bias=False, dtype=dtype)

    def forward(self, x, cos, sin):
        h = (_rms(x) * (1.0 + self.input_norm)).to(self.k_proj.weight.dtype)
        k = self.k_proj(h)
        return k * cos + _rotate_half(k) * sin, self.v_proj(h)


class GemmaPrefix(nn.Module):
    """The PaliGemma language model over the image and text tokens, as one graph."""

    def __init__(
        self,
        width: int,
        mlp_dim: int,
        heads: int,
        depth: int,
        dtype: torch.dtype,
        tp: int = 1,
        tp_rank: int = 0,
        all_reduce: Callable | None = None,
    ):
        super().__init__()
        if heads % tp or mlp_dim % tp:
            raise ValueError(
                f"the prefix model has {heads} heads and MLP width {mlp_dim}; a TP size of {tp} "
                "does not divide them"
            )
        self.width = width
        self.tp = tp
        self.tp_rank = tp_rank
        self._all_reduce = all_reduce
        self.layers = nn.ModuleList(
            [_PrefixLayer(width, mlp_dim, heads, tp, dtype) for _ in range(depth - 1)]
        )
        self.last = _LastPrefixLayer(width, dtype)

    def _reduce(self, x: torch.Tensor) -> torch.Tensor:
        return x if self.tp == 1 else self._all_reduce(x)

    def forward(self, image_tokens, text_embeddings, cos, sin, mask):
        """image_tokens ``[C, 256, W]`` and text_embeddings ``[1, T, W]`` (float32), cos and sin
        ``[1, S, 256]`` and the additive mask ``[1, 1, S, S]`` (float32), with ``S = C * 256 + T``
        -> every layer's keys (float32) and values (weight dtype), each ``[depth, 1, S, 256]``."""
        x = torch.cat([image_tokens.reshape(1, -1, self.width), text_embeddings], dim=1)
        keys, values = [], []
        for layer in self.layers:
            x, k, v = layer(x, cos, sin, mask, self._reduce)
            keys.append(k)
            values.append(v)
        k, v = self.last(x, cos, sin)
        return torch.stack([*keys, k]), torch.stack([*values, v])

    def load_weights(self, checkpoint: Pi05Checkpoint) -> None:
        """Load this rank's shard of the language model layers."""
        rank, tp = self.tp_rank, self.tp
        state = {}
        for i in range(len(self.layers) + 1):
            src = f"{LANGUAGE}layers.{i}."
            dst = f"layers.{i}." if i < len(self.layers) else "last."
            state[dst + "input_norm"] = checkpoint.tensor(src + "input_layernorm.weight")
            state[dst + "k_proj.weight"] = checkpoint.tensor(src + "self_attn.k_proj.weight")
            state[dst + "v_proj.weight"] = checkpoint.tensor(src + "self_attn.v_proj.weight")
            if i == len(self.layers):
                break
            state[dst + "post_attention_norm"] = checkpoint.tensor(
                src + "post_attention_layernorm.weight"
            )
            state.update(_block_shards(checkpoint, src, dst, rank, tp))
        _assign(self, state)


class _ExpertLayer(_Block):
    def forward(self, x, cos, sin, mask, prefix_k, prefix_v, attn_mod, mlp_mod):
        """``attn_mod`` and ``mlp_mod``: the scale, shift and gate ``[3, width]`` of the two AdaRMS norms."""
        h = (_rms(x) * (1.0 + attn_mod[0]) + attn_mod[1]).to(self.dtype)
        k, v = self.keys_values(h, cos, sin)
        k, v = torch.cat([prefix_k, k], dim=1), torch.cat([prefix_v.to(v.dtype), v], dim=1)
        x = x + attn_mod[2] * self.attend(h, cos, sin, mask, k, v).float()
        h = (_rms(x) * (1.0 + mlp_mod[0]) + mlp_mod[1]).to(self.dtype)
        return x + mlp_mod[2] * self.mlp(h).float()


class ActionExpert(nn.Module):
    """One denoising step of the action expert, as one graph."""

    def __init__(
        self, width: int, mlp_dim: int, heads: int, depth: int, action_dim: int, dtype: torch.dtype
    ):
        super().__init__()
        self.action_in = nn.Linear(action_dim, width, dtype=torch.float32)
        self.action_out = nn.Linear(width, action_dim, dtype=torch.float32)
        self.layers = nn.ModuleList(
            [_ExpertLayer(width, mlp_dim, heads, 1, dtype) for _ in range(depth)]
        )

    def velocity(self, x_t, modulations, cos, sin, mask, keys, values):
        """The flow velocity ``[1, H, action_dim]`` (float32) of noisy actions ``x_t``.

        modulations: ``[2 * depth + 1, 3, width]`` float32 from :class:`TimeConditioning`; cos and
        sin: ``[1, H, 256]`` of the action positions; mask: additive ``[1, 1, H, S + H]``; keys and
        values: ``[depth, 1, S, 256]`` from :class:`GemmaPrefix`.
        """
        x = self.action_in(x_t)
        for i, layer in enumerate(self.layers):
            x = layer(
                x, cos, sin, mask, keys[i], values[i], modulations[2 * i], modulations[2 * i + 1]
            )
        final = modulations[2 * len(self.layers)]
        return self.action_out(_rms(x) * (1.0 + final[0]) + final[1])

    def forward(self, x_t, dt, modulations, cos, sin, mask, keys, values):
        """One Euler step: ``x_t + dt * velocity``; ``dt`` is a ``[1]`` float32 tensor."""
        return x_t + dt * self.velocity(x_t, modulations, cos, sin, mask, keys, values)

    def load_weights(self, checkpoint: Pi05Checkpoint) -> None:
        """Load the expert layers and the action projections. The AdaRMS projections stay on the
        host, in :class:`TimeConditioning`."""
        state = {
            "action_in.weight": checkpoint.tensor("action_in_proj.weight"),
            "action_in.bias": checkpoint.tensor("action_in_proj.bias"),
            "action_out.weight": checkpoint.tensor("action_out_proj.weight"),
            "action_out.bias": checkpoint.tensor("action_out_proj.bias"),
        }
        for i in range(len(self.layers)):
            src, dst = f"{EXPERT}layers.{i}.", f"layers.{i}."
            state[dst + "k_proj.weight"] = checkpoint.tensor(src + "self_attn.k_proj.weight")
            state[dst + "v_proj.weight"] = checkpoint.tensor(src + "self_attn.v_proj.weight")
            state.update(_block_shards(checkpoint, src, dst, 0, 1))
        _assign(self, state)


def _block_shards(checkpoint: Pi05Checkpoint, src: str, dst: str, rank: int, tp: int) -> dict:
    """The TP-sharded projections of one layer: columns of q, gate and up, rows of o and down."""
    return {
        dst + "q_proj.weight": checkpoint.shard(src + "self_attn.q_proj.weight", 0, rank, tp),
        dst + "o_proj.weight": checkpoint.shard(src + "self_attn.o_proj.weight", 1, rank, tp),
        dst + "gate_proj.weight": checkpoint.shard(src + "mlp.gate_proj.weight", 0, rank, tp),
        dst + "up_proj.weight": checkpoint.shard(src + "mlp.up_proj.weight", 0, rank, tp),
        dst + "down_proj.weight": checkpoint.shard(src + "mlp.down_proj.weight", 1, rank, tp),
    }


def _assign(module: nn.Module, state: dict) -> None:
    """Load ``state`` strictly, each tensor in the dtype of its parameter."""
    dtypes = {name: param.dtype for name, param in module.named_parameters()}
    state = {name: tensor.to(dtypes[name]) for name, tensor in state.items()}
    module.load_state_dict(state, strict=True, assign=True)


class TimeConditioning:
    """The AdaRMS modulations of the action expert, computed on the host.

    The timestep enters the expert only through its ``2 * depth + 1`` AdaRMS norms, and the
    timesteps of a request are fixed by its number of steps. So the time embedding, the time MLP
    and the norms' projections run here in float32, once per number of steps.
    """

    def __init__(
        self, checkpoint: Pi05Checkpoint, depth: int, min_period: float, max_period: float
    ):
        self._checkpoint = checkpoint
        self.depth = depth
        self.min_period = min_period
        self.max_period = max_period
        self._schedules: dict[int, list[torch.Tensor]] = {}

    def condition(self, timesteps: torch.Tensor) -> torch.Tensor:
        """The conditioning vectors ``[N, width]`` of timesteps ``[N]``."""
        from torch.nn.functional import linear, silu
        from vllm_omni.diffusion.models.pi05 import create_sinusoidal_pos_embedding

        weight = self._checkpoint.tensor
        width = weight("time_mlp_in.weight").shape[1]
        emb = create_sinusoidal_pos_embedding(
            timesteps,
            width,
            min_period=self.min_period,
            max_period=self.max_period,
            device=timesteps.device,
        ).to(torch.float32)
        cond = silu(linear(emb, weight("time_mlp_in.weight"), weight("time_mlp_in.bias")))
        return silu(linear(cond, weight("time_mlp_out.weight"), weight("time_mlp_out.bias")))

    def schedule(self, num_steps: int) -> list[torch.Tensor]:
        """Each step's modulations ``[2 * depth + 1, 3, width]`` (scale, shift, gate per norm, in
        layer order, the final norm last), for the ``num_steps`` timesteps of the Euler sampler."""
        if num_steps not in self._schedules:
            from torch.nn.functional import linear

            # The same float32 timesteps as the reference sampler: 1.0 + step * (-1 / num_steps).
            dt = -1.0 / num_steps
            times = torch.tensor(
                [1.0 + step * dt for step in range(num_steps)], dtype=torch.float32
            )
            cond = self.condition(times)
            names = [
                f"{EXPERT}layers.{i}.{norm}.dense."
                for i in range(self.depth)
                for norm in ("input_layernorm", "post_attention_layernorm")
            ] + [f"{EXPERT}norm.dense."]
            weight = self._checkpoint.tensor
            mods = torch.stack(
                [linear(cond, weight(name + "weight"), weight(name + "bias")) for name in names],
                dim=1,
            )  # [steps, norms, 3 * width]
            mods = mods.view(num_steps, len(names), 3, -1)
            self._schedules[num_steps] = [m.contiguous() for m in mods.unbind(0)]
        return self._schedules[num_steps]
