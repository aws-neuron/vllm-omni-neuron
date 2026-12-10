# SPDX-License-Identifier: Apache-2.0
"""The GR00T N1.7 action head on Neuron.

``FeatureEncoder`` runs once per request on the language model's features:

  features [1, L, 2048] -> layer norm -> 4 self-attention blocks -> vl_embeds [1, L, 2048]
  state [1, 1, 132] -> state encoder -> state token [1, 1, 1536]

``ActionDenoiser`` (the action encoder, the 32-block DiT and the action decoder) runs once per
denoising step on the state token and the 40 action tokens, and takes one Euler step:

  x_t [1, 40, 132] -> x_t + dt * v_t

Its even blocks cross-attend to vl_embeds, alternately to the text tokens and to the image tokens;
its odd blocks self-attend. vl_embeds are the same at every step, so ``ActionDenoiser.cross_keys``
can project the cross-attention keys and values once per request, each block's over the rows it
attends to, for ``ActionDenoiser.cached_step`` to take in place of vl_embeds.

Parallelism (TP group):
  - ``FeatureEncoder``: q/k/v and the feed-forward's first projection are column shards, to_out
    and the second projection are row shards, and a TP all-reduce follows each row shard. The
    state encoder is replicated.
  - ``ActionDenoiser`` is replicated, so the denoising loop has no collectives.

The residual stream, the layer norms and the attention scores are float32. The projections run in
the weight dtype.

The embodiment-specific layers hold the weights of the deployment's one embodiment. The timestep
embeddings and the AdaLayerNorm modulations are computed on the host and are graph inputs.
"""

from typing import Callable

import torch
from torch import nn
from torch.nn.functional import layer_norm, relu, silu

from .checkpoint import HEAD, Gr00tCheckpoint, assign
from .vision import gelu_tanh

EPS = 1e-5
FINAL_EPS = 1e-6
TIME_CHANNELS = 256


class _Attention(nn.Module):
    """A diffusers ``Attention``: ``heads // tp`` heads of this rank."""

    def __init__(
        self, width: int, context_width: int, heads: int, head_dim: int, tp: int, dtype: torch.dtype
    ):
        super().__init__()
        self.heads = heads // tp
        self.head_dim = head_dim
        inner = self.heads * head_dim
        self.to_q = nn.Linear(width, inner, dtype=dtype)
        self.to_k = nn.Linear(context_width, inner, dtype=dtype)
        self.to_v = nn.Linear(context_width, inner, dtype=dtype)
        self.to_out = nn.Linear(inner, width, bias=False, dtype=dtype)
        self.out_bias = nn.Parameter(torch.zeros(width, dtype=dtype))

    def _heads(self, t):
        return t.view(t.shape[0], -1, self.heads, self.head_dim).transpose(1, 2)

    def keys_values(self, context):
        """The keys and values ``[1, heads, K, head_dim]`` of ``context`` ``[1, K, context_width]``,
        in the weight dtype."""
        return self._heads(self.to_k(context)), self._heads(self.to_v(context))

    def forward(self, h, context, mask):
        """The output ``[1, S, width]`` of queries ``h`` over ``context`` ``[1, K, context_width]``,
        before the all-reduce and the bias. ``context`` may also be its keys and values, from
        :meth:`keys_values`. ``mask`` is additive, ``[1, 1, 1, K]`` float32, or None."""
        batch, tokens, _ = h.shape
        q = self._heads(self.to_q(h))
        k, v = context if isinstance(context, tuple) else self.keys_values(context)
        scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * self.head_dim**-0.5
        if mask is not None:
            scores = scores + mask
        attn = torch.matmul(torch.softmax(scores, dim=-1).to(v.dtype), v)
        return self.to_out(attn.transpose(1, 2).reshape(batch, tokens, self.heads * self.head_dim))


class _FeedForward(nn.Module):
    """A diffusers ``FeedForward`` (``gelu-approximate``): ``4 * width // tp`` columns of this rank."""

    def __init__(self, width: int, tp: int, dtype: torch.dtype):
        super().__init__()
        self.fc1 = nn.Linear(width, 4 * width // tp, dtype=dtype)
        self.fc2 = nn.Linear(4 * width // tp, width, bias=False, dtype=dtype)
        self.fc2_bias = nn.Parameter(torch.zeros(width, dtype=dtype))

    def forward(self, h):
        """The output of ``h``, before the all-reduce and the bias."""
        return self.fc2(gelu_tanh(self.fc1(h)))


class _EncoderBlock(nn.Module):
    def __init__(self, width: int, heads: int, head_dim: int, tp: int, dtype: torch.dtype):
        super().__init__()
        self.norm1 = nn.LayerNorm(width, eps=EPS, dtype=torch.float32)
        self.norm3 = nn.LayerNorm(width, eps=EPS, dtype=torch.float32)
        self.attn = _Attention(width, width, heads, head_dim, tp, dtype)
        self.ff = _FeedForward(width, tp, dtype)

    def forward(self, x, key_mask, reduce: Callable):
        dtype = self.ff.fc1.weight.dtype
        h = self.norm1(x).to(dtype)
        x = x + (reduce(self.attn(h, h, key_mask).float()) + self.attn.out_bias)
        h = self.norm3(x).to(dtype)
        return x + (reduce(self.ff(h).float()) + self.ff.fc2_bias)


class FeatureEncoder(nn.Module):
    """The action head's encoders of one observation: the language model's features to the
    DiT's cross-attention context, and the robot state to the state token.

    ``config`` is the ``Gr00tN1d7Config`` and ``embodiment_id`` the row of the embodiment-specific
    layers to load.
    """

    def __init__(
        self,
        config,
        embodiment_id: int,
        dtype: torch.dtype,
        tp: int = 1,
        tp_rank: int = 0,
        all_reduce: Callable | None = None,
    ):
        super().__init__()
        cfg = config.vl_self_attention_cfg
        heads, head_dim = cfg["num_attention_heads"], cfg["attention_head_dim"]
        width = heads * head_dim
        if width != config.backbone_embedding_dim:
            raise ValueError(
                f"vl_self_attention is {width} wide, the backbone features {config.backbone_embedding_dim}"
            )
        if heads % tp or 4 * width % tp:
            raise ValueError(
                f"vl_self_attention has {heads} heads; a TP size of {tp} does not divide them"
            )
        self.embodiment_id = embodiment_id
        self.tp = tp
        self.tp_rank = tp_rank
        self._all_reduce = all_reduce
        self.vlln = nn.LayerNorm(width, dtype=torch.float32)
        self.blocks = nn.ModuleList(
            [_EncoderBlock(width, heads, head_dim, tp, dtype) for _ in range(cfg["num_layers"])]
        )
        state_dim = config.max_state_dim * config.state_history_length
        self.state1 = nn.Linear(state_dim, config.hidden_size, dtype=dtype)
        self.state2 = nn.Linear(config.hidden_size, config.input_embedding_dim, dtype=dtype)

    def _reduce(self, x: torch.Tensor) -> torch.Tensor:
        return x if self.tp == 1 else self._all_reduce(x)

    def forward(self, features, key_mask, state):
        """features ``[1, L, W]`` float32, key_mask additive ``[1, 1, 1, L]`` float32 (the real
        tokens), state ``[1, 1, state_dim]`` float32 -> vl_embeds ``[1, L, W]`` and the state token
        ``[1, 1, input_embedding_dim]``, float32."""
        x = self.vlln(features)
        for block in self.blocks:
            x = block(x, key_mask, self._reduce)
        state = self.state2(relu(self.state1(state.to(self.state1.weight.dtype))))
        return x, state.float()

    def load_weights(self, checkpoint: Gr00tCheckpoint) -> None:
        """Load this rank's shard of the self-attention blocks, and the state encoder."""
        rank, tp = self.tp_rank, self.tp
        state = {
            "vlln.weight": checkpoint.tensor(HEAD + "vlln.weight"),
            "vlln.bias": checkpoint.tensor(HEAD + "vlln.bias"),
            **_embodiment_linear(checkpoint, "state_encoder.layer1", "state1", self.embodiment_id),
            **_embodiment_linear(checkpoint, "state_encoder.layer2", "state2", self.embodiment_id),
        }
        for i in range(len(self.blocks)):
            src, dst = f"{HEAD}vl_self_attention.transformer_blocks.{i}.", f"blocks.{i}."
            for norm in ("norm1", "norm3"):
                for part in ("weight", "bias"):
                    state[f"{dst}{norm}.{part}"] = checkpoint.tensor(f"{src}{norm}.{part}")
            state.update(_block_shards(checkpoint, src, dst, rank, tp))
        assign(self, state)


class _DiTBlock(nn.Module):
    """One DiT block: AdaLayerNorm, cross-attention to ``context_width`` (self-attention if None),
    layer norm, feed-forward."""

    def __init__(
        self, width: int, context_width: int | None, heads: int, head_dim: int, dtype: torch.dtype
    ):
        super().__init__()
        self.width = width
        self.attn = _Attention(width, context_width or width, heads, head_dim, 1, dtype)
        self.ff = _FeedForward(width, 1, dtype)

    def forward(self, x, modulation, context, mask):
        """``modulation``: the scale and shift ``[2, width]`` of the AdaLayerNorm; ``context``: the
        cross-attention context or its keys and values, None to self-attend."""
        dtype = self.ff.fc1.weight.dtype
        h = layer_norm(x, (self.width,), eps=EPS) * (1.0 + modulation[0]) + modulation[1]
        h = h.to(dtype)
        attn = self.attn(h, h if context is None else context, mask)
        x = x + (attn.float() + self.attn.out_bias)
        h = layer_norm(x, (self.width,), eps=EPS).to(dtype)
        return x + (self.ff(h).float() + self.ff.fc2_bias)


class ActionDenoiser(nn.Module):
    """One denoising step of the action head, as one graph.

    ``config`` is the ``Gr00tN1d7Config`` and ``embodiment_id`` the row of the embodiment-specific
    layers to load. ``image_starts`` is the index of each image's first token in vl_embeds and
    ``image_tokens`` the number of tokens of an image; :meth:`cross_keys` splits the rows by them.
    """

    def __init__(
        self,
        config,
        embodiment_id: int,
        dtype: torch.dtype,
        image_starts: tuple[int, ...],
        image_tokens: int,
    ):
        super().__init__()
        cfg = config.diffusion_model_cfg
        heads, head_dim = cfg["num_attention_heads"], cfg["attention_head_dim"]
        self.width = width = heads * head_dim
        if width != config.input_embedding_dim:
            raise ValueError(
                f"the DiT is {width} wide, the action tokens {config.input_embedding_dim}"
            )
        self.embodiment_id = embodiment_id
        self.image_starts = tuple(image_starts)
        self.image_tokens = image_tokens
        self.horizon = config.action_horizon
        self.text_every = 2 * config.attend_text_every_n_blocks
        self.dt = 1.0 / config.num_inference_timesteps
        action_dim, hidden = config.max_action_dim, config.hidden_size
        self.action1 = nn.Linear(action_dim, width, dtype=dtype)
        self.action2 = nn.Linear(2 * width, width, dtype=dtype)
        self.action3 = nn.Linear(width, width, dtype=dtype)
        self.position_embedding = nn.Parameter(
            torch.zeros(self.horizon, width, dtype=torch.float32)
        )
        self.blocks = nn.ModuleList(
            [
                _DiTBlock(
                    width, None if i % 2 else config.backbone_embedding_dim, heads, head_dim, dtype
                )
                for i in range(cfg["num_layers"])
            ]
        )
        self.proj_out = nn.Linear(width, cfg["output_dim"], dtype=dtype)
        self.decode1 = nn.Linear(cfg["output_dim"], hidden, dtype=dtype)
        self.decode2 = nn.Linear(hidden, action_dim, dtype=dtype)

    def _tokens(self, x_t, time, state):
        """The DiT's input ``[1, 1 + H, width]`` (float32): the state token and the encoded noisy
        actions."""
        dtype = self.action1.weight.dtype
        time = time.to(dtype).expand(1, self.horizon, self.width)
        actions = torch.cat([self.action1(x_t.to(dtype)), time], dim=-1)
        actions = self.action3(silu(self.action2(actions))).float() + self.position_embedding
        return torch.cat([state, actions], dim=1)

    def _decode(self, x, final):
        """The DiT's output tokens -> the flow velocity ``[1, H, action_dim]`` (float32); ``final``
        is the scale and shift of the last norm."""
        x = layer_norm(x, (self.width,), eps=FINAL_EPS) * (1.0 + final[0]) + final[1]
        x = self.decode2(relu(self.decode1(self.proj_out(x.to(self.action1.weight.dtype)))))
        return x[:, -self.horizon :].float()

    def velocity(self, x_t, time, modulations, state, vl_embeds, text_mask, image_mask):
        """The flow velocity ``[1, H, action_dim]`` (float32) of noisy actions ``x_t``.

        time: this step's action-encoder timestep embedding ``[1, 1, width]``; modulations: its
        AdaLayerNorm scales and shifts ``[depth + 1, 2, width]``, both float32 from
        :class:`TimeConditioning`; state and vl_embeds: from :class:`FeatureEncoder`; text_mask and
        image_mask: additive ``[1, 1, 1, L]`` float32, the real text tokens and the image tokens.
        """
        x = self._tokens(x_t, time, state)
        context = vl_embeds.to(self.action1.weight.dtype)
        for i, block in enumerate(self.blocks):
            if i % 2:
                x = block(x, modulations[i], None, None)
            else:
                mask = image_mask if i % self.text_every else text_mask
                x = block(x, modulations[i], context, mask)
        return self._decode(x, modulations[len(self.blocks)])

    def forward(self, x_t, time, modulations, state, vl_embeds, text_mask, image_mask):
        """One Euler step: ``x_t + dt * velocity``."""
        return x_t + self.dt * self.velocity(
            x_t, time, modulations, state, vl_embeds, text_mask, image_mask
        )

    def cross_keys(self, vl_embeds):
        """vl_embeds ``[1, L, W]`` -> the cross-attending blocks' keys and values over the rows they
        attend to, in the weight dtype: text keys and text values ``[blocks, 1, heads, T, head_dim]``
        of the T rows that are not image tokens, image keys and image values
        ``[blocks, 1, heads, I, head_dim]`` of the I image tokens."""
        text, image, end = [], [], 0
        for start in self.image_starts:
            text.append(vl_embeds[:, end:start])
            end = start + self.image_tokens
            image.append(vl_embeds[:, start:end])
        dtype = self.action1.weight.dtype
        text = torch.cat([*text, vl_embeds[:, end:]], dim=1).to(dtype)
        image = torch.cat(image, dim=1).to(dtype)
        text_kv, image_kv = [], []
        for i in range(0, len(self.blocks), 2):
            if i % self.text_every:
                image_kv.append(self.blocks[i].attn.keys_values(image))
            else:
                text_kv.append(self.blocks[i].attn.keys_values(text))
        return tuple(torch.stack(part) for part in (*zip(*text_kv), *zip(*image_kv)))

    def cached_step(
        self,
        x_t,
        time,
        modulations,
        state,
        text_keys,
        text_values,
        image_keys,
        image_values,
        text_mask,
    ):
        """One Euler step on the keys and values of :meth:`cross_keys`, with ``x_t``, ``time``,
        ``modulations`` and ``state`` as in :meth:`velocity`; text_mask: additive ``[1, 1, 1, T]``
        float32, the real text rows. The image rows are all real, so they take no mask."""
        x = self._tokens(x_t, time, state)
        for i, block in enumerate(self.blocks):
            text = i // self.text_every
            if i % 2:
                x = block(x, modulations[i], None, None)
            elif i % self.text_every:
                # The even blocks before block i, less the text blocks among them.
                image = i // 2 - text - 1
                x = block(x, modulations[i], (image_keys[image], image_values[image]), None)
            else:
                x = block(x, modulations[i], (text_keys[text], text_values[text]), text_mask)
        return x_t + self.dt * self._decode(x, modulations[len(self.blocks)])

    def load_weights(self, checkpoint: Gr00tCheckpoint) -> None:
        """Load the action encoder, the DiT blocks and the action decoder. The timestep encoder
        and the AdaLayerNorm projections stay on the host, in :class:`TimeConditioning`."""
        row = self.embodiment_id
        state = {
            **_embodiment_linear(checkpoint, "action_encoder.W1", "action1", row),
            **_embodiment_linear(checkpoint, "action_encoder.W2", "action2", row),
            **_embodiment_linear(checkpoint, "action_encoder.W3", "action3", row),
            **_embodiment_linear(checkpoint, "action_decoder.layer1", "decode1", row),
            **_embodiment_linear(checkpoint, "action_decoder.layer2", "decode2", row),
            "position_embedding": checkpoint.rows(
                HEAD + "position_embedding.weight", 0, self.horizon
            ),
            "proj_out.weight": checkpoint.tensor(HEAD + "model.proj_out_2.weight"),
            "proj_out.bias": checkpoint.tensor(HEAD + "model.proj_out_2.bias"),
        }
        for i in range(len(self.blocks)):
            src, dst = f"{HEAD}model.transformer_blocks.{i}.", f"blocks.{i}."
            state.update(_block_shards(checkpoint, src, dst, 0, 1))
        assign(self, state)


def require_image_blocks(config) -> None:
    """Raise unless a DiT block of ``config`` cross-attends to the image tokens:
    :meth:`ActionDenoiser.cross_keys` gives the keys and values of the text blocks and of the
    image blocks, and :meth:`ActionDenoiser.cached_step` takes both."""
    text_every = 2 * config.attend_text_every_n_blocks
    depth = config.diffusion_model_cfg["num_layers"]
    if not any(i % text_every for i in range(0, depth, 2)):
        raise ValueError(
            "cross_attention_kv_cache needs a DiT block that attends to the image tokens; with "
            f"attend_text_every_n_blocks {config.attend_text_every_n_blocks} and {depth} blocks "
            "every cross-attending block attends to the text"
        )


def _embodiment_linear(checkpoint: Gr00tCheckpoint, src: str, dst: str, row: int) -> dict:
    """Row ``row`` of a category-specific linear layer (``W`` ``[C, in, out]``, ``b`` ``[C, out]``) as
    the weight and bias of an ``nn.Linear``."""
    weight = checkpoint.rows(f"{HEAD}{src}.W", row, row + 1)[0]
    bias = checkpoint.rows(f"{HEAD}{src}.b", row, row + 1)[0]
    return {dst + ".weight": weight.t().contiguous(), dst + ".bias": bias}


def _block_shards(checkpoint: Gr00tCheckpoint, src: str, dst: str, rank: int, tp: int) -> dict:
    """The TP-sharded projections of one transformer block: columns of q, k, v and the
    feed-forward's first projection, rows of to_out and the second projection."""
    state = {}
    for proj in ("to_q", "to_k", "to_v"):
        for part in ("weight", "bias"):
            state[f"{dst}attn.{proj}.{part}"] = checkpoint.shard(
                f"{src}attn1.{proj}.{part}", 0, rank, tp
            )
    state[dst + "attn.to_out.weight"] = checkpoint.shard(src + "attn1.to_out.0.weight", 1, rank, tp)
    state[dst + "attn.out_bias"] = checkpoint.tensor(src + "attn1.to_out.0.bias")
    state[dst + "ff.fc1.weight"] = checkpoint.shard(src + "ff.net.0.proj.weight", 0, rank, tp)
    state[dst + "ff.fc1.bias"] = checkpoint.shard(src + "ff.net.0.proj.bias", 0, rank, tp)
    state[dst + "ff.fc2.weight"] = checkpoint.shard(src + "ff.net.2.weight", 1, rank, tp)
    state[dst + "ff.fc2_bias"] = checkpoint.tensor(src + "ff.net.2.bias")
    return state


class TimeConditioning:
    """The timestep-dependent tensors of the action head, computed on the host.

    The denoising timesteps are fixed by the checkpoint's number of steps, and a timestep enters
    the head only through the action encoder's embedding and the DiT's AdaLayerNorms. So the two
    sinusoidal embeddings, the timestep MLP and the norms' projections run here in float32, once.
    """

    def __init__(self, checkpoint: Gr00tCheckpoint, config):
        self._checkpoint = checkpoint
        self.depth = config.diffusion_model_cfg["num_layers"]
        self.width = config.input_embedding_dim
        self.steps = config.num_inference_timesteps
        self.buckets = config.num_timestep_buckets

    def schedule(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Each step's action-encoder embedding ``[1, 1, width]`` and modulations
        ``[depth + 1, 2, width]`` (scale and shift per block, the final norm last)."""
        from diffusers.models.embeddings import get_timestep_embedding
        from torch.nn.functional import linear
        from vllm_omni.diffusion.utils.flow_matching import SinusoidalPositionalEncoding

        def weight(name):
            return self._checkpoint.tensor(HEAD + "model." + name).to(torch.float32)

        def project(x, name):
            return linear(x, weight(name + ".weight"), weight(name + ".bias"))

        # The same integer timesteps as the reference sampler.
        timesteps = torch.tensor([step * self.buckets // self.steps for step in range(self.steps)])
        times = SinusoidalPositionalEncoding(self.width)(timesteps[:, None])
        emb = get_timestep_embedding(
            timesteps, TIME_CHANNELS, flip_sin_to_cos=True, downscale_freq_shift=1
        )
        embedder = "timestep_encoder.timestep_embedder."
        cond = silu(project(silu(project(emb, embedder + "linear_1")), embedder + "linear_2"))
        mods = [project(cond, f"transformer_blocks.{i}.norm1.linear") for i in range(self.depth)]
        # The final norm's projection gives the shift first.
        shift, scale = project(cond, "proj_out_1").chunk(2, dim=1)
        mods = torch.stack([*mods, torch.cat([scale, shift], dim=1)], dim=1)
        mods = mods.view(self.steps, self.depth + 1, 2, self.width)
        return [
            (times[step][None].contiguous(), mods[step].contiguous()) for step in range(self.steps)
        ]
