# SPDX-License-Identifier: Apache-2.0
"""YuE2-3B's acoustic transformer (NAR flow matching) as static Neuron graphs.

YuE2 is a mixture of transformers over one Qwen3-class stack: every layer has an AR branch
(``self_attn`` / ``mlp``) that writes the song's codec tokens, and a NAR branch
(``nar_self_attn`` / ``nar_mlp``) that turns noise into acoustic latents with a 32-step
midpoint flow-matching ODE while attending to the AR tokens. The AR stage runs in
vLLM-Neuron; this module is the NAR half.

It follows upstream's ``CachedNAR`` (``vllm_omni.model_executor.models.yue2``):

* **prefill** - the AR prefix goes once through the AR branch and each layer's K and V are
  kept; they do not change during the ODE;
* **velocity** - one ODE evaluation runs the NAR positions through the NAR branch,
  attending to ``[cached AR K/V ; NAR K/V]``.

What differs is what a NeuronCore needs: shapes are fixed (the clip length is compiled in
and the AR prefix is padded to a bucket whose pad keys are masked), attention is explicit
matmul + additive mask, and the stack is cut into groups of layers because one graph over
all 28 layers of a 2.5-minute clip exceeds neuronx-cc's instruction limit (NCC_EBVF030).
Embedding lookup, the timestep embedding, RoPE tables and the two-line midpoint update run
on the host.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from vllm_omni_neuron.diffusion.models.yue2.stage_input import CODEC_OFFSET, CODEC_SIZE, MUSIC_END

LATENT_DIM = 64
ODE_STEPS = 32
# Large enough to zero a masked key after softmax, small enough to stay finite in FP32.
MASKED = -1e9


class Yue2RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (
            x
            * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype)
            * self.weight
        )


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """RoPE for x [T, heads, dim] with cos / sin [T, dim / 2]."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    cos, sin = cos[:, None, :].to(x.dtype), sin[:, None, :].to(x.dtype)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


def rotary_tables(
    positions: torch.Tensor, head_dim: int, base: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """cos / sin [T, head_dim / 2] in FP32 on the host."""
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    angles = positions.float().unsqueeze(-1) * inv_freq
    return angles.cos(), angles.sin()


class Yue2Attention(nn.Module):
    """Projections and q / k norms of one branch; the attention itself is `attend`."""

    def __init__(self, config: dict):
        super().__init__()
        hidden = config["hidden_size"]
        self.heads, self.kv_heads = config["num_attention_heads"], config["num_key_value_heads"]
        self.head_dim = config["head_dim"]
        self.q_proj = nn.Linear(hidden, self.heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(hidden, self.kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(hidden, self.kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.heads * self.head_dim, hidden, bias=False)
        self.q_norm = Yue2RMSNorm(self.head_dim, config["rms_norm_eps"])
        self.k_norm = Yue2RMSNorm(self.head_dim, config["rms_norm_eps"])

    def project_qkv(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        """x [T, hidden] -> q [T, H, D], k and v [T, Hkv, D], with q / k normed and rotated."""
        tokens = x.shape[0]
        q = self.q_norm(self.q_proj(x).reshape(tokens, self.heads, self.head_dim))
        k = self.k_norm(self.k_proj(x).reshape(tokens, self.kv_heads, self.head_dim))
        v = self.v_proj(x).reshape(tokens, self.kv_heads, self.head_dim)
        return apply_rotary(q, cos, sin), apply_rotary(k, cos, sin), v


class Yue2MLP(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        hidden, inner = config["hidden_size"], config["intermediate_size"]
        self.gate_proj = nn.Linear(hidden, inner, bias=False)
        self.up_proj = nn.Linear(hidden, inner, bias=False)
        self.down_proj = nn.Linear(inner, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Yue2Layer(nn.Module):
    """One layer with both branches, named as in the checkpoint (``model.layers.N.*``)."""

    def __init__(self, config: dict):
        super().__init__()
        eps = config["rms_norm_eps"]
        self.input_layernorm = Yue2RMSNorm(config["hidden_size"], eps)
        self.self_attn = Yue2Attention(config)
        self.post_attention_layernorm = Yue2RMSNorm(config["hidden_size"], eps)
        self.mlp = Yue2MLP(config)
        self.nar_input_layernorm = Yue2RMSNorm(config["hidden_size"], eps)
        self.nar_self_attn = Yue2Attention(config)
        self.nar_pre_mlp_layernorm = Yue2RMSNorm(config["hidden_size"], eps)
        self.nar_mlp = Yue2MLP(config)


class Yue2Backbone(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        self.layers = nn.ModuleList(Yue2Layer(config) for _ in range(config["num_hidden_layers"]))
        self.norm = Yue2RMSNorm(config["hidden_size"], config["rms_norm_eps"])


class Yue2TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.frequency_embedding_size = frequency_embedding_size

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.frequency_embedding_size // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32) / half)
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        return self.mlp(torch.cat([torch.cos(args), torch.sin(args)], dim=-1))


class Yue2AcousticModel(nn.Module):
    """The checkpoint's layers plus the latent projections, named as in the checkpoint.

    ``embed_tokens``, ``latent_pos_embed`` and ``time_embedder`` are host-side tables and
    are not part of this module; see `Yue2NAR`.
    """

    def __init__(self, config: dict):
        super().__init__()
        self.model = Yue2Backbone(config)
        self.vae2llm = nn.Linear(LATENT_DIM, config["hidden_size"])
        self.llm2vae = nn.Linear(config["hidden_size"], LATENT_DIM)


def attend_causal(q, k, v, mask, tile: int):
    """Causal grouped-query attention over the padded AR prefix, tiled over the query rows.

    q [T, H, D]; k, v [T, Hkv, D]; mask additive FP32 [T, T]. Query head h reads K/V head
    h // (H / Hkv). A tile ending at row e only multiplies the first e keys: the rest are
    masked for every row of the tile anyway.
    """
    groups = q.shape[1] // k.shape[1]
    qh = q.transpose(0, 1)
    kh = k.transpose(0, 1).repeat_interleave(groups, dim=0)
    vh = v.transpose(0, 1).repeat_interleave(groups, dim=0)
    scale = q.shape[-1] ** -0.5
    outputs = []
    for start in range(0, q.shape[0], tile):
        end = min(start + tile, q.shape[0])
        scores = torch.matmul(qh[:, start:end], kh[:, :end].transpose(1, 2)) * scale
        weights = torch.softmax(scores.float() + mask[start:end, :end], dim=-1).to(q.dtype)
        outputs.append(torch.matmul(weights, vh[:, :end]))
    return torch.cat(outputs, dim=1).transpose(0, 1)


def attend_keys(q, k, v, key_mask, tile: int):
    """Grouped-query attention with a per-key mask, without expanding K/V to the query heads.

    q [Tq, H, D] is stacked to [Hkv, G * Tq, D]: query head h = kv * G + g becomes rows
    g * Tq .. (g + 1) * Tq of K/V head kv, so each K/V head is multiplied once.
    key_mask is additive FP32 [1, Tk]. `tile` counts stacked rows.
    """
    rows, heads, dim = q.shape
    kv_heads = k.shape[1]
    stacked = q.transpose(0, 1).reshape(kv_heads, (heads // kv_heads) * rows, dim)
    keys = k.transpose(0, 1).transpose(1, 2)
    values = v.transpose(0, 1)
    scale = dim**-0.5
    outputs = []
    for start in range(0, stacked.shape[1], tile):
        scores = torch.matmul(stacked[:, start : start + tile], keys) * scale
        weights = torch.softmax(scores.float() + key_mask, dim=-1).to(q.dtype)
        outputs.append(torch.matmul(weights, values))
    return torch.cat(outputs, dim=1).reshape(heads, rows, dim).transpose(0, 1)


def attend_keys_flash(q, k, v, ar_k, ar_v, used_len):
    """`attend_keys` through vLLM-Neuron's ``flash_attention`` (nkilib's attention_cte).

    Three things of its contract match what the NAR needs, and remove work this file used to
    do by hand: grouped-query attention is native (the 16 query heads read the 8 K/V heads
    without a copy), the AR cache goes in as a prefix whose real length is a runtime tensor
    (``k_prior`` / ``prior_used_len``), so the bucket's padding never enters the softmax and
    needs no mask, and the softmax maximum is taken online, so no bound is involved.

    Prefix caching requires ``scale=1.0``, so the queries carry the scale.

    q [Tq, H, D]; k, v the NAR's own [Tn, Hkv, D]; ``ar_k`` the cached AR keys d-major
    [Hkv, D, ar_bucket] and ``ar_v`` token-major [Hkv, ar_bucket, D]; ``used_len`` the real
    prefix length, an int32 [1] tensor.

    Returns [Tq, H, D], as `attend_keys` does.
    """
    from vllm_neuron.functional.attention.attention_cte import flash_attention

    scale = q.shape[-1] ** -0.5
    out = flash_attention(
        (q.transpose(0, 1).float() * scale).to(q.dtype).contiguous(),  # [H, Tq, D]
        k.permute(1, 2, 0).contiguous(),  # d-major [Hkv, D, Tn]
        v.transpose(0, 1).contiguous(),  # [Hkv, Tn, D]
        scale=1.0,
        causal_mask=False,
        k_prior=ar_k,
        v_prior=ar_v,
        prior_used_len=used_len,
    )
    out = out[0] if isinstance(out, tuple) else out
    return out.transpose(0, 1)


class PrefillGroup(nn.Module):
    """AR branch over the padded prefix for a group of layers.

    Returns the hidden state for the next group and this group's K and V, [group, T, Hkv, D],
    or with `flash` d-major K [group, Hkv, D, T] and token-major V [group, Hkv, T, D] -- the
    layout `attend_keys_flash` passes as its prefix, transposed here inside the graph rather
    than on the host (which would hold both layouts of a ~1 GB cache at once).
    With `last` the final layer only projects its K/V: its output feeds nothing.
    """

    def __init__(self, layers, tile: int, last: bool = False, flash: bool = False):
        super().__init__()
        self.norms = nn.ModuleList(layer.input_layernorm for layer in layers)
        self.attns = nn.ModuleList(layer.self_attn for layer in layers)
        self.post_norms = nn.ModuleList(layer.post_attention_layernorm for layer in layers)
        self.mlps = nn.ModuleList(layer.mlp for layer in layers)
        self.tile, self.last = tile, last
        self.flash = flash

    def forward(self, x, cos, sin, causal_mask):
        keys, values = [], []
        final = len(self.norms) - 1
        for index, (norm, attn, post_norm, mlp) in enumerate(
            zip(self.norms, self.attns, self.post_norms, self.mlps)
        ):
            q, k, v = attn.project_qkv(norm(x), cos, sin)
            if self.flash:
                keys.append(k.permute(1, 2, 0).contiguous())
                values.append(v.transpose(0, 1).contiguous())
            else:
                keys.append(k)
                values.append(v)
            if self.last and index == final:
                break
            h = attend_causal(q, k, v, causal_mask, self.tile)
            x = x + attn.o_proj(h.flatten(1))
            x = x + mlp(post_norm(x))
        return x, torch.stack(keys), torch.stack(values)


class VelocityGroup(nn.Module):
    """NAR branch over the latent positions for a group of layers.

    The first group embeds the ODE state (``vae2llm`` + timestep + position embeddings); the
    last one applies the final norm and ``llm2vae`` and drops LATENT_START / LATENT_END.
    """

    def __init__(
        self,
        model: Yue2AcousticModel,
        layers,
        tile: int,
        pos_emb=None,
        last: bool = False,
        flash: bool = False,
    ):
        super().__init__()
        self.norms = nn.ModuleList(layer.nar_input_layernorm for layer in layers)
        self.attns = nn.ModuleList(layer.nar_self_attn for layer in layers)
        self.pre_mlp_norms = nn.ModuleList(layer.nar_pre_mlp_layernorm for layer in layers)
        self.mlps = nn.ModuleList(layer.nar_mlp for layer in layers)
        self.tile, self.first, self.last = tile, pos_emb is not None, last
        self.flash = flash
        if self.first:
            self.vae2llm = model.vae2llm
            self.register_buffer("pos_emb", pos_emb)
        if last:
            self.final_norm, self.llm2vae = model.model.norm, model.llm2vae

    def forward(self, x, time_emb, ar_k, ar_v, cos, sin, key_mask):
        """``key_mask`` is the additive [1, Sk] mask, or with ``flash`` the real prefix length
        as an int32 [1] tensor; with ``flash`` ``ar_k`` is d-major."""
        if self.first:
            x = self.vae2llm(F.pad(x, (0, 0, 1, 1))) + time_emb + self.pos_emb
        for index, (norm, attn, pre_mlp_norm, mlp) in enumerate(
            zip(self.norms, self.attns, self.pre_mlp_norms, self.mlps)
        ):
            q, k, v = attn.project_qkv(norm(x), cos, sin)
            if self.flash:
                h = attend_keys_flash(q, k, v, ar_k[index], ar_v[index], key_mask)
            else:
                h = attend_keys(
                    q, torch.cat((ar_k[index], k)), torch.cat((ar_v[index], v)), key_mask, self.tile
                )
            x = x + attn.o_proj(h.flatten(1))
            x = x + mlp(pre_mlp_norm(x))
        if self.last:
            return self.llm2vae(self.final_norm(x))[1:-1]
        return x


class Yue2NAR:
    """NAR synthesis for clips of exactly `frames` codec frames and AR prefixes up to `ar_bucket`.

    Build it on the host, then `to(device)` and `compile(...)`. `synthesize` returns the
    clip's latents, [frames, 64] FP32 on the host.
    """

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        frames: int,
        ar_bucket: int,
        dtype=torch.bfloat16,
        layers_per_graph: int = 7,
        query_tile: int = 1024,
        attention: str = "torch",
    ):
        from safetensors.torch import load_file

        checkpoint = Path(checkpoint)
        self.config = config = json.loads((checkpoint / "config.json").read_text())
        self.frames, self.ar_bucket, self.dtype = frames, ar_bucket, dtype
        self.nar_length = frames + 2  # LATENT_START + frames + LATENT_END
        if attention not in ("torch", "flash"):
            raise ValueError(f"attention must be 'torch' or 'flash', got {attention!r}")
        self.attention = attention
        if ar_bucket + self.nar_length > config["max_position_embeddings"]:
            raise ValueError("AR bucket + clip length exceeds the model context")

        state = load_file(str(checkpoint / "model.safetensors"))
        # Host-side tables: one embedding row per prefix token, the latent position rows of
        # this clip length, and the timestep MLP (one scalar per velocity evaluation).
        self.embed = state.pop("model.embed_tokens.weight")
        state.pop("lm_head.weight", None)  # the AR head; unused here
        local = torch.arange(self.nar_length).clamp(max=config["max_latent_frames"] - 1)
        pos_emb = state.pop("latent_pos_embed.pe")[local].to(dtype)
        self.time_embedder = Yue2TimestepEmbedder(config["hidden_size"])
        self.time_embedder.load_state_dict(
            {
                key.removeprefix("time_embedder."): state.pop(key).float()
                for key in list(state)
                if key.startswith("time_embedder.")
            }
        )
        # Explicit: the loader may construct pipelines under a non-FP32 default dtype.
        self.time_embedder = self.time_embedder.float().eval()
        self.timestep_shift = float(config.get("timestep_shift", 1.0))

        self.model = Yue2AcousticModel(config)
        self.model.load_state_dict(state)  # strict: every remaining tensor has a home
        self.model = self.model.to(dtype).eval()

        layers = list(self.model.model.layers)
        groups = [layers[i : i + layers_per_graph] for i in range(0, len(layers), layers_per_graph)]
        self.prefill = [
            PrefillGroup(
                group,
                query_tile // 2,
                last=index == len(groups) - 1,
                flash=attention == "flash",
            )
            for index, group in enumerate(groups)
        ]
        self.velocity = [
            VelocityGroup(
                self.model,
                group,
                query_tile,
                pos_emb if index == 0 else None,
                last=index == len(groups) - 1,
                flash=attention == "flash",
            )
            for index, group in enumerate(groups)
        ]
        bucket = torch.arange(ar_bucket)
        # Causal over the bucket. Pad rows sit after every real token, so no real row sees them.
        self.causal_mask = torch.where(bucket[None, :] <= bucket[:, None], 0.0, MASKED).float()
        self.device = torch.device("cpu")

    def to(self, device):
        self.device = torch.device(device)
        self.prefill = [group.to(self.device) for group in self.prefill]
        self.velocity = [group.to(self.device) for group in self.velocity]
        self.causal_mask = self.causal_mask.to(self.device)
        return self

    def compile(self, **kwargs):
        """Compile every group; `kwargs` are `torch.compile`'s (backend, options, ...)."""
        options = dict(kwargs.pop("options", None) or {})
        for family, groups in (("prefill", self.prefill), ("velocity", self.velocity)):
            for index, group in enumerate(groups):
                graph_options = {**options, "model_name": f"yue2_nar_{family}_{index}"}
                groups[index] = torch.compile(
                    group, fullgraph=True, dynamic=False, options=graph_options, **kwargs
                )
        return self

    def _time_emb(self, t: float) -> torch.Tensor:
        raw = torch.logit(torch.tensor(t, dtype=torch.float64)).clamp(-20, 20)
        sigma = torch.sigmoid(raw.float())
        shifted = self.timestep_shift * sigma / (1 + (self.timestep_shift - 1) * sigma)
        return self.time_embedder(shifted.expand(1)).to(self.dtype)

    @torch.no_grad()
    def synthesize(self, prefix, codec, seed: int) -> torch.Tensor:
        """prefix: the AR prompt ids up to and including MUSIC_START; codec: `frames` values in 0..32767."""
        if len(codec) != self.frames:
            raise ValueError(
                f"this pipeline is compiled for {self.frames} frames, got {len(codec)}"
            )
        if min(codec) < 0 or max(codec) >= CODEC_SIZE:
            raise ValueError("codec values are outside 0..32767")
        ar_tokens = [int(v) for v in prefix] + [int(v) + CODEC_OFFSET for v in codec] + [MUSIC_END]
        ar_length = len(ar_tokens)
        if ar_length > self.ar_bucket:
            raise ValueError(
                f"AR prefix of {ar_length} tokens exceeds the {self.ar_bucket}-token bucket"
            )
        head_dim, base = self.config["head_dim"], float(self.config["rope_theta"])

        # Same draw as upstream's song_chunks: the whole clip's noise, host FP32, one generator.
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        state = torch.randn(
            (self.frames, LATENT_DIM), dtype=torch.float32, device="cpu", generator=generator
        )

        ids = torch.tensor(ar_tokens + [0] * (self.ar_bucket - ar_length), dtype=torch.long)
        cos, sin = rotary_tables(torch.arange(self.ar_bucket), head_dim, base)
        x, cos, sin = self.embed[ids].to(self.device), cos.to(self.device), sin.to(self.device)
        cache = []
        for group in self.prefill:
            x, keys, values = group(x, cos, sin, self.causal_mask)
            cache.append((keys, values))

        # NAR positions continue the sequence right after the real prefix, not after the pad.
        cos, sin = rotary_tables(
            torch.arange(ar_length, ar_length + self.nar_length), head_dim, base
        )
        cos, sin = cos.to(self.device), sin.to(self.device)
        if self.attention == "flash":
            # The prefill graphs already emitted the prefix layout, so ``key_mask`` only
            # carries the real length: the bucket's padding is never read and needs no mask.
            key_mask = torch.tensor([ar_length], dtype=torch.int32).to(self.device)
        else:
            key_mask = torch.zeros((1, self.ar_bucket + self.nar_length), dtype=torch.float32)
            key_mask[:, ar_length : self.ar_bucket] = MASKED
            key_mask = key_mask.to(self.device)

        def velocity(state, t):
            x, time_emb = state.to(self.device), self._time_emb(t).to(self.device)
            for group, (keys, values) in zip(self.velocity, cache):
                x = group(x, time_emb, keys, values, cos, sin, key_mask)
            # Reading the result back also retires the executions queued for this evaluation.
            return x.cpu()

        dt = 1.0 / ODE_STEPS
        state = state.to(self.dtype)
        for index in range(ODE_STEPS):
            t = 1.0 - index * dt
            mid = state - velocity(state, t) * (dt / 2)
            state = state - velocity(mid, t - dt / 2) * dt
        result = state.float()
        if not torch.isfinite(result).all():
            raise FloatingPointError("acoustic flow matching produced non-finite latents")
        return result
