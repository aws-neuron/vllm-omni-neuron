# SPDX-License-Identifier: Apache-2.0
"""The LTX-2.3 embeddings processor on Neuron: the Gemma features and the video / audio connectors.

It computes the same result as ltx_core EmbeddingsProcessor.process_hidden_states for one prompt:
the V2 feature extractor of the 22B model, then the two Embeddings1DConnector. It runs in the
dtype of its weights. ``ltx2_neuron_text_encoder`` uses the encoder dtype (bf16 by default).

* Features: the processor applies a per-token RMS norm to each Gemma hidden state, and flattens
  the result to [T, 3840 * 49]. The video and the audio aggregate_embed linears then take this
  input. ``ws`` ranks split the input dimension: rank r holds the hidden channels
  [r * 3840 / ws, (r + 1) * 3840 / ws) of each hidden state. One all-reduce over
  ``world_group`` adds the partial products.
* Connectors: the padded positions take the learnable registers. Then 8 transformer blocks and
  a final RMS norm follow. Each block has a self attention (q/k RMS norm, split RoPE and one
  gate for each head) and a GELU feed-forward. ``tp`` ranks split the heads and the
  feed-forward. With pp > 1, the ranks with the same TP rank also split the blocks into
  stages, as in ``ltx2_gemma_te``.
* Output: the ranks with the same index in the feature split run one copy of the
  connectors, so each index has its own copy. The all-reduces of the copies can add the
  partial results in different orders, and the copies can then differ by rounding. Each rank
  returns the output of the rank with index 0 in both splits (``_from_owner``), bit for bit.
  Thus each DiT rank gets the same context.

The Gemma hidden states come right-padded to a bucket length L with n real tokens. The features
of the real tokens are the same as with the left padding of ltx_core. The connector input is
also the same: the real tokens first, then the registers up to 1024 positions.

``ltx2_neuron_text_encoder`` runs it with ``ws`` set to the DiT TP size and ``tp`` set to the
size of the SP x guidance grid.
"""
# Adapted from vllm_neuron/model/ltx2/text_connector.py of vllm-neuron at commit 7a134e1ed2.

import math
from typing import Callable

import torch
import torch.nn as nn

from vllm_omni_neuron.diffusion.models.ltx2.ltx2_gemma_te import HIDDEN, N_LAYERS

N_HS = N_LAYERS + 1  # Gemma hidden states: the embeddings and the 48 layer outputs
SEQ = 1024  # connector length (the tokenizer max length)
N_REGISTERS = 128
EPS = 1e-6
CONNECTOR_LAYERS = 8
VIDEO = dict(dim=4096, heads=32, head_dim=128)
AUDIO = dict(dim=2048, heads=32, head_dim=64)
ROPE_THETA = 10000.0
ROPE_MAX_POS = [4096]


def _gelu_tanh(x):
    # Use the formula of gelu(approximate="tanh"), not F.gelu. See ltx2_gemma_te._gelu_tanh
    # for the reason.
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))


def _rms(x):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)


def connector_rope(dim: int, heads: int) -> tuple[torch.Tensor, torch.Tensor]:
    """cos/sin [1, heads, SEQ, head_dim / 2] of the connector, as Embeddings1DConnector computes them.

    The frequencies are the fp32 values of ltx_core. The function computes cos and sin in fp64 and
    rounds them to fp32. For these arguments, the first fp32 torch.cos call of a CPU process can be
    wrong by 1.5e-4.
    """
    from ltx_core.model.transformer.rope import generate_freq_grid_np, generate_freqs

    grid = torch.arange(SEQ, dtype=torch.float32)[None, None, :]
    freqs = generate_freqs(generate_freq_grid_np(ROPE_THETA, 1, dim), grid, ROPE_MAX_POS, False)
    assert freqs.shape[-1] == dim // 2
    out = []
    for f in (freqs.double().cos(), freqs.double().sin()):
        out.append(f.float().reshape(1, SEQ, heads, -1).transpose(1, 2).contiguous())
    return out[0], out[1]


class _Block(nn.Module):
    """One _BasicTransformerBlock1D with the heads and the feed-forward split over tp ranks."""

    def __init__(self, dim: int, heads: int, head_dim: int, tp: int):
        super().__init__()
        self.dim, self.hl, self.hd, self.inner = dim, heads // tp, head_dim, heads * head_dim
        inner = self.hl * head_dim
        self.to_q = nn.Linear(dim, inner)
        self.to_k = nn.Linear(dim, inner)
        self.to_v = nn.Linear(dim, inner)
        self.q_norm = nn.Parameter(torch.ones(inner))
        self.k_norm = nn.Parameter(torch.ones(inner))
        self.to_gate_logits = nn.Linear(dim, self.hl)
        self.to_out = nn.Linear(inner, dim, bias=False)
        self.to_out_bias = nn.Parameter(torch.zeros(dim))
        self.ff_in = nn.Linear(dim, 4 * dim // tp)
        self.ff_out = nn.Linear(4 * dim // tp, dim, bias=False)
        self.ff_out_bias = nn.Parameter(torch.zeros(dim))

    def _qk_norm(self, x, w, reduce):
        # RMSNorm over the full inner dimension: the TP all-reduce adds the partial sums of squares.
        ss = reduce(x.pow(2).sum(-1, keepdim=True))
        return x * torch.rsqrt(ss / self.inner + EPS) * w

    def forward(self, x, cos, sin, reduce: Callable):
        b, t, _ = x.shape
        h = _rms(x)
        q = self._qk_norm(self.to_q(h), self.q_norm, reduce)
        k = self._qk_norm(self.to_k(h), self.k_norm, reduce)
        v = self.to_v(h)
        q, k, v = (y.view(b, t, self.hl, self.hd).transpose(1, 2) for y in (q, k, v))
        q, k = (self._rope(y, cos, sin) for y in (q, k))
        scores = torch.matmul(q, k.transpose(-1, -2)) * (self.hd**-0.5)
        a = torch.matmul(torch.softmax(scores, dim=-1), v)  # [b, hl, t, hd]
        gates = 2.0 * torch.sigmoid(self.to_gate_logits(h))  # [b, t, hl]
        a = a.transpose(1, 2) * gates.unsqueeze(-1)
        x = x + reduce(self.to_out(a.reshape(b, t, self.hl * self.hd))) + self.to_out_bias
        h = _rms(x)
        return x + reduce(self.ff_out(_gelu_tanh(self.ff_in(h)))) + self.ff_out_bias

    @staticmethod
    def _rope(x, cos, sin):
        # Split RoPE (ltx_core apply_split_rotary_emb): the halves of each head rotate together.
        half = x.shape[-1] // 2
        x1, x2 = x[..., :half], x[..., half:]
        return torch.cat((x1 * cos - sin * x2, x2 * cos + sin * x1), dim=-1)


class EmbeddingsProcessorTP(nn.Module):
    """Gemma hidden states [49, 1, L, 3840] and n -> (video [1, 1024, 4096], audio [1, 1024, 2048]).

    ``ws`` ranks split the feature input channels, and ``rank`` is the index of this rank in
    them. ``world_group`` is the all-reduce group of the features. ``tp`` ranks split the
    connector heads and the feed-forward, and ``tp_rank`` is the index of this rank in them.
    ``tp_group`` is the all-reduce group of the connectors. ``pp`` stages split the blocks,
    ``pp_rank`` is the stage of this rank, and ``pp_group`` is the all-reduce group of the
    stages. ``all_reduce(x, group)`` adds ``x`` over a group.
    """

    def __init__(
        self,
        *,
        ws: int,
        rank: int,
        tp: int,
        tp_group,
        pp: int,
        pp_rank: int,
        pp_group,
        world_group,
        all_reduce: Callable,
        tp_rank: int | None = None,
    ):
        super().__init__()
        assert HIDDEN % ws == 0 and CONNECTOR_LAYERS % pp == 0
        self.ws, self.rank, self.tp, self.pp, self.pp_rank = ws, rank, tp, pp, pp_rank
        # Index of this rank in its TP group (default rank % tp, the DiT TP layout).
        self.tp_rank = (rank % tp if tp > 1 else 0) if tp_rank is None else tp_rank
        self._tp_group, self._pp_group, self._world_group, self._all_reduce = (
            tp_group,
            pp_group,
            world_group,
            all_reduce,
        )
        k = HIDDEN // ws * N_HS
        self.video_embed = nn.Linear(k, VIDEO["dim"], bias=False)
        self.video_embed_bias = nn.Parameter(torch.zeros(VIDEO["dim"]))
        self.audio_embed = nn.Linear(k, AUDIO["dim"], bias=False)
        self.audio_embed_bias = nn.Parameter(torch.zeros(AUDIO["dim"]))
        per = CONNECTOR_LAYERS // pp
        self.video_blocks = nn.ModuleList([_Block(**VIDEO, tp=tp) for _ in range(per)])
        self.audio_blocks = nn.ModuleList([_Block(**AUDIO, tp=tp) for _ in range(per)])
        self.video_registers = nn.Parameter(torch.zeros(N_REGISTERS, VIDEO["dim"]))
        self.audio_registers = nn.Parameter(torch.zeros(N_REGISTERS, AUDIO["dim"]))
        t = self.tp_rank
        for name, cfg in (("video", VIDEO), ("audio", AUDIO)):
            cos, sin = connector_rope(cfg["dim"], cfg["heads"])
            hl = cfg["heads"] // tp
            self.register_buffer(
                f"{name}_cos", cos[:, t * hl : (t + 1) * hl].contiguous(), persistent=False
            )
            self.register_buffer(
                f"{name}_sin", sin[:, t * hl : (t + 1) * hl].contiguous(), persistent=False
            )
        if pp > 1:
            self.register_buffer("stage_owner", torch.arange(pp) == pp_rank, persistent=False)
        # The rank whose connector output each rank keeps (see _from_owner). Keep it as data,
        # not as a graph constant, so that all ranks trace the same graph.
        self.register_buffer(
            "context_owner", torch.tensor(self.rank == 0 and self.tp_rank == 0), persistent=False
        )

    def _tp_reduce(self, x):
        return x if self.tp == 1 else self._all_reduce(x, self._tp_group)

    def _from_owner(self, x):
        """Return the ``x`` of the owner rank (``context_owner``) on each rank, bit for bit.

        The other ranks give zeros to the all-reduces, and the addition of a zero does not
        change a value. With pp > 1, ``connect`` gives the ranks of a stage group the same
        output, so the owner of each stage group gives the same result.
        """
        if self.ws == 1 and self.tp == 1:
            return x
        x = torch.where(self.context_owner, x, torch.zeros_like(x))
        if self.ws > 1:
            x = self._all_reduce(x, self._world_group)
        if self.tp > 1:
            x = self._all_reduce(x, self._tp_group)
        return x

    @staticmethod
    def _with_registers(x, registers, n):
        # The real tokens stay at the start. Position p >= n takes register p % 128.
        pos = torch.arange(SEQ, device=x.device)[None, :, None]
        x = torch.nn.functional.pad(x, (0, 0, 0, SEQ - x.shape[1]))
        return torch.where(pos < n, x, registers.repeat(SEQ // N_REGISTERS, 1)[None])

    def features(self, hs, n):
        """Gemma hidden states [49, 1, L, D] and n -> the connector inputs [1, 1024, dim] (video, audio)."""
        # Normalize each hidden state of each token by its RMS over D. Then take the channels of
        # this rank from the flattened features.
        _, b, length, _ = hs.shape
        normed = hs * torch.rsqrt(hs.pow(2).mean(-1, keepdim=True) + EPS)
        d = HIDDEN // self.ws
        part = (
            normed[..., self.rank * d : (self.rank + 1) * d]
            .permute(1, 2, 3, 0)
            .reshape(b, length, d * N_HS)
        )
        video = self._all_reduce(
            self.video_embed(part * math.sqrt(VIDEO["dim"] / HIDDEN)), self._world_group
        )
        audio = self._all_reduce(
            self.audio_embed(part * math.sqrt(AUDIO["dim"] / HIDDEN)), self._world_group
        )
        video = self._with_registers(video + self.video_embed_bias, self.video_registers, n)
        audio = self._with_registers(audio + self.audio_embed_bias, self.audio_registers, n)
        return video, audio

    def connect(self, video, audio):
        """The two connectors, one stage at a time. Each rank holds len(video_blocks) blocks of each."""
        for s in range(self.pp):
            for vb, ab in zip(self.video_blocks, self.audio_blocks):
                video = vb(video, self.video_cos, self.video_sin, self._tp_reduce)
                audio = ab(audio, self.audio_cos, self.audio_sin, self._tp_reduce)
            if self.pp > 1:
                own = self.stage_owner[s]
                video = self._all_reduce(
                    torch.where(own, video, torch.zeros_like(video)), self._pp_group
                )
                audio = self._all_reduce(
                    torch.where(own, audio, torch.zeros_like(audio)), self._pp_group
                )
        # Give each rank the output of one copy of the connectors (see the module docstring).
        return self._from_owner(_rms(video)), self._from_owner(_rms(audio))

    def forward(self, hs, n):
        return self.connect(*self.features(hs, n))


def load_processor_shard(model: EmbeddingsProcessorTP, checkpoint_path: str):
    """Load this rank's shard of the embeddings processor from the LTX-2 checkpoint.

    The function reads the weights as fp32. ``load_state_dict`` then casts them to the dtype of
    the parameters of ``model``. The RoPE buffers stay fp32. Cast the result with ``.to(dtype)``
    to run all of it in ``dtype``.
    """
    from safetensors import safe_open

    tp, t = model.tp, model.tp_rank
    d = HIDDEN // model.ws
    sd = {}
    with safe_open(checkpoint_path, "pt") as h:

        def get(name, rows=None, cols=None):
            sl = h.get_slice(name)
            if rows is None and cols is None:
                return h.get_tensor(name).float()
            if rows is not None:
                n = sl.get_shape()[0] // tp
                return sl[t * n : (t + 1) * n].float()
            n = sl.get_shape()[1] // tp
            return sl[:, t * n : (t + 1) * n].float()

        for name in ("video", "audio"):
            w = h.get_slice(f"text_embedding_projection.{name}_aggregate_embed.weight")
            # The input index is c * 49 + l (hidden channel c, hidden state l): this rank's channels are
            # one contiguous column range.
            sd[f"{name}_embed.weight"] = w[
                :, model.rank * d * N_HS : (model.rank + 1) * d * N_HS
            ].float()
            sd[f"{name}_embed_bias"] = get(f"text_embedding_projection.{name}_aggregate_embed.bias")
            p = f"model.diffusion_model.{name}_embeddings_connector."
            sd[f"{name}_registers"] = get(p + "learnable_registers")
            per = len(model.video_blocks)
            for j in range(per):
                q, r = f"{name}_blocks.{j}.", f"{p}transformer_1d_blocks.{model.pp_rank * per + j}."
                for x in ("to_q", "to_k", "to_v"):
                    sd[q + x + ".weight"] = get(r + f"attn1.{x}.weight", rows=True)
                    sd[q + x + ".bias"] = get(r + f"attn1.{x}.bias", rows=True)
                sd[q + "q_norm"] = get(r + "attn1.q_norm.weight", rows=True)
                sd[q + "k_norm"] = get(r + "attn1.k_norm.weight", rows=True)
                sd[q + "to_gate_logits.weight"] = get(r + "attn1.to_gate_logits.weight", rows=True)
                sd[q + "to_gate_logits.bias"] = get(r + "attn1.to_gate_logits.bias", rows=True)
                sd[q + "to_out.weight"] = get(r + "attn1.to_out.0.weight", cols=True)
                sd[q + "to_out_bias"] = get(r + "attn1.to_out.0.bias")
                sd[q + "ff_in.weight"] = get(r + "ff.net.0.proj.weight", rows=True)
                sd[q + "ff_in.bias"] = get(r + "ff.net.0.proj.bias", rows=True)
                sd[q + "ff_out.weight"] = get(r + "ff.net.2.weight", cols=True)
                sd[q + "ff_out_bias"] = get(r + "ff.net.2.bias")
    model.load_state_dict(sd, strict=True)
    return model
