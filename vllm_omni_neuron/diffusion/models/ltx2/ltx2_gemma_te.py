# SPDX-License-Identifier: Apache-2.0
"""Gemma-3 12B text encoder for the LTX-2 prompt encoding on Neuron, with tensor parallelism.

The model computes the same 49 hidden states as the Gemma3 text model of transformers. These are
the token embeddings, the outputs of the first 47 layers and the final norm of the last layer.
The LTX-2 embeddings processor reads all of them.

Tensor parallelism: q/k/v, gate and up are column shards, o and down are row shards. An
all-reduce over the TP group follows each row shard. TP does not shard the norms, the embeddings
or RoPE.

Layer pipelining (pp > 1) lets Gemma stay resident next to the DiT. Each rank of a pp group holds
only N_LAYERS / pp layers, so each rank needs only 1/pp of the HBM for the layer weights. In stage
s, each rank runs its own layers. Then an all-reduce over the pp group keeps the result of the
rank that owns stage s, because the other ranks add zeros. Each rank runs the same graph, and the
compute on each rank is the same as with all the layers. With pp > 1, the caller looks up the
token embeddings on the host (``ltx2_neuron_text_encoder._HostEmbedding``), and the model takes
the embedded tokens.

The caller pads one prompt on the right to a fixed bucket length (see ``bucket_for``). The
attention is causal, so the real tokens do not see the pad tokens. Thus the pad tokens do not
change the hidden states of the real tokens.

The model multiplies the token embeddings by sqrt(HIDDEN) in fp32 and then casts them to the
weight dtype. ``ltx2_neuron_text_encoder`` runs this model in the vLLM-Omni workers.
"""

# Adapted from vllm_neuron/model/ltx2/gemma_te.py of vllm-neuron at commit 7a134e1ed2. This
# copy has no Gemma3TextEncoderWide and no embed_tokens_host.

from typing import Callable

import torch
import torch.nn as nn

# Gemma-3 12B (the LTX-2 text encoder). See ltx_core.text_encoders.gemma.config.
HIDDEN = 3840
INTER = 15360
N_LAYERS = 48
N_HEADS = 16
N_KV = 8
HEAD_DIM = 256
QUERY_PRE_ATTN_SCALAR = 256
EPS = 1e-6
VOCAB = 262208
ROPE_GLOBAL_THETA = 1_000_000.0
ROPE_GLOBAL_FACTOR = 8.0  # linear scaling of the full-attention layers
ROPE_LOCAL_THETA = 10_000.0
SLIDING_PATTERN = 6  # layer i is full attention if (i + 1) % 6 == 0, else sliding
SLIDING_WINDOW = 1024


def is_sliding(layer_idx: int) -> bool:
    """True if layer ``layer_idx`` uses the sliding-window attention (5 of each 6 layers)."""
    return (layer_idx + 1) % SLIDING_PATTERN != 0


def rope_tables(length: int, dtype: torch.dtype):
    """cos/sin [1, L, HEAD_DIM] for the full-attention and the sliding layers (transformers layout)."""
    pos = torch.arange(length, dtype=torch.float32)[None, :, None]
    out = {}
    for name, theta, factor in (
        ("full", ROPE_GLOBAL_THETA, ROPE_GLOBAL_FACTOR),
        ("sliding", ROPE_LOCAL_THETA, 1.0),
    ):
        inv = 1.0 / (theta ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.float32) / HEAD_DIM))
        inv = inv / factor
        freqs = pos * inv[None, None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        out[name] = (emb.cos().to(dtype), emb.sin().to(dtype))
    return out


class _RMSNorm(nn.Module):
    """Gemma RMSNorm: x * rsqrt(mean(x^2) + eps) * (1 + w), computed in fp32."""

    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        y = x.float()
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + EPS)
        return (y * (1.0 + self.weight.float())).type_as(x)


def _gelu_tanh(x):
    # Use the formula of gelu(approximate="tanh"), not F.gelu. libtorch_neuronx_lite replaces
    # F.gelu, and dynamo cannot trace the replacement in a fullgraph compile.
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))


def _rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class _Layer(nn.Module):
    def __init__(self, idx: int, tp: int):
        super().__init__()
        self.idx = idx
        self.hq = N_HEADS // tp
        self.hkv = N_KV // tp
        self.input_layernorm = _RMSNorm(HIDDEN)
        self.post_attention_layernorm = _RMSNorm(HIDDEN)
        self.pre_feedforward_layernorm = _RMSNorm(HIDDEN)
        self.post_feedforward_layernorm = _RMSNorm(HIDDEN)
        self.q_proj = nn.Linear(HIDDEN, self.hq * HEAD_DIM, bias=False)
        self.k_proj = nn.Linear(HIDDEN, self.hkv * HEAD_DIM, bias=False)
        self.v_proj = nn.Linear(HIDDEN, self.hkv * HEAD_DIM, bias=False)
        self.o_proj = nn.Linear(self.hq * HEAD_DIM, HIDDEN, bias=False)
        self.q_norm = _RMSNorm(HEAD_DIM)
        self.k_norm = _RMSNorm(HEAD_DIM)
        self.gate_proj = nn.Linear(HIDDEN, INTER // tp, bias=False)
        self.up_proj = nn.Linear(HIDDEN, INTER // tp, bias=False)
        self.down_proj = nn.Linear(INTER // tp, HIDDEN, bias=False)

    def forward(self, x, cos, sin, mask, reduce: Callable):
        b, seq, _ = x.shape
        h = self.input_layernorm(x)
        q = self.q_proj(h).view(b, seq, self.hq, HEAD_DIM).transpose(1, 2)
        k = self.k_proj(h).view(b, seq, self.hkv, HEAD_DIM).transpose(1, 2)
        v = self.v_proj(h).view(b, seq, self.hkv, HEAD_DIM).transpose(1, 2)
        q = self.q_norm(q)
        k = self.k_norm(k)
        c, s = cos.unsqueeze(1), sin.unsqueeze(1)
        q = q * c + _rotate_half(q) * s
        k = k * c + _rotate_half(k) * s
        rep = self.hq // self.hkv
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        scores = torch.matmul(q, k.transpose(-1, -2)).float() * (QUERY_PRE_ATTN_SCALAR**-0.5) + mask
        p = torch.softmax(scores, dim=-1).to(v.dtype)
        a = torch.matmul(p, v).transpose(1, 2).reshape(b, seq, self.hq * HEAD_DIM)
        a = reduce(self.o_proj(a))
        x = x + self.post_attention_layernorm(a)
        h = self.pre_feedforward_layernorm(x)
        m = self.down_proj(_gelu_tanh(self.gate_proj(h)) * self.up_proj(h))
        m = reduce(m)
        return x + self.post_feedforward_layernorm(m)


class Gemma3TextEncoderTP(nn.Module):
    """The Gemma-3 text model as one graph: the token ids [1, L] (pp == 1) or the embedded
    tokens [1, L, HIDDEN] (pp > 1) -> hidden states [49, 1, L, HIDDEN].

    ``tp`` ranks of ``tp_group`` split the heads and the MLP. ``pp`` ranks of ``pp_group``
    split the layers into stages, and ``pp_rank`` is the stage of this rank.
    ``all_reduce(x, group)`` adds ``x`` over a group.
    """

    def __init__(
        self,
        tp: int = 1,
        tp_group=None,
        all_reduce: Callable | None = None,
        pp: int = 1,
        pp_rank: int = 0,
        pp_group=None,
    ):
        super().__init__()
        assert N_HEADS % tp == 0 and N_KV % tp == 0 and INTER % tp == 0 and N_LAYERS % pp == 0
        self.tp = tp
        self.pp = pp
        self.pp_rank = pp_rank
        self._group = tp_group
        self._pp_group = pp_group
        self._all_reduce = all_reduce
        per = N_LAYERS // pp
        if pp == 1:
            self.embed_tokens = nn.Embedding(VOCAB, HIDDEN)
        else:
            # Keep the stage owner as data, not as a graph constant, so that all ranks trace
            # the same graph.
            self.register_buffer("stage_owner", torch.arange(pp) == pp_rank, persistent=False)
        self.layers = nn.ModuleList([_Layer(pp_rank * per + j, tp) for j in range(per)])
        self.norm = _RMSNorm(HIDDEN)

    def _reduce(self, x):
        if self.tp == 1 or self._all_reduce is None:
            return x
        return self._all_reduce(x, self._group)

    def forward(self, x, cos_full, sin_full, cos_sliding, sin_sliding, mask):
        """x: input_ids [1, L] (pp == 1) or the embedded tokens [1, L, HIDDEN] (pp > 1)."""
        if self.pp == 1:
            # Multiply the embedding by sqrt(3840) in fp32, then cast it to the weight dtype.
            # ltx2_neuron_text_encoder._HostEmbedding (pp > 1) embeds the tokens on the host in
            # the same way.
            x = (self.embed_tokens(x).float() * torch.tensor(HIDDEN**0.5, dtype=torch.float32)).to(
                self.embed_tokens.weight.dtype
            )
        per = len(self.layers)
        hs = [x]
        for s in range(self.pp):
            outs = []
            for j, layer in enumerate(self.layers):
                if is_sliding(s * per + j):
                    x = layer(x, cos_sliding, sin_sliding, mask, self._reduce)
                else:
                    x = layer(x, cos_full, sin_full, mask, self._reduce)
                outs.append(x)
            if self.pp > 1:
                # Keep the result of the owner. Use torch.where, not a multiply, so that an inf or a
                # NaN of another rank cannot leak.
                y = torch.stack(outs, dim=0)
                y = self._all_reduce(
                    torch.where(self.stage_owner[s], y, torch.zeros_like(y)), self._pp_group
                )
                outs = list(y.unbind(0))
                x = outs[-1]
            hs.extend(outs)
        hs[-1] = self.norm(x)
        return torch.stack(hs, dim=0)


def _weight_files(gemma_root: str):
    """({tensor name: safetensors file}, name prefix of the language model)."""
    import glob
    import json
    import os

    from safetensors import safe_open

    idx = glob.glob(os.path.join(gemma_root, "**", "model.safetensors.index.json"), recursive=True)
    if idx:
        with open(idx[0]) as fh:
            wmap = json.load(fh)["weight_map"]
        base = os.path.dirname(idx[0])
        files = {k: os.path.join(base, f) for k, f in wmap.items()}
    else:
        files = {}
        for f in glob.glob(os.path.join(gemma_root, "**", "*.safetensors"), recursive=True):
            with safe_open(f, "pt") as h:
                for k in h.keys():
                    files[k] = f
    pref = next(
        (
            p
            for p in ("language_model.model.", "model.language_model.", "model.")
            if any(k.startswith(p + "embed_tokens") for k in files)
        ),
        None,
    )
    if pref is None:
        raise ValueError(
            f"{gemma_root!r} has no Gemma embed_tokens weight. Give the Gemma-3 text "
            "encoder directory as gemma_root."
        )
    return files, pref


def load_gemma_shard(model: Gemma3TextEncoderTP, gemma_root: str, tp_rank: int, dtype: torch.dtype):
    """Load this rank's shard of the Gemma-3 weights (language model only): its TP slice of its layers."""
    from safetensors import safe_open

    files, pref = _weight_files(gemma_root)
    tp = model.tp
    handles = {}

    def get(name, dim=None):
        f = files[pref + name]
        h = handles.get(f) or handles.setdefault(f, safe_open(f, "pt"))
        if dim is None:
            return h.get_tensor(pref + name)
        sl = h.get_slice(pref + name)
        n = sl.get_shape()[dim] // tp
        return (
            sl[tp_rank * n : (tp_rank + 1) * n]
            if dim == 0
            else sl[:, tp_rank * n : (tp_rank + 1) * n]
        )

    sd = {"norm.weight": get("norm.weight")}
    if model.pp == 1:
        sd["embed_tokens.weight"] = get("embed_tokens.weight")
    for j, layer in enumerate(model.layers):
        p, q = f"layers.{layer.idx}.", f"layers.{j}."
        for n in (
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
            "self_attn.q_norm",
            "self_attn.k_norm",
        ):
            sd[q + n.split(".")[-1] + ".weight"] = get(p + n + ".weight")
        for n in ("q_proj", "k_proj", "v_proj"):
            sd[q + n + ".weight"] = get(p + "self_attn." + n + ".weight", 0)
        sd[q + "o_proj.weight"] = get(p + "self_attn.o_proj.weight", 1)
        sd[q + "gate_proj.weight"] = get(p + "mlp.gate_proj.weight", 0)
        sd[q + "up_proj.weight"] = get(p + "mlp.up_proj.weight", 0)
        sd[q + "down_proj.weight"] = get(p + "mlp.down_proj.weight", 1)
    sd = {k: v.to(dtype) for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)
    return model


def causal_mask(length: int, n_real: int) -> torch.Tensor:
    """Additive fp32 mask [1, 1, L, L]: causal, and it hides the pad keys (at and after n_real).

    A pad query row still sees the real keys, so no row is fully masked.
    """
    i = torch.arange(length)
    allow = (i[None, :] <= i[:, None]) & (i[None, :] < n_real)
    # The largest bucket (1024 tokens) is equal to SLIDING_WINDOW, so no key is outside the sliding
    # window. Thus the sliding layers use the same causal mask as the full-attention layers.
    return torch.where(allow, 0.0, torch.finfo(torch.float32).min / 2)[None, None]


BUCKETS = (128, 256, 512, 1024)


def bucket_for(n: int) -> int:
    """The smallest bucket of ``BUCKETS`` that holds ``n`` tokens.

    Example::

        bucket_for(200)  # 256
    """
    for b in BUCKETS:
        if n <= b:
            return b
    raise ValueError(
        f"The prompt has {n} tokens, more than the largest bucket {BUCKETS[-1]}. "
        f"Set max_sequence_length to {BUCKETS[-1]} or less."
    )
