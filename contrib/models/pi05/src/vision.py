# SPDX-License-Identifier: Apache-2.0
"""The pi0.5 image encoder on Neuron: the SigLIP So400m/14 vision tower and the PaliGemma
projector, with tensor parallelism.

    pixels [B, 3, 224, 224] -> patch embed (matmul) + position embedding
        -> 27 pre-norm layers -> post_layernorm -> projector -> image tokens [B, 256, 2048]

Tensor parallelism: q/k/v and fc1 are column shards (attention heads, MLP width), out_proj and fc2
are row shards, and an all-reduce over the TP group follows each row shard. The biases of the row
shards are added once, after the all-reduce. The embeddings, the norms and the projector are
replicated.

Precision: the residual stream, the layer norms, and the attention scores and softmax are float32.
The projections run in the weight dtype, and the all-reduce adds their per-rank results in float32.
"""

from typing import Callable

import torch
from torch import nn

from .checkpoint import PROJECTOR, VISION, Pi05Checkpoint

HIDDEN = 1152
INTER = 4304
N_LAYERS = 27
N_HEADS = 16
HEAD_DIM = HIDDEN // N_HEADS
PATCH = 14
IMAGE = 224
GRID = IMAGE // PATCH
TOKENS = GRID * GRID
EPS = 1e-6


def gelu_tanh(x: torch.Tensor) -> torch.Tensor:
    """``gelu(approximate="tanh")`` as a formula. libtorch_neuronx_lite replaces ``F.gelu``, and
    Dynamo cannot trace the replacement in a fullgraph compile."""
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))


class _Layer(nn.Module):
    def __init__(self, tp: int, dtype: torch.dtype):
        super().__init__()
        self.heads = N_HEADS // tp
        inner = self.heads * HEAD_DIM
        self.layer_norm1 = nn.LayerNorm(HIDDEN, eps=EPS, dtype=torch.float32)
        self.layer_norm2 = nn.LayerNorm(HIDDEN, eps=EPS, dtype=torch.float32)
        self.q_proj = nn.Linear(HIDDEN, inner, dtype=dtype)
        self.k_proj = nn.Linear(HIDDEN, inner, dtype=dtype)
        self.v_proj = nn.Linear(HIDDEN, inner, dtype=dtype)
        self.out_proj = nn.Linear(inner, HIDDEN, bias=False, dtype=dtype)
        self.out_bias = nn.Parameter(torch.zeros(HIDDEN, dtype=dtype))
        self.fc1 = nn.Linear(HIDDEN, INTER // tp, dtype=dtype)
        self.fc2 = nn.Linear(INTER // tp, HIDDEN, bias=False, dtype=dtype)
        self.fc2_bias = nn.Parameter(torch.zeros(HIDDEN, dtype=dtype))

    def forward(self, x: torch.Tensor, reduce: Callable) -> torch.Tensor:
        """x: the float32 residual stream ``[B, 256, 1152]``."""
        batch, tokens, _ = x.shape
        dtype = self.q_proj.weight.dtype

        def heads(t):
            return t.view(batch, tokens, self.heads, HEAD_DIM).transpose(1, 2)

        h = self.layer_norm1(x).to(dtype)
        q, k, v = heads(self.q_proj(h)), heads(self.k_proj(h)), heads(self.v_proj(h))
        scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * HEAD_DIM**-0.5
        attn = torch.matmul(torch.softmax(scores, dim=-1).to(dtype), v)
        attn = attn.transpose(1, 2).reshape(batch, tokens, self.heads * HEAD_DIM)
        x = x + (reduce(self.out_proj(attn).float()) + self.out_bias)
        h = self.layer_norm2(x).to(dtype)
        return x + (reduce(self.fc2(gelu_tanh(self.fc1(h))).float()) + self.fc2_bias)


class SiglipVisionEncoder(nn.Module):
    """Images to PaliGemma image tokens, as one graph.

    ``tp`` ranks split the heads and the MLP; ``all_reduce(x)`` adds ``x`` over them.
    """

    def __init__(
        self,
        dtype: torch.dtype,
        out_features: int = 2048,
        tp: int = 1,
        tp_rank: int = 0,
        all_reduce: Callable | None = None,
    ):
        super().__init__()
        if N_HEADS % tp or INTER % tp:
            raise ValueError(
                f"the SigLIP tower has {N_HEADS} heads and MLP width {INTER}; a TP size of {tp} "
                "does not divide them"
            )
        self.tp = tp
        self.tp_rank = tp_rank
        self._all_reduce = all_reduce
        self.patch_weight = nn.Parameter(torch.zeros(3 * PATCH * PATCH, HIDDEN, dtype=dtype))
        self.patch_bias = nn.Parameter(torch.zeros(HIDDEN, dtype=dtype))
        self.position_embedding = nn.Parameter(torch.zeros(TOKENS, HIDDEN, dtype=torch.float32))
        self.layers = nn.ModuleList([_Layer(tp, dtype) for _ in range(N_LAYERS)])
        self.post_layernorm = nn.LayerNorm(HIDDEN, eps=EPS, dtype=torch.float32)
        self.projector = nn.Linear(HIDDEN, out_features, dtype=dtype)

    def _reduce(self, x: torch.Tensor) -> torch.Tensor:
        return x if self.tp == 1 else self._all_reduce(x)

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        """pixels: ``[B, 3, 224, 224]`` float32 in [-1, 1] -> image tokens ``[B, 256, out]`` float32."""
        batch = pixels.shape[0]
        # The patch convolution has kernel == stride, so it is a matmul over the flattened
        # patches, in the filter's (channel, row, column) order.
        patches = pixels.reshape(batch, 3, GRID, PATCH, GRID, PATCH).permute(0, 2, 4, 1, 3, 5)
        patches = patches.reshape(batch, TOKENS, 3 * PATCH * PATCH).to(self.patch_weight.dtype)
        x = torch.matmul(patches, self.patch_weight) + self.patch_bias
        x = x.float() + self.position_embedding
        for layer in self.layers:
            x = layer(x, self._reduce)
        x = self.post_layernorm(x).to(self.projector.weight.dtype)
        return self.projector(x).float()

    def load_weights(self, checkpoint: Pi05Checkpoint) -> None:
        """Load this rank's shard of the vision tower and the projector."""
        rank, tp = self.tp_rank, self.tp
        whole = checkpoint.tensor
        patch = whole(VISION + "embeddings.patch_embedding.weight")  # [1152, 3, 14, 14]
        state = {
            "patch_weight": patch.reshape(HIDDEN, -1).t().contiguous(),
            "patch_bias": whole(VISION + "embeddings.patch_embedding.bias"),
            "position_embedding": whole(VISION + "embeddings.position_embedding.weight"),
            "post_layernorm.weight": whole(VISION + "post_layernorm.weight"),
            "post_layernorm.bias": whole(VISION + "post_layernorm.bias"),
            "projector.weight": whole(PROJECTOR + "weight"),
            "projector.bias": whole(PROJECTOR + "bias"),
        }
        for i in range(N_LAYERS):
            src, dst = f"{VISION}encoder.layers.{i}.", f"layers.{i}."
            for norm in ("layer_norm1", "layer_norm2"):
                for part in ("weight", "bias"):
                    state[f"{dst}{norm}.{part}"] = whole(f"{src}{norm}.{part}")
            for proj in ("q_proj", "k_proj", "v_proj"):
                for part in ("weight", "bias"):
                    state[f"{dst}{proj}.{part}"] = checkpoint.shard(
                        f"{src}self_attn.{proj}.{part}", 0, rank, tp
                    )
            state[dst + "out_proj.weight"] = checkpoint.shard(
                src + "self_attn.out_proj.weight", 1, rank, tp
            )
            state[dst + "out_bias"] = whole(src + "self_attn.out_proj.bias")
            state[dst + "fc1.weight"] = checkpoint.shard(src + "mlp.fc1.weight", 0, rank, tp)
            state[dst + "fc1.bias"] = checkpoint.shard(src + "mlp.fc1.bias", 0, rank, tp)
            state[dst + "fc2.weight"] = checkpoint.shard(src + "mlp.fc2.weight", 1, rank, tp)
            state[dst + "fc2_bias"] = whole(src + "mlp.fc2.bias")
        dtypes = {name: param.dtype for name, param in self.named_parameters()}
        state = {name: tensor.to(dtypes[name]) for name, tensor in state.items()}
        self.load_state_dict(state, strict=True, assign=True)
