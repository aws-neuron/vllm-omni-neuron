# SPDX-License-Identifier: Apache-2.0
"""Neuron CLIP vision encoder (Wan2.1 I2V image conditioning).

Wan2.1 I2V conditions the DiT image-token cross-attention on the penultimate
hidden state of a CLIP ViT-H/14 vision tower. This module computes that hidden
state with TP-sharded vllm-neuron kernels:

  pixels -> patch embed (matmul) -> + class token -> + position embedding
         -> pre_layrnorm -> encoder layers [0, num_hidden_layers - 1)

  Each encoder layer (pre-norm):
    NF.qkv_proj (fused layer_norm1 + QKV + bias) -> NF.flash_attention
      -> NF.o_proj -> TP all-reduce -> + out_proj bias -> residual
    NF.mlp (fused layer_norm2 + fc1 + exact GELU, skip_gate) -> TP all-reduce
      -> + fc2 bias -> residual

The last encoder layer and post_layernorm are not used, so they are not built.

Parallelism (TP group of the DiT):
  - Attention heads are sharded. QKV weights are column-parallel, out_proj is
    row-parallel.
  - The MLP intermediate dim is sharded. fc1 is column-parallel, fc2 is
    row-parallel.
  - The embeddings and norms are replicated.
"""

import json
import logging
import os

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import vllm_neuron.functional as NF
from nkilib.core.utils.common_types import ActFnType, NormType
from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
from vllm.distributed.parallel_state import get_tp_group
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    fused_qkv_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
)

logger = logging.getLogger(__name__)

_CHECKPOINT_PREFIX = "vision_model."

# Pad the token sequence to a multiple of this size. The fused NF.mlp kernel needs
# batch * seq to be a multiple of the LNC shard count, and the flash_attention
# bounds path loads bounds in tiles of 128. Bounds masking keeps the padded keys
# out of every real query.
_SEQ_ALIGN = 128

# Compiler arguments for the encoder graph. They match the text encoder, including
# the hierarchy-splitter flag that the Wan components set for precision. The
# pipeline and the accuracy test both use these values.
_COMPILER_ARGS = (
    "--model-type=transformer",
    "--auto-cast=none",
    "-O1",
    "--hbm-scratchpad-page-size=2048",
    "--internal-hlo2tensorizer-options=--hierarchy-splitter=false",
)


def _column_loader(shard_size: int, num_shards: int):
    """Shard the output dim of a [out, in] checkpoint weight into a [in, out/tp] param."""
    return sharding_weight_loader(
        shard_dim=1, shard_size=shard_size, num_shards=num_shards, is_storage_transposed=True
    )


def _row_loader(shard_size: int, num_shards: int):
    """Shard the input dim of a [out, in] checkpoint weight into a [in/tp, out] param."""
    return sharding_weight_loader(
        shard_dim=0, shard_size=shard_size, num_shards=num_shards, is_storage_transposed=True
    )


def _column_bias_loader(shard_size: int, num_shards: int):
    """Shard a 1D bias of a column-parallel projection."""
    return sharding_weight_loader(shard_dim=0, shard_size=shard_size, num_shards=num_shards)


def _fused_qkv_bias_loader(size: int):
    """Shard the Q, K and V biases by head and concatenate them (1D fused QKV bias)."""

    def transform(slices, rank):
        assert len(slices) == 3
        return torch.cat([sl[rank * size : (rank + 1) * size] for sl in slices], dim=0)

    return SafetensorsWeightLoader(transform=transform)


def _patch_embed_weight_loader():
    """Load the bias-free Conv2d patch filter as a [C * P * P, hidden] matmul weight.

    The convolution has kernel_size == stride == patch_size, so it is a matmul
    over flattened, non-overlapping patches.
    """

    def transform(slices, rank):
        assert len(slices) == 1
        weight = slices[0][:]  # [hidden, C, P, P]
        return weight.reshape(weight.shape[0], -1).t().contiguous()

    return SafetensorsWeightLoader(transform=transform)


class NeuronClipEncoderLayer(nn.Module):
    """One pre-norm CLIP encoder layer with TP-sharded attention and MLP."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        intermediate_size: int,
        eps: float,
        tp_size: int,
        tp_group,
        dtype: torch.dtype,
    ):
        super().__init__()
        if num_heads % tp_size != 0:
            raise ValueError(
                f"CLIP num_attention_heads ({num_heads}) is not divisible by the TP size "
                f"({tp_size}). Use a TP size that divides the number of heads."
            )
        if intermediate_size % tp_size != 0:
            raise ValueError(
                f"CLIP intermediate_size ({intermediate_size}) is not divisible by the TP "
                f"size ({tp_size}). Use a TP size that divides the intermediate size."
            )
        self.eps = eps
        self.tp_size = tp_size
        self.tp_group = tp_group
        self.head_dim = hidden_size // num_heads
        self.heads_per_rank = num_heads // tp_size
        self.scale = self.head_dim**-0.5
        inner = self.heads_per_rank * self.head_dim
        self.inner = inner
        inter = intermediate_size // tp_size

        def param(*shape):
            return nn.Parameter(torch.empty(*shape, dtype=dtype), requires_grad=False)

        self.ln1_weight = param(hidden_size)
        self.ln1_bias = param(hidden_size)
        self.ln2_weight = param(hidden_size)
        self.ln2_bias = param(hidden_size)

        # Fused QKV: [hidden, 3 * inner], column-parallel over heads.
        self.qkv_weight = param(hidden_size, 3 * inner)
        set_weight_loader(
            self.qkv_weight,
            fused_qkv_weight_loader(
                q_size=inner,
                kv_size=inner,
                shard_dim=1,
                num_shards=tp_size,
                is_storage_transposed=True,
            ),
        )
        self.qkv_bias = param(3 * inner)
        set_weight_loader(self.qkv_bias, _fused_qkv_bias_loader(inner))

        # out_proj: [inner, hidden], row-parallel. The bias is added once after the
        # all-reduce, so it stays replicated.
        self.o_weight = param(inner, hidden_size)
        set_weight_loader(self.o_weight, _row_loader(inner, tp_size))
        self.o_bias = param(hidden_size)

        # fc1: [hidden, inter], column-parallel. fc2: [inter, hidden], row-parallel.
        self.fc1_weight = param(hidden_size, inter)
        set_weight_loader(self.fc1_weight, _column_loader(inter, tp_size))
        self.fc1_bias = param(inter)
        set_weight_loader(self.fc1_bias, _column_bias_loader(inter, tp_size))
        self.fc2_weight = param(inter, hidden_size)
        set_weight_loader(self.fc2_weight, _row_loader(inter, tp_size))
        self.fc2_bias = param(hidden_size)

    def _all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        if self.tp_size > 1:
            dist.all_reduce(x, op=dist.ReduceOp.SUM, group=self.tp_group)
        return x

    def forward(
        self, x: torch.Tensor, bound_min: torch.Tensor, bound_max: torch.Tensor
    ) -> torch.Tensor:
        """Run one layer on the padded sequence.

        Args:
            x: ``[B, S_pad, hidden]``.
            bound_min: ``[B * heads_per_rank, S_pad, 1]`` int32, inclusive KV start.
            bound_max: ``[B * heads_per_rank, S_pad, 1]`` int32, exclusive KV end.
        """
        batch, seq, hidden = x.shape

        # Attention: layer_norm1 is fused into the QKV projection.
        qkv = NF.qkv_proj(
            x,
            self.qkv_weight,
            norm_weights=self.ln1_weight.unsqueeze(0),
            norm_b=self.ln1_bias.unsqueeze(0),
            norm_type=NormType.LAYER_NORM,
            eps=self.eps,
            bias=self.qkv_bias.unsqueeze(0),
        )
        q, k, v = torch.split(qkv, self.inner, dim=-1)

        def to_heads(t):
            # [B, S, N * D] -> [B * N, S, D]
            t = t.view(batch, seq, self.heads_per_rank, self.head_dim).permute(0, 2, 1, 3)
            return t.reshape(batch * self.heads_per_rank, seq, self.head_dim)

        attn = NF.flash_attention(
            to_heads(q),
            to_heads(k),
            to_heads(v),
            scale=self.scale,
            causal_mask=False,
            tp_q=True,
            tp_k=True,
            bound_min=bound_min,
            bound_max=bound_max,
        )
        # [B * N, S, D] -> [B, N, D, S] for NF.o_proj
        attn = attn.view(batch, self.heads_per_rank, seq, self.head_dim).permute(0, 1, 3, 2)
        attn_out = self._all_reduce(NF.o_proj(attn, self.o_weight))
        # Add the bias to the projection first, in the same order as HF.
        x = x + (attn_out + self.o_bias)

        # MLP: layer_norm2 is fused into fc1. skip_gate gives fc1 -> GELU -> fc2.
        # At TP 1 the per-rank intermediate dim (5120) is too large for the NF.mlp
        # prefill kernel, and NF.mlp uses its torch fallback. TP 2, 4 and 8 use the kernel.
        mlp_out = NF.mlp(
            x.reshape(batch * seq, hidden),
            gate_w=self.fc1_weight,
            up_w=self.fc1_weight,
            down_w=self.fc2_weight,
            skip_gate=True,
            act_fn=ActFnType.GELU,
            up_b=self.fc1_bias.unsqueeze(0),
            ln_w=self.ln2_weight.unsqueeze(0),
            norm_b=self.ln2_bias.unsqueeze(0),
            norm_type=NormType.LAYER_NORM,
            eps=self.eps,
        )
        mlp_out = self._all_reduce(mlp_out).view(batch, seq, hidden)
        return x + (mlp_out + self.fc2_bias)


class NeuronClipVisionEncoder(nn.Module):
    """CLIP vision tower penultimate hidden state, TP-sharded for Neuron.

    Built from ``<model>/image_encoder/config.json``. Weights load from the same
    directory with :meth:`load_weights`.

    Args:
        model_path: Path to the ``image_encoder`` subfolder of the checkpoint.
        dtype: Parameter dtype. Default: bfloat16.

    Example:
        >>> encoder = NeuronClipVisionEncoder("/path/to/model/image_encoder")
        >>> encoder.load_weights("/path/to/model/image_encoder")
        >>> hidden = encoder(pixel_values)  # [B, 3, 224, 224] -> [B, 257, 1280]
    """

    def __init__(self, model_path: str, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        with open(os.path.join(model_path, "config.json")) as f:
            config = json.load(f)
        if config.get("hidden_act", "gelu") != "gelu":
            raise ValueError(
                f"CLIP hidden_act {config.get('hidden_act')!r} is not supported. "
                "This encoder implements the exact (erf) GELU only."
            )
        self._dtype = dtype
        self.hidden_size = config["hidden_size"]
        self.patch_size = config["patch_size"]
        self.num_channels = config.get("num_channels", 3)
        self.image_size = config["image_size"]
        self.num_patches = (self.image_size // self.patch_size) ** 2
        self.seq_len = self.num_patches + 1
        self.padded_seq_len = -(-self.seq_len // _SEQ_ALIGN) * _SEQ_ALIGN
        eps = config["layer_norm_eps"]
        # hidden_states[-2] is the output of all layers but the last.
        self.num_layers = config["num_hidden_layers"] - 1

        self.tp_size = get_tensor_model_parallel_world_size()
        self.tp_rank = get_tensor_model_parallel_rank()
        tp_group = get_tp_group().device_group

        patch_dim = self.num_channels * self.patch_size * self.patch_size
        self.patch_weight = nn.Parameter(
            torch.empty(patch_dim, self.hidden_size, dtype=dtype), requires_grad=False
        )
        set_weight_loader(self.patch_weight, _patch_embed_weight_loader())
        self.class_embedding = nn.Parameter(
            torch.empty(self.hidden_size, dtype=dtype), requires_grad=False
        )
        self.position_embedding = nn.Parameter(
            torch.empty(self.num_patches + 1, self.hidden_size, dtype=dtype), requires_grad=False
        )
        self.pre_layrnorm = nn.LayerNorm(self.hidden_size, eps=eps, dtype=dtype)
        self.layers = nn.ModuleList(
            [
                NeuronClipEncoderLayer(
                    hidden_size=self.hidden_size,
                    num_heads=config["num_attention_heads"],
                    intermediate_size=config["intermediate_size"],
                    eps=eps,
                    tp_size=self.tp_size,
                    tp_group=tp_group,
                    dtype=dtype,
                )
                for _ in range(self.num_layers)
            ]
        )
        self._compiled = None

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype

    def load_weights(self, model_path: str) -> None:
        """Load the CLIP vision weights from ``model_path`` (the image_encoder subfolder)."""
        p = _CHECKPOINT_PREFIX
        mappings: dict[str, str | list[str]] = {
            "patch_weight": f"{p}embeddings.patch_embedding.weight",
            "class_embedding": f"{p}embeddings.class_embedding",
            "position_embedding": f"{p}embeddings.position_embedding.weight",
            "pre_layrnorm.weight": f"{p}pre_layrnorm.weight",
            "pre_layrnorm.bias": f"{p}pre_layrnorm.bias",
        }
        for i in range(self.num_layers):
            src = f"{p}encoder.layers.{i}."
            dst = f"layers.{i}."
            attn = f"{src}self_attn."
            mappings[f"{dst}qkv_weight"] = [f"{attn}{n}_proj.weight" for n in "qkv"]
            mappings[f"{dst}qkv_bias"] = [f"{attn}{n}_proj.bias" for n in "qkv"]
            mappings[f"{dst}o_weight"] = f"{attn}out_proj.weight"
            mappings[f"{dst}o_bias"] = f"{attn}out_proj.bias"
            mappings[f"{dst}fc1_weight"] = f"{src}mlp.fc1.weight"
            mappings[f"{dst}fc1_bias"] = f"{src}mlp.fc1.bias"
            mappings[f"{dst}fc2_weight"] = f"{src}mlp.fc2.weight"
            mappings[f"{dst}fc2_bias"] = f"{src}mlp.fc2.bias"
            mappings[f"{dst}ln1_weight"] = f"{src}layer_norm1.weight"
            mappings[f"{dst}ln1_bias"] = f"{src}layer_norm1.bias"
            mappings[f"{dst}ln2_weight"] = f"{src}layer_norm2.weight"
            mappings[f"{dst}ln2_bias"] = f"{src}layer_norm2.bias"

        result = SafetensorsCheckpoint(model_path).load_sharded(
            rank=self.tp_rank,
            world_size=self.tp_size,
            model=self,
            mappings=mappings,
            device=torch.device("cpu"),
            strict=False,
        )
        missing = [name for name in mappings if name not in result.state_dict]
        if missing:
            raise RuntimeError(
                f"CLIP checkpoint at {model_path} has no weights for {len(missing)} parameters "
                f"(first: {missing[0]}). Check that the checkpoint is a CLIP vision model."
            )
        state_dict = {name: t.to(self._dtype) for name, t in result.state_dict.items()}
        self.load_state_dict(state_dict, strict=True, assign=True)
        logger.info(
            "Loaded CLIP vision weights: %d tensors (rank=%d, tp=%d)",
            len(state_dict),
            self.tp_rank,
            self.tp_size,
        )

    def _encode(self, pixel_values: torch.Tensor) -> torch.Tensor:
        batch = pixel_values.shape[0]
        grid = self.image_size // self.patch_size
        # [B, C, H, W] -> [B, num_patches, C * P * P], in Conv2d filter order.
        patches = pixel_values.reshape(
            batch, self.num_channels, grid, self.patch_size, grid, self.patch_size
        )
        patches = patches.permute(0, 2, 4, 1, 3, 5).reshape(batch, self.num_patches, -1)
        x = torch.matmul(patches, self.patch_weight)
        cls = self.class_embedding.expand(batch, 1, self.hidden_size)
        x = torch.cat([cls, x], dim=1) + self.position_embedding
        x = self.pre_layrnorm(x)

        # Pad to the kernel alignment. Each query attends to the real keys only.
        x = F.pad(x, (0, 0, 0, self.padded_seq_len - self.seq_len))
        bounds_shape = (batch * self.layers[0].heads_per_rank, self.padded_seq_len, 1)
        bound_min = torch.zeros(bounds_shape, dtype=torch.int32, device=x.device)
        bound_max = torch.full(bounds_shape, self.seq_len, dtype=torch.int32, device=x.device)
        for layer in self.layers:
            x = layer(x, bound_min, bound_max)
        return x[:, : self.seq_len]

    def compile(self, *args, **kwargs) -> None:
        """Compile the encoder graph for Neuron.

        The default ``compiler_args`` are ``_COMPILER_ARGS``. The graph is static per
        batch size, so each new batch size compiles a new graph.
        """
        options = dict(kwargs.pop("options", None) or {})
        options.setdefault("model_name", "wan_image_encoder")
        options.setdefault("compiler_args", list(_COMPILER_ARGS))
        kwargs.setdefault("fullgraph", True)
        self._compiled = torch.compile(self._encode, *args, options=options, **kwargs)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Return the penultimate hidden state, ``[B, num_patches + 1, hidden_size]``."""
        fn = self._compiled if self._compiled is not None else self._encode
        return fn(pixel_values)
