# SPDX-License-Identifier: Apache-2.0
"""The DreamZero text encoder on Neuron: UMT5-XXL as the plugin's ``NeuronTextEncoderWrapper``,
with DreamZero's configuration and checkpoint names.

    token ids, attention mask [1, 512] -> token embedding -> 24 pre-norm blocks, each with its
        relative position bias -> final norm -> prompt embeddings [1, 512, 4096], zero at the
        padded positions

The host tokenizes with ``google/umt5-xxl`` and pads every prompt to 512 tokens, as vLLM-Omni
does, so the graph has one static shape.

Tensor parallelism: q/k/v and wi_0/wi_1 are column shards (attention heads, FFN width), o and wo
are row shards with an all-reduce after each, the token embedding is sharded over the vocabulary
with an all-reduce after the lookup, and each rank holds its heads of the relative position bias.
The norms are replicated.

Precision: the plugin class's. The residual stream, the projections and the all-reduces are in the
weight dtype; the variance of the norms and the attention softmax are float32. vLLM-Omni's
encoder takes the softmax in the weight dtype.

The encoder runs once per prompt. With ``offload`` this rank's shards are on the device only
while a prompt is encoded (:meth:`UMT5TextEncoder.device_session`) and the host keeps them in
between; :class:`PromptCache` keeps the embeddings of the prompts used last on the host, so that a
known prompt does not bring the shards back.
"""

import collections
import contextlib
import os
import tempfile
from typing import Callable

import torch
from transformers import UMT5Config
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import set_weight_loader, sharding_weight_loader

from vllm_omni_neuron.diffusion.models.umt5_encoder.umt5_encoder import (
    NeuronTextEncoderWrapper,
    VocabDimShardedEmbedding2D,
)

from .checkpoint import TEXT_ENCODER

#: UMT5-XXL as vLLM-Omni's ``DreamZeroPipeline`` configures it; the checkpoint has no text-encoder
#: configuration.
CONFIG = {
    "d_model": 4096,
    "d_ff": 10240,
    "num_heads": 64,
    "num_layers": 24,
    "vocab_size": 256384,
    "relative_attention_num_buckets": 32,
    "relative_attention_max_distance": 128,
}
#: Parameter of an encoder block -> its name in a block of the checkpoint (original-Wan T5 names).
BLOCK_KEYS = {
    "attn_norm": "norm1",
    "self_attn.q": "attn.q",
    "self_attn.k": "attn.k",
    "self_attn.v": "attn.v",
    "self_attn.o": "attn.o",
    "self_attn.relative_attention_bias": "pos_embedding.embedding",
    "ffn_norm": "norm2",
    "ffn.wi_0": "ffn.gate.0",
    "ffn.wi_1": "ffn.fc1",
    "ffn.wo": "ffn.fc2",
}
#: neuronx-cc flags of the UMT5 graph (the plugin's Wan text-encoder set).
COMPILER_ARGS: tuple[str, ...] = (
    "--model-type=transformer",
    "--auto-cast=none",
    "-O1",
    "--hbm-scratchpad-page-size=2048",
    "--internal-hlo2tensorizer-options=--hierarchy-splitter=false",
)
#: Prompts whose embeddings a :class:`PromptCache` keeps: ``[1, 512, 4096]`` float32, 8.4 MB each.
PROMPT_CACHE_SIZE = 32


class UMT5TextEncoder(NeuronTextEncoderWrapper):
    """Token ids and attention mask ``[1, 512]`` -> ``.last_hidden_state``: the prompt embeddings
    ``[1, 512, 4096]`` in ``dtype``, zero at the padded positions, as one graph.

    ``tp_group`` is the process group whose ranks split the encoder (the world group by default).
    ``offload`` takes the encoder off the device outside :meth:`device_session`.
    """

    def __init__(self, dtype: torch.dtype = torch.bfloat16, tp_group=None, offload: bool = False):
        # The plugin encoder reads <model_path>/text_encoder/config.json, so the configuration
        # is written to a directory that lives for the construction.
        with tempfile.TemporaryDirectory() as root:
            UMT5Config(**CONFIG).save_pretrained(os.path.join(root, "text_encoder"))
            super().__init__(root, dtype=dtype, tp_group=tp_group)
        if self._tp_size == 1:
            # The encoder graph passes the rank to the embedding. The plugin's vocabulary-sharded
            # embedding takes it; the nn.Embedding the plugin encoder builds for one rank does not.
            self.embed_tokens = VocabDimShardedEmbedding2D(
                vocab_size=CONFIG["vocab_size"],
                embed_dim=CONFIG["d_model"],
                dtype=dtype,
                tp_group=tp_group,
            )
        self._offload = offload
        self._shards: dict[str, torch.Tensor] = {}

    def load_weights(self, model_dir: str) -> None:
        """Load this rank's shards of ``action_head.text_encoder.*`` from the checkpoint directory
        ``model_dir``."""
        heads = CONFIG["num_heads"] // self._tp_size
        mappings = {
            "embed_tokens.weight": TEXT_ENCODER + "token_embedding.weight",
            "final_norm.weight": TEXT_ENCODER + "norm.weight",
        }
        for i, block in enumerate(self.blocks):
            # The bias table [buckets, heads] has no loader of its own: shard it over the heads.
            set_weight_loader(
                block.self_attn.relative_attention_bias.weight,
                sharding_weight_loader(shard_dim=1, shard_size=heads, num_shards=self._tp_size),
            )
            for ours, theirs in BLOCK_KEYS.items():
                mappings[f"blocks.{i}.{ours}.weight"] = f"{TEXT_ENCODER}blocks.{i}.{theirs}.weight"
        result = SafetensorsCheckpoint(model_dir).load_sharded(
            rank=self._tp_rank,
            world_size=self._tp_size,
            model=self,
            mappings=mappings,
            device=torch.device("cpu"),
        )
        state = {name: tensor.to(self._dtype) for name, tensor in result.state_dict.items()}
        self.load_state_dict(state, strict=True, assign=True)
        if self._offload:
            self._shards = state

    @contextlib.contextmanager
    def device_session(self, device: torch.device):
        """With ``offload``: this rank's shards are on ``device`` inside the block, copied from
        the host when they are not there, and on the meta device, which holds no memory, after
        it."""
        if not self._offload:
            yield
            return
        if self.final_norm.weight.device.type == "meta":
            # A request runs in inference mode, and Dynamo's guards tell a tensor made there from
            # the parameters the graph was traced with: the copies are made outside it, or the
            # first load would trace the graph again.
            with torch.inference_mode(False):
                state = {name: shard.to(device) for name, shard in self._shards.items()}
            self.load_state_dict(state, strict=True, assign=True)
        try:
            yield
        finally:
            self.to("meta")

    def compile(self, *args, **kwargs) -> None:
        """Wrap the encoder graph in lazy ``torch.compile``; the NEFF builds on first use."""
        options = {
            **(kwargs.pop("options", None) or {}),
            "model_name": "dreamzero_text_encoder",
            "compiler_args": list(COMPILER_ARGS),
        }
        kwargs.setdefault("fullgraph", True)
        super().compile(*args, dynamic=False, options=options, **kwargs)


class PromptCache:
    """``encode(input_ids, attention_mask)`` with the embeddings of the ``size`` prompts used
    last kept on the host, by token ids: a prompt among them is not encoded again."""

    def __init__(
        self,
        encode: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        size: int = PROMPT_CACHE_SIZE,
    ):
        self._encode = encode
        self._size = size
        self._embeds: collections.OrderedDict[bytes, torch.Tensor] = collections.OrderedDict()

    def __call__(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        key = input_ids.numpy().tobytes()
        embeds = self._embeds.pop(key, None)
        if embeds is None:
            embeds = self._encode(input_ids, attention_mask)
        self._embeds[key] = embeds
        while len(self._embeds) > self._size:
            self._embeds.popitem(last=False)
        return embeds
