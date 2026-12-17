# SPDX-License-Identifier: Apache-2.0
"""Neuron Qwen3-VL-4B text encoder for FLUX.3 Action (TP-sharded): an instruction's DiT context is the
unnormalized outputs of text blocks 4, 8, ..., 32, concatenated per token into ``[1, L, 8 * 2560]``."""

import logging
import math
from collections import deque

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed._functional_collectives import AsyncCollectiveTensor
from transformers import AutoProcessor, Qwen3VLConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextRotaryEmbedding

from vllm_omni_neuron.diffusion.device import await_device_tensor
from vllm_omni_neuron.diffusion.models.flux.flux_transformer import (
    _MAX_INFLIGHT_GRAPHS,
    TRANSFORMER_COMPILER_ARGS,
    compile_unit,
)
from vllm_omni_neuron.diffusion.models.minimax_h3.encoders import (
    NeuronQwen3VLTextModel,
    _tp_size_rank,
    load_checkpoint,
)

logger = logging.getLogger(__name__)

FLUX3_TEXT_ENCODER_LAYERS = (4, 8, 12, 16, 20, 24, 28, 32)
TEXT_PAD_MULTIPLE = 80
TEXT_PAD_MAX_LENGTH = 8192
GRAPH_SEQ_MULTIPLE = 128


class NeuronQwen3VLStackedTextModel(NeuronQwen3VLTextModel):
    """Qwen3-VL text blocks 1..32 as an embedding unit, a per-layer block unit and a unit that
    stacks the selected layers' outputs into the context."""

    def embed(self, input_ids: torch.Tensor, rank: torch.Tensor) -> torch.Tensor:
        """``[T]`` token IDs -> ``[T, hidden]``; ``rank`` is a graph input so every rank runs one NEFF.
        An eager TP all-reduce returns a waited plain tensor, which the NKI kernels of the blocks take."""
        if self._tp_size == 1:
            return self.embed_tokens(input_ids)
        hidden = self.embed_tokens(input_ids, scatter_tokens=False, rank=rank)
        return hidden.wait() if isinstance(hidden, AsyncCollectiveTensor) else hidden

    @staticmethod
    def block(layer, hidden_states, residual, cos, sin, bound_min, bound_max):
        """One decoder layer under per-query KV bounds ``[heads per rank, T, 1]``; returns
        ``(hidden_states, residual)``, whose sum is the layer output."""
        return layer(hidden_states, residual, cos, sin, (bound_min, bound_max))

    @staticmethod
    def stack(layer_outputs, length: int) -> torch.Tensor:
        """Selected layers' ``(hidden_states, residual)`` pairs -> their sums concatenated per token,
        the first ``length`` rows as ``[1, length, layers * hidden]``."""
        return torch.cat([hidden + residual for hidden, residual in layer_outputs], dim=-1)[
            None, :length
        ]


class NeuronFlux3TextEncoder(nn.Module):
    """FLUX.3 Action text encoder: Qwen3-VL-4B text blocks 1..32, TP-sharded, an embedding graph
    and one decoder-block graph per ``GRAPH_SEQ_MULTIPLE``-rounded bucket length, and one graph per
    context length that stacks the selected layers.

    Args:
        model_path: Local Qwen3-VL-4B-Instruct directory: config, processor and safetensors.
        dtype: Model dtype (default: bfloat16).
        tp_group: Tensor parallel process group; None is the world group, or TP1 without one.
    """

    def __init__(self, model_path: str, dtype: torch.dtype = torch.bfloat16, tp_group=None):
        super().__init__()
        self._model_path = model_path
        self._dtype = dtype
        self._tp_group = tp_group
        self._tp_size, self._tp_rank = _tp_size_rank(tp_group)
        self._compiled = None

        self.text_config = Qwen3VLConfig.from_pretrained(model_path).text_config
        num_layers = FLUX3_TEXT_ENCODER_LAYERS[-1]
        if self.text_config.num_hidden_layers <= num_layers:
            raise ValueError(
                f"FLUX.3 Action reads hidden_states[{num_layers}], which needs more than "
                f"{num_layers} decoder layers, but the checkpoint has "
                f"{self.text_config.num_hidden_layers}: the last hidden state is post-norm."
            )
        self.processor = AutoProcessor.from_pretrained(model_path)
        self.language_model = NeuronQwen3VLStackedTextModel(
            self.text_config, num_layers, dtype=dtype, tp_group=tp_group
        )
        max_len = math.ceil(TEXT_PAD_MAX_LENGTH / GRAPH_SEQ_MULTIPLE) * GRAPH_SEQ_MULTIPLE
        cos, sin = Qwen3VLTextRotaryEmbedding(self.text_config)(
            torch.empty(0, dtype=dtype), torch.arange(max_len)[None, None].expand(3, 1, -1)
        )
        self._rope = (cos[0], sin[0])

    def load_weights(self):
        """Load the embedding and blocks 1..32 from ``model_path``, sharded for this rank."""
        num_params = load_checkpoint(
            self, self._model_path, prefix="model.", tp_group=self._tp_group
        )
        logger.info(
            "Loaded FLUX.3 Action text encoder: %d params (rank=%d, tp=%d)",
            num_params,
            self._tp_rank,
            self._tp_size,
        )

    def compile(self, *args, **kwargs):
        """Compile the embedding, decoder-block and stack units; each graph length compiles on first use."""
        model = self.language_model
        units = (("embed", model.embed), ("block", model.block), ("stack", model.stack))
        self._compiled = {
            name: compile_unit(
                fn, f"flux3_action_text_{name}", TRANSFORMER_COMPILER_ARGS, *args, **kwargs
            )
            for name, fn in units
        }

    def tokenize(self, prompt: str) -> tuple[torch.Tensor, int]:
        """Chat-format and tokenize ``prompt`` as ``Qwen3VLEmbedder.forward_bucketed`` does.

        Returns:
            ``(input_ids, real_len)``: ``[L]`` token IDs right-padded to the bucket ``L``, and
            the number of real tokens.
        """
        tokenizer = self.processor.tokenizer
        text = self.processor.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
        real_len = len(
            tokenizer(text, padding=False, truncation=True, max_length=TEXT_PAD_MAX_LENGTH)[
                "input_ids"
            ]
        )
        length = min(
            math.ceil(real_len / TEXT_PAD_MULTIPLE) * TEXT_PAD_MULTIPLE, TEXT_PAD_MAX_LENGTH
        )
        tokens = tokenizer(
            text,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=length,
            padding_side="right",
        )
        return tokens["input_ids"][0], int(tokens["attention_mask"].sum())

    def layer_inputs(self, real_len: int, graph_len: int, device) -> tuple[torch.Tensor, ...]:
        """RoPE tables and per-query KV bounds ``[heads per rank, T, 1]`` on ``device`` for a
        ``graph_len``-row block graph whose first ``real_len`` rows are real."""
        cos, sin = (table[:graph_len] for table in self._rope)
        heads = self.language_model.layers[0].self_attn.num_heads
        bound_max = (
            torch.arange(1, graph_len + 1, dtype=torch.int32)
            .clamp(max=real_len)
            .view(1, graph_len, 1)
            .expand(heads, -1, -1)
            .contiguous()
        )
        return tuple(t.to(device) for t in (cos, sin, torch.zeros_like(bound_max), bound_max))

    @torch.no_grad()
    def encode(self, prompt: str) -> torch.Tensor:
        """Encode one instruction into its ``[1, L, 20480]`` context on the module's device, returning
        once the context is computed so that none of its graphs stays queued for the next caller."""
        input_ids, real_len = self.tokenize(prompt)
        length = input_ids.shape[0]
        graph_len = math.ceil(length / GRAPH_SEQ_MULTIPLE) * GRAPH_SEQ_MULTIPLE
        input_ids = F.pad(
            input_ids, (0, graph_len - length), value=self.processor.tokenizer.pad_token_id
        )

        device = next(self.parameters()).device
        rank = torch.tensor([self._tp_rank], dtype=torch.long, device=device)
        model = self.language_model
        embed, block, stack = (
            (self._compiled["embed"], self._compiled["block"], self._compiled["stack"])
            if self._compiled is not None
            else (model.embed, model.block, model.stack)
        )
        args = self.layer_inputs(real_len, graph_len, device)
        hidden_states, residual = embed(input_ids.to(device), rank), None
        inflight = deque([hidden_states])
        outputs = []
        for index, layer in enumerate(model.layers, start=1):
            hidden_states, residual = block(layer, hidden_states, residual, *args)
            inflight.append(hidden_states)
            if len(inflight) > _MAX_INFLIGHT_GRAPHS - 2:
                await_device_tensor(inflight.popleft())
            if index in FLUX3_TEXT_ENCODER_LAYERS:
                outputs.append((hidden_states, residual))
        context = stack(outputs, length)
        await_device_tensor(context)
        return context
