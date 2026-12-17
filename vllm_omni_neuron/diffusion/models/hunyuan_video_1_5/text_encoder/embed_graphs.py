# SPDX-License-Identifier: Apache-2.0
"""HunyuanVideo-1.5's prompt-embed graphs: one text encoder's forward plus its post-processing, as one
module to ``torch.compile``.

The post-processing is inside the graph because Lite does not support an eager dtype-changing copy on a
device tensor, and an eager encoder would run op by op through Lite's per-op CPU fallback.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class QwenPromptEmbedGraph(nn.Module):
    """Qwen2.5-VL forward from the looked-up token embeddings, plus hidden-state pick, prefix crop and
    dtype cast.

    Args:
        encoder: the (TP-sharded) ``Qwen2_5_VLTextModel``.
        dtype: output dtype.
        crop_start: leading chat-template tokens (system turn and user-turn header) to drop.
        skip: take ``hidden_states[-(skip + 1)]``, ``skip`` layers before the last.
    """

    def __init__(self, encoder: nn.Module, dtype: torch.dtype, crop_start: int, skip: int):
        super().__init__()
        self.encoder = encoder
        self.dtype = dtype
        self.crop_start = crop_start
        self.skip = skip

    def forward(self, inputs_embeds: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        hidden = self.encoder(
            inputs_embeds=inputs_embeds, attention_mask=attention_mask, output_hidden_states=True
        ).hidden_states[-(self.skip + 1)]
        return hidden[:, self.crop_start :].to(dtype=self.dtype)


class ByT5EmbedGraph(nn.Module):
    """ByT5 (T5 encoder) forward plus the output cast."""

    def __init__(self, encoder: nn.Module, dtype: torch.dtype):
        super().__init__()
        self.encoder = encoder
        self.dtype = dtype

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.encoder(input_ids=input_ids, attention_mask=attention_mask)[0].to(self.dtype)


def install_output_capturing_hooks(model: nn.Module) -> None:
    """Install transformers' output-capturing forward hooks on ``model`` now, outside any compiled
    region."""
    # transformers installs them lazily on the first forward (a lock and a hook registration), a graph
    # break that rules out fullgraph=True. On modules that are never replaced they persist across
    # weight loads.
    try:
        from transformers.utils.output_capturing import maybe_install_capturing_hooks
    except ImportError:  # pragma: no cover - transformers without output capturing
        return
    maybe_install_capturing_hooks(model)
