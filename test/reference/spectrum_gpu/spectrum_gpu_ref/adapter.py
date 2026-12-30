# SPDX-License-Identifier: Apache-2.0
"""Spectrum adapters for upstream vLLM-Omni's GPU transformers.

Upstream's transformers have no seam to call their prologue, blocks and output head separately:
``forward`` is one function with a loop over a block list in the middle. The seam is made here
without touching upstream's code: the block list is replaced by a list with one element,
:class:`BlockGate`, which runs the original blocks or returns a forecast in their place.

The block conventions covered:

- HunyuanVideo-1.5: ``transformer_blocks``, each block takes and returns two streams,
  ``(hidden_states, encoder_hidden_states)``;
- Wan2.2 and MiniMax-H3: ``blocks``, each block takes the hidden states and more arguments and
  returns the hidden states alone;
- FLUX.1: two lists, ``transformer_blocks`` and ``single_transformer_blocks``, each block called
  with keywords and returning ``(encoder_hidden_states, hidden_states)``. One gate takes the place
  of both (:class:`FluxBlockGate`).
"""

from __future__ import annotations

from collections.abc import Callable, Hashable
from typing import Any

import numpy as np
import torch

#: MiniMax-H3, as SGLang and the Neuron adapter have it: the most stored outputs, and the weight of
#: the forecast in its blend with the newest stored output, for the video rows and the audio rows.
H3_HISTORY_SLOTS = 8
H3_VIDEO_BLEND = 0.5
H3_AUDIO_BLEND = 0.0
#: The token tag of an audio row in MiniMax-H3's packed sequence (text 1, video 0).
H3_AUDIO_TAG = 2


class BlockGate(torch.nn.Module):
    """Stands in for a transformer's block list as its only element.

    - On a real step the gate runs the original blocks, in order and with the arguments it was
      given, and keeps a reference to the output of the last one in ``captured``.
    - On a forecast step ``inject`` holds the forecast; the gate returns it and runs nothing, so the
      ``forward`` around it executes only the prologue and the output head.

    ``pair_output``: the blocks take and return ``(hidden_states, encoder_hidden_states)``
    (HunyuanVideo-1.5). Otherwise they return ``hidden_states`` alone (Wan2.2, MiniMax-H3).
    """

    def __init__(self, blocks: torch.nn.ModuleList, pair_output: bool = True):
        super().__init__()
        self.blocks = blocks
        self.pair_output = pair_output
        self.inject: torch.Tensor | None = None
        self.captured: torch.Tensor | None = None

    def __getattr__(self, name: str) -> Any:
        """Attributes the gate does not have are read from the first original block.

        Upstream's HunyuanVideo-1.5 pipeline reads the transformer's dtype as
        ``transformer_blocks[0].norm1.linear.weight.dtype``, so element 0 of the list has to answer
        for a block.
        """
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(super().__getattr__("blocks")[0], name)

    def forward(self, hidden_states: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        if self.pair_output:
            encoder_hidden_states, rest = args[0], args[1:]
            if self.inject is not None:
                return self.inject, encoder_hidden_states
            for block in self.blocks:
                hidden_states, encoder_hidden_states = block(
                    hidden_states, encoder_hidden_states, *rest, **kwargs
                )
            self.captured = hidden_states
            return hidden_states, encoder_hidden_states
        if self.inject is not None:
            return self.inject
        for block in self.blocks:
            hidden_states = block(hidden_states, *args, **kwargs)
        self.captured = hidden_states
        return hidden_states


def install_gate(
    transformer: torch.nn.Module, attr: str = "transformer_blocks", pair_output: bool = True
) -> None:
    """Put the gate in place of ``transformer.<attr>``. Idempotent. Called once, when the backend is
    enabled.

    vLLM-Omni compiles the blocks before it enables a cache backend, each block on its own, so the
    gate holds the compiled blocks and calls them exactly as upstream's loop did.
    """
    blocks = getattr(transformer, attr)
    if len(blocks) == 1 and isinstance(blocks[0], BlockGate):
        return
    setattr(transformer, attr, torch.nn.ModuleList([BlockGate(blocks, pair_output)]))


def make_adapter(
    hook_module: Any,
    install: Callable[[torch.nn.Module], None] = install_gate,
    gate_of: Callable[[torch.nn.Module], Any] = lambda module: module.transformer_blocks[0],
    branch_key: Callable[[tuple, dict], Hashable] | None = None,
    forecast_of: Callable[[tuple, dict], Any] | None = None,
    max_history: int | None = None,
) -> Any:
    """The adapter, built on the ``SpectrumAdapter`` / ``SpectrumContext`` of ``hook_module``.

    ``hook_module`` is the generic ``cache/spectrum/hook.py``, which this package loads by path.
    ``install`` puts the gate in place; ``gate_of(module)`` finds it again.
    ``branch_key(args, kwargs)``: tells the CFG branches apart from the call's arguments, for a
    transformer that carries no stamp of its own (see :func:`wan_branch_key`).
    ``forecast_of(args, kwargs)``: a forecast for this call, for a model whose forecast depends on
    the call (see :func:`h3_forecast_of`). ``max_history``: the most stored outputs.
    """

    def build_context(module: torch.nn.Module, *args: Any, **kwargs: Any) -> Any:
        gate = gate_of(module)
        forward = module._omni_original_forward
        done: dict[str, Any] = {}

        def run_blocks() -> torch.Tensor:
            # A real step is one ordinary forward. Its output is kept for ``finalize``, so the
            # output head does not run a second time.
            done["output"] = forward(*args, **kwargs)
            return gate.captured

        def finalize(feature: torch.Tensor) -> Any:
            if "output" in done:
                return done["output"]
            gate.inject = feature
            try:
                return forward(*args, **kwargs)
            finally:
                gate.inject = None

        return hook_module.SpectrumContext(
            run_blocks,
            finalize,
            branch_key=branch_key(args, kwargs) if branch_key is not None else None,
            forecast=forecast_of(args, kwargs) if forecast_of is not None else None,
        )

    return hook_module.SpectrumAdapter(
        build_context=build_context, install=install, max_history=max_history
    )


def wan_branch_key(args: tuple, kwargs: dict) -> Hashable:
    """The CFG branch of a Wan2.2 call: the identity of its text context.

    Upstream stamps ``cfg_branch`` on ``pipeline.transformer`` only, so the second expert,
    ``transformer_2``, would not see it. The pipeline passes the same prompt and negative-prompt
    tensors on every step of a request, so their identity tells the branches apart, as the Neuron
    adapter does.
    """
    context = kwargs["encoder_hidden_states"] if "encoder_hidden_states" in kwargs else args[2]
    return id(context)


def wan_adapter(hook_module: Any) -> Any:
    """Upstream ``WanTransformer3DModel``: both experts of Wan2.2 take this adapter."""
    return make_adapter(
        hook_module,
        install=lambda transformer: install_gate(transformer, "blocks", pair_output=False),
        gate_of=lambda module: module.blocks[0],
        branch_key=wan_branch_key,
    )


# ----------------------------------------------------------------------------- FLUX.1


class FluxBlockGate(torch.nn.Module):
    """Stands in for FLUX.1's ``transformer_blocks`` as its only element and holds the
    ``single_transformer_blocks`` too, whose list is emptied: the forward's second loop then runs
    over nothing. The feature is the image stream leaving the last single-stream block, as in
    SGLang. The Neuron adapter stores the text rows with it; the output head reads the image rows
    only, so what the two forecast there is the same."""

    def __init__(self, blocks: torch.nn.ModuleList, single_blocks: torch.nn.ModuleList):
        super().__init__()
        self.blocks = blocks
        self.single_blocks = single_blocks
        self.inject: torch.Tensor | None = None
        self.captured: torch.Tensor | None = None

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(super().__getattr__("blocks")[0], name)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb: torch.Tensor,
        image_rotary_emb: Any = None,
        joint_attention_kwargs: dict | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.inject is not None:
            return encoder_hidden_states, self.inject
        for block in [*self.blocks, *self.single_blocks]:
            encoder_hidden_states, hidden_states = block(
                hidden_states=hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                temb=temb,
                image_rotary_emb=image_rotary_emb,
                joint_attention_kwargs=joint_attention_kwargs,
            )
        self.captured = hidden_states
        return encoder_hidden_states, hidden_states


def install_flux_gate(transformer: torch.nn.Module) -> None:
    """Put the FLUX gate in place. Idempotent."""
    blocks = transformer.transformer_blocks
    if len(blocks) == 1 and isinstance(blocks[0], FluxBlockGate):
        return
    gate = FluxBlockGate(blocks, transformer.single_transformer_blocks)
    transformer.transformer_blocks = torch.nn.ModuleList([gate])
    transformer.single_transformer_blocks = torch.nn.ModuleList()


def flux_adapter(hook_module: Any) -> Any:
    """Upstream ``FluxTransformer2DModel``. One branch: the guidance is embedded."""
    return make_adapter(
        hook_module,
        install=install_flux_gate,
        gate_of=lambda module: module.transformer_blocks[0],
    )


# ----------------------------------------------------------------------------- MiniMax-H3


def h3_row_weights(weights: np.ndarray) -> np.ndarray:
    """``[2, n]``: row 0 weights the video rows (and every other non-audio row), row 1 the audio
    rows. SGLang blends a forecast ``p`` with the newest stored output ``h`` as
    ``h + blend * (p - h)``; with ``p = sum_k weights[k] * H[k]`` and ``h = H[-1]`` that is the
    weighted sum with ``blend * weights``, plus ``1 - blend`` on the newest."""
    weights = np.asarray(weights, dtype=np.float64)
    rows = []
    for blend in (H3_VIDEO_BLEND, H3_AUDIO_BLEND):
        row = blend * weights
        row[-1] += 1.0 - blend
        rows.append(row)
    return np.stack(rows)


def h3_forecast_of(args: tuple, kwargs: dict) -> Callable[[list, np.ndarray], torch.Tensor]:
    """The forecast of a MiniMax-H3 call: audio rows held, video rows half forecast and half the
    newest stored output. Which rows are audio comes with the call (``token_tags``)."""
    token_tags = kwargs["token_tags"].reshape(-1)

    def forecast(features: list[torch.Tensor], weights: np.ndarray) -> torch.Tensor:
        rows = torch.as_tensor(
            h3_row_weights(weights), dtype=torch.float32, device=features[0].device
        )
        # The packed rows run along the dimension whose size is the sequence length.
        shape = features[0].shape
        row_dim = next(dim for dim, size in enumerate(shape) if size == token_tags.numel())
        view = [1] * len(shape)
        view[row_dim] = -1
        audio = (token_tags.to(features[0].device) == H3_AUDIO_TAG).view(view)
        acc = None
        for k, feature in enumerate(features):
            term = feature.float() * torch.where(audio, rows[1, k], rows[0, k])
            acc = term if acc is None else acc + term
        return acc.to(features[0].dtype)

    return forecast


def h3_adapter(hook_module: Any) -> Any:
    """Upstream ``MiniMaxH3DiTModel``. Guidance-distilled: one branch."""
    return make_adapter(
        hook_module,
        install=lambda transformer: install_gate(transformer, "blocks", pair_output=False),
        gate_of=lambda module: module.blocks[0],
        forecast_of=h3_forecast_of,
        max_history=H3_HISTORY_SLOTS,
    )
