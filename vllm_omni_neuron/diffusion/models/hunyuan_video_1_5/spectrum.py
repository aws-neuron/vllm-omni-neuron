# SPDX-License-Identifier: Apache-2.0
"""Spectrum adapter for HunyuanVideo-1.5 on Neuron.

Spectrum (``cache_backend: spectrum``) runs the transformer blocks on a fixed subset of the denoise
steps and forecasts their output on the others; see ``vllm_omni_neuron/diffusion/cache/spectrum``.

The prologue, the blocks and the output head are the DiT's own methods (``_prologue``,
``_run_blocks``, ``_finalize``), the ones its ``forward`` and its TeaCache extractor call, so a
change to ``forward`` cannot leave this path behind. The feature that is stored and forecast is the
video stream leaving the last block: still CP-sharded, so each rank keeps and forecasts its own
shard. The forecast is a weighted sum, element by element, so the shards of the forecast are the
forecasts of the shards; and the schedule is host-side arithmetic on the step count, so every rank
skips the same steps and the block collectives stay in step.
"""

from __future__ import annotations

import functools

import torch

from vllm_omni_neuron.diffusion.cache.spectrum.core import relative_l2_ratio, weighted_sum
from vllm_omni_neuron.diffusion.cache.spectrum.hook import SpectrumAdapter, SpectrumContext
from vllm_omni_neuron.diffusion.cache.spectrum_neuron import (
    FORECAST_SLOTS,
    SlotFillers,
    launch_forecast,
    register_adapter,
    upload_weights,
)
from vllm_omni_neuron.diffusion.models.hunyuan_video_1_5.compile_utils import (
    await_on_host,
    compile_graph,
)
from vllm_omni_neuron.lite_compat import is_lite_runtime

TRANSFORMER_CLS_NAME = "HunyuanVideo15Transformer3DModel"

__all__ = [
    "FORECAST_SLOTS",
    "SlotFillers",
    "build_context",
    "forecast",
    "forecast_error",
    "register",
    "upload_weights",
]


def build_context(
    module,
    hidden_states: torch.Tensor,
    timestep: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    encoder_attention_mask: torch.Tensor,
    encoder_hidden_states_2: torch.Tensor,
    encoder_perm: torch.Tensor,
    encoder_out_mask: torch.Tensor,
    rotary_emb: tuple[torch.Tensor, torch.Tensor],
    **kwargs,
) -> SpectrumContext:
    """Split one call of ``HunyuanVideo15Transformer3DModel.forward`` at the last block's output.

    The hook calls this in place of ``forward`` with that call's arguments, so the signature mirrors
    ``forward`` and Python binds them positionally or by keyword. ``**kwargs`` absorbs
    ``return_dict``, which ``forward`` ignores too, and carries ``timestep_key`` (the AdaLN-bank
    key) when the pipeline passes one.
    """
    prep = module._prologue(
        hidden_states,
        timestep,
        encoder_hidden_states,
        encoder_attention_mask,
        encoder_hidden_states_2,
        encoder_perm,
        encoder_out_mask,
        rotary_emb,
        timestep_key=kwargs.get("timestep_key"),
    )

    def run_blocks() -> torch.Tensor:
        """Run every block; return the video stream. The text stream is not needed after them."""
        return module._run_blocks(prep, prep.hidden, prep.encoder)[0]

    def finalize(video: torch.Tensor):
        """``forward``'s output for a video stream, real or forecast: always a 1-tuple."""
        return (module._finalize(video, prep),)

    # The weights of every forecast go to the device on the first step, before its blocks.
    prepare = functools.partial(upload_weights, device=hidden_states.device)
    return SpectrumContext(run_blocks=run_blocks, finalize=finalize, prepare=prepare)


@functools.cache
def _forecast_graph():
    """The core's ``weighted_sum`` compiled once as graph ``hunyuan_spectrum_forecast``."""
    # Not held on the DiT: Dynamo's caching precompile serializes the callable attributes of every
    # module a graph guards on, and a compiled callable does not serialize (see teacache.py).
    return compile_graph(weighted_sum, "hunyuan_spectrum_forecast")


def forecast(features: list[torch.Tensor], weights: torch.Tensor) -> torch.Tensor:
    """The forecast of a step that skips the blocks: one launch of the compiled weighted sum.

    ``weights`` is on the device already (``upload_weights``, the context's ``prepare``).
    """
    video = launch_forecast(_forecast_graph(), features, weights)
    if _lite_on_device(video):
        # A step that skips the blocks has no per-block wait (see LaggedAwait). Its launches are the
        # prologue, this graph and the output head, twice per step with sequential CFG, before the
        # pipeline's one wait per step; Lite holds 8 launches per core and raises on a ninth.
        await_on_host(video)
    return video


def _lite_on_device(tensor: torch.Tensor) -> bool:
    """Whether ``tensor`` is the result of a Lite launch, which returns before the device ran it."""
    return is_lite_runtime() and tensor.device.type != "cpu"


@functools.cache
def _error_graph():
    """The core's ``relative_l2_ratio`` compiled once as graph ``hunyuan_spectrum_error``."""
    return compile_graph(relative_l2_ratio, "hunyuan_spectrum_error")


def forecast_error(predicted: torch.Tensor, actual: torch.Tensor) -> float:
    """The shadow error of debug mode: one launch, and a one-element read to the host.

    Compiled for the same reason as the forecast: the eager measure of the core would run through
    Lite's per-op CPU fallback and move both features to the host. The read also waits for the
    launch, as the decision scalar of TeaCache does (see ``teacache.py``).
    """
    return float(_error_graph()(predicted, actual).cpu().item())


def register() -> None:
    """Register the adapter. Called when the DiT module is imported."""
    register_adapter(
        TRANSFORMER_CLS_NAME,
        SpectrumAdapter(
            build_context=build_context,
            forecast=forecast,
            max_history=FORECAST_SLOTS,
            error_fn=forecast_error,
            default_steps=50,  # as vLLM-Omni's HunyuanVideo15Pipeline.forward
        ),
    )
