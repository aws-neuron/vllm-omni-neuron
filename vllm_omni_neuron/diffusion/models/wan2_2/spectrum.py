# SPDX-License-Identifier: Apache-2.0
"""Spectrum adapter for Wan2.2 on Neuron (text-to-video and image-to-video share the DiT).

Spectrum (``cache_backend: spectrum``) runs the transformer blocks on a fixed subset of the denoise
steps and forecasts their output on the others; see ``vllm_omni_neuron/diffusion/cache/spectrum``.

Without a cache backend a forward of the Wan DiT is one compiled graph, which leaves no place to
skip the blocks. With Spectrum each kind of step is one graph
(``WanTransformer3DModel.compile_spectrum``; the pipeline's ``compile_transformer`` picks it when
:func:`install` has marked the DiT):

- a step that runs the blocks launches the whole DiT, as it does without Spectrum, with the last
  block's output as one more output of the graph;
- a step that skips them launches one graph that forecasts that output and runs the output head on
  it. Of the prologue it runs the timestep embedding only.

So a forward is one launch either way. The steps that run the blocks keep the whole-DiT graph, and
the pipeline's one wait per step bounds the Lite runtime's queue as before: this adapter waits for
nothing and reads nothing to the host, which CPU compile mode requires. The weights of every
forecast, of both experts, go to the device on the first step of the request (``upload_weights``,
:func:`announce_experts`), not on the steps that forecast. The first forecast of a feature shape
also copies the zeros of the open slots (``SlotFillers``).

``spectrum_split_epilogue`` makes a step that runs the blocks two launches, the blocks and the
output head, to measure what the second one costs (see ``NeuronSpectrumBackend``). The pipeline
still waits once per step. Between two waits T2V under CFG-parallel then launches 8 graphs: the
cast of the latents, these two, the CFG combine, the cast back and three of the scheduler. That is
as many as the Lite runtime queues, so nothing can be added to such a step without another wait.

Three things are particular to Wan2.2:

- two experts. The high-noise transformer runs the first steps and the low-noise one the rest. Each
  has its own hook and so its own schedule, which starts with a warm-up of its own, as in SGLang.
  The time axis of the fit is the request's step index, which the pipeline publishes.
- the CFG branches. vLLM-Omni stamps the branch on ``pipeline.transformer`` only, so the second
  expert would not see it. The adapter tells the branches apart by their encoder context instead,
  the way the pipeline keys its cross-attention K/V cache.
- that K/V cache. The first call of an expert brings no K/V and expects them back. It is a step
  that runs the blocks, because every expert starts with a warm-up, and the first-step graph
  generates and returns them as it does without Spectrum. Should a later call bring none on a step
  that skips the blocks, the skip graph projects and returns them.

Pipeline parallelism is refused, as Cache-DiT refuses it: a stage holds a part of the blocks, and
the last block's output exists on the last stage only.

The feature is the output of the last block on this rank: its CP shard of the sequence, and under
sequence parallelism its TP shard of that. The forecast is a weighted sum, element by element, so
every rank forecasts its own shard.
"""

from __future__ import annotations

import functools

import torch
from diffusers.models.modeling_outputs import Transformer2DModelOutput

from vllm_omni_neuron.diffusion.cache.spectrum.core import relative_l2_ratio, weighted_sum
from vllm_omni_neuron.diffusion.cache.spectrum.hook import (
    SpectrumAdapter,
    SpectrumContext,
    announce_steps,
)
from vllm_omni_neuron.diffusion.cache.spectrum_neuron import (
    FORECAST_SLOTS,
    launch_forecast,
    pad_features,
    register_adapter,
    upload_weights,
)

TRANSFORMER_CLS_NAME = "WanTransformer3DModel"


def install(transformer) -> None:
    """Mark the DiT for the pipeline's ``compile_transformer``: compile the Spectrum graphs.

    Raises:
        NotImplementedError: the DiT is a stage of a pipeline-parallel layout.
    """
    if not (
        getattr(transformer, "is_first_pp_stage", True)
        and getattr(transformer, "is_last_pp_stage", True)
    ):
        raise NotImplementedError(
            "Spectrum does not support pipeline parallelism. "
            "Set pipeline_parallel_size to 1 or disable the cache backend."
        )
    transformer._spectrum_enabled = True


def announce_experts(pipeline, timesteps: list[float], boundary: float | None) -> None:
    """Tell Spectrum which steps each expert runs. The pipelines call it before their loop.

    The loop gives a step to the low-noise expert when its timestep is below ``boundary``.
    """
    experts = (pipeline.transformer, pipeline.transformer_2)
    if boundary is None or None in experts:
        return  # one transformer runs every step
    switch = sum(timestep >= boundary for timestep in timesteps)
    announce_steps(experts, (range(switch), range(switch, len(timesteps))))


def _graph(module, name: str):
    """The compiled graph ``name``, or the method itself where the DiT was not compiled."""
    return getattr(module, f"_compiled_spectrum_{name}", None) or getattr(
        module, f"_spectrum_{name}"
    )


def build_context(
    module,
    hidden_states: torch.Tensor,
    timestep: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    encoder_hidden_states_image: torch.Tensor | None = None,
    return_dict: bool = True,
    attention_kwargs: dict | None = None,
    cross_attention_kv_cache: tuple[torch.Tensor, ...] | None = None,
    _return_cross_attention_kv_cache: bool = False,
    **kwargs,
) -> SpectrumContext:
    """One call of ``WanTransformer3DModel.forward``, as a step that runs the blocks or one that
    skips them.

    The hook calls this in place of ``forward`` with that call's arguments, so the signature
    mirrors ``forward``; ``attention_kwargs`` and ``**kwargs`` are unused there too.
    """
    call = (hidden_states, timestep, encoder_hidden_states, encoder_hidden_states_image)
    split = getattr(module, "_spectrum_split_epilogue", False)
    results: list[tuple[torch.Tensor | None, tuple[torch.Tensor, ...]]] = []

    def result(output: torch.Tensor, generated: tuple[torch.Tensor, ...]):
        """What ``forward`` returns for ``output``, with the K/V this call generated."""
        if _return_cross_attention_kv_cache:
            return (output, *(generated or cross_attention_kv_cache))
        if not return_dict:
            return (output,)
        return Transformer2DModelOutput(sample=output)

    def run_blocks() -> torch.Tensor:
        """Launch the whole DiT; keep its output for ``finalize`` and return the feature. When the
        step is split, launch the blocks alone, which leave the output to ``finalize``."""
        graph = "blocks" if split else "full"
        if cross_attention_kv_cache is None:
            returned = _graph(module, f"{graph}_cache_gen")(*call)
        else:
            returned = _graph(module, graph)(*call, cross_attention_kv_cache)
        output, feature, *generated = (None, *returned) if split else returned
        results.append((output, tuple(generated)))
        return feature

    def finalize(feature: torch.Tensor):
        """``forward``'s output on a step that ran the blocks: the same launch computed it, or,
        when the step is split, one more launch does."""
        output, generated = results[-1]
        if split:
            (output,) = _graph(module, "epilogue")(feature, *call)
        return result(output, generated)

    def skip(features: list[torch.Tensor], weights: torch.Tensor):
        """``forward``'s output on a step that skips the blocks: one launch."""
        output, *generated = _graph(module, "skip")(
            weights,
            hidden_states,
            timestep,
            encoder_hidden_states,
            encoder_hidden_states_image,
            _return_cross_attention_kv_cache and cross_attention_kv_cache is None,
            *pad_features(features, weights.shape[-1]),
        )
        return result(output, tuple(generated))

    # The same key the pipeline's K/V cache uses: one encoder context per CFG branch, each the same
    # tensors on every step of a request.
    branch_key = (id(encoder_hidden_states), id(encoder_hidden_states_image))
    return SpectrumContext(
        run_blocks=run_blocks,
        finalize=finalize,
        branch_key=branch_key,
        # The weights of every forecast go to the device on the first step (announce_experts).
        prepare=functools.partial(upload_weights, device=hidden_states.device),
        skip=skip,
    )


def _spectrum_forecast(weights: torch.Tensor, *history: torch.Tensor) -> torch.Tensor:
    return weighted_sum(weights, *history)


def _spectrum_error(predicted: torch.Tensor, actual: torch.Tensor) -> torch.Tensor:
    return relative_l2_ratio(predicted, actual)


def _compile(helper):
    """Compile a small arithmetic graph the way the pipeline compiles its own (``wan<name>``)."""
    from vllm_neuron.envs import get_compile_backend_name

    # Imported here: the pipeline module imports the DiT, which registers this adapter on import.
    from vllm_omni_neuron.diffusion.models.wan2_2.pipeline_wan2_2 import _compile_lite_helper

    return _compile_lite_helper(helper, backend=get_compile_backend_name())


@functools.cache
def _forecast_graph():
    """The core's ``weighted_sum`` compiled once as graph ``wan_spectrum_forecast``."""
    return _compile(_spectrum_forecast)


@functools.cache
def _error_graph():
    """The core's ``relative_l2_ratio`` compiled once as graph ``wan_spectrum_error``."""
    return _compile(_spectrum_error)


def forecast(features: list[torch.Tensor], weights: torch.Tensor) -> torch.Tensor:
    """The forecast alone, one launch of the compiled weighted sum. Debug mode launches it on a
    step that ran the blocks, to compare it with their output; a step that skips the blocks
    forecasts inside its own graph."""
    return launch_forecast(_forecast_graph(), features, weights)


def forecast_error(predicted: torch.Tensor, actual: torch.Tensor) -> float:
    """The shadow error of debug mode: one launch, and a one-element read to the host."""
    return float(_error_graph()(predicted, actual).cpu().item())


def register() -> None:
    """Register the adapter. Called when the DiT module is imported."""
    register_adapter(
        TRANSFORMER_CLS_NAME,
        SpectrumAdapter(
            build_context=build_context,
            forecast=forecast,
            install=install,
            max_history=FORECAST_SLOTS,
            error_fn=forecast_error,
            default_steps=40,  # as vLLM-Omni's Wan2.2 pipelines, T2V and I2V
        ),
        split_epilogue=True,
    )
