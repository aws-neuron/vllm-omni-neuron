# SPDX-License-Identifier: Apache-2.0
"""Spectrum adapter for MiniMax-H3 on Neuron.

Spectrum (``cache_backend: spectrum``) runs the transformer blocks on a fixed subset of the denoise
steps and forecasts their output on the others; see ``vllm_omni_neuron/diffusion/cache/spectrum``.

Without a cache backend the MiniMax-H3 DiT is one compiled graph, which leaves no place to skip the
blocks. With Spectrum each kind of step is one graph
(``MiniMaxH3Transformer3DModel._compile_spectrum``; the DiT's ``compile`` picks it when
:func:`install` has marked the DiT):

- a step that runs the blocks launches the whole model, as it does without Spectrum, with the last
  block's output as one more output of the graph;
- a step that skips them launches one graph that forecasts that output and runs the epilogue on it.

So a step launches as many graphs as without Spectrum, the DiT and the scheduler update. The steps
that run the blocks keep the whole-model graph, and the pipeline's bound of two steps in flight
bounds the Lite runtime's queue as before: this adapter waits for nothing. The weights of every
forecast go to the device on the first step (``upload_weights``), like the pipeline's scheduler
coefficients, not on the steps that forecast. The first forecast of a feature shape also copies the
zeros of the open slots (``SlotFillers``).

``spectrum_split_epilogue`` makes a step that runs the blocks two launches of the DiT, the blocks
and the epilogue, to measure what the second one costs (see ``NeuronSpectrumBackend``). The
pipeline still keeps two steps in flight. With the scheduler update two such steps are 6 launches,
and the Lite runtime queues 8. With neither ``adaln_cache`` nor ``adaln_on_host`` every step also
launches the graph of the AdaLN projections. Two split steps would then fill the queue, and one more
launch before the loop would overflow it, so :func:`install` refuses the split there.

The feature is the output of the last block on this rank: its CP slice of the packed sequence, and
under sequence parallelism its 1/TP of that slice. The forecast is a weighted sum, row by row, so
every rank forecasts its own rows.

Three things are particular to MiniMax-H3:

- the settings. SGLang runs Spectrum on MiniMax-H3 with settings of its own, and this adapter takes
  them over so that the same parameters give the same forecast. At most 8 outputs are stored. The
  audio rows are not forecast: they are held at the newest stored output. The forecast of the video
  rows is averaged with that newest output. All three are weights on the stored outputs, so the
  forecast is still one weighted sum, with one row of weights for the audio rows and one for the
  others (:func:`row_weights`).
- the rows. The packed sequence is text, keyframe conditions, audio, video, and a rank holds a slice
  of it. Which of a rank's rows are audio depends on the request, so the forecast finds them in
  ``token_tags``, which comes with every call. That is why the graphs are launched per call
  (``SpectrumContext.skip`` and ``SpectrumContext.forecast``).
- the step count. The scheduler takes ``num_inference_steps`` as its grid points, the terminal one
  included, so a request for 50 steps is 49 calls of the DiT. The pipeline publishes the step index
  and that count in vLLM-Omni's forward context, as upstream's MiniMax-H3 loop does, and the hook
  reads them there.

SGLang forecasts the target audio and video rows only and leaves every other row at the DiT's
input. Here every row a rank holds goes through the same weighted sum, text rows included, with the
weights of the video rows. The DiT's output is the same either way, because the heads' output is
read at the video and audio rows only. SGLang's path needs sequence parallelism off; this one does
not, since no row leaves its rank.

The single-device layout (``compile_per_block``) is refused. It runs the DiT block by block because
the whole-model graph does not fit one device, within about 1 GB of free HBM at 768p; one block
output is 0.4 GB there, and Spectrum stores up to 8.
"""

from __future__ import annotations

import functools

import numpy as np
import torch

from vllm_omni_neuron.diffusion.cache.spectrum.core import relative_l2_ratio
from vllm_omni_neuron.diffusion.cache.spectrum.hook import SpectrumAdapter, SpectrumContext
from vllm_omni_neuron.diffusion.cache.spectrum_neuron import (
    pad_features,
    register_adapter,
    upload_weights,
)

TRANSFORMER_CLS_NAME = "MiniMaxH3Transformer3DModel"

#: Inputs of the compiled forecast, and so the most outputs a request keeps. SGLang's
#: ``H3_SPECTRUM_HISTORY_SIZE``; the parameter ``history_size`` can only lower it.
HISTORY_SLOTS = 8
#: Weight of the forecast in its blend with the newest stored output, for the video rows and for
#: the audio rows. SGLang's ``H3_VIDEO_BLEND_WEIGHT`` and ``H3_AUDIO_BLEND_WEIGHT``. At 0 the rows
#: are the newest stored output.
VIDEO_BLEND = 0.5
AUDIO_BLEND = 0.0


def install(transformer) -> None:
    """Mark the DiT for its ``compile``: compile the Spectrum graphs, not the whole model.

    Raises:
        NotImplementedError: the DiT runs block by block (``compile_per_block``), or
            ``spectrum_split_epilogue`` is on and every step launches the AdaLN graph too.
    """
    config = getattr(transformer, "config", None)
    if getattr(config, "compile_per_block", False):
        raise NotImplementedError(
            "Spectrum does not support compile_per_block, the single-device layout of MiniMax-H3: "
            "it keeps up to 8 block outputs in HBM, which that layout has no room for. Disable the "
            "cache backend, or use a layout that compiles the whole model."
        )
    if getattr(transformer, "_spectrum_split_epilogue", False) and not (
        config.adaln_cache or config.adaln_on_host
    ):
        raise NotImplementedError(
            "On MiniMax-H3 spectrum_split_epilogue needs adaln_cache: true (or adaln_on_host: true) "
            "in model_config. Without them every step also launches the graph of the AdaLN "
            "projections, and the two steps in flight would fill the 8 launches that the Lite "
            "runtime queues."
        )
    transformer._spectrum_enabled = True


def _graph(module, name: str):
    """The compiled graph ``name``, or the method itself where the DiT was not compiled."""
    return getattr(module, f"_compiled_spectrum_{name}", None) or getattr(
        module, f"_spectrum_{name}"
    )


def row_weights(weights: np.ndarray) -> np.ndarray:
    """``[2, n]`` from the ``n`` forecast weights: row 0 for the video rows, row 1 for the audio rows.

    SGLang blends a forecast ``p`` with the newest stored output ``h`` as ``h + blend * (p - h)``.
    ``p`` is ``sum_k weights[k] * H[k]`` and ``h`` is ``H[-1]``, so the blend is the weighted sum
    with ``blend * weights``, plus ``1 - blend`` on the newest.
    """
    weights = np.asarray(weights, dtype=np.float64)
    rows = []
    for blend in (VIDEO_BLEND, AUDIO_BLEND):
        row = blend * weights
        row[-1] += 1.0 - blend
        rows.append(row)
    return np.stack(rows)


def build_context(
    module,
    hidden_states: torch.Tensor,
    audio_hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    timestep: torch.Tensor,
    timestep_indices: torch.Tensor,
    token_tags: torch.Tensor,
    position_ids: torch.Tensor,
    video_indices: torch.Tensor,
    audio_indices: torch.Tensor,
    packed_sources: torch.Tensor,
    block_modulations: tuple[torch.Tensor, ...],
    return_dict: bool = True,
) -> SpectrumContext:
    """One call of ``MiniMaxH3Transformer3DModel.forward``, as a step that runs the blocks or one
    that skips them.

    The hook calls this in place of ``forward`` with that call's arguments, so the signature
    mirrors ``forward``. ``block_modulations`` is read on the steps that run the blocks only.
    """
    split = getattr(module, "_spectrum_split_epilogue", False)
    outputs: list[tuple[torch.Tensor, torch.Tensor]] = []

    def run_blocks() -> torch.Tensor:
        """Launch the whole model; keep its output for ``finalize`` and return the feature. When
        the step is split, launch the blocks alone, which leave the output to ``finalize``."""
        returned = _graph(module, "blocks" if split else "full")(
            hidden_states,
            audio_hidden_states,
            encoder_hidden_states,
            timestep,
            timestep_indices,
            token_tags,
            position_ids,
            video_indices,
            audio_indices,
            packed_sources,
            block_modulations,
        )
        if split:
            return returned
        video_output, audio_output, feature = returned
        outputs.append((video_output, audio_output))
        return feature

    def finalize(feature: torch.Tensor):
        """``forward``'s output on a step that ran the blocks: the same launch computed it, or,
        when the step is split, one more launch does."""
        if split:
            outputs.append(
                _graph(module, "epilogue")(
                    feature, timestep, timestep_indices, video_indices, audio_indices
                )
            )
        return module._finish(outputs[-1], return_dict)

    def skip(features: list[torch.Tensor], weights: torch.Tensor):
        """``forward``'s output on a step that skips the blocks: one launch."""
        return module._finish(
            _graph(module, "skip")(
                weights,
                token_tags,
                timestep,
                timestep_indices,
                video_indices,
                audio_indices,
                *pad_features(features, HISTORY_SLOTS),
            ),
            return_dict,
        )

    def forecast(features: list[torch.Tensor], weights: torch.Tensor) -> torch.Tensor:
        """The forecast alone. Debug mode launches it on a step that ran the blocks, to compare
        it with their output."""
        return _graph(module, "forecast")(
            weights, token_tags, *pad_features(features, HISTORY_SLOTS)
        )

    def prepare(weights: np.ndarray) -> torch.Tensor:
        """The two rows of weights of one forecast, on the device."""
        return upload_weights(row_weights(weights), hidden_states.device, HISTORY_SLOTS)

    return SpectrumContext(
        run_blocks=run_blocks, finalize=finalize, forecast=forecast, prepare=prepare, skip=skip
    )


@functools.cache
def _error_graph():
    """The core's ``relative_l2_ratio`` compiled once as graph ``minimax_h3_spectrum_error``."""
    from vllm_neuron.envs import get_compile_backend_name

    # Imported here: the pipeline module imports the DiT, which registers this adapter on import.
    from vllm_omni_neuron.diffusion.models.minimax_h3.pipeline_minimax_h3 import (
        TRANSFORMER_COMPILER_ARGS,
    )

    return torch.compile(
        relative_l2_ratio,
        backend=get_compile_backend_name(),
        fullgraph=True,
        dynamic=False,
        options={
            "model_name": "minimax_h3_spectrum_error",
            "compiler_args": list(TRANSFORMER_COMPILER_ARGS),
        },
    )


def forecast_error(predicted: torch.Tensor, actual: torch.Tensor) -> float:
    """The shadow error of debug mode: one launch, and a one-element read to the host.

    It covers every row the rank holds. A rank whose slice is text rows reports the error of rows
    the heads never read, so on MiniMax-H3 the errors to look at are those of the ranks that hold
    video rows; the debug switch prints every rank's.
    """
    return float(_error_graph()(predicted, actual).cpu().item())


def register() -> None:
    """Register the adapter. Called when the DiT module is imported."""
    register_adapter(
        TRANSFORMER_CLS_NAME,
        SpectrumAdapter(
            build_context=build_context,
            install=install,
            max_history=HISTORY_SLOTS,
            error_fn=forecast_error,
            default_steps=50,  # as the pipeline's DEFAULT_NUM_STEPS
        ),
        forecast_per_call=True,
        split_epilogue=True,
    )
