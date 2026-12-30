# SPDX-License-Identifier: Apache-2.0
"""Spectrum adapter for FLUX.1-dev on Neuron.

Spectrum (``cache_backend: spectrum``) runs the transformer blocks on a fixed subset of the denoise
steps and forecasts their output on the others; see ``vllm_omni_neuron/diffusion/cache/spectrum``.

The FLUX DiT's ``forward`` orchestrates compiled units, and this adapter orchestrates the same
units, so that no step launches more graphs than it does without Spectrum:

- a step that runs the blocks (:func:`run_blocks`) launches the units ``forward`` launches, in its
  order. On the folded path the last one is the tail graph, which holds the last chunk of single
  blocks, the output projection and the Euler update; here it is that graph with the last single
  block's output as one more output (:func:`tail_with_block_output`). On the per-block path every
  block is a graph already, so the output is at hand between two of ``forward``'s units;
- a step that skips the blocks launches one graph (:func:`skip_blocks`): the forecast of that
  output, the output projection and the Euler update.

So two graphs are new, both made of the DiT's own methods. The DiT itself is not changed.

The feature is the joint text and image rows of this TP rank that leave the last single block.
The forecast is a weighted sum, element by element, so every rank forecasts its own rows. The
weights of every forecast go to the device on the first step (``upload_weights``), and the zeros of
the open slots on the first step that skips the blocks (``SlotFillers``). Either copy waits for the
request's condition graph to finish.

The denoise loop hands ``forward`` the index of each step, which the hook takes as the step of the
schedule. A request with several images runs the loop once per image: the index starts over, and
so does the schedule. FLUX.1-dev is guidance-distilled, so there is one CFG branch.
"""

from __future__ import annotations

import functools

import torch

from vllm_omni_neuron.diffusion.cache.spectrum.core import relative_l2_ratio, weighted_sum
from vllm_omni_neuron.diffusion.cache.spectrum.hook import SpectrumAdapter, SpectrumContext
from vllm_omni_neuron.diffusion.cache.spectrum_neuron import (
    FORECAST_SLOTS,
    launch_forecast,
    pad_features,
    register_adapter,
    upload_weights,
)
from vllm_omni_neuron.diffusion.device import await_device_tensor

TRANSFORMER_CLS_NAME = "NeuronFluxTransformer2DModel"


def _tail_after_blocks(module, h, final_mod, step, image_rows, latents, dt):
    """What the DiT's ``_tail`` does after its single blocks: ``_tail`` itself, given none. The
    output projection and, with ``dt``, the Euler update."""
    return module._tail((), h, (), final_mod, step, None, None, image_rows, latents, dt)


def tail_with_block_output(
    module, blocks, h, mods, final_mod, step, cos, sin, image_rows, latents, dt
):
    """The DiT's ``_tail`` with the last single block's output as a second output.

    ``_tail`` is the last single blocks, the output projection and the Euler update in one graph.
    A graph cannot be left halfway, so Spectrum's copy of it also returns what Spectrum stores.
    """
    h = module._single_chain(blocks, h, mods, step, cos, sin)
    return _tail_after_blocks(module, h, final_mod, step, image_rows, latents, dt), h


def skip_blocks(module, weights, final_mod, step, image_rows, latents, dt, *history):
    """A step that skips the blocks: the forecast of the last single block's output, the weighted
    sum of the stored outputs ``history``, and the rest of the DiT's ``_tail`` on it."""
    feature = weighted_sum(weights, *history)
    return _tail_after_blocks(module, feature, final_mod, step, image_rows, latents, dt)


def _unit(module, function, graph):
    """``function`` compiled (``graph()``) when the DiT's own units are, else ``function``."""
    return graph() if module._tail_graph is not type(module)._tail else function


def run_blocks(module, latents, cond, step, layout, dt):
    """Every double and single block: ``(the last single block's output, the step's output)``.

    Follows ``NeuronFluxTransformer2DModel._folded`` and ``_per_block``. On the folded path the
    tail graph computes both; on the per-block path the step's output is None here, and
    :func:`finish` computes it.
    """
    singles = module.single_transformer_blocks
    if not module.folds(layout):
        cos, sin = layout.cos, layout.sin
        x = module._track(module._embed_graph(module, latents, layout.img_index_tp))
        c = cond.context
        for i in range(len(module.transformer_blocks)):
            blocks = module.transformer_blocks[i : i + 1]
            x, c = module._double_graph(blocks, x, c, cond.double[i : i + 1], step, cos, sin)
            module._track(x)
        h = module._track(module._join_graph(c, x, layout.txt_rows_tp))
        cos, sin = layout.joint_cos, layout.joint_sin
        for i in range(len(singles)):
            h = module._track(
                module._single_graph(singles[i : i + 1], h, cond.single[i : i + 1], step, cos, sin)
            )
        return h, None

    cos, sin = layout.joint_cos, layout.joint_sin
    h = module._track(
        module._head_graph(
            module,
            module.transformer_blocks,
            latents,
            layout.img_index_tp,
            cond.context,
            cond.double,
            step,
            layout.cos,
            layout.sin,
            layout.txt_rows_tp,
        )
    )
    n = module.single_per_graph
    last = len(singles) - n
    for i in range(0, last, n):
        h = module._track(
            module._single_graph(singles[i : i + n], h, cond.single[i : i + n], step, cos, sin)
        )
    out, feature = _unit(module, tail_with_block_output, _tail_graph)(
        module,
        singles[last:],
        h,
        cond.single[last:],
        cond.final,
        step,
        cos,
        sin,
        layout.joint_image_rows,
        latents,
        dt,
    )
    return feature, module._track(out)


def finish(module, feature, latents, cond, step, layout, dt):
    """``forward``'s output for the last single block's output on the per-block path: the
    prediction, or with ``dt`` the Euler-updated latents. The units ``forward`` runs there."""
    out = module._track(
        module._final_graph(module, feature, cond.final, step, layout.joint_image_rows)
    )
    return out if dt is None else module._euler_graph(latents, out, dt)


def build_context(module, latents, cond, index: int, layout, dt=None) -> SpectrumContext:
    """One call of ``NeuronFluxTransformer2DModel.forward``, as a step that runs the blocks or one
    that skips them.

    The hook calls this in place of ``forward`` with that call's arguments.
    """
    step = cond.steps[index]
    outputs: list[torch.Tensor | None] = []

    def blocks() -> torch.Tensor:
        feature, output = run_blocks(module, latents, cond, step, layout, dt)
        outputs.append(output)
        return feature

    def finalize(feature: torch.Tensor):
        """``forward``'s output on a step that ran the blocks."""
        if outputs[-1] is not None:
            return outputs[-1]
        return finish(module, feature, latents, cond, step, layout, dt)

    def skip(features: list[torch.Tensor], weights: torch.Tensor):
        """``forward``'s output on a step that skips the blocks: one launch."""
        return module._track(
            _unit(module, skip_blocks, _skip_graph)(
                module,
                weights,
                cond.final,
                step,
                layout.joint_image_rows,
                latents,
                dt,
                *pad_features(features, weights.shape[-1], condition_done),
            )
        )

    @functools.cache  # the first step copies many tensors, and waits before the first of them
    def condition_done() -> None:
        """Wait for the graph that computed ``cond``: called before a copy to the device.

        The graph may still run on the first two steps, and a host-to-device copy made while it
        runs can corrupt its outputs (see ``NeuronFluxPipeline.forward``, which copies the noise
        before it).
        """
        await_device_tensor(cond.final)

    return SpectrumContext(
        run_blocks=blocks,
        finalize=finalize,
        step_index=index,
        # The weights of every forecast go to the device on the first step, before its launches.
        prepare=functools.partial(
            upload_weights, device=latents.device, before_copy=condition_done
        ),
        skip=skip,
    )


def _compile(function, name: str):
    """Compile a small arithmetic graph as the DiT compiles its small units."""
    from vllm_neuron.envs import get_compile_backend_name

    from vllm_omni_neuron.diffusion.models.flux.flux_transformer import (
        TRANSFORMER_COMPILER_ARGS,
        compile_unit,
    )

    return compile_unit(
        function, name, TRANSFORMER_COMPILER_ARGS, backend=get_compile_backend_name()
    )


@functools.cache
def _tail_graph():
    """:func:`tail_with_block_output` compiled once as graph ``flux_spectrum_tail``."""
    return _compile(tail_with_block_output, "flux_spectrum_tail")


@functools.cache
def _skip_graph():
    """:func:`skip_blocks` compiled once as graph ``flux_spectrum_skip``."""
    return _compile(skip_blocks, "flux_spectrum_skip")


@functools.cache
def _forecast_graph():
    """The core's ``weighted_sum`` compiled once as graph ``flux_spectrum_forecast``."""
    return _compile(weighted_sum, "flux_spectrum_forecast")


@functools.cache
def _error_graph():
    """The core's ``relative_l2_ratio`` compiled once as graph ``flux_spectrum_error``."""
    return _compile(relative_l2_ratio, "flux_spectrum_error")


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
            max_history=FORECAST_SLOTS,
            error_fn=forecast_error,
            default_steps=28,  # as NeuronFluxPipeline.forward
        ),
    )
