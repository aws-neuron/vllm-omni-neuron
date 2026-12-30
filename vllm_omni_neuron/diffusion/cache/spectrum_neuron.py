# SPDX-License-Identifier: Apache-2.0
"""Spectrum on Neuron: subclasses of the generic hook and backend, and the adapter registry.

The generic part (``cache/spectrum``) decides on the host which steps run the transformer blocks and
with which weights the other steps are forecast. What Neuron adds:

- the forecast of an adapter is a compiled graph, and so is the error measure of debug mode: under
  the Lite runtime eager device arithmetic runs through a per-op CPU fallback, a host round trip per
  operation;
- the hook declares that with ``lite_safe = True``, which a DiT's ``apply_compiler`` checks under
  Lite;
- the debug switch is the plugin's ``VLLM_OMNI_NEURON_SPECTRUM_DEBUG``;
- the cache config takes one more key, ``spectrum_split_epilogue``: a second layout of the steps
  that run the blocks, to measure against the default one (:class:`NeuronSpectrumBackend`).

A model module registers its adapter on import with :func:`register_adapter`, the way it registers
its TeaCache extractor. What every adapter's compiled forecast needs is here too:

- a graph has a fixed number of inputs, so the history is padded to :data:`FORECAST_SLOTS`
  (:func:`pad_weights`, :func:`pad_features`, :func:`launch_forecast`);
- the weights go to the device before the first step of a request, not on the steps that use them
  (:func:`upload_weights`): a host-to-device copy waits for the work queued on the device, so a
  copy per step would hold the host until the step before it ends. The pipelines send their
  per-step scheduler constants the same way.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

from vllm_omni_neuron import envs
from vllm_omni_neuron.diffusion.cache.spectrum.hook import (
    SpectrumAdapter,
    SpectrumBackend,
    SpectrumHook,
    config_mapping,
)

#: Transformer class name -> adapter. Filled by the model modules when they are imported.
NEURON_SPECTRUM_ADAPTERS: dict[str, SpectrumAdapter] = {}

#: Key of the cache config, the same for every model: launch a step that runs the blocks as two
#: graphs, the blocks and the output head. See :class:`NeuronSpectrumBackend`.
SPLIT_EPILOGUE_KEY = "spectrum_split_epilogue"

#: Class names of the transformers that can. Filled by :func:`register_adapter`.
SPLIT_EPILOGUE_TRANSFORMERS: set[str] = set()

#: Inputs of a compiled forecast, and so the most features a branch keeps. A graph has a fixed
#: number of inputs, and one graph per history length would be ten graphs in a default run. The
#: default schedule stores 14 features in 50 steps. A schedule with more real steps than this fits
#: its forecast to the newest ``FORECAST_SLOTS`` of them; ``spectrum_history_size`` can only lower
#: the number. The slots a shorter history leaves open take zero tensors (see ``SlotFillers``).
FORECAST_SLOTS = 16


class SlotFillers:
    """Zero tensors for the forecast's open slots: one set per process, for the newest feature shape.

    Each open slot needs a tensor of its own. Dynamo turns arguments that are one object into one
    graph input and guards on which arguments those were, so a history padded with repeats of one
    feature compiles a graph per history length after all. With a tensor of its own in every slot,
    every history length runs the same graph.

    The cost is memory: ``FORECAST_SLOTS`` minus the shortest history that is forecast from
    (``spectrum_warmup_steps``; 11 tensors by default), each the size of one feature, kept until a
    feature of another shape arrives. They are copied to the device at the first forecast of the
    first request with that shape; later forecasts and requests find them here.
    """

    def __init__(self) -> None:
        self._like: tuple | None = None
        self._tensors: list[torch.Tensor] = []

    def take(
        self, like: torch.Tensor, count: int, before_copy: Callable[[], None] | None = None
    ) -> list[torch.Tensor]:
        """``count`` zero tensors of ``like``'s shape, dtype and device: the same ones on every call.

        ``before_copy`` is called when some of them are not here yet, before they are copied.
        """
        key = (tuple(like.shape), like.dtype, like.device)
        if key != self._like:
            self._like, self._tensors = key, []
        if before_copy is not None and len(self._tensors) < count:
            before_copy()
        while len(self._tensors) < count:
            # Made on the host and copied over, like the weights: no eager device math under Lite.
            self._tensors.append(torch.zeros(like.shape, dtype=like.dtype).to(like.device))
        return self._tensors[:count]


class WeightUploads:
    """Forecast weights on a device: one tensor per distinct array of padded weights.

    The weights of a schedule are the same in every request with that schedule, and in both CFG
    branches of a request. So an array is copied to the device the first time it is asked for and
    found here afterwards. The least recently used tensors are dropped past ``capacity``; the
    default schedule needs 36 of them in 50 steps.
    """

    def __init__(self, capacity: int = 512) -> None:
        self._capacity = capacity
        self._tensors: OrderedDict[tuple, torch.Tensor] = OrderedDict()

    def get(
        self,
        padded: np.ndarray,
        device: torch.device,
        before_copy: Callable[[], None] | None = None,
    ) -> torch.Tensor:
        """``padded`` as an FP32 tensor on ``device``: the same tensor for the same values.

        ``before_copy`` is called when the tensor is not here yet, before it is copied.
        """
        key = (device, padded.shape, padded.tobytes())
        tensor = self._tensors.get(key)
        if tensor is None:
            if before_copy is not None:
                before_copy()
            # Cast on the host: under Lite a host-to-device copy cannot also cast.
            tensor = torch.tensor(padded, dtype=torch.float32).to(device)
            self._tensors[key] = tensor
            if len(self._tensors) > self._capacity:
                self._tensors.popitem(last=False)
        else:
            self._tensors.move_to_end(key)
        return tensor

    def __len__(self) -> int:
        return len(self._tensors)


_fillers = SlotFillers()
_uploads = WeightUploads()


def pad_weights(weights: np.ndarray, slots: int = FORECAST_SLOTS) -> np.ndarray:
    """``weights`` filled up to ``slots`` entries along its last axis with zeros, in float64.

    ``weights`` holds one weight per stored feature along its last axis; an adapter that weights
    groups of rows apart passes one row of weights per group.
    """
    weights = np.asarray(weights, dtype=np.float64)
    if weights.ndim < 1 or not 0 < weights.shape[-1] <= slots:
        raise ValueError(
            f"expected weights for 1 to {slots} features, got weights of shape {weights.shape}"
        )
    padded = np.zeros((*weights.shape[:-1], slots), dtype=np.float64)
    padded[..., : weights.shape[-1]] = weights
    return padded


def upload_weights(
    weights: np.ndarray,
    device: torch.device,
    slots: int = FORECAST_SLOTS,
    before_copy: Callable[[], None] | None = None,
) -> torch.Tensor:
    """The weights of one forecast as the graph takes them: padded to ``slots``, FP32, on ``device``.

    An adapter gives this to the hook as ``SpectrumContext.prepare``. The hook then calls it for
    every forecast of a request on the request's first step, so the copies happen there and not on
    the steps that forecast. The weights are computed on the host in float64 and enter the graph
    as an FP32 tensor, so the graph is the same for every step and every blend weight.

    ``before_copy`` is called before a copy, and not for weights that are on the device already: a
    model that must not copy while one of its graphs runs waits for the graph there (FLUX.1).
    """
    return _uploads.get(pad_weights(weights, slots), torch.device(device), before_copy)


def pad_features(
    features: list[torch.Tensor],
    slots: int = FORECAST_SLOTS,
    before_copy: Callable[[], None] | None = None,
) -> list[torch.Tensor]:
    """``features`` filled up to ``slots`` tensors with zero tensors of their shape.

    The filler only has to be a valid input of the right shape, and a tensor of its own (see
    :class:`SlotFillers`); its weight is zero (:func:`pad_weights`). ``before_copy`` is called
    before fillers are copied to the device, as in :func:`upload_weights`.
    """
    count = len(features)
    if not 0 < count <= slots:
        raise ValueError(f"expected 1 to {slots} features, got {count}")
    return list(features) + _fillers.take(features[-1], slots - count, before_copy)


def launch_forecast(graph, features: list[torch.Tensor], weights: torch.Tensor) -> torch.Tensor:
    """One launch of a compiled ``weighted_sum``: the uploaded weights and the padded history.

    ``weights`` comes from :func:`upload_weights`; its last axis gives the number of slots.
    """
    return graph(weights, *pad_features(features, weights.shape[-1]))


def register_adapter(
    transformer_cls_name: str,
    adapter: SpectrumAdapter,
    *,
    forecast_per_call: bool = False,
    split_epilogue: bool = False,
) -> None:
    """Make Spectrum available for the transformer class ``transformer_cls_name``.

    Args:
        forecast_per_call: the adapter's contexts carry the compiled forecast themselves
            (``SpectrumContext.forecast``), because it takes arguments of the call. The adapter
            then has none of its own, and a context without one is an error (see
            :class:`NeuronSpectrumHook`).
        split_epilogue: the DiT is one graph, and it and the adapter can also run a step as two
            when the backend marks the DiT for it (see :class:`NeuronSpectrumBackend`).

    Raises:
        ValueError: the adapter has no compiled forecast and does not forecast per call, or it has
            no compiled error measure for debug mode. The eager defaults of the generic hook are
            not safe under Lite.
    """
    if adapter.forecast is None and not forecast_per_call:
        raise ValueError(
            f"The Spectrum adapter of {transformer_cls_name} must supply a compiled forecast."
        )
    if adapter.error_fn is None:
        raise ValueError(
            f"The Spectrum adapter of {transformer_cls_name} must supply a compiled error measure "
            "(error_fn) for debug mode."
        )
    NEURON_SPECTRUM_ADAPTERS[transformer_cls_name] = adapter
    if split_epilogue:
        SPLIT_EPILOGUE_TRANSFORMERS.add(transformer_cls_name)


def _no_forecast(features: list[torch.Tensor], weights: np.ndarray) -> torch.Tensor:
    raise RuntimeError(
        "This Spectrum adapter forecasts per call, and the context of this call carried no "
        "forecast (SpectrumContext.forecast)."
    )


class NeuronSpectrumHook(SpectrumHook):
    """The generic hook, declared safe for the Lite runtime.

    Safe because of what :func:`register_adapter` accepts: between the DiT's compiled phases the
    hook itself does host-side Python only, and its device arithmetic is the adapter's compiled
    graphs: the forecast, and in debug mode the error of a forecast against the real block output.

    With ``VLLM_OMNI_NEURON_SPECTRUM_DEBUG`` every step that runs the blocks after warm-up also
    launches those two graphs and reads the error to the host. That is for inspection, not for
    timing.
    """

    lite_safe = True
    #: Whether the steps that run the blocks launch two graphs: the backend's mark on the DiT, noted
    #: on every call for the summary line.
    split_epilogue = False

    def __init__(self, params: Any, adapter: SpectrumAdapter, debug: bool = False):
        super().__init__(params, adapter, debug)
        if adapter.forecast is None:
            # Registered with forecast_per_call. The generic hook would fall back to its eager
            # forecast for a context that brings none, which is not safe under Lite.
            self.forecast = _no_forecast

    def new_forward(self, module: torch.nn.Module, *args: Any, **kwargs: Any) -> Any:
        self.split_epilogue = getattr(module, "_spectrum_split_epilogue", False)
        return super().new_forward(module, *args, **kwargs)

    def _finish(self, branch: str, stepper: Any) -> None:
        """Also print the branch's summary, so that a run shows which steps ran the blocks.

        Rank 0 prints one line per request and branch; with the debug switch every rank does, which
        shows the branch of the other CFG replica too and each forecast's error.
        """
        super()._finish(branch, stepper)
        rank = dist.get_rank() if dist.is_initialized() else 0
        if rank != 0 and not self.debug:
            return
        s = self.summaries[branch]
        errors = {step: round(error, 4) for step, error in s["shadow_errors"].items()}
        model = f" model={self.label}" if self.label else ""
        layout = " split_epilogue=True" if self.split_epilogue else ""
        print(
            f"SPECTRUM_SUMMARY rank={rank} branch={branch}{model}{layout} "
            f"steps={s['steps']} real={s['real']} "
            f"forecast={s['forecast']} real_steps={s['real_steps']} "
            f"history_cap={s['max_history']} capped_forecasts={s['capped_forecasts']} "
            f"shadow_errors={errors}",
            flush=True,
        )


class NeuronSpectrumBackend(SpectrumBackend):
    """``cache_backend: spectrum`` on Neuron.

    It reads one key itself, ``spectrum_split_epilogue`` (default false). Where a DiT compiles as
    one graph, a step that runs the blocks launches that graph, with the last block's output as one
    more output. With the key true such a step launches two graphs instead, the blocks and then the
    output head on what they return. Every such step then pays one more launch, and the head no
    longer overlaps the last block. The key is there to measure that cost: two configs that differ
    in this line alone. The steps that skip the blocks run the same graph either way. A model whose
    DiT is not one graph has nothing to split, and the key is refused for it.
    """

    hook_cls = NeuronSpectrumHook
    adapters = NEURON_SPECTRUM_ADAPTERS
    debug_env = "VLLM_OMNI_NEURON_SPECTRUM_DEBUG"
    own_keys = (SPLIT_EPILOGUE_KEY,)

    def __init__(self, config: Any):
        super().__init__(config)
        # The plugin's environment module, so the variable is parsed like its other switches.
        self.debug = bool(envs.VLLM_OMNI_NEURON_SPECTRUM_DEBUG)
        self.split_epilogue = config_mapping(config).get(SPLIT_EPILOGUE_KEY, False)
        if not isinstance(self.split_epilogue, bool):
            raise ValueError(
                f"{SPLIT_EPILOGUE_KEY} must be true or false, got {self.split_epilogue!r}."
            )

    def enable(self, pipeline: Any) -> None:
        transformers = [transformer for _, transformer in self.transformers(pipeline)]
        if self.split_epilogue:
            for name in (type(transformer).__name__ for transformer in transformers):
                if name in self.adapters and name not in SPLIT_EPILOGUE_TRANSFORMERS:
                    raise NotImplementedError(
                        f"{SPLIT_EPILOGUE_KEY} splits the graph of a whole DiT, and {name} is not "
                        f"compiled as one. Supported: {sorted(SPLIT_EPILOGUE_TRANSFORMERS)}."
                    )
        for transformer in transformers:
            # Before the adapters' ``install``, which may refuse the split for a DiT's other
            # options. Read again when the DiT compiles and on every call.
            transformer._spectrum_split_epilogue = self.split_epilogue
        super().enable(pipeline)
