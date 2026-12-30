# SPDX-License-Identifier: Apache-2.0
"""Spectrum as a vLLM-Omni cache backend: the generic hook and backend.

This module depends on the core next to it and on vLLM-Omni's hook framework and cache backend
interface. It imports nothing from Neuron. Two things build on it:

- the Neuron subclasses in ``cache/spectrum_neuron.py``, which declare the hook safe for the Lite
  runtime and replace the eager forecast by a compiled graph;
- the GPU reference adapter in ``test/reference/spectrum_gpu``, which loads this subpackage by path
  into an environment where the plugin is not installed.

A model takes part through a :class:`SpectrumAdapter`. Its ``build_context`` is called on every
forward of the transformer and returns a :class:`SpectrumContext`: how to run the blocks, and how to
turn the output of the last block, real or forecast, into the model's output. The hook owns nothing
model-specific.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Collection, Hashable, Mapping, Sequence
from typing import Any, NamedTuple

import torch
from vllm.logger import init_logger
from vllm_omni.diffusion.cache.base import CacheBackend
from vllm_omni.diffusion.distributed.parallel_state import (
    get_classifier_free_guidance_rank,
    get_classifier_free_guidance_world_size,
    is_cfg_group_initialized,
)
from vllm_omni.diffusion.hooks import HookRegistry, ModelHook, StateManager

from .core import (
    Forecast,
    PrepareWeights,
    Skip,
    Skipped,
    SpectrumParams,
    SpectrumStepper,
    eager_forecast,
    relative_l2,
)

try:
    from vllm_omni.diffusion.forward_context import (
        get_forward_context,
        is_forward_context_available,
    )
except ImportError:  # a vLLM-Omni without the forward context: no pipeline publishes its step
    get_forward_context = is_forward_context_available = None

logger = init_logger(__name__)

#: Key of the cache config that holds the parameters: a mapping from the names of
#: :class:`SpectrumParams` to values. SGLang's sampling parameter of that name takes the same.
PARAMS_KEY = "spectrum_params"

_FALSE = ("", "0", "false", "no", "off")


class SpectrumContext(NamedTuple):
    """One forward call of a transformer, split at the output of its last block."""

    #: Runs the blocks and returns the output of the last one, rank-local.
    run_blocks: Callable[[], torch.Tensor]
    #: Turns that output, or a forecast of it, into what the transformer's ``forward`` returns.
    finalize: Callable[[torch.Tensor], Any]
    #: The index of this denoising step in its request, when the call itself carries it. ``None``:
    #: the step vLLM-Omni's forward context holds if the pipeline publishes it there, else the
    #: number of calls the branch has had so far.
    step_index: int | None = None
    #: Tells the CFG branches of this model apart, when the adapter can do that better than the
    #: hook: any hashable that is the same on every call of one branch within a request.
    #: ``None``: the hook's own rules, see ``SpectrumHook._cfg_branch``.
    branch_key: Hashable | None = None
    #: The forecast for this call, when it needs something the call carries: MiniMax-H3 weights its
    #: audio rows apart, and which rows those are comes with the call. ``None``: the adapter's.
    forecast: Forecast | None = None
    #: Turns the weights of a forecast into what ``forecast`` and ``skip`` take. The hook passes it
    #: to the stepper with the number of steps of the request, so on the branch's first call it is
    #: applied for every forecast of the request (``SpectrumStepper.step``). An adapter on a device
    #: copies the weights there in it: once, before the first step. ``None``: the weights as they
    #: are computed, a float64 array.
    prepare: PrepareWeights | None = None
    #: A step that skips the blocks, in one call: ``skip(features, weights)`` returns what the
    #: transformer's ``forward`` returns. For a model that forecasts and runs its output head in one
    #: graph. ``None``: ``finalize(forecast(features, weights))``.
    skip: Skip | None = None


class SpectrumAdapter(NamedTuple):
    """What one transformer class supplies."""

    #: ``build_context(module, *args, **kwargs)`` with the arguments of ``module.forward``.
    build_context: Callable[..., SpectrumContext]
    #: The forecast on steps that skip the blocks. ``None``: the eager weighted sum of the core.
    forecast: Forecast | None = None
    #: Called once with the transformer when the backend is enabled.
    install: Callable[[torch.nn.Module], None] | None = None
    #: Largest number of stored features the forecast accepts. ``None``: ``history_size``.
    max_history: int | None = None
    #: The shadow error of debug mode, ``error_fn(forecast, actual) -> float``. ``None``: the eager
    #: relative L2 of the core.
    error_fn: Callable[[torch.Tensor, torch.Tensor], float] | None = None
    #: How many denoising steps the model's pipeline runs for a request that does not say. The
    #: backend puts it where vLLM-Omni's runner looks for it (``SpectrumBackend.enable``).
    #: ``None``: a request for this model has to say.
    default_steps: int | None = None


def published_step_index() -> int | None:
    """The denoising step the running pipeline published in vLLM-Omni's forward context, if any.

    Some pipelines do (Wan2.2, through ``record_denoise_step``) and some do not
    (HunyuanVideo-1.5).
    """
    if is_forward_context_available is None or not is_forward_context_available():
        return None
    return getattr(get_forward_context(), "denoise_step_idx", None)


def published_total_steps() -> int | None:
    """The number of denoising steps the running pipeline published in the forward context, if any.

    A pipeline's loop need not run the request's ``num_inference_steps``: MiniMax-H3's scheduler
    takes that number as its grid points, the terminal one included, and so runs one step fewer.
    """
    if is_forward_context_available is None or not is_forward_context_available():
        return None
    return getattr(get_forward_context(), "total_denoise_steps", None)


class HookGroup:
    """What the hooks of one pipeline share. A pipeline with two expert transformers has two hooks.

    The experts take turns within a request, each on its share of the steps (Wan2.2: the
    high-noise expert, then the low-noise one). So the group counts the calls of a branch across
    them, which is the index of the step when nothing else gives it; it names the branches an
    adapter tells apart by key; and it knows which hook ran last, so that a hook can tell when it
    takes over from another.
    """

    def __init__(self) -> None:
        self.hooks: list[SpectrumHook] = []
        self.reset()

    def reset(self) -> None:
        self.active: SpectrumHook | None = None
        self.calls: dict[str, int] = {}
        self.branch_names: dict[Hashable, str] = {}


class SpectrumHook(ModelHook):
    """Replaces the transformer's forward: runs the blocks or forecasts their output, per step.

    One :class:`SpectrumStepper` per CFG branch, created on the branch's first call of a request
    and dropped by ``reset_state``, which the backend calls at the start of every request. The
    features a stepper stores are released earlier, after the branch's last step: vLLM-Omni resets
    a hook only when the next request starts, which is after this request's decode.
    """

    _HOOK_NAME = "spectrum"

    def __init__(self, params: SpectrumParams, adapter: SpectrumAdapter, debug: bool = False):
        self.adapter = adapter
        self.debug = debug
        self.forecast: Forecast = adapter.forecast or eager_forecast
        self.state_manager = StateManager(
            SpectrumStepper,
            init_args=(params,),
            init_kwargs={
                "max_history": adapter.max_history,
                "debug": debug,
                "error_fn": adapter.error_fn or relative_l2,
            },
        )
        #: Set by the backend at each refresh: the number of denoising steps of the request.
        self.num_inference_steps: int | None = None
        #: The steps of the request this hook's transformer runs, when its pipeline has several and
        #: says so (:func:`announce_steps`). ``None``: from its first call to the last step.
        self.steps: range | None = None
        #: Branch -> summary of its stepper, for the branches that finished in the current
        #: request. Emptied when the next request starts.
        self.summaries: dict[str, dict[str, Any]] = {}
        #: The name of this hook's transformer on its pipeline, when the pipeline has several.
        self.label: str | None = None
        #: Shared with the other hooks of the pipeline; the backend replaces this group of one.
        self.group = HookGroup()
        self.group.hooks.append(self)
        self._steppers: dict[str, SpectrumStepper] = {}
        self._forward_cnt = 0

    def new_forward(self, module: torch.nn.Module, *args: Any, **kwargs: Any) -> Any:
        ctx = self.adapter.build_context(module, *args, **kwargs)
        branch = self._branch(module, ctx)
        self._forward_cnt += 1
        group = self.group
        if group.active is not self:
            # Another expert ran the steps up to here; it has no more of this request.
            previous, group.active = group.active, self
            if previous is not None:
                previous.finish_all()
        step_index = ctx.step_index if ctx.step_index is not None else published_step_index()
        if step_index == 0 and group.calls.get(branch, 0) > 0:
            # The step index starts over without a refresh: another denoising run of the same
            # request (several outputs for one prompt).
            for hook in group.hooks:
                hook._restart(branch)
            group.calls[branch] = 0
        calls = group.calls.get(branch, 0)
        total = self._total_steps()
        if total is None or branch in self.summaries or calls >= total:
            # vLLM-Omni's runner refreshes a backend only when it knows the request's step count
            # (see SpectrumBackend.enable). Without the refresh this call would continue the
            # schedule of the previous request.
            raise RuntimeError(
                "Spectrum was not refreshed for this request, or the request runs more steps than "
                "Spectrum was refreshed for. Set num_inference_steps on the request."
            )
        if step_index is None:
            step_index = calls
        if calls == 0 and ctx.prepare is not None:
            # The first call of the run prepares for every expert whose steps are known, so that
            # none of them does it when it takes over, in the middle of the loop.
            for hook in group.hooks:
                if hook.steps is not None:
                    hook._stepper(branch).plan(hook.steps.start, hook.steps.stop, ctx.prepare)
        stepper = self._stepper(branch)
        forecast = ctx.forecast if ctx.forecast is not None else self.forecast
        result = stepper.step(
            ctx.run_blocks,
            forecast,
            step_index,
            total_steps=total if self.steps is None else None,  # planned above when known
            prepare=ctx.prepare,
            skip=ctx.skip,
        )
        output = result.output if isinstance(result, Skipped) else ctx.finalize(result)
        group.calls[branch] = calls + 1
        if step_index >= total - 1:
            self._finish(branch, stepper)
            # Here and not in _finish, so that a subclass overriding _finish cannot leave it out.
            stepper.release()
        return output

    def reset_state(self, module: torch.nn.Module) -> torch.nn.Module:
        self.state_manager.reset()
        self._steppers = {}
        self.summaries = {}
        self.steps = None
        self._forward_cnt = 0
        self.group.reset()
        return module

    def finish_all(self) -> None:
        """Finish every branch that has not finished: another expert took over the request."""
        for branch, stepper in self._steppers.items():
            if branch not in self.summaries and stepper.calls:
                self._finish(branch, stepper)
                stepper.release()

    def _total_steps(self) -> int | None:
        """The number of steps of the running denoising run; ``None`` before the first refresh.

        What the pipeline published wins over the count the backend was refreshed with. The refresh
        carries the request's ``num_inference_steps``, and the pipeline knows how many steps its
        loop runs for it.
        """
        if self.num_inference_steps is None:
            return None
        return published_total_steps() or self.num_inference_steps

    def _stepper(self, branch: str) -> SpectrumStepper:
        self.state_manager.set_context(f"spectrum_{branch}")
        stepper: SpectrumStepper = self.state_manager.get_state()
        self._steppers[branch] = stepper
        return stepper

    def _restart(self, branch: str) -> None:
        """Start ``branch`` afresh for another denoising run of the same request."""
        stepper = self._steppers.get(branch)
        if stepper is not None:
            stepper.reset()
        self.summaries.pop(branch, None)

    def _branch(self, module: torch.nn.Module, ctx: SpectrumContext) -> str:
        """The CFG branch of this call: by the adapter's key when it gives one, else by the stamps."""
        if ctx.branch_key is None:
            return self._cfg_branch(module)
        names = self.group.branch_names
        if ctx.branch_key not in names:
            names[ctx.branch_key] = self._name_for_new_key(len(names))
        return names[ctx.branch_key]

    @staticmethod
    def _name_for_new_key(seen: int) -> str:
        """Name the next branch an adapter's key shows. Under CFG-parallel a rank runs one branch,
        which its CFG rank names; otherwise the calls of a step come positive first."""
        if is_cfg_group_initialized() and get_classifier_free_guidance_world_size() > 1:
            return "negative" if get_classifier_free_guidance_rank() > 0 else "positive"
        return ("positive", "negative")[seen] if seen < 2 else f"branch{seen}"

    def _cfg_branch(self, module: torch.nn.Module) -> str:
        """The branch of this call, by the same rules as vLLM-Omni's ``TeaCacheHook``.

        The stamp that ``CFGParallelMixin`` puts on the transformer wins. Without one: a single
        branch when the request has no true CFG; the CFG rank under CFG-parallel; otherwise the
        calls on this rank are taken to alternate, positive first.
        """
        branch = getattr(module, "cfg_branch", None)
        if branch is not None:
            if branch not in ("positive", "negative"):
                raise ValueError(
                    f"Invalid cfg_branch={branch!r}; expected 'positive' or 'negative'."
                )
            return branch
        if not getattr(module, "do_true_cfg", False):
            return "positive"
        if is_cfg_group_initialized() and get_classifier_free_guidance_world_size() > 1:
            return "negative" if get_classifier_free_guidance_rank() > 0 else "positive"
        return "negative" if self._forward_cnt % 2 == 1 else "positive"

    def _finish(self, branch: str, stepper: SpectrumStepper) -> None:
        """Called after the last step of a branch: keeps and logs the stepper's summary."""
        s = self.summaries[branch] = stepper.summary()
        shadow = s["shadow_error_mean"]
        logger.info(
            "Spectrum[%s]%s: %d steps, %d real, %d forecast; real steps %s; history cap %d, "
            "%d forecasts from a capped history; shadow error mean %s",
            branch,
            f" on {self.label}" if self.label else "",
            s["steps"],
            s["real"],
            s["forecast"],
            s["real_steps"],
            s["max_history"],
            s["capped_forecasts"],
            "n/a" if shadow is None else f"{shadow:.4f}",
        )


def announce_steps(transformers: Sequence[torch.nn.Module], steps: Sequence[range]) -> None:
    """Say which steps of the request each transformer of a pipeline runs, before its loop starts.

    For a pipeline whose transformers take turns: it knows where they change and the hooks do not.
    The first call of the request then prepares the forecast weights of all of them, with the
    ``prepare`` of its own context. Without the announcement, or when the run turns out otherwise,
    a transformer prepares its own when it runs. Transformers without a Spectrum hook are left
    alone.
    """
    for transformer, run in zip(transformers, steps, strict=True):
        registry: HookRegistry | None = getattr(transformer, "_hook_registry", None)
        hook = registry.get_hook(SpectrumHook._HOOK_NAME) if registry is not None else None
        if hook is not None:
            hook.steps = run


def config_mapping(config: Any) -> Mapping[str, Any]:
    """The keys of a cache config as a mapping.

    vLLM-Omni's ``DiffusionCacheConfig.from_dict`` keeps the keys it has no field for, which is
    where the ``spectrum_*`` keys of a stage config end up.
    """
    if isinstance(config, Mapping):
        return config
    return dict(getattr(config, "_extra_params", None) or {})


def read_params(config: Mapping[str, Any], own_keys: Collection[str] = ()) -> SpectrumParams:
    """The parameters that a cache config holds under :data:`PARAMS_KEY`; the defaults without it.

    ``own_keys`` are the keys that the caller reads itself. Any other key with ``spectrum`` in its
    name is an error, because it would do nothing: a misspelt key, a parameter written next to
    ``spectrum_params`` instead of under it, or SGLang's ``enable_spectrum``, which is
    ``cache_backend: spectrum`` here. The keys of other cache backends are left alone.
    """
    valid = (PARAMS_KEY, *own_keys)
    unknown = sorted(key for key in config if "spectrum" in key and key not in valid)
    if unknown:
        raise ValueError(
            f"Unknown Spectrum keys in the cache config: {unknown}. Valid keys: "
            f"{', '.join(valid)}. The parameters go under {PARAMS_KEY}, by these names: "
            f"{', '.join(SpectrumParams.names())}."
        )
    values = config.get(PARAMS_KEY)
    if values is None:  # not given, or a key with nothing under it
        return SpectrumParams()
    if not isinstance(values, Mapping):
        raise ValueError(
            f"{PARAMS_KEY} must be a mapping of parameter names to values, got {values!r}."
        )
    return SpectrumParams.from_mapping(values)


class SpectrumBackend(CacheBackend):
    """``cache_backend: spectrum``. Subclasses fill ``adapters`` and may replace ``hook_cls``."""

    hook_cls: type[SpectrumHook] = SpectrumHook
    #: Transformer class name -> adapter.
    adapters: dict[str, SpectrumAdapter] = {}
    #: Environment variable that turns on the shadow-error check of the stepper.
    debug_env = "VLLM_OMNI_SPECTRUM_DEBUG"
    #: Where a pipeline keeps its transformers. Wan2.2 holds a second expert in ``transformer_2``.
    transformer_attributes: tuple[str, ...] = ("transformer", "transformer_2")
    #: Keys of the cache config that a subclass reads itself, next to :data:`PARAMS_KEY`.
    own_keys: tuple[str, ...] = ()

    def __init__(self, config: Any):
        super().__init__(config)
        self.params = read_params(config_mapping(config), self.own_keys)
        self.debug = os.environ.get(self.debug_env, "").strip().lower() not in _FALSE

    def transformers(self, pipeline: Any) -> list[tuple[str, torch.nn.Module]]:
        """The transformers ``pipeline`` holds, with the attribute each one is under."""
        found = [(name, getattr(pipeline, name, None)) for name in self.transformer_attributes]
        return [(name, module) for name, module in found if module is not None]

    def enable(self, pipeline: Any) -> None:
        transformers = self.transformers(pipeline)
        if not transformers:
            raise NotImplementedError("Spectrum found no transformer on the pipeline.")
        for _, transformer in transformers:
            name = type(transformer).__name__
            if name not in self.adapters:
                raise NotImplementedError(
                    f"Spectrum is not implemented for {name}. Supported: {sorted(self.adapters)}."
                )
        group = HookGroup()
        for label, transformer in transformers:
            adapter = self.adapters[type(transformer).__name__]
            if adapter.install is not None:
                adapter.install(transformer)
            hook = self.hook_cls(self.params, adapter, debug=self.debug)
            hook.label = label if len(transformers) > 1 else None
            hook.group = group
            group.hooks.append(hook)
            HookRegistry.get_or_create(transformer).register_hook(self.hook_cls._HOOK_NAME, hook)
        default_steps = self.adapters[type(transformers[0][1]).__name__].default_steps
        if default_steps and getattr(pipeline, "default_num_inference_steps", None) is None:
            # The runner refreshes a backend with the request's number of steps. For a request that
            # leaves it to the pipeline it reads this attribute, and without it does not refresh.
            pipeline.default_num_inference_steps = default_steps
        self.enabled = True
        names = ", ".join(type(transformer).__name__ for _, transformer in transformers)
        logger.info("Spectrum enabled on %s with %s, debug=%s", names, self.params, self.debug)

    def refresh(self, pipeline: Any, num_inference_steps: int, verbose: bool = True) -> None:
        for _, transformer in self.transformers(pipeline):
            registry: HookRegistry | None = getattr(transformer, "_hook_registry", None)
            hook = registry.get_hook(self.hook_cls._HOOK_NAME) if registry is not None else None
            if hook is None:
                continue
            registry.reset_hook(self.hook_cls._HOOK_NAME)
            hook.num_inference_steps = num_inference_steps
