# SPDX-License-Identifier: Apache-2.0
"""Compile a pipeline's graphs with no Neuron device and run no NEFF.

CPU compile runs one whole request for each :class:`PrecompileCase`, on Lite's empty Neuron
tensors (``NEURON_LIBTORCH_COMPILE_ONLY=1``). The request takes the same ``forward`` as a
served request, so the graphs match a device run.
"""

from __future__ import annotations

import contextlib
import functools
import logging
import os
import sys
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

logger = logging.getLogger(__name__)

PRECOMPILE_CASES_KEY = "precompile_cases"


@dataclass(frozen=True)
class PrecompileCase:
    """The request shape that decides which graphs a pipeline compiles.

    Args:
        sampling_params: vLLM-Omni's ``OmniDiffusionSamplingParams`` of the request. It needs
            ``height`` and ``width``. ``num_frames``, ``num_inference_steps`` and
            ``guidance_scale`` also decide graphs; a ``guidance_scale`` above 1 adds the
            negative branch.
        num_requests: Requests that run as one batch, as with ``max_num_seqs`` above 1. The
            batch size is part of some graph shapes, such as the text encoder input.

    Example::

        PrecompileCase.from_dict({"height": 480, "width": 832, "num_frames": 81})
    """

    sampling_params: Any
    num_requests: int = 1

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> PrecompileCase:
        """Build a case from a config dict of sampling parameters plus ``num_requests``.

        Raises:
            ValueError: ``height`` or ``width`` is missing.
            TypeError: A key is not a field of ``OmniDiffusionSamplingParams``.
        """
        from vllm_omni.inputs.data import OmniDiffusionSamplingParams

        values = dict(values)
        num_requests = values.pop("num_requests", 1)
        if values.get("height") is None or values.get("width") is None:
            raise ValueError(f"A precompile case needs a height and a width, got {values}.")
        return cls(OmniDiffusionSamplingParams(**values), num_requests)

    def __str__(self) -> str:
        params = self.sampling_params
        return (
            f"{params.height}x{params.width}, {params.num_frames} frames, "
            f"{params.num_inference_steps} steps, guidance {params.guidance_scale}, "
            f"{self.num_requests} requests"
        )


def precompile_cases(additional_config: Mapping[str, Any] | None) -> list[PrecompileCase]:
    """Read the cases from ``additional_config["precompile_cases"]``.

    Example::

        precompile_cases({"precompile_cases": [{"height": 480, "width": 832}]})
    """
    raw = (additional_config or {}).get(PRECOMPILE_CASES_KEY) or []
    if isinstance(raw, Mapping):
        raw = [raw]
    return [PrecompileCase.from_dict(values) for values in raw]


# The tensor methods that copy a value to the host. Output copies (.cpu(), .to("cpu")) are
# allowed: they give the host garbage bytes but pick no branch.
_VALUE_READS = ("item", "tolist", "__bool__", "__int__", "__float__", "__index__")
_TORCH_DIR = os.path.dirname(torch.__file__)
_HOST_DEVICES = ("cpu", "meta")


class PlaceholderReadError(RuntimeError):
    """CPU compile read the value of a placeholder Neuron tensor on the host."""


def _caller() -> str:
    """Return ``file:line`` of the first frame outside torch and this module."""
    frame = sys._getframe(2)
    while frame is not None and (
        frame.f_code.co_filename.startswith(_TORCH_DIR) or frame.f_code.co_filename == __file__
    ):
        frame = frame.f_back
    return "unknown" if frame is None else f"{frame.f_code.co_filename}:{frame.f_lineno}"


@contextlib.contextmanager
def forbid_placeholder_reads() -> Iterator[None]:
    """Raise :class:`PlaceholderReadError` when code reads a Neuron tensor value on the host.

    A placeholder holds no data, so a value read gives garbage that can pick a branch and skip
    a graph with no error. Reads inside a traced graph and reads of tensor subclasses (fake
    tensors) are let through.
    """
    originals = {name: getattr(torch.Tensor, name) for name in _VALUE_READS}
    # Most of these live on the C base class, so restore them by deleting the override.
    own = {name for name in _VALUE_READS if name in vars(torch.Tensor)}

    def guard(name: str, original: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(original)
        def checked(self: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
            if (
                type(self) in (torch.Tensor, torch.nn.Parameter)
                and self.device.type not in _HOST_DEVICES
                and not torch.compiler.is_compiling()
            ):
                raise PlaceholderReadError(
                    f"CPU compile read a placeholder {self.device} tensor with {name} at "
                    f"{_caller()}. Its value is garbage. Read a host copy instead."
                )
            return original(self, *args, **kwargs)

        return checked

    for name, original in originals.items():
        setattr(torch.Tensor, name, guard(name, original))
    try:
        yield
    finally:
        for name, original in originals.items():
            if name in own:
                setattr(torch.Tensor, name, original)
            else:
                delattr(torch.Tensor, name)


def precompile_requests(
    pipeline: object,
    cases: Sequence[PrecompileCase],
    execute: Callable[[Any], Any],
    execute_batch: Callable[[list[Any]], list[Any]] | None = None,
) -> None:
    """Compile the graphs of ``pipeline`` with one whole request for each case.

    Args:
        pipeline: The pipeline. It needs ``supports_cpu_compile = True``.
            ``precompile_needs_image = True`` gives each request an image.
        cases: The request shapes to compile.
        execute: Runs one ``OmniDiffusionRequest`` as the model runner does, and returns its
            ``DiffusionOutput``.
        execute_batch: Runs a list of requests as one batch, and returns one
            ``DiffusionOutput`` for each. Cases with ``num_requests`` above 1 need it.

    Raises:
        ValueError: The pipeline does not support CPU compile, ``cases`` is empty, or a case
            has ``num_requests`` above 1 and there is no ``execute_batch``.
        RuntimeError: A request returned an error or compiled no graph.
        PlaceholderReadError: A request read a placeholder value on the host.
    """
    from vllm_omni_neuron import lite_compat

    if not getattr(pipeline, "supports_cpu_compile", False):
        raise ValueError(
            f"{type(pipeline).__name__} does not support CPU compile mode "
            "(VLLM_NEURON_CPU_COMPILE=1)."
        )
    if not cases:
        raise ValueError(
            f"CPU compile mode needs at least one case in additional_config"
            f"['{PRECOMPILE_CASES_KEY}']."
        )
    for case in cases:
        if case.num_requests > 1 and execute_batch is None:
            raise ValueError(f"The case {case} needs a batch runner.")
        compiled = []
        start = time.perf_counter()
        with (
            lite_compat.observe_native_compiles(lambda: compiled.append(1)),
            torch.no_grad(),
            lite_compat.native_precompile_scope(),
            forbid_placeholder_reads(),
        ):
            if case.num_requests == 1:
                outputs = [execute(request_from_case(case, pipeline))]
            else:
                requests = [
                    request_from_case(case, pipeline, f"precompile-{index}")
                    for index in range(case.num_requests)
                ]
                outputs = execute_batch(requests)
        # The upstream runner returns a request error as an output, not a raise.
        for output in outputs:
            if getattr(output, "error", None):
                raise RuntimeError(f"The CPU compile request for {case} failed: {output.error}")
        if not compiled:
            raise RuntimeError(f"The CPU compile request for {case} compiled no graph.")
        logger.info(
            "Precompile request for %s took %.1fs and compiled %d graphs",
            case,
            time.perf_counter() - start,
            len(compiled),
        )


def request_from_case(
    case: PrecompileCase, pipeline: object, request_id: str = "precompile"
) -> Any:
    """Build one ``OmniDiffusionRequest`` with the sampling values of ``case``.

    Args:
        case: The request shape. Each request gets its own copy of its sampling params.
        pipeline: The pipeline. ``precompile_needs_image = True`` adds a zero image of the
            case size.
        request_id: The request id. Each request of one batch needs its own.

    Returns:
        The request, with a negative prompt when its ``guidance_scale`` is above 1.
    """
    from vllm_omni.diffusion.request import OmniDiffusionRequest

    params = case.sampling_params.clone()
    prompt: dict[str, Any] = {"prompt": "precompile"}
    # A negative prompt turns on the CFG branch, so its graphs compile.
    if (params.guidance_scale or 0.0) > 1.0:
        prompt["negative_prompt"] = "precompile"
    if getattr(pipeline, "precompile_needs_image", False):
        image = torch.zeros(3, params.height, params.width, dtype=torch.float32)
        prompt["multi_modal_data"] = {"image": image}
    return OmniDiffusionRequest(prompt=prompt, sampling_params=params, request_id=request_id)
