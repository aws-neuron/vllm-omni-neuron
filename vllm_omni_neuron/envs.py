# SPDX-License-Identifier: Apache-2.0
"""
vLLM Omni Neuron Environment Variables Configuration

This module provides centralized environment variable management for vLLM Omni Neuron

All environment variables are:
- Lazily evaluated when accessed
- Type-safe with proper validation
- Prefixed with VLLM_OMNI_NEURON_ for namespace isolation
"""

import os
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    # Logical NeuronCore count. This Neuron var is the single source of truth for LNC: it drives
    # both the compiler (set in env_profiles.Wan22EnvProfile) and the NKI kernel launch degree.
    NEURON_LOGICAL_NC_CONFIG: int | None = None
    # Keep VLLM_NEURON_LIBTORCH_NEURONX_LITE for now, for new added env var, better use VLLM_OMNI_NEURON_
    VLLM_NEURON_LIBTORCH_NEURONX_LITE: bool = False
    # Resolutions the Diffusers adapter compiles at startup and accepts, as "HxW[,HxW...]".
    # The first entry is the default for requests that omit height or width.
    VLLM_OMNI_NEURON_DIFFUSERS_RESOLUTIONS: list[tuple[int, int]] = [(256, 256)]


def maybe_convert_bool(value: str | None) -> bool | None:
    if value is None:
        return None
    return bool(int(value))


def maybe_convert_int(value: str | None) -> int | None:
    if value is None:
        return None
    return int(value)


def _get_bool(name: str, default: bool) -> bool:
    value = maybe_convert_bool(os.getenv(name))
    return default if value is None else value


def parse_resolutions(value: str) -> list[tuple[int, int]]:
    resolutions = []
    for item in value.split(","):
        try:
            height, width = (int(part) for part in item.strip().lower().split("x"))
        except ValueError:
            raise ValueError(
                f"Invalid VLLM_OMNI_NEURON_DIFFUSERS_RESOLUTIONS entry {item!r}; expected HxW, "
                "for example 256x256,512x512."
            ) from None
        if (height, width) not in resolutions:
            resolutions.append((height, width))
    return resolutions


environment_variables: dict[str, Callable[[], Any]] = {
    "NEURON_LOGICAL_NC_CONFIG": lambda: maybe_convert_int(os.getenv("NEURON_LOGICAL_NC_CONFIG")),
    "VLLM_NEURON_LIBTORCH_NEURONX_LITE": lambda: _get_bool(
        "VLLM_NEURON_LIBTORCH_NEURONX_LITE", False
    ),
    "VLLM_OMNI_NEURON_DIFFUSERS_RESOLUTIONS": lambda: parse_resolutions(
        os.getenv("VLLM_OMNI_NEURON_DIFFUSERS_RESOLUTIONS", "256x256")
    ),
}


def __getattr__(name: str) -> Any:
    if name in environment_variables:
        return environment_variables[name]()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return list(environment_variables.keys())


def is_set(name: str) -> bool:
    if name in environment_variables:
        return name in os.environ
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
