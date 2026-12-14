# SPDX-License-Identifier: Apache-2.0
"""Scope the torch compile cache for Neuron diffusion workers.

Before the first ``torch.compile``, point ``TORCHINDUCTOR_CACHE_DIR`` at a directory
per configuration and per rank, as vllm-neuron's ``NeuronWorker`` does for LLMs
(``vllm_neuron/vllm/inductor_cache.py``). Lite saves Dynamo precompile packages at
exit, and a shared directory let one configuration restore another's packages, which
failed on a process-group guard.

Active only when vllm-neuron's ``should_save_compile_cache()`` holds: native backend,
not CPU mode, and caching-precompile on. Otherwise it is inert.

TODO: save the packages after warmup, as vllm-neuron does, with a CI warm-start test.
"""

from __future__ import annotations

import logging
import os
from importlib.metadata import PackageNotFoundError, version
from typing import Any

logger = logging.getLogger(__name__)

_ENV_VAR = "TORCHINDUCTOR_CACHE_DIR"
_SCALARS = (str, int, float, bool, type(None))
_VERSIONED_PACKAGES = (
    "torch",
    "vllm",
    "vllm-omni",
    "vllm-neuron",
    "vllm-omni-neuron",
    "libtorch-neuronx-lite",
    "neuronx-cc",
    "nki",
)


def _json_scalars(values: dict[str, Any]) -> dict[str, Any]:
    """Keep scalar entries and lists of scalars, sorted by key.

    Other values are dropped: an object's repr can carry a memory address, which
    would give every process and every start a different fingerprint.
    """
    kept: dict[str, Any] = {}
    for key in sorted(values):
        value = values[key]
        if isinstance(value, _SCALARS):
            kept[key] = value
        elif isinstance(value, (list, tuple)) and all(isinstance(v, _SCALARS) for v in value):
            kept[key] = list(value)
    return kept


def _neff_cache_dir() -> str:
    """Return Lite's native NEFF cache directory, or "" when Lite is absent.

    A precompile package names its NEFFs by cache key and does not hold them, so a
    package must not outlive or move away from the NEFF cache it was saved against.
    vllm-neuron makes this a fingerprint input for the same reason (P524534517).
    """
    try:
        from libtorch_neuronx_lite.envs import NATIVE_BACKEND_NAME, get_neff_cache_dir

        return get_neff_cache_dir(NATIVE_BACKEND_NAME)
    except Exception:  # noqa: BLE001 - a fingerprint must not break a startup
        logger.debug("Cannot resolve the NEFF cache directory for the fingerprint.")
        return ""


def _versions() -> dict[str, str]:
    versions = {}
    for package in _VERSIONED_PACKAGES:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = "absent"
    return versions


def build_fingerprint_inputs(od_config: Any) -> dict[str, Any]:
    """Assemble the rank-independent inputs that decide whether graphs can be reused."""
    from vllm_neuron import envs
    from vllm_neuron.envs import get_compile_backend_name
    from vllm_neuron.utils.hardware_config import get_logical_nc_config

    from vllm_omni_neuron.lite_compat import get_platform_target

    parallel_config = getattr(od_config, "parallel_config", None)
    return {
        "model": od_config.model,
        "model_class_name": od_config.model_class_name,
        "dtype": str(od_config.dtype),
        "parallel": _json_scalars(vars(parallel_config)) if parallel_config is not None else {},
        "custom_pipeline_args": _json_scalars(od_config.custom_pipeline_args or {}),
        "model_config": _json_scalars(od_config.model_config or {}),
        "cache_backend": od_config.cache_backend,
        "compile": {
            "backend": get_compile_backend_name(),
            "fullgraph": not envs.VLLM_NEURON_DEBUG_MODE,
            "logical_nc_config": get_logical_nc_config(),
        },
        "platform_target": get_platform_target(),
        "versions": _versions(),
        "neff_cache_dir": _neff_cache_dir(),
    }


def configure_torchinductor_cache_dir(od_config: Any) -> str | None:
    """Point TORCHINDUCTOR_CACHE_DIR at this configuration's per-rank directory.

    Call it once per worker, before the first ``torch.compile``.

    Returns:
        str | None: The directory the env var now names, or None when inert.
    """
    from vllm_neuron.vllm.inductor_cache import (
        compute_fingerprint,
        log_precompile_state,
        resolve_cache_dir,
        should_save_compile_cache,
    )

    if not should_save_compile_cache():
        return None
    import torch.distributed as dist

    rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
    fingerprint = compute_fingerprint(build_fingerprint_inputs(od_config))
    # Diffusion data-parallel replicas run as separate worlds with identical
    # graphs per rank, so they share one directory.
    cache_dir = resolve_cache_dir(fingerprint, dp_index=0, tp_rank=rank)
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ[_ENV_VAR] = str(cache_dir)
    logger.info("Set %s=%s (fingerprint=%s, rank=%d)", _ENV_VAR, cache_dir, fingerprint, rank)
    log_precompile_state()
    return str(cache_dir)
