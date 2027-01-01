# SPDX-License-Identifier: Apache-2.0
"""``cache_backend: mag_cache`` on Neuron: a thin adapter to pipelines with their own MagCache.

vLLM-Omni's ``MagCacheBackend`` replaces ``forward`` of every transformer block with a hook. That
cannot work for FLUX.1 on Neuron:

- its strategies are registered by transformer class, and ``NeuronFluxTransformer2DModel`` has none,
  so ``enable`` raises. With explicit ``mag_ratios`` it installs the hooks, but they never run: the
  compiled units call ``FluxDoubleBlock.forward(block, ...)`` on the class, not on the block;
- a unit holds up to 19 blocks in one graph, so there is no point between two blocks at which Python
  could skip the rest, and the hooks' eager device math would leave the compiled graphs.

``NeuronFluxPipeline`` therefore runs MagCache in its denoise loop, where a step is either the units
that run the blocks or the one that reuses the residual (``models/flux/magcache.py`` plans which).
This backend only checks the settings and hands them over, as vLLM-Omni's own backend does for
Kandinsky 6. Pipelines without ``enable_magcache`` keep vLLM-Omni's hooks.
"""

from __future__ import annotations

import dataclasses
import logging
from typing import Any

from vllm_omni.diffusion.cache.magcache import MagCacheBackend

logger = logging.getLogger(__name__)


class NeuronMagCacheBackend(MagCacheBackend):
    """``MagCacheBackend`` that defers to a pipeline's ``enable_magcache(**options)`` if it has one."""

    _in_pipeline = False

    def enable(self, pipeline: Any) -> None:
        """Turn MagCache on; called once, before the pipeline is compiled.

        Raises:
            ValueError: a setting is unknown, unsupported by the pipeline's MagCache, of a wrong type
                or out of range.
        """
        self._in_pipeline = hasattr(pipeline, "enable_magcache")
        if not self._in_pipeline:
            super().enable(pipeline)
            return
        config, name = self.config, type(pipeline).__name__
        # DiffusionCacheConfig keeps the keys it does not know without a word.
        if config._extra_params:
            raise ValueError(f"unknown cache_config settings: {sorted(config._extra_params)}")
        if config.mag_ratios is not None or config.mag_calibrate:
            raise ValueError(
                f"{name} has fixed MagCache ratios; mag_ratios and mag_calibrate are not supported"
            )
        for key in ("mag_threshold", "mag_max_skip_steps", "mag_retention_ratio"):
            value, kind = getattr(config, key), int if key == "mag_max_skip_steps" else (int, float)
            if isinstance(value, bool) or not isinstance(value, kind):
                expected = "an integer" if kind is int else "a number"
                raise ValueError(f"{key} must be {expected}, got {value!r}")
        defaults = type(config)()
        ignored = [
            field.name
            for field in dataclasses.fields(config)
            if not field.name.startswith(("mag_", "_"))
            and getattr(config, field.name) != getattr(defaults, field.name)
        ]
        if ignored:
            logger.warning("mag_cache on %s ignores the cache_config settings %s", name, ignored)
        pipeline.enable_magcache(
            threshold=config.mag_threshold,
            max_skips=config.mag_max_skip_steps,
            retention=config.mag_retention_ratio,
        )
        self.enabled = True

    def refresh(self, pipeline: Any, num_inference_steps: int, verbose: bool = True) -> None:
        """Reset the hooks for a request; a pipeline's own MagCache keeps nothing between images."""
        if not self._in_pipeline:
            super().refresh(pipeline, num_inference_steps)
