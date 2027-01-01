# SPDX-License-Identifier: Apache-2.0
"""Host-side MagCache scheduling for FLUX.1-dev.

Adapted from Zehong-Ma/MagCache, MagCache4FLUX/magcache_flux.py.
Precomputes skip decisions before the denoising loop begins.

The ratios and the forced refresh at calibrated step 11 are those of the original. vLLM-Omni's own
MagCache has other FLUX.1 ratios and no forced refresh, so the same settings skip other steps there
(see examples/flux/README.md).

One addition: the first step is always computed. Where ``retention`` rounds to no step (4 steps or
fewer by default), the original skips the first step too and fails, as it has no residual yet.
"""

from math import isfinite
from typing import NamedTuple

# Precomputed magnitude ratios for FLUX.1-dev (28 steps)
FLUX_RATIOS = (
    1.0,
    1.21094,
    1.11719,
    1.07812,
    1.0625,
    1.03906,
    1.03125,
    1.03906,
    1.02344,
    1.03125,
    1.02344,
    0.98047,
    1.01562,
    1.00781,
    1.0,
    1.00781,
    1.0,
    1.00781,
    1.0,
    1.0,
    0.99609,
    0.99609,
    0.98047,
    0.98828,
    0.96484,
    0.95703,
    0.93359,
    0.89062,
)


class Decision(NamedTuple):
    reuse: bool
    residual_from: int
    candidate_error: float
    reason: str


def build_schedule(
    num_steps: int = 28,
    *,
    threshold: float = 0.24,
    max_skips: int = 5,
    retention: float = 0.1,
) -> tuple[Decision, ...]:
    """Precompute MagCache decisions for each denoising step."""

    if num_steps < 1 or max_skips < 0:
        raise ValueError("Invalid num_steps or max_skips")

    if not 0 <= retention <= 1 or threshold < 0 or not isfinite(threshold):
        raise ValueError("Invalid retention or threshold")

    # Always compute at least the first step (not in the original, see above).
    warmup = max(1, int(retention * num_steps + 0.5))

    # Nearest-neighbor interpolation for different step counts.
    scale = (len(FLUX_RATIOS) - 1) / max(1, num_steps - 1)

    plan = []

    # Initialize accumulation variables.
    ratio = 1.0
    error = 0.0
    skips = 0
    anchor = 0

    for i in range(num_steps):
        # Always recompute during the initial retention period.
        if i < warmup:
            anchor = i
            plan.append(Decision(False, i, 0.0, "warmup"))
            continue

        # Map the current step to its calibrated magnitude ratio.
        index = round(i * scale)

        # Estimate accumulated skip error.
        ratio *= FLUX_RATIOS[index]
        error += abs(1.0 - ratio)

        # Determine whether to refresh the cache.
        if index == 11:
            reason = "forced refresh"

        elif error > threshold:
            reason = "error budget"

        elif skips >= max_skips:
            reason = "skip limit"

        else:
            # Reuse the previously cached residual.
            plan.append(Decision(True, anchor, error, "reuse"))
            skips += 1
            continue

        # Refresh the cache and reset accumulators.
        anchor = i
        plan.append(Decision(False, i, error, reason))

        ratio = 1.0
        error = 0.0
        skips = 0

    return tuple(plan)
