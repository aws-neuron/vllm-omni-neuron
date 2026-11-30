# SPDX-License-Identifier: Apache-2.0
"""HunyuanVideo-1.5 checkpoint variants and their HuggingFace repo ids."""

from __future__ import annotations

# Variants map to diffusers-layout HF repo ids ``f"{_HF_REPO_PREFIX}-{variant}"``.
_HF_REPO_PREFIX = "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers"


VARIANTS: frozenset[str] = frozenset(
    {
        "480p_t2v",
        "480p_t2v_distilled",
        "720p_t2v",
    }
)

#: CFG-distilled 480p text-to-video: one DiT forward per step (no CFG pass).
DEFAULT_VARIANT = "480p_t2v_distilled"


def repo_id_for_variant(variant: str | None = None) -> str:
    """Return the HF repo id for ``variant`` (default: ``DEFAULT_VARIANT``).

    Raises:
        KeyError: ``variant`` is not in ``VARIANTS``.
    """
    variant = variant or DEFAULT_VARIANT
    if variant not in VARIANTS:
        if variant == "720p_t2v_distilled":
            hint = " There is no distilled 720p text-to-video variant; use '720p_t2v'."
        else:
            hint = ""
        raise KeyError(
            f"Unknown HunyuanVideo-1.5 variant {variant!r}. "
            f"Valid variants: {sorted(VARIANTS)}.{hint}"
        )
    return f"{_HF_REPO_PREFIX}-{variant}"
