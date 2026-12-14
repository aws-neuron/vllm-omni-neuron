# SPDX-License-Identifier: Apache-2.0
"""The precision of the LTX-2 DiT: one switch for the three fp8 paths.

``VLLM_OMNI_NEURON_LTX2_DIT_PRECISION`` is ``auto`` (the default), ``bf16`` or ``fp8``.
``auto`` selects ``bf16`` for the two-stage pipeline and ``fp8`` for the one-stage
pipeline. For the two-stage pipeline, bf16 gives a sharper video, and the time cost is
small. ``fp8`` turns on these paths:

- the video FeedForward in fp8 (``hf_ffn``);
- the video self-attention QKV projection in static fp8 (``attention_ltx2``, SP only);
- the SP-ring K/V transport in fp8 (the ``attention_ltx2`` kernel reads ``LTX2_SP_RING_FP8``).

An explicit ``VLLM_OMNI_NEURON_LTX2_FFN_FP8``, ``VLLM_OMNI_NEURON_LTX2_QKV_FP8`` or
``LTX2_SP_RING_FP8`` overrides the switch for that path.
"""

from __future__ import annotations

import os

from vllm_omni_neuron import env_profiles, envs

_PRECISIONS = ("auto", "bf16", "fp8")
#: The pipeline kind that ``auto`` reads. The pipeline sets it before it builds the DiT.
_STATE = {"pipeline_kind": "one_stage"}


def set_pipeline_kind(kind: str) -> None:
    """Set the pipeline kind (``one_stage`` or ``two_stage``) for the ``auto`` precision.

    Example::

        set_pipeline_kind("two_stage")
    """
    _STATE["pipeline_kind"] = kind


def dit_precision() -> str:
    """The DiT precision, ``bf16`` or ``fp8``, with ``auto`` resolved.

    Example::

        dit_precision()  # "fp8" for one stage by default
    """
    precision = envs.VLLM_OMNI_NEURON_LTX2_DIT_PRECISION
    if precision not in _PRECISIONS:
        raise ValueError(
            f"VLLM_OMNI_NEURON_LTX2_DIT_PRECISION={precision!r} is not valid. "
            f"Use one of {_PRECISIONS}."
        )
    if precision == "auto":
        return "bf16" if _STATE["pipeline_kind"] == "two_stage" else "fp8"
    return precision


def dit_fp8() -> bool:
    """True when the DiT precision is ``fp8``.

    Example::

        if dit_fp8(): ...
    """
    return dit_precision() == "fp8"


def ffn_fp8() -> bool:
    """True when the video FeedForward runs in fp8.

    Example::

        pack_feed_forward(ff, tp_size, fp8=ffn_fp8())
    """
    explicit = envs.VLLM_OMNI_NEURON_LTX2_FFN_FP8
    return dit_fp8() if explicit is None else explicit


def qkv_fp8() -> bool:
    """True when the video self-attention QKV projection runs in static fp8.

    Example::

        if qkv_fp8(): packed = quantize_qkv_fp8(packed, qkv_fp8_max())
    """
    explicit = envs.VLLM_OMNI_NEURON_LTX2_QKV_FP8
    return dit_fp8() if explicit is None else explicit


def ring_fp8() -> bool:
    """True when the SP ring carries K/V in fp8.

    The kernel reads ``LTX2_SP_RING_FP8`` from the environment at import. A value other than
    "0" selects fp8. This function reads the same variable with the same rule, so it agrees
    with the kernel. When the variable is not set, the DiT precision selects the ring.

    Example::

        elem_bytes = 1 if ring_fp8() else 2
    """
    explicit = os.environ.get(env_profiles.LTX2_RING_FP8_ENV)
    return dit_fp8() if explicit is None else explicit != "0"


def set_kernel_ring_env() -> None:
    """Write the env of the ``attention_ltx2`` kernel (``env_profiles.ltx2_kernel_ring_env``).

    The kernel reads these variables once, at import. Call this function before you import
    the kernel module, and after the pipeline sets its kind. ``LTX2_SP_RING_FP8`` follows
    ``ring_fp8``. The writes are deferred, so a value that is already in the environment wins.

    Example::

        set_kernel_ring_env()
        importlib.import_module(_KERNEL_MODULE)
    """
    env_profiles.apply(env_profiles.ltx2_kernel_ring_env(ring_fp8=ring_fp8()))
