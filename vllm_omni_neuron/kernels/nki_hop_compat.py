# SPDX-License-Identifier: Apache-2.0
"""Patches for the NKI HOP of libtorch-neuronx-lite, and the HOP symbols that this plugin imports.

The ``nki_hop`` module of libtorch-neuronx-lite resolves each kernel argument from the
passed tensors and the registered constants. Its ``_merge_all_args`` raises ``KeyError``
for an optional kernel argument that the caller does not pass. The error occurs inside the
fake-tensor dispatch of dynamo, which hides the cause. ``apply_hop_patches`` installs a
``_merge_all_args`` that uses the signature default for such an argument. The patched
function has the same signature as the installed function.

The patch keeps the ``_split_tensor_constant`` of ``nki_hop``. The callers here register
their constants under their own key, so they do not need a different split. A replacement
with a different signature breaks every NKI kernel.

The import of this module calls ``apply_hop_patches``. Import ``wrap_nki`` and
``nki_kernel_wrapper`` from this module, so that the patches are in place before the first
trace. The output projection uses ``lite_compat.wrap_nki_kernel``. Its launcher passes each
argument, so it does not need the ``_merge_all_args`` patch. The attention installers import
this module before the output projection, so the MAC count fix is also in place for it.

The patches apply to the full process. Only the LTX-2 kernel code imports this module, and
only inside a function. A worker process hosts one pipeline, so a Wan2.2 or FLUX process
does not get the patches. The ``_merge_all_args`` patch changes no compile-cache key: a
call that passes all arguments gets the same merged arguments. The MAC count fix can
change the NEFF cache key (see ``mac_count_fix``).

Example::

    from vllm_omni_neuron.kernels.nki_hop_compat import nki_kernel_wrapper, wrap_nki
"""

from __future__ import annotations

from typing import Any, Sequence

from libtorch_neuronx_lite.nki import nki_hop as _hop

kernel_registry = _hop.kernel_registry
nki_kernel_wrapper = _hop.nki_kernel_wrapper
wrap_nki = _hop.wrap_nki

__all__ = ["apply_hop_patches", "kernel_registry", "nki_kernel_wrapper", "wrap_nki"]

_installed = False


def _merge_all_args(
    kernel_idx: int,
    args: Sequence[Any],
    arg_names: Sequence[str],
    constant_args_key: int,
) -> dict[str, Any]:
    """Resolve each kernel argument: passed tensor, then constant, then signature default."""
    all_names = _hop.kernel_registry.get_arg_names(kernel_idx)
    constants = _hop.kernel_registry.get_constant_args(constant_args_key)
    defaults = _hop.kernel_registry.get_default_args(kernel_idx)
    names_args = getattr(_hop, "_merge_names_args", None)
    tensor_dict = names_args(arg_names, args) if names_args else dict(zip(arg_names, args))
    return {
        n: tensor_dict[n] if n in tensor_dict else (constants[n] if n in constants else defaults[n])
        for n in all_names
    }


def apply_hop_patches() -> None:
    """Install ``_merge_all_args`` into ``nki_hop`` and the NKI MAC count fix (idempotent).

    Example::

        apply_hop_patches()
    """
    global _installed
    if _installed:
        return
    from vllm_omni_neuron.kernels.mac_count_fix import apply_mac_count_fix

    _hop._merge_all_args = _merge_all_args
    apply_mac_count_fix()
    _installed = True


apply_hop_patches()
