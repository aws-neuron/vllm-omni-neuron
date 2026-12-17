# SPDX-License-Identifier: Apache-2.0
"""Patches for the NKI HOP of libtorch-neuronx-lite, and the HOP symbols that this plugin imports.

The ``nki_hop`` module of libtorch-neuronx-lite resolves each kernel argument from the
passed tensors and the registered constants. Its ``_merge_all_args`` raises ``KeyError``
for an optional kernel argument that the caller does not pass. The error occurs inside the
fake-tensor dispatch of dynamo, which hides the cause. ``apply_hop_patches`` installs a
``_merge_all_args`` that uses the signature default for such an argument. The patched
function has the same signature as the installed function.

The CPU dispatch of the HOP runs the NKI CPU simulator with the passed arguments and the
signature defaults only, so a kernel called with a ``constant_args_key`` gets ``None`` for each
constant. In CPU mode with ``NKI_SIMULATOR=1``, the fake-tensor dispatch runs the simulator in
the same way to infer the output shapes while dynamo traces. ``apply_hop_patches`` wraps both
dispatches so that they add the registered constants. The CPU dispatch runs only for CPU
tensors, and the fake-tensor wrapper adds the constants only when the simulator runs, so
neither wrapper changes a call on a Neuron device.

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

import os
from typing import Any, Sequence

from libtorch_neuronx_lite.nki import nki_hop as _hop
from torch._C import DispatchKey
from torch._subclasses.fake_tensor import FakeTensorMode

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


def _simulating() -> bool:
    """Return whether the fake-tensor dispatch of the HOP runs the NKI CPU simulator."""
    return bool(_hop.envs.NEURON_LIBTORCH_CPU_MODE) and os.environ.get("NKI_SIMULATOR") == "1"


def _with_constants(impl, simulator_only: bool):
    """Return a HOP dispatch that passes the constants of ``constant_args_key`` to ``impl``.

    With ``simulator_only``, the dispatch adds the constants only while ``_simulating()`` is true.
    """

    def run(*mode, args, arg_names, constant_args_key, **kwargs):
        if constant_args_key != -1 and (not simulator_only or _simulating()):
            constants = _hop.kernel_registry.get_constant_args(constant_args_key)
            extra = [n for n in constants if n not in arg_names]
            args = (*args, *(constants[n] for n in extra))
            arg_names = (*arg_names, *extra)
        return impl(
            *mode, args=args, arg_names=arg_names, constant_args_key=constant_args_key, **kwargs
        )

    return run


def apply_hop_patches() -> None:
    """Install the HOP patches and the MAC count fix (idempotent).

    Example::

        apply_hop_patches()
    """
    global _installed
    if _installed:
        return
    from vllm_omni_neuron.kernels.mac_count_fix import apply_mac_count_fix

    _hop._merge_all_args = _merge_all_args
    cpu_impl = nki_kernel_wrapper.py_kernels.get(DispatchKey.CPU)
    if cpu_impl is not None:
        nki_kernel_wrapper.py_kernels[DispatchKey.CPU] = _with_constants(cpu_impl, False)
    fake_impl = nki_kernel_wrapper.python_key_table.get(FakeTensorMode)
    if fake_impl is not None:
        nki_kernel_wrapper.python_key_table[FakeTensorMode] = _with_constants(fake_impl, True)
    nki_kernel_wrapper._dispatch_cache.clear()
    apply_mac_count_fix()
    _installed = True


apply_hop_patches()
