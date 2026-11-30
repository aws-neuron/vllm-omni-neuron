# SPDX-License-Identifier: Apache-2.0
"""Correct the MAC count that NKI reports for a double_row matmul.

The NKI tracer adds the MACs of each nc_matmul to the kernel ``mac_count``. This value goes into
the custom call backend config, and then into ``HloMacCount`` in the ``hlo_stats.json`` of the
NEFF. The profiler calculates ``model_flops`` and the default MFU from ``HloMacCount``.

The tracer counts a double_row matmul at two times its real MACs. A double_row matmul contracts
two K tiles of 128 rows in one instruction, and the fp8 FFN and QKV kernels use it. In nki
0.7.0b1, the tracer adds 4*128*M*N for one [128, 2, M] x [128, 2, N] call, but the real count
is 2*128*M*N. This error makes model_flops and the reported MFU too high.

This patch removes half of each double_row contribution, so the reported count is the real count.
The patch changes only the reported number. The emitted kernel does not change.

Adapted from vllm-neuron ``vllm_neuron/nki/mac_count_fix.py`` at commit ``7a134e1ed2``. The
patch does nothing if the installed NKI does not have the patched functions.

The patch applies to the full process. The corrected count goes into the backend config of
each double_row kernel call. Thus the patch can change the NEFF cache key of a graph that
calls such a kernel.
"""

import logging
from typing import Callable

logger = logging.getLogger(__name__)

# Excess MACs of the double_row matmuls in the kernel that the tracer compiles now.
_excess = [0]
_installed = False


def _patched_emit_matmul(orig: Callable) -> Callable:
    from nki._backends.context import get_current_ir_ctx
    from nki.compiler._internal.dialects.nisa import PerfOptMode

    def emit_matmul(*args, perf_opt=1, **kwargs):
        if perf_opt != PerfOptMode.DoubleRow:
            return orig(*args, perf_opt=perf_opt, **kwargs)
        ctx = get_current_ir_ctx()
        before = ctx.mac_count
        result = orig(*args, perf_opt=perf_opt, **kwargs)
        _excess[0] += (ctx.mac_count - before) // 2
        return result

    emit_matmul._mac_fix = True
    return emit_matmul


def _patched_compile(orig: Callable) -> Callable:
    import dataclasses

    def _compile(self, *args, **kwargs):
        _excess[0] = 0
        res = orig(self, *args, **kwargs)
        if _excess[0]:
            res = dataclasses.replace(res, mac_count=res.mac_count - _excess[0])
        return res

    _compile._mac_fix = True
    return _compile


def apply_mac_count_fix() -> None:
    """Install the correction of the double_row MAC count into the NKI tracer.

    The function is idempotent. Call it before the tracer compiles the first NKI kernel. A kernel
    that is already in the NKI trace cache keeps the count that the cache has for it.

    Example::

        from vllm_omni_neuron.kernels.mac_count_fix import apply_mac_count_fix

        apply_mac_count_fix()
    """
    global _installed
    if _installed:
        return
    _installed = True
    try:
        from nki._backends.mlir_tracer import isa, isa_emit
        from nki.compiler.frontend import TracerFrontend

        # The vllm-neuron copy of this fix sets the same marker. Correct the count one time.
        if getattr(isa.emit_matmul, "_mac_fix", False):
            return
        fixed = _patched_emit_matmul(isa_emit.emit_matmul)
        compile_fn = _patched_compile(TracerFrontend._compile)
    except (ImportError, AttributeError) as exc:
        logger.info(
            "NKI does not have a function that the MAC count fix patches (%s). "
            "The fix does not apply.",
            exc,
        )
        return
    # isa.py imports emit_matmul with `from .isa_emit import *`. Rebind the name in both modules.
    isa_emit.emit_matmul = fixed
    isa.emit_matmul = fixed
    TracerFrontend._compile = compile_fn
