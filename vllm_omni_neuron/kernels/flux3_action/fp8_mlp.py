# SPDX-License-Identifier: Apache-2.0
"""FLUX.3 Action SwiGLU MLP on row-wise FP8 weights in one NKI kernel: the AdaLN kernel quantizes each bf16 row
to Trainium2 e4m3 with one fp32 scale (no norm, unit modulation), then the image's nkilib ROW FP8 MLP runs the gate,
up and down projections with double-row matmuls and returns bf16. Every FP8 tensor crosses the framework as uint8."""

import nki
import nki.language as nl
from nkilib.core.mlp.mlp import mlp
from nkilib.core.utils.common_types import ActFnType, ComputationMode
from nkilib.core.utils.common_types import DtypeMode as MLPDtypeMode
from nkilib.core.utils.common_types import QuantizationType as MLPQuantizationType

from .nkilib.core.utils.common_types import (
    DtypeMode,
    NormType,
    QuantizationType,
)
from .nkilib.experimental.norm.adaln_quant import (
    AdaLNQuantKernelArgs,
    adaln_quant_kernel,
)


@nki.jit
def fp8_mlp_kernel(hidden, ones, zeros, gate, up, down, gate_scale, up_scale, down_scale):
    """``(silu(x @ gate) * (x @ up)) @ down`` of the bf16 rows ``hidden`` ``[1, S, H]`` -> bf16 ``[1, S, H]``.

    Args:
        hidden: ``[1, S, H]`` bf16 rows; ``S`` divides by the launch's logical cores.
        ones, zeros: ``[1, H]`` bf16 unit modulation of the row quantization.
        gate, up: ``[H, I]`` Trainium2 e4m3 bytes (uint8); ``down``: ``[I, H]``.
        gate_scale, up_scale: ``[128, I]`` fp32 column scales; ``down_scale``: ``[128, H]``.
    """
    packed = adaln_quant_kernel(
        hidden,
        AdaLNQuantKernelArgs(
            norm_type=NormType.NO_NORM, quantization_type=QuantizationType.ROW, uint8_out=True
        ),
        mul=ones,
        add=zeros,
        dtype_mode=DtypeMode.NON_OCP,
    )
    return mlp(
        hidden_tensor=packed.view(nl.float8_e4m3),
        gate_proj_weights_tensor=gate.view(nl.float8_e4m3),
        up_proj_weights_tensor=up.view(nl.float8_e4m3),
        down_proj_weights_tensor=down.view(nl.float8_e4m3),
        activation_fn=ActFnType.SiLU,
        quantization_type=MLPQuantizationType.ROW,
        gate_w_scale=gate_scale,
        up_w_scale=up_scale,
        down_w_scale=down_scale,
        output_dtype=hidden.dtype,
        mode=ComputationMode.PREFILL,
        force_cte_mode=True,
        dtype_mode=MLPDtypeMode.NON_OCP,
    )[0]
