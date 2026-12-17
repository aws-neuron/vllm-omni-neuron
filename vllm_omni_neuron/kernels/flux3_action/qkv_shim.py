# SPDX-License-Identifier: Apache-2.0
"""Torch-compatible ``@nki.jit`` shims around the vendored QKV CTE kernel.

Mirrors ``vllm_neuron.functional.attention.qkv._torch_compatible_qkv_kernel``: the QK-norm
config is passed as FLATTENED scalar args (norm-type enums + eps) plus separate gamma/cos/sin
tensors, and the ``QKNormConfig`` object is constructed INSIDE this ``@nki.jit`` function — so no
config object ever crosses the ``wrap_nki`` / dynamo boundary (which cannot proxy the mutable
``QKNormConfig`` dataclass). The quantization type, weight layout and DMA transpose are constants
of each shim: BF16 / CONTIGUOUS for ``torch_compatible_bf16_qkv`` and ROW_MX / MX_CONTIGUOUS for
``torch_compatible_row_mx_qkv``, both with the DMA-transposed input load.
The ``torch_compatible_bf16_qkv_dmajor`` and ``torch_compatible_bf16_qkv_kv_ring*`` shims return the d-major
``qkv_cte`` outputs that FLUX.3 Action's ring kernel takes.

The launchers (``wrap_nki_kernel`` over a shim) live in the torch-side callers, because this
folder imports only the kernel stack (see ``vllm_omni_neuron/kernels/README.md``).
"""

from typing import Optional

import nki
from torch import Tensor

from .nkilib.core.qkv.qkv import qkv as _vendored_qkv
from .nkilib.core.utils.common_types import (
    NormType,
    QKNormConfig,
    QKVOutputLayout,
    QKVWeightLayout,
    QuantizationType,
)


# The body runs only when NKI traces the kernel for a Neuron device (no CPU unit test can run it).
@nki.jit
def torch_compatible_bf16_qkv(  # pragma: no cover
    hidden: Tensor,
    qkv_weights: Tensor,
    bias: Optional[Tensor] = None,
    d_head: Optional[int] = None,
    num_q_heads: Optional[int] = None,
    num_kv_heads: Optional[int] = None,
    output_layout: QKVOutputLayout = QKVOutputLayout.BSD,
    fused_rope: bool = False,
    cos_cache: Optional[Tensor] = None,
    sin_cache: Optional[Tensor] = None,
    qk_norm_pre_rope_q_norm: Optional[NormType] = None,
    qk_norm_pre_rope_k_norm: Optional[NormType] = None,
    qk_norm_pre_rope_eps: float = 1e-6,
    qk_norm_pre_rope_q_gamma: Optional[Tensor] = None,
    qk_norm_pre_rope_k_gamma: Optional[Tensor] = None,
    replica_groups: Optional[tuple] = None,
):
    has_pre_rope = qk_norm_pre_rope_q_norm is not None or qk_norm_pre_rope_k_norm is not None
    qk_norm_pre_rope_config = (
        QKNormConfig(
            q_norm=qk_norm_pre_rope_q_norm,
            k_norm=qk_norm_pre_rope_k_norm,
            eps=qk_norm_pre_rope_eps,
        )
        if has_pre_rope
        else None
    )
    return _vendored_qkv(
        input=hidden,
        fused_qkv_weights=qkv_weights,
        bias=bias,
        d_head=d_head,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        output_layout=output_layout,
        quantization_type=QuantizationType.NONE,
        qkv_w_scale=None,
        qkv_in_scale=None,
        weight_layout=QKVWeightLayout.CONTIGUOUS,
        load_input_with_DMA_transpose=True,
        fused_rope=fused_rope,
        cos_cache=cos_cache,
        sin_cache=sin_cache,
        norm_eps=qk_norm_pre_rope_eps,
        qk_norm_pre_rope=qk_norm_pre_rope_config,
        qk_norm_pre_rope_q_gamma=qk_norm_pre_rope_q_gamma,
        qk_norm_pre_rope_k_gamma=qk_norm_pre_rope_k_gamma,
        replica_groups=replica_groups,
    )


# The body runs only when NKI traces the kernel for a Neuron device (no CPU unit test can run it).
@nki.jit
def torch_compatible_row_mx_qkv(  # pragma: no cover
    hidden: Tensor,
    qkv_weights: Tensor,
    qkv_w_scale: Tensor,
    bias: Optional[Tensor] = None,
    d_head: Optional[int] = None,
    num_q_heads: Optional[int] = None,
    num_kv_heads: Optional[int] = None,
    output_layout: QKVOutputLayout = QKVOutputLayout.BSD,
    fused_rope: bool = False,
    cos_cache: Optional[Tensor] = None,
    sin_cache: Optional[Tensor] = None,
    qk_norm_pre_rope_q_norm: Optional[NormType] = None,
    qk_norm_pre_rope_k_norm: Optional[NormType] = None,
    qk_norm_pre_rope_eps: float = 1e-6,
    qk_norm_pre_rope_q_gamma: Optional[Tensor] = None,
    qk_norm_pre_rope_k_gamma: Optional[Tensor] = None,
    replica_groups: Optional[tuple] = None,
):
    has_pre_rope = qk_norm_pre_rope_q_norm is not None or qk_norm_pre_rope_k_norm is not None
    qk_norm_pre_rope_config = (
        QKNormConfig(
            q_norm=qk_norm_pre_rope_q_norm,
            k_norm=qk_norm_pre_rope_k_norm,
            eps=qk_norm_pre_rope_eps,
        )
        if has_pre_rope
        else None
    )
    return _vendored_qkv(
        input=hidden,
        fused_qkv_weights=qkv_weights,
        bias=bias,
        d_head=d_head,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        output_layout=output_layout,
        quantization_type=QuantizationType.ROW_MX,
        qkv_w_scale=qkv_w_scale,
        qkv_in_scale=None,
        weight_layout=QKVWeightLayout.MX_CONTIGUOUS,
        load_input_with_DMA_transpose=True,
        fused_rope=fused_rope,
        cos_cache=cos_cache,
        sin_cache=sin_cache,
        norm_eps=qk_norm_pre_rope_eps,
        qk_norm_pre_rope=qk_norm_pre_rope_config,
        qk_norm_pre_rope_q_gamma=qk_norm_pre_rope_q_gamma,
        qk_norm_pre_rope_k_gamma=qk_norm_pre_rope_k_gamma,
        replica_groups=replica_groups,
    )


@nki.jit
def torch_compatible_bf16_qkv_dmajor(  # pragma: no cover
    hidden: Tensor,
    qkv_weights: Tensor,
    d_head: int,
    num_heads: int,
    cos_cache: Tensor,
    sin_cache: Tensor,
    qk_norm_pre_rope_eps: float,
    qk_norm_pre_rope_q_gamma: Tensor,
    qk_norm_pre_rope_k_gamma: Tensor,
):
    """BF16 QKV with per-head Q/K RMSNorm and fused RoPE, returning the ``qk_dmajor_out`` outputs
    ``(v, q_dmajor, k_dmajor, qk_sumsq)`` of ``qkv_cte``: the inputs of the ring kernel's ``qk_dmajor`` path."""
    return _vendored_qkv(
        input=hidden,
        fused_qkv_weights=qkv_weights,
        d_head=d_head,
        num_q_heads=num_heads,
        num_kv_heads=num_heads,
        output_layout=QKVOutputLayout.BSD,
        quantization_type=QuantizationType.NONE,
        weight_layout=QKVWeightLayout.CONTIGUOUS,
        load_input_with_DMA_transpose=True,
        fused_rope=True,
        cos_cache=cos_cache,
        sin_cache=sin_cache,
        norm_eps=qk_norm_pre_rope_eps,
        qk_norm_pre_rope=QKNormConfig(
            q_norm=NormType.RMS_NORM, k_norm=NormType.RMS_NORM, eps=qk_norm_pre_rope_eps
        ),
        qk_norm_pre_rope_q_gamma=qk_norm_pre_rope_q_gamma,
        qk_norm_pre_rope_k_gamma=qk_norm_pre_rope_k_gamma,
        qk_dmajor_out=True,
    )


@nki.jit
def torch_compatible_bf16_qkv_kv_ring(  # pragma: no cover
    hidden: Tensor,
    qkv_weights: Tensor,
    d_head: int,
    num_heads: int,
    cos_cache: Tensor,
    sin_cache: Tensor,
    qk_norm_pre_rope_eps: float,
    qk_norm_pre_rope_q_gamma: Tensor,
    qk_norm_pre_rope_k_gamma: Tensor,
):
    """:func:`torch_compatible_bf16_qkv_dmajor` with K and V written as the ring kernel's first K|V buffer:
    returns ``(kv_ring, q_dmajor, qk_sumsq)`` of ``qkv_cte`` ``kv_ring_out``."""
    return _vendored_qkv(
        input=hidden,
        fused_qkv_weights=qkv_weights,
        d_head=d_head,
        num_q_heads=num_heads,
        num_kv_heads=num_heads,
        output_layout=QKVOutputLayout.BSD,
        quantization_type=QuantizationType.NONE,
        weight_layout=QKVWeightLayout.CONTIGUOUS,
        load_input_with_DMA_transpose=True,
        fused_rope=True,
        cos_cache=cos_cache,
        sin_cache=sin_cache,
        norm_eps=qk_norm_pre_rope_eps,
        qk_norm_pre_rope=QKNormConfig(
            q_norm=NormType.RMS_NORM, k_norm=NormType.RMS_NORM, eps=qk_norm_pre_rope_eps
        ),
        qk_norm_pre_rope_q_gamma=qk_norm_pre_rope_q_gamma,
        qk_norm_pre_rope_k_gamma=qk_norm_pre_rope_k_gamma,
        qk_dmajor_out=True,
        kv_ring_out=True,
    )


@nki.jit
def torch_compatible_bf16_qkv_kv_ring_kmax(  # pragma: no cover
    hidden: Tensor,
    qkv_weights: Tensor,
    d_head: int,
    num_heads: int,
    cos_cache: Tensor,
    sin_cache: Tensor,
    qk_norm_pre_rope_eps: float,
    qk_norm_pre_rope_q_gamma: Tensor,
    qk_norm_pre_rope_k_gamma: Tensor,
):
    """:func:`torch_compatible_bf16_qkv_kv_ring` that also carries each tile's max ||k||^2 in the buffer's K pad
    columns (``qkv_cte`` ``kv_ring_kmax``), the input of the ring kernel's ``local_first_bound``."""
    return _vendored_qkv(
        input=hidden,
        fused_qkv_weights=qkv_weights,
        d_head=d_head,
        num_q_heads=num_heads,
        num_kv_heads=num_heads,
        output_layout=QKVOutputLayout.BSD,
        quantization_type=QuantizationType.NONE,
        weight_layout=QKVWeightLayout.CONTIGUOUS,
        load_input_with_DMA_transpose=True,
        fused_rope=True,
        cos_cache=cos_cache,
        sin_cache=sin_cache,
        norm_eps=qk_norm_pre_rope_eps,
        qk_norm_pre_rope=QKNormConfig(
            q_norm=NormType.RMS_NORM, k_norm=NormType.RMS_NORM, eps=qk_norm_pre_rope_eps
        ),
        qk_norm_pre_rope_q_gamma=qk_norm_pre_rope_q_gamma,
        qk_norm_pre_rope_k_gamma=qk_norm_pre_rope_k_gamma,
        qk_dmajor_out=True,
        kv_ring_out=True,
        kv_ring_kmax=True,
    )


@nki.jit
def torch_compatible_bf16_qkv_kv_ring_dense(  # pragma: no cover
    hidden: Tensor,
    qkv_weights: Tensor,
    d_head: int,
    num_heads: int,
    cos_cache: Tensor,
    sin_cache: Tensor,
    qk_norm_pre_rope_eps: float,
    qk_norm_pre_rope_q_gamma: Tensor,
    qk_norm_pre_rope_k_gamma: Tensor,
):
    """:func:`torch_compatible_bf16_qkv_kv_ring_kmax` in the pad-free buffer layout (``qkv_cte``
    ``kv_ring_dense``), the input of the ring kernel's ``kv_ring_dense``."""
    return _vendored_qkv(
        input=hidden,
        fused_qkv_weights=qkv_weights,
        d_head=d_head,
        num_q_heads=num_heads,
        num_kv_heads=num_heads,
        output_layout=QKVOutputLayout.BSD,
        quantization_type=QuantizationType.NONE,
        weight_layout=QKVWeightLayout.CONTIGUOUS,
        load_input_with_DMA_transpose=True,
        fused_rope=True,
        cos_cache=cos_cache,
        sin_cache=sin_cache,
        norm_eps=qk_norm_pre_rope_eps,
        qk_norm_pre_rope=QKNormConfig(
            q_norm=NormType.RMS_NORM, k_norm=NormType.RMS_NORM, eps=qk_norm_pre_rope_eps
        ),
        qk_norm_pre_rope_q_gamma=qk_norm_pre_rope_q_gamma,
        qk_norm_pre_rope_k_gamma=qk_norm_pre_rope_k_gamma,
        qk_dmajor_out=True,
        kv_ring_out=True,
        kv_ring_kmax=True,
        kv_ring_dense=True,
    )
