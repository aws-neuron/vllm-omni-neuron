# SPDX-License-Identifier: Apache-2.0
"""Device synchronization helpers shared by the diffusion models."""

from functools import cache

import torch


def await_device_tensor(tensor):
    """Wait for a device tensor without copying its payload to the host."""
    source = tensor.view(-1)[:1]
    torch.empty_like(source).copy_(source)


def _cast(tensor, dtype):
    return tensor.to(dtype=dtype)


@cache
def _compiled_cast(compiler_args: tuple[str, ...] = ()):
    """The dtype cast as a compiled graph.

    Lite rejects an eager dtype-changing copy on a Neuron tensor (``Expected self.dtype() ==
    dst.dtype()``), so a tensor already on the device is cast in-graph, as Wan2.2's
    ``_cast_device_dtype`` does. One small graph per input shape and dtype pair.
    ``compiler_args``: the graph's own neuronx-cc flags (none: the environment's).
    """
    from vllm_neuron.envs import get_compile_backend_name

    options = {"options": {"compiler_args": list(compiler_args)}} if compiler_args else {}
    return torch.compile(
        _cast, backend=get_compile_backend_name(), fullgraph=True, dynamic=False, **options
    )


def to_device_dtype(tensor, device, dtype, *, compiler_args: tuple[str, ...] = ()):
    """``tensor`` as ``dtype`` on ``device``, with no device-host round trip.

    * On the host: cast on the host, then move (under Lite one ``.to()`` cannot change both
      the device and the dtype), as MiniMax-H3 and LTX-2 do.
    * Already on ``device`` in another dtype: cast in a compiled graph on the device (with
      ``compiler_args`` as its neuronx-cc flags, when given).
    * Already matching: returned as is.

    Raises:
        ValueError: ``tensor`` is on a device other than the host or ``device``.
    """
    device = torch.device(device)
    if tensor.device.type == "cpu":
        if tensor.dtype != dtype:
            tensor = tensor.to(dtype)
        return tensor if device.type == "cpu" else tensor.contiguous().to(device)
    if tensor.device != device:
        raise ValueError(f"tensor is on {tensor.device}; expected the host or {device}")
    if tensor.dtype == dtype:
        return tensor
    from vllm_omni_neuron.lite_compat import is_lite_runtime

    if not is_lite_runtime():
        return tensor.to(dtype)
    return _compiled_cast(tuple(compiler_args))(tensor, dtype)


def resolve_can_run_kernel():
    """Resolve the kernel gate from the installed vLLM-Neuron stack."""
    try:
        from vllm_neuron.utils.neuron_utils import can_run_kernel
    except ModuleNotFoundError as error:
        if error.name != "vllm_neuron.utils.neuron_utils":
            raise
        from vllm_neuron.nki.nki_hop import can_run_kernel

    return can_run_kernel


@cache
def _can_run_kernel_impl():
    return resolve_can_run_kernel()


def can_run_kernel(tensor):
    """Run the import-safe kernel availability gate."""
    return _can_run_kernel_impl()(tensor)
