# SPDX-License-Identifier: Apache-2.0
"""A Neuron tensor that answers host reads from a host copy of its values.

In CPU compile a Neuron tensor is a placeholder, so a host read of it (``t < boundary``,
``float(t)``) gives garbage. Upstream denoise loops read the timesteps this way. A
:class:`HostValued` timestep tensor lets those loops run unchanged: reads and compares with a
Python number use the host copy, and every other op gets the plain Neuron tensor, so the
graphs are the same as for a plain tensor.
"""

from __future__ import annotations

import operator
from collections.abc import Sequence
from typing import Any

import torch
from torch._C import DisableTorchFunctionSubclass
from torch.utils._pytree import tree_map

_COMPARES = {
    "lt": operator.lt,
    "le": operator.le,
    "gt": operator.gt,
    "ge": operator.ge,
    "__lt__": operator.lt,
    "__le__": operator.le,
    "__gt__": operator.gt,
    "__ge__": operator.ge,
}
_READS = {"__bool__": bool, "__float__": float, "__int__": int, "item": float}


def _plain(value: Any) -> Any:
    return value.as_subclass(torch.Tensor) if isinstance(value, HostValued) else value


class HostValued(torch.Tensor):
    """``tensor`` plus ``host``: a list for a 1-D tensor, a float for one element.

    Example::

        timesteps = HostValued.wrap(device_timesteps, [999.0, 500.0])
        for t in timesteps:
            t < 875.0  # 999.0 < 875.0, no device read
    """

    _host: list[float] | float

    @staticmethod
    def wrap(tensor: torch.Tensor, host: Sequence[float] | float) -> HostValued:
        with DisableTorchFunctionSubclass():
            wrapped = tensor.as_subclass(HostValued)
        wrapped._host = list(host) if isinstance(host, Sequence) else float(host)
        if isinstance(wrapped._host, list) and len(wrapped._host) != tensor.shape[0]:
            raise ValueError(f"{len(wrapped._host)} host values for {tensor.shape[0]} rows")
        return wrapped

    def __iter__(self):
        if not isinstance(self._host, list):
            raise TypeError("A one-element HostValued is not iterable")
        rows = _plain(self).unbind(0)
        return (HostValued.wrap(row, host) for row, host in zip(rows, self._host, strict=True))

    def __len__(self) -> int:
        return len(self._host) if isinstance(self._host, list) else 1

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        name = getattr(func, "__name__", "")
        first = args[0] if args else None
        if isinstance(first, HostValued):
            host = first._host
            if isinstance(host, float):
                if name in _READS:
                    return _READS[name](host)
                if name in _COMPARES and isinstance(args[1], int | float):
                    return _COMPARES[name](host, args[1])
            elif name == "tolist":
                return list(host)
            elif name == "__getitem__" and isinstance(args[1], int):
                with DisableTorchFunctionSubclass():
                    row = func(_plain(first), args[1])
                return HostValued.wrap(row, host[args[1]])
        with DisableTorchFunctionSubclass():
            return func(*tree_map(_plain, args), **tree_map(_plain, kwargs))
