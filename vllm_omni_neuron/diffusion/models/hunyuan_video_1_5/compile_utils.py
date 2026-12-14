# SPDX-License-Identifier: Apache-2.0
"""``torch.compile`` options, neuronx-cc flags and the Lite device wait shared by HunyuanVideo-1.5.

Imports only torch at module level, so the DiT, the VAE and TeaCache can share it without importing
each other.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import torch

logger = logging.getLogger(__name__)

# First-compile-flags note (other sites point here): a graph without ``compiler_args`` takes
# ``NEURON_CC_FLAGS`` (``-O1 ...`` wherever an env profile or the test conftest sets it). Lite's
# per-process compilation service records ``NEURON_CC_FLAGS`` when it starts and puts it ahead of every
# later graph's own flags. It starts inside the process's first compile, where Lite has replaced
# ``NEURON_CC_FLAGS`` with that graph's own flags, so the prefix is the first graph's flags: the env's
# only for a flagless first graph, or when something calls ``ensure_compilation_service`` before any
# compile. An ``-O1`` anywhere on the command line takes precedence over ``-O2``. So no Hunyuan graph is
# flagless: the VAE decoder compiled with an inherited ``-O1`` does not fit in HBM at full resolution.

#: Default flags for every graph: auto-cast off. Any non-empty set keeps a graph from being flagless (see
#: the note above).
HUNYUAN_COMPILER_ARGS = ("--auto-cast=none",)


def compile_options(
    model_name: str, compiler_args: Sequence[str] = HUNYUAN_COMPILER_ARGS, base: dict | None = None
) -> dict:
    """Return the Neuron backend options for graph ``model_name``.

    Args:
        model_name: graph name.
        compiler_args: flags appended to any ``base`` already carries.
        base: the runner's ``pipeline.compile`` options, if any.
    """
    options = dict(base or {})
    options["model_name"] = model_name
    args = list(options.get("compiler_args") or [])
    options["compiler_args"] = args + [a for a in compiler_args if a not in args]
    return options


def compile_graph(
    fn,
    model_name: str,
    *,
    fullgraph: bool = True,
    compiler_args: Sequence[str] = HUNYUAN_COMPILER_ARGS,
    compile_kwargs: dict | None = None,
    options: dict | None = None,
):
    """``torch.compile`` ``fn`` as static graphs named ``model_name``.

    Args:
        fn: function or module to compile.
        model_name, compiler_args: passed to :func:`compile_options`.
        fullgraph: default for ``torch.compile``'s ``fullgraph``.
        compile_kwargs: the runner's ``pipeline.compile`` arguments; they override the backend and
            ``fullgraph``, and their ``options`` are the base of the graph's options.
        options: a :func:`compile_options` dict used as is, ignoring ``model_name``, ``compiler_args``
            and ``compile_kwargs``' options. Graphs passing equal dicts share one backend (and so one
            cached graph); passing the same object keeps them equal even under a backend that mutates
            it.

    Returns:
        The compiled callable.
    """
    from vllm_neuron.envs import get_compile_backend_name

    torch_compile_kwargs = dict(compile_kwargs or {})
    base = torch_compile_kwargs.pop("options", None)
    if options is None:
        options = compile_options(model_name, compiler_args, base)
    backend = torch_compile_kwargs.pop("backend", None) or get_compile_backend_name()
    fullgraph = torch_compile_kwargs.pop("fullgraph", fullgraph)
    return torch.compile(
        fn,
        backend=backend,
        fullgraph=fullgraph,
        dynamic=False,
        options=options,
        **torch_compile_kwargs,
    )


def raise_recompile_limit(minimum: int, label: str) -> None:
    """Raise Dynamo's process-wide ``recompile_limit`` to at least ``minimum``; it is never lowered.

    Needed when one module class compiles more graph variants than the limit (8 by default): its
    instances share one code object, and past the limit a fullgraph compile raises and a graph-breaking
    one falls back to eager (under Lite, op by op through the per-op CPU fallback). The limit counts
    per code object (each graph-break resume function separately) but is one setting for the whole
    process, so the largest call wins.

    Args:
        minimum: the limit to reach.
        label: what the limit is raised for, for the log line.
    """
    dynamo_config = torch._dynamo.config
    if dynamo_config.recompile_limit < minimum:
        logger.info(
            "raising torch._dynamo.config.recompile_limit %d -> %d for %s",
            dynamo_config.recompile_limit,
            minimum,
            label,
        )
        dynamo_config.recompile_limit = minimum


def await_on_host(tensor: torch.Tensor) -> None:
    """Block until the device work that writes ``tensor`` has finished, by reading one element to the host.

    Under Lite a compiled-graph launch returns before the device runs it, and Lite queues at most 8
    launches per core and rejects a further launch rather than waiting for a slot, so any loop of more
    than 8 launches needs a wait.
    """
    # Every copy out of a device tensor first waits on its pending execution, so one element is enough. A
    # device-to-device copy (vllm_omni_neuron.diffusion.device.await_device_tensor) waits the same way,
    # but Lite's device-to-device path does not support a view with a nonzero storage offset.
    tensor.reshape(-1)[:1].cpu()
