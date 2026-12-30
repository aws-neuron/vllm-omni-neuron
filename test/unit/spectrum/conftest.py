# SPDX-License-Identifier: Apache-2.0
"""Fixtures shared by the Spectrum unit tests."""

from __future__ import annotations

import socket

import pytest


@pytest.fixture(scope="module")
def one_process_parallel_state():
    """TP, CP and CFG groups of size one, so that a real Neuron DiT can be built in CPU mode.

    The DiTs read their parallel groups when they are constructed. vLLM-Omni's initialisation
    divides by the device count, which is zero without a device, so the count is faked for the
    duration of that call.

    The groups are state of the process, and vLLM-Omni refuses to initialise them twice. So they are
    destroyed after the last test of the module, and groups that are there already are used as they
    are.
    """
    pytest.importorskip("vllm_neuron")
    from vllm_omni.diffusion.distributed.parallel_state import (
        destroy_distributed_env,
        init_distributed_environment,
        initialize_model_parallel,
        model_parallel_is_initialized,
    )
    from vllm_omni.platforms import current_omni_platform

    if model_parallel_is_initialized():
        yield
        return
    try:
        with pytest.MonkeyPatch.context() as patch:
            platform = type(current_omni_platform)
            patch.setattr(platform, "get_device_count", classmethod(lambda cls: 1))
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
                port = probe.getsockname()[1]
            init_distributed_environment(
                world_size=1,
                rank=0,
                distributed_init_method=f"tcp://127.0.0.1:{port}",
                local_rank=0,
                backend="gloo",
            )
            initialize_model_parallel(backend="gloo")
        yield
    finally:
        destroy_distributed_env()


@pytest.fixture
def uploads(monkeypatch):
    """A cache of uploaded weights of this test's own, in place of the process's."""
    from vllm_omni_neuron.diffusion.cache import spectrum_neuron

    fresh = spectrum_neuron.WeightUploads()
    monkeypatch.setattr(spectrum_neuron, "_uploads", fresh)
    return fresh


class LaunchQueue:
    """The launches of a loop that the host has not waited for yet.

    :meth:`compile` stands in for ``torch.compile``: the graph runs uncompiled, and every call of it
    joins the queue. :meth:`wait` for a tensor takes out the launch that returned it and all before
    it, which is what a wait on the device guarantees. ``deepest`` is the most the queue has held.
    """

    def __init__(self) -> None:
        self.launched: list[str] = []
        self.deepest = 0
        self._queued: list[tuple] = []

    def compile(self, fn, *args, options=None, **kwargs):
        name = (options or {}).get("model_name", fn.__name__)

        def launch(*args, **kwargs):
            returned = fn(*args, **kwargs)
            self.launched.append(name)
            self._queued.append(returned if isinstance(returned, tuple) else (returned,))
            self.deepest = max(self.deepest, len(self._queued))
            return returned

        return launch

    def wait(self, tensor) -> None:
        made = [any(output is tensor for output in outputs) for outputs in self._queued]
        del self._queued[: made.index(True) + 1]


@pytest.fixture
def launch_queue(monkeypatch):
    """Returns a function that installs a fresh :class:`LaunchQueue` as ``torch.compile``."""
    import torch

    def fresh() -> LaunchQueue:
        queue = LaunchQueue()
        monkeypatch.setattr(torch, "compile", queue.compile)
        return queue

    return fresh


@pytest.fixture(scope="session")
def spectrum_stage_config():
    """Read an example stage config with Spectrum, checking what every one of them carries.

    Returns a function of the config's path that gives ``(params, steps)``: the Spectrum parameters
    and the request's step count, for the model's tests to check the schedule against the config's
    header comment.
    """
    yaml = pytest.importorskip("yaml")
    from vllm_omni_neuron.diffusion.cache import get_neuron_cache_backend
    from vllm_omni_neuron.diffusion.cache.spectrum import core

    def read(path):
        (stage,) = yaml.safe_load(path.read_text())["stages"]
        engine_args = stage["engine_args"]
        assert engine_args["cache_backend"] == "spectrum"
        params = get_neuron_cache_backend("spectrum", engine_args["cache_config"]).params
        steps = stage["default_sampling_params"]["num_inference_steps"]
        real = core.planned_real_steps(params, steps)
        assert 0 < len(real) < steps  # the config does skip steps, and a real step comes first
        return params, steps

    return read
