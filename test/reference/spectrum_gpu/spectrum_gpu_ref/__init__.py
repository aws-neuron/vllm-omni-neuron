# SPDX-License-Identifier: Apache-2.0
"""GPU reference path for Spectrum: a general plugin for upstream vLLM-Omni. Not used on Neuron.

The Neuron plugin cannot be installed next to upstream vLLM-Omni on a GPU: it registers its
pipelines under upstream's names and patches torch on import. This package therefore loads only the
generic subpackage ``vllm_omni_neuron/diffusion/cache/spectrum`` by path, and adds what a GPU run
needs:

- adapters for upstream's ``HunyuanVideo15Transformer3DModel``, ``WanTransformer3DModel``,
  ``FluxTransformer2DModel`` and ``MiniMaxH3DiTModel`` (``adapter.py``);
- ``cache_backend: spectrum`` in upstream's backend selector;
- latent output for HunyuanVideo-1.5: a request whose ``extra_args`` holds
  ``spectrum_ref_latent_path`` skips the VAE decode and saves the latents, so that decoding can run
  in a separate process. Upstream's runner calls ``pipeline.forward(batch)`` without
  ``output_type``, so a request cannot ask for this;
- output capture for the other pipelines: a request whose ``extra_args`` holds
  ``spectrum_ref_output_path`` runs as usual, and the worker saves the pipeline's output tensors and
  what Spectrum did, before media post-processing.

The package is not installed. Put the directory that holds it and its ``dist-info`` on
``PYTHONPATH``; the ``dist-info`` declares the ``vllm_omni.general_plugins`` entry point, and
vLLM-Omni calls :func:`register` in every process, workers included. For example, in an environment
with upstream vLLM-Omni 0.32.0 and from the root of this repository,
``PYTHONPATH=test/reference/spectrum_gpu python run.py`` with this ``run.py``::

    from vllm_omni.entrypoints.omni import Omni
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    if __name__ == "__main__":
        omni = Omni(
            model="black-forest-labs/FLUX.1-dev",
            enable_cpu_offload=True,
            cache_backend="spectrum",
            cache_config={"spectrum_params": {"w": 0.5}},
        )
        params = OmniDiffusionSamplingParams(
            height=1024,
            width=1024,
            num_inference_steps=28,
            guidance_scale=3.5,
            seed=42,
            extra_args={"spectrum_ref_output_path": "out/flux"},
        )
        omni.generate({"prompt": "a lighthouse at dusk"}, params)

It writes ``out/flux.rank0.pt``: the decoded images and, under ``spectrum``, which steps ran the
blocks. The same run without the two ``cache_`` arguments is the reference to compare with.
"""

from __future__ import annotations

import functools
import importlib
import importlib.util
import multiprocessing
import os
import sys
from pathlib import Path
from typing import Any

LATENT_PATH_KEY = "spectrum_ref_latent_path"
OUTPUT_PATH_KEY = "spectrum_ref_output_path"
BACKEND_NAME = "spectrum"
#: Name under which the generic subpackage is loaded. Not ``spectrum``: that name is too common.
GENERIC = "spectrum_generic"

_REPO = Path(__file__).resolve().parents[4]
_GENERIC_DIR = _REPO / "vllm_omni_neuron" / "diffusion" / "cache" / "spectrum"
_PATCHED = "_spectrum_gpu_ref_patched"


def _log(message: str) -> None:
    print(f"[spectrum_gpu_ref pid={os.getpid()}] {message}", file=sys.stderr, flush=True)


def load_generic() -> Any:
    """``cache/spectrum`` as the package :data:`GENERIC`, loaded from its files."""
    if GENERIC in sys.modules:
        return sys.modules[GENERIC]
    spec = importlib.util.spec_from_file_location(
        GENERIC, _GENERIC_DIR / "__init__.py", submodule_search_locations=[str(_GENERIC_DIR)]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[GENERIC] = module
    spec.loader.exec_module(module)
    return module


def _rank(pipeline: Any) -> int:
    """The tensor-parallel rank, or the device index when there is no TP group."""
    try:
        from vllm.distributed.parallel_state import get_tensor_model_parallel_rank

        return int(get_tensor_model_parallel_rank())
    except Exception:
        return getattr(getattr(pipeline, "device", None), "index", None) or 0


def _patch_latent_output() -> None:
    from vllm_omni.diffusion.models.hunyuan_video.pipeline_hunyuan_video_1_5 import (
        HunyuanVideo15Pipeline,
    )

    if getattr(HunyuanVideo15Pipeline, _PATCHED, False):
        return
    original = HunyuanVideo15Pipeline.forward

    @functools.wraps(original)
    def forward(self, req, *args, **kwargs):
        extra = getattr(getattr(req, "sampling_params", None), "extra_args", None) or {}
        path = extra.get(LATENT_PATH_KEY)
        if not path:
            return original(self, req, *args, **kwargs)

        import torch

        kwargs["output_type"] = "latent"
        out = original(self, req, *args, **kwargs)
        latents = out.output
        rank = _rank(self)
        # What Spectrum did in this request, if it is enabled: the evidence that the hook ran.
        registry = getattr(self.transformer, "_hook_registry", None)
        spectrum_hook = registry.get_hook(BACKEND_NAME) if registry is not None else None
        spectrum = dict(spectrum_hook.summaries) if spectrum_hook is not None else None
        target = f"{path}.rank{rank}.pt"
        os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
        tmp = f"{target}.tmp{os.getpid()}"
        torch.save(
            {
                "latents": latents.detach().to("cpu", torch.float32),
                "dtype": str(latents.dtype),
                "scaling_factor": float(self.vae.config.scaling_factor),
                "rank": rank,
                "spectrum": spectrum,
            },
            tmp,
        )
        os.replace(tmp, target)
        _log(f"rank {rank}: saved latents {tuple(latents.shape)} {latents.dtype} -> {target}")
        for branch, summary in (spectrum or {}).items():
            counts = (
                f"{summary['steps']} steps, {summary['real']} real, {summary['forecast']} forecast"
            )
            _log(f"rank {rank}: Spectrum[{branch}] {counts}; real steps {summary['real_steps']}")

        # A result without media: vLLM-Omni treats it like a stage that emits none and skips
        # its media post-processing.
        out.output = None
        out.custom_output = {**(out.custom_output or {}), "spectrum_ref_latent": target}
        return out

    HunyuanVideo15Pipeline.forward = forward
    setattr(HunyuanVideo15Pipeline, _PATCHED, True)


def _to_cpu(value: Any) -> Any:
    """Tensors in ``value`` (nested in tuples, lists and dicts) as FP32 CPU tensors."""
    import torch

    if isinstance(value, torch.Tensor):
        return value.detach().to("cpu", torch.float32)
    if isinstance(value, (tuple, list)):
        return type(value)(_to_cpu(v) for v in value)
    if isinstance(value, dict):
        return {k: _to_cpu(v) for k, v in value.items()}
    return value


def _output_of(out: Any) -> Any:
    """The media a pipeline produced: ``output``, or the typed media where a pipeline puts it there.

    Upstream Wan2.2 returns its decoded video as ``media.video.tensor`` and leaves ``output`` None.
    """
    if out.output is not None:
        return out.output
    media = getattr(out, "media", None)
    for kind in ("video", "image", "audio"):
        tensor = getattr(getattr(media, kind, None), "tensor", None)
        if tensor is not None:
            return tensor
    return None


def _spectrum_summaries(pipeline: Any) -> dict[str, Any] | None:
    """Each hooked transformer's summaries, by its attribute on the pipeline; None without any."""
    found = {}
    for name in ("transformer", "transformer_2"):
        registry = getattr(getattr(pipeline, name, None), "_hook_registry", None)
        hook = registry.get_hook(BACKEND_NAME) if registry is not None else None
        if hook is not None:
            found[name] = dict(hook.summaries)
    return found or None


def _patch_output_capture(module_name: str, class_name: str) -> None:
    """Wrap ``<class_name>.forward``: with ``OUTPUT_PATH_KEY`` in a request's ``extra_args``, save
    the pipeline's output and what Spectrum did as ``<path>.rank<k>.pt``, and return no media."""
    try:
        cls = getattr(importlib.import_module(module_name), class_name)
    except Exception as error:  # a model this upstream build does not have: nothing to capture
        _log(f"output capture for {class_name} not installed: {type(error).__name__}: {error}")
        return
    if getattr(cls, _PATCHED, False):
        return
    original = cls.forward

    @functools.wraps(original)
    def forward(self, req, *args, **kwargs):
        params = getattr(req, "sampling_params", None)
        if params is None:
            params_list = getattr(req, "sampling_params_list", None) or [None]
            params = params_list[0]
        path = (getattr(params, "extra_args", None) or {}).get(OUTPUT_PATH_KEY)
        if not path:
            return original(self, req, *args, **kwargs)

        import torch

        result = original(self, req, *args, **kwargs)
        outputs = result if isinstance(result, list) else [result]
        rank = _rank(self)
        target = f"{path}.rank{rank}.pt"
        os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
        tmp = f"{target}.tmp{os.getpid()}"
        spectrum = _spectrum_summaries(self)
        torch.save(
            {
                "outputs": [_to_cpu(_output_of(out)) for out in outputs],
                "rank": rank,
                "spectrum": spectrum,
            },
            tmp,
        )
        os.replace(tmp, target)
        _log(f"rank {rank}: saved {len(outputs)} output(s) -> {target}")
        for label, summaries in (spectrum or {}).items():
            for branch, summary in summaries.items():
                _log(
                    f"rank {rank}: Spectrum[{label}/{branch}] {summary['steps']} steps, "
                    f"{summary['real']} real; real steps {summary['real_steps']}"
                )
        for out in outputs:
            out.output = None
            if getattr(out, "media", None) is not None:
                out.media = None
            out.custom_output = {**(out.custom_output or {}), "spectrum_ref_output": target}
        return result

    cls.forward = forward
    setattr(cls, _PATCHED, True)


def _register_backend() -> None:
    """Make ``cache_backend: spectrum`` resolve to the generic backend with the GPU adapter."""
    import vllm_omni.diffusion.cache.selector as selector
    import vllm_omni.diffusion.worker.diffusion_model_runner as runner
    from vllm_omni.diffusion.data import DiffusionCacheConfig

    if getattr(selector.get_cache_backend, _PATCHED, False):
        return
    load_generic()
    hook_module = importlib.import_module(f"{GENERIC}.hook")
    from .adapter import flux_adapter, h3_adapter, make_adapter, wan_adapter

    class GpuReferenceSpectrumBackend(hook_module.SpectrumBackend):
        adapters = {
            "HunyuanVideo15Transformer3DModel": make_adapter(hook_module),
            "WanTransformer3DModel": wan_adapter(hook_module),
            "FluxTransformer2DModel": flux_adapter(hook_module),
            "MiniMaxH3DiTModel": h3_adapter(hook_module),
        }

        def enable(self, pipeline):
            super().enable(pipeline)
            # vLLM-Omni's INFO log is off in offline runs, so say it on stderr as well.
            names = ", ".join(
                f"{label}={type(t).__name__}" for label, t in self.transformers(pipeline)
            )
            _log(f"Spectrum enabled on {names}: {self.params}, debug={self.debug}")

    original = selector.get_cache_backend

    @functools.wraps(original)
    def get_cache_backend(cache_backend, cache_config):
        if cache_backend != BACKEND_NAME:
            return original(cache_backend, cache_config)
        if isinstance(cache_config, dict):
            cache_config = DiffusionCacheConfig.from_dict(cache_config)
        return GpuReferenceSpectrumBackend(cache_config)

    setattr(get_cache_backend, _PATCHED, True)
    # The runner imported the selector's function by name, so both bindings are replaced.
    selector.get_cache_backend = get_cache_backend
    runner.get_cache_backend = get_cache_backend


def register() -> None:
    """Entry point of ``vllm_omni.general_plugins``, called in every process. Idempotent."""
    _patch_latent_output()
    _patch_output_capture("vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2", "Wan22Pipeline")
    _patch_output_capture("vllm_omni.diffusion.models.flux.pipeline_flux", "FluxPipeline")
    _patch_output_capture(
        "vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3", "MiniMaxH3Pipeline"
    )
    _register_backend()
    _log(f"loaded in process {multiprocessing.current_process().name}")
