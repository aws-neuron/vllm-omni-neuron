# SPDX-License-Identifier: Apache-2.0
"""Single-device Diffusers adapter for the native Neuron runtime.

The initial target pipeline is FLUX.2 Klein. Request conversion and output
packing remain owned by vLLM-Omni's Diffusers adapter.
"""

import functools
import inspect
import logging
import time
from types import SimpleNamespace

import torch
from diffusers import FlowMatchEulerDiscreteScheduler, Flux2KleinPipeline
from diffusers.schedulers.scheduling_flow_match_euler_discrete import (
    FlowMatchEulerDiscreteSchedulerOutput,
)
from vllm_omni.diffusion.models.diffusers_adapter.pipeline_diffusers_adapter import (
    DiffusersAdapterPipeline,
)
from vllm_omni.errors import OmniClientError

from vllm_omni_neuron import envs

logger = logging.getLogger(__name__)


def _euler_update(sample, model_output, dt):
    # Same arithmetic and dtype promotion as FlowMatchEulerDiscreteScheduler.step.
    prev_sample = sample.to(torch.float32) + dt * model_output
    return prev_sample.to(model_output.dtype)


class _CompiledEulerStep:
    """Drop-in for ``FlowMatchEulerDiscreteScheduler.step`` with one graph per latent shape.

    Compiling ``scheduler.step`` itself with ``dynamic=False`` specializes on the Python int
    ``step_index``, so every denoising step becomes a separate graph (and NEFF). Here the index
    bookkeeping stays in Python and only the update is compiled, with ``dt`` passed as a tensor.
    """

    def __init__(self, scheduler, compile_kwargs):
        if not isinstance(scheduler, FlowMatchEulerDiscreteScheduler):
            raise ValueError(
                "The Neuron Diffusers PoC requires FlowMatchEulerDiscreteScheduler, got "
                f"{type(scheduler).__name__}."
            )
        if scheduler.config.stochastic_sampling:
            raise ValueError("Stochastic sampling is not supported by the Neuron Diffusers PoC.")
        self._scheduler = scheduler
        self._update = torch.compile(_euler_update, **compile_kwargs)
        self._sigmas = None
        self._dts = None
        self._in_flight = None

    def _dts_for(self, sigmas, device):
        # set_timesteps creates a new sigmas tensor per request: one device-to-host copy per request.
        if self._sigmas is not sigmas:
            cpu_sigmas = sigmas.detach().to("cpu", torch.float32)
            diffs = cpu_sigmas[1:] - cpu_sigmas[:-1]
            self._dts = [diffs[i].clone().to(device) for i in range(diffs.shape[0])]
            self._sigmas = sigmas
        return self._dts

    def __call__(self, model_output, timestep, sample, *args, return_dict=True, **kwargs):
        if args or kwargs:
            raise TypeError(
                "The Neuron Diffusers PoC scheduler step accepts only "
                "(model_output, timestep, sample, return_dict)."
            )
        scheduler = self._scheduler
        if scheduler.step_index is None:
            scheduler._init_step_index(timestep)
            self._in_flight = None
        dt = self._dts_for(scheduler.sigmas, sample.device)[scheduler.step_index]
        prev_sample = self._update(sample, model_output, dt)
        # Executions run asynchronously and the runtime queues at most 8 by default, so the
        # denoising loop can fill the queue ("Execution Queue Full"). Waiting for the previous
        # step keeps at most two steps in flight (aws-neuron/torch-neuronx#1056).
        if self._in_flight is not None:
            self._in_flight.cpu()
        self._in_flight = prev_sample
        scheduler._step_index += 1
        if scheduler._step_index == len(scheduler.timesteps):
            self._in_flight = None
        if not return_dict:
            return (prev_sample,)
        return FlowMatchEulerDiscreteSchedulerOutput(prev_sample=prev_sample)


# libtorch-neuronx-lite's eager kernels reject a copy from a non-contiguous view
# ("Expected self.is_contiguous()") and a copy that changes dtype ("Expected self.dtype() ==
# dst.dtype()"). The regions below that need either run compiled, or are rewritten here.


def _timesteps_in_dtype(set_timesteps, scheduler, dtype):
    """Wrap ``scheduler.set_timesteps`` so ``scheduler.timesteps`` is already in ``dtype``.

    Klein broadcasts each timestep with ``t.expand(batch).to(latents.dtype)``, a dtype-changing
    copy from a stride-0 view that the lite eager kernels reject. With the timesteps already in
    the latents dtype, ``.to()`` is a no-op. The cast runs on CPU (once per request) for the same
    reason. Klein casts the timestep to this dtype before the transformer anyway, so the values
    the transformer sees are unchanged; the Euler step uses sigmas, not timesteps.
    """

    @functools.wraps(set_timesteps)
    def wrapper(*args, **kwargs):
        set_timesteps(*args, **kwargs)
        timesteps = scheduler.timesteps
        if timesteps.dtype != dtype:
            scheduler.timesteps = timesteps.detach().to("cpu").to(dtype).to(timesteps.device)

    return wrapper


class _ConcatenatedHiddenStates(torch.nn.Module):
    """Text encoder whose output holds the selected hidden layers as one concatenated layer.

    Klein builds prompt embeddings with stack -> permute -> reshape, and the reshape copies a
    non-contiguous view. Concatenating along the feature dim gives the same values; with a
    single layer, Klein's reshape is a view and nothing is copied.
    """

    def __init__(self, text_encoder, layers):
        super().__init__()
        self.text_encoder = text_encoder
        self.layers = tuple(layers)

    @property
    def dtype(self):
        return self.text_encoder.dtype

    @property
    def device(self):
        return self.text_encoder.device

    def forward(self, **kwargs):
        output = self.text_encoder(**kwargs)
        hidden_states = torch.cat([output.hidden_states[k] for k in self.layers], dim=-1)
        return SimpleNamespace(hidden_states=(hidden_states,))


def _prompt_embeds_from_concatenated_layers(get_prompt_embeds):
    signature = inspect.signature(get_prompt_embeds)

    @functools.wraps(get_prompt_embeds)
    def wrapper(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        bound.arguments["text_encoder"] = _ConcatenatedHiddenStates(
            bound.arguments["text_encoder"], bound.arguments["hidden_states_layers"]
        )
        bound.arguments["hidden_states_layers"] = (0,)
        return get_prompt_embeds(*bound.args, **bound.kwargs)

    return wrapper


class NeuronDiffusersAdapterPipeline(DiffusersAdapterPipeline):
    def _raise_unsupported_features(self) -> None:
        super()._raise_unsupported_features()
        config = self.od_config
        if config.parallel_config.world_size != 1:
            raise ValueError(
                "The Neuron Diffusers PoC requires world_size=1; TP/CP/CFG/DP are not supported yet."
            )
        if config.enable_cpu_offload or config.enable_layerwise_offload:
            raise ValueError("CPU offload is not supported by the Neuron Diffusers PoC.")
        if config.vae_use_slicing or config.vae_use_tiling:
            raise ValueError("VAE slicing/tiling is not validated by the Neuron Diffusers PoC.")
        if (
            config.quantization_config is not None
            or "quantization_config" in config.diffusers_load_kwargs
        ):
            raise ValueError("The Neuron Diffusers PoC supports unquantized BF16 weights only.")
        if config.dtype != torch.bfloat16:
            raise ValueError("The Neuron Diffusers PoC requires dtype=bfloat16.")
        if config.diffusers_load_kwargs.get("device_map") is not None:
            raise ValueError(
                "Neuron worker placement is incompatible with diffusers_load_kwargs.device_map."
            )
        if (config.model_config or {}).get("tensor_capture"):
            raise ValueError(
                "Native pipeline tensor_capture is not supported by the Diffusers adapter."
            )

    def _load_pipeline_from_pretrained(self, model_id, load_kwargs):
        pipeline = super()._load_pipeline_from_pretrained(model_id, load_kwargs)
        if not isinstance(pipeline, Flux2KleinPipeline):
            raise ValueError("The Neuron Diffusers PoC currently supports Flux2KleinPipeline only.")
        return pipeline

    def load_weights(self) -> None:
        super().load_weights()
        for component in self._pipeline.components.values():
            if isinstance(component, torch.nn.Module):
                component.eval()

    def _set_attention_backend(self) -> None:
        spec = self.od_config.diffusion_attention_config.default
        if spec is not None and spec.backend not in (None, "TORCH_SDPA"):
            raise ValueError("The Neuron Diffusers PoC requires TORCH_SDPA attention.")
        self._pipeline.transformer.set_attention_backend("native")

    def to(self, device=None, dtype=None):
        # DiffusionPipeline is not an nn.Module, so nn.Module.to() would not
        # traverse the wrapped encoder, transformer, or VAE.
        self._pipeline.to(device=device, dtype=dtype)
        self.device = self._pipeline._execution_device
        if self.device.type == "neuron":
            # Flush lazy parameter copies before tracing the denoiser.
            torch.neuron.synchronize()
        return self

    def _build_call_kwargs(self, req):
        kwargs = super()._build_call_kwargs(req)
        height, width = envs.VLLM_OMNI_NEURON_DIFFUSERS_RESOLUTIONS[0]
        if req.is_dummy_run():
            # Omni probes every advertised modality at 512px. Neuron compiles one graph set per
            # resolution, so warm up the first declared resolution instead (text-to-image only).
            kwargs.pop("image", None)
            kwargs.update(height=height, width=width, guidance_scale=1.0)
            return kwargs
        if kwargs.get("image") is not None:
            raise OmniClientError("The Neuron Diffusers PoC supports text-to-image only.")
        # Unset height/width default to the first declared resolution rather than the pipeline's 1024px.
        if kwargs.get("height") is None:
            kwargs["height"] = height
        if kwargs.get("width") is None:
            kwargs["width"] = width
        # The step count needs no check: no compiled graph depends on it.
        requested = (kwargs["height"], kwargs["width"])
        if requested not in envs.VLLM_OMNI_NEURON_DIFFUSERS_RESOLUTIONS:
            supported = ", ".join(
                f"{h}x{w}" for h, w in envs.VLLM_OMNI_NEURON_DIFFUSERS_RESOLUTIONS
            )
            raise OmniClientError(
                f"Unsupported resolution {requested[0]}x{requested[1]}: Neuron compiles each resolution "
                f"ahead of serving. Supported HxW: {supported} "
                "(configure with VLLM_OMNI_NEURON_DIFFUSERS_RESOLUTIONS)."
            )
        return kwargs

    def warmup(self):
        """Compile every declared resolution before serving, so no request triggers compilation."""
        for height, width in envs.VLLM_OMNI_NEURON_DIFFUSERS_RESOLUTIONS:
            start = time.perf_counter()
            with torch.inference_mode():
                # Two steps run every compiled region; other step counts reuse the same graphs.
                self._pipeline(
                    prompt="warmup",
                    height=height,
                    width=width,
                    num_inference_steps=2,
                    guidance_scale=1.0,
                    generator=torch.Generator("cpu").manual_seed(0),
                )
            logger.info(
                "Neuron Diffusers warmup %dx%d: %.1fs", height, width, time.perf_counter() - start
            )

    def compile(self, *, backend, options=None, fullgraph=True):
        # The serving runtime requires dtype-changing operations in compiled
        # graphs (e.g. Qwen's attention mask conversion and VAE normalization).
        compile_kwargs = dict(backend=backend, options=options, fullgraph=fullgraph, dynamic=False)
        # Each compiled region holds one graph per declared resolution. Other resolutions are
        # rejected before reaching the pipeline, so this limit is never exceeded.
        torch._dynamo.config.recompile_limit = max(
            torch._dynamo.config.recompile_limit, len(envs.VLLM_OMNI_NEURON_DIFFUSERS_RESOLUTIONS)
        )
        pipeline = self._pipeline
        pipeline._get_qwen3_prompt_embeds = _prompt_embeds_from_concatenated_layers(
            pipeline._get_qwen3_prompt_embeds
        )
        if self._pipeline.text_encoder is not None:
            from transformers.utils.output_capturing import install_all_output_capturing_hooks

            install_all_output_capturing_hooks(self._pipeline.text_encoder)
            self._pipeline.text_encoder = torch.compile(
                self._pipeline.text_encoder, **compile_kwargs
            )
        self._pipeline.transformer = torch.compile(self._pipeline.transformer, **compile_kwargs)
        self._pipeline.vae.decode = torch.compile(self._pipeline.vae.decode, **compile_kwargs)
        # Keep tokenization and the denoising loop in Python, but capture tensor
        # layout/dtype conversions unsupported by the runtime's eager kernels.
        pack_latents = self._pipeline._pack_latents

        def pack_contiguous(latents):
            return pack_latents(latents).contiguous()

        self._pipeline._pack_latents = torch.compile(pack_contiguous, **compile_kwargs)
        unpack_latents = pipeline._unpack_latents_with_ids

        def unpack_contiguous(*args, **kwargs):
            return unpack_latents(*args, **kwargs).contiguous()

        pipeline._unpack_latents_with_ids = torch.compile(unpack_contiguous, **compile_kwargs)
        pipeline._unpatchify_latents = torch.compile(pipeline._unpatchify_latents, **compile_kwargs)
        pipeline.scheduler.set_timesteps = _timesteps_in_dtype(
            pipeline.scheduler.set_timesteps, pipeline.scheduler, self.od_config.dtype
        )
        self._pipeline.scheduler.step = _CompiledEulerStep(self._pipeline.scheduler, compile_kwargs)
        return self
