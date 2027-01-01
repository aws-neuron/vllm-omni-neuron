# SPDX-License-Identifier: Apache-2.0
"""NeuronFluxPipeline: FLUX.1-dev text-to-image on Neuron with a compiled batch of one image."""

import json
import logging
import os
import statistics
import time
from typing import NamedTuple

import torch
import torch.distributed as dist
from diffusers.models.transformers.transformer_flux import (
    FluxTransformer2DModel as DiffusersFluxTransformer2DModel,
)
from diffusers.schedulers.scheduling_flow_match_euler_discrete import (
    FlowMatchEulerDiscreteScheduler,
)
from torch import nn
from transformers import CLIPTokenizer, T5TokenizerFast
from vllm_omni.diffusion.data import DiffusionOutput
from vllm_omni.diffusion.distributed.parallel_state import get_world_group
from vllm_omni.diffusion.distributed.utils import get_local_device
from vllm_omni.diffusion.models.flux.pipeline_flux import (
    FluxPipeline,
    get_flux_post_process_func,
)

from vllm_omni_neuron.diffusion.device import await_device_tensor
from vllm_omni_neuron.diffusion.distributed.autoencoders.autoencoder_kl_flux import build_flux_vae
from vllm_omni_neuron.diffusion.models.flux.flux_transformer import (
    T5_SEQ_LEN,
    TRANSFORMER_COMPILER_ARGS,
    NeuronFluxTransformer2DModel,
    compile_unit,
)
from vllm_omni_neuron.diffusion.models.flux.magcache import build_schedule
from vllm_omni_neuron.diffusion.models.flux.text_encoders import (
    NeuronCLIPTextEncoder,
    NeuronT5Encoder,
)

logger = logging.getLogger(__name__)

PIPELINE_REGISTRY = [
    {
        "model_arch": "Flux1Pipeline",
        "class_name": "NeuronFluxPipeline",
        "post_process_func_name": "get_neuron_flux_post_process_func",
    },
]


def get_neuron_flux_post_process_func(od_config):
    """Upstream Flux post-processor that rejects non-finite images."""
    post_process = get_flux_post_process_func(od_config)

    def post_process_func(images: torch.Tensor):
        if not torch.isfinite(images).all():
            raise ValueError("FLUX pipeline produced non-finite image values")
        return post_process(images)

    return post_process_func


class FluxPromptEmbeds(NamedTuple):
    """Device-resident text conditioning for one prompt."""

    prompt_embeds: torch.Tensor  # T5 hidden states [1, 512, 4096]
    pooled: torch.Tensor  # CLIP pooled output [1, 768]


class NeuronFluxPipeline(FluxPipeline):
    """FLUX.1-dev on Neuron: compiled text encoders, TP/CP DiT, distributed VAE, per-image loop."""

    supports_cpu_compile = True
    default_num_inference_steps = 28

    dummy_run_num_frames = 0

    def __init__(self, *, od_config, prefix: str = ""):
        nn.Module.__init__(self)
        if od_config.enforce_eager:
            raise ValueError(
                "NeuronFluxPipeline requires compiled execution; enforce_eager is not supported"
            )
        self.od_config = od_config
        self.device = get_local_device()
        model = od_config.model
        dtype = getattr(od_config, "dtype", torch.bfloat16)
        local_files_only = os.path.isdir(model)

        model_config = dict(od_config.model_config or {})
        t5_precision = model_config.pop("t5_precision", "bf16")
        self._magcache_options: dict | None = None  # None: off
        self._warned_magcache_layout = False

        self.scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
            model, subfolder="scheduler", local_files_only=local_files_only
        )
        self.tokenizer = CLIPTokenizer.from_pretrained(
            model, subfolder="tokenizer", local_files_only=local_files_only
        )
        self.tokenizer_2 = T5TokenizerFast.from_pretrained(
            model, subfolder="tokenizer_2", local_files_only=local_files_only
        )
        self.text_encoder = NeuronCLIPTextEncoder(model, dtype)
        self.text_encoder_2 = NeuronT5Encoder(model, t5_precision, output_dtype=dtype)
        self.vae, _ = build_flux_vae(
            model, dtype, od_config.parallel_config.vae_patch_parallel_size
        )
        self.is_vae_rank = self.vae is not None

        cfg = DiffusersFluxTransformer2DModel.load_config(
            model, subfolder="transformer", local_files_only=local_files_only
        )
        cfg.update(model_config)
        if not cfg.get("guidance_embeds", False):
            raise ValueError(
                "NeuronFluxPipeline supports guidance-distilled FLUX.1-dev checkpoints only"
            )
        self.transformer = NeuronFluxTransformer2DModel(**cfg)

        self.is_output_rank = dist.get_rank() == 0
        self._collect_perf = bool(os.environ.get("WORKLOAD_OUTPUT_RW"))
        self._schedules: dict[tuple, tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]] = {}

    def to(self, *args, **kwargs):
        """Move the text encoders, transformer and (on VAE ranks) the VAE."""
        for module in (self.text_encoder, self.text_encoder_2, self.transformer, self.vae):
            if module is not None:
                module.to(*args, **kwargs)
        return self

    def load_weights(self, weights=None):
        """Load T5 and DiT weights from the model directory; CLIP and VAE load in __init__."""
        model_path = self.od_config.model
        if not os.path.isdir(model_path):
            from huggingface_hub import snapshot_download

            model_path = snapshot_download(model_path)
        self.text_encoder_2.load_weights(os.path.join(model_path, "text_encoder_2"))
        self.transformer.load_weights(os.path.join(model_path, "transformer"))

    def compile(self, *args, **kwargs):
        """Wrap every device component and pipeline helper with lazy torch.compile."""
        self.text_encoder.compile(*args, **kwargs)
        self.text_encoder_2.compile(*args, **kwargs)
        self.transformer.compile(*args, **kwargs)
        if self.is_vae_rank:
            self.vae.compile(*args, **kwargs)
        self._vae_input_graph = compile_unit(
            self.vae_input, "flux_vae_input", TRANSFORMER_COMPILER_ARGS, *args, **kwargs
        )
        return self

    def encode_prompt(self, prompt: str) -> FluxPromptEmbeds:
        """Submit CLIP-L (pooled) and T5-XXL (512 tokens, unmasked) for one prompt; no wait."""
        clip_ids = self.tokenizer(
            prompt, padding="max_length", max_length=77, truncation=True, return_tensors="pt"
        ).input_ids
        pooled = self.text_encoder(
            clip_ids.to(self.device), self.text_encoder.eos_index(clip_ids).to(self.device)
        )
        t5_ids = self.tokenizer_2(
            prompt,
            padding="max_length",
            max_length=T5_SEQ_LEN,
            truncation=True,
            return_tensors="pt",
        ).input_ids
        prompt_embeds = self.text_encoder_2(t5_ids.to(self.device))
        return FluxPromptEmbeds(prompt_embeds, pooled)

    def prepare_latents(
        self, height: int, width: int, generator: torch.Generator | None
    ) -> torch.Tensor:
        """Draw one (1, 16, h, w) bf16 CPU noise sample, pack it on the host and upload it."""
        h, w = 2 * (height // 16), 2 * (width // 16)
        noise = torch.randn((1, 16, h, w), generator=generator, device="cpu", dtype=torch.bfloat16)
        return self._pack_latents(noise, 1, 16, h, w).contiguous().to(self.device)

    def _schedule(self, height, width, num_steps, guidance_scale):
        """Stacked timestep projections, guidance projection and per-step Euler dt on device."""
        key = (height, width, num_steps, guidance_scale)
        if key not in self._schedules:
            timesteps, _ = self.prepare_timesteps(num_steps, None, (height // 16) * (width // 16))
            sigmas = self.scheduler.sigmas
            t_proj = self.transformer.time_projection(
                timesteps.to(torch.bfloat16) / 1000 * 1000
            ).to(self.device)
            g_model = torch.full([1], guidance_scale, dtype=torch.float32).to(torch.bfloat16) * 1000
            g_proj = self.transformer.time_projection(g_model).to(self.device)
            dt = [
                (sigmas[i + 1] - sigmas[i]).reshape(1).to(self.device)
                for i in range(len(timesteps))
            ]
            self._schedules[key] = (t_proj, g_proj, dt)
        return self._schedules[key]

    def condition(self, embeds, height, width, num_steps, guidance_scale):
        """Per-request DiT conditioning: text tokens and all steps' modulation rows."""
        layout = self.transformer.sequence_layout(height, width)
        t_proj, g_proj, _ = self._schedule(height, width, num_steps, guidance_scale)
        return self.transformer.condition(
            embeds.prompt_embeds, embeds.pooled, t_proj, g_proj, layout
        )

    def enable_magcache(self, **options) -> None:
        """Turn MagCache on with these ``build_schedule`` options (``cache_backend: mag_cache``)."""
        # Built to reject bad options at start-up; every image builds its own.
        build_schedule(self.default_num_inference_steps, **options)
        self._magcache_options = options

    def _magcache_reuse(self, layout, num_steps) -> list[bool] | None:
        """Per step, whether it reuses the residual; None runs the uncached path."""
        if self._magcache_options is None:
            return None
        if not self.transformer.folds(layout):
            if not self._warned_magcache_layout:
                self._warned_magcache_layout = True
                logger.warning(
                    "MagCache supports folded layouts only; running %d image tokens uncached",
                    layout.image_tokens,
                )
            return None
        plan = build_schedule(num_steps, **self._magcache_options)
        reuse = [decision.reuse for decision in plan]
        return reuse if any(reuse) else None

    def denoise(self, latents, cond, height, width, num_steps, guidance_scale):
        """Run the flow-matching Euler loop; returns final latents and per-step seconds.

        Three-graph steps wait on the previous step's latents (two steps in flight), others on each.
        The MagCache residual lives in this call only, so no two images share one.
        """
        layout = self.transformer.sequence_layout(height, width)
        _, _, dt = self._schedule(height, width, num_steps, guidance_scale)
        step_seconds = []
        lag = self.transformer.folds(layout)
        reuse = self._magcache_reuse(layout, len(dt))
        residual = None
        self._num_reuse_steps = 0
        t0 = time.perf_counter()
        for i in range(len(dt)):
            previous = latents
            if reuse is None:
                latents = self.transformer(latents, cond, i, layout, dt[i])
            else:
                latents, residual = self.transformer.magcache_step(
                    latents, cond, i, layout, dt[i], residual if reuse[i] else None
                )
                self._num_reuse_steps += reuse[i]
            await_device_tensor(previous if lag else latents)
            step_seconds.append(time.perf_counter() - t0)
            t0 = time.perf_counter()
        return latents, step_seconds

    def decode(self, latents, height, width):
        """Decode packed latents on the VAE group; rank 0 returns a [1, 3, H, W] bf16 CPU image."""
        if not self.is_vae_rank:
            return None
        z = self._vae_input_graph(
            latents, height, width, self.vae.config.scaling_factor, self.vae.config.shift_factor
        )
        image = self.vae.decode(z, return_dict=False)[0]
        if not self.is_output_rank:
            return None
        return image.to("cpu")

    @staticmethod
    def vae_input(latents, height, width, scaling_factor, shift_factor):
        """Unpack [1, N, 64] latents to [1, 16, H/8, W/8] and undo the VAE scaling and shift."""
        z = FluxPipeline._unpack_latents(latents, height, width, 8)
        return z / scaling_factor + shift_factor

    def forward(self, req) -> list[DiffusionOutput]:
        """Generate num_outputs_per_prompt images for one request, one compiled image at a time."""
        t_start = time.perf_counter()
        if req.num_reqs != 1:
            raise NotImplementedError(
                "NeuronFluxPipeline runs one request per batch (max_num_seqs: 1)"
            )
        params = req.sampling_params_list[0]
        raw_prompt = req.prompts[0]
        if isinstance(raw_prompt, str):
            prompt, negative_prompt = raw_prompt, None
        else:
            if raw_prompt.get("prompt_embeds") is not None:
                raise NotImplementedError(
                    "precomputed prompt embeddings are not supported on Neuron"
                )
            prompt, negative_prompt = (
                raw_prompt.get("prompt") or "",
                raw_prompt.get("negative_prompt"),
            )
        if negative_prompt is not None and (params.true_cfg_scale or 1.0) > 1:
            raise NotImplementedError(
                "true CFG with a negative prompt is not supported for FLUX.1-dev on Neuron"
            )
        if params.output_type == "latent":
            raise NotImplementedError("latent output is not supported for FLUX.1-dev on Neuron")
        height = params.height or 1024
        width = params.width or 1024
        num_steps = params.num_inference_steps or self.default_num_inference_steps
        guidance_scale = params.guidance_scale if params.guidance_scale_provided else 3.5
        n = params.num_outputs_per_prompt if params.num_outputs_per_prompt > 0 else 1
        self.transformer.sequence_layout(height, width)
        generators = req.collate_request_generators(n, None) or [None] * n

        t0 = time.perf_counter()
        embeds = self.encode_prompt(prompt)
        text_encode_seconds = time.perf_counter() - t0
        t0 = time.perf_counter()
        # Copy the noise to the device before the condition graph starts. A host-to-device copy
        # made while that graph runs can corrupt one of its modulation outputs on one rank, which
        # changes every image of the request.
        noise = [self.prepare_latents(height, width, generator) for generator in generators]
        cond = self.condition(embeds, height, width, num_steps, guidance_scale)
        if self._collect_perf:  # keep the text and condition graphs out of the denoise time
            await_device_tensor(cond.final)
        condition_seconds = time.perf_counter() - t0
        denoise_seconds = vae_decode_seconds = 0.0
        step_seconds: list[float] = []
        images = []
        for i in range(n):
            t0 = time.perf_counter()
            latents, step_seconds = self.denoise(
                noise[i], cond, height, width, num_steps, guidance_scale
            )
            if self._collect_perf:  # a folding layout leaves the last step in flight
                await_device_tensor(latents)
            denoise_seconds += time.perf_counter() - t0
            t0 = time.perf_counter()
            image = self.decode(latents, height, width)
            vae_decode_seconds += time.perf_counter() - t0
            if image is not None:
                images.append(image)
            if i < n - 1:
                dist.all_reduce(torch.zeros(1), group=get_world_group().cpu_group)

        if not self.is_output_rank:
            return [DiffusionOutput(output=None)]
        e2e_forward_seconds = time.perf_counter() - t_start
        if self._collect_perf:
            from vllm_omni_neuron.diffusion.ar_diffusion.memory import log_device_hbm

            hbm = log_device_hbm("FLUX rank 0 after generation")
            metrics = {
                "text_encode_seconds": text_encode_seconds,
                "condition_seconds": condition_seconds,
                "denoise_seconds": denoise_seconds,
                "denoise_step_seconds": step_seconds,
                "denoise_step_p50_seconds": statistics.median(step_seconds),
                "vae_decode_seconds": vae_decode_seconds,
                "e2e_forward_seconds": e2e_forward_seconds,
                "frames_per_second": n / e2e_forward_seconds,
                "num_frames": n,
                "num_images": n,
                "height": height,
                "width": width,
                "num_steps": len(step_seconds),
                "num_full_steps": len(step_seconds) - self._num_reuse_steps,
                "num_reuse_steps": self._num_reuse_steps,
                "device_hbm_used_bytes": hbm and hbm[0],
                "guidance_scale": guidance_scale,
            }
            metrics_dir = os.path.join(os.environ["WORKLOAD_OUTPUT_RW"], "metrics")
            os.makedirs(metrics_dir, exist_ok=True)
            with open(os.path.join(metrics_dir, "pipeline_perf_metrics.json"), "w") as f:
                json.dump(metrics, f, indent=2)
        return [DiffusionOutput(output=torch.cat(images))]
