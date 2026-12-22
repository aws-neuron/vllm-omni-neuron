# SPDX-License-Identifier: Apache-2.0
"""NeuronMiniMaxH3Pipeline: MiniMax-H3 text-to-video-and-audio on Neuron.

vllm-omni's ``MiniMaxH3Pipeline`` carries its own DiT, VAE and a disaggregated text-encoder
stage, so this pipeline follows the diffusers ``MiniMaxH3ModularPipeline`` reference instead:
its layout and patchify helpers, scheduler, keyframe and decode recipes, around the Neuron
Qwen3-VL conditioner, TP/CP DiT, video VAE and audio VAE. The checkpoint is
guidance-distilled, so every step is one DiT forward.

Tasks: ``t2va``, and ``fl2va`` with a first keyframe (``multi_modal_data["image"]``), a last one
(``multi_modal_data["last_image"]``) or both.
"""

import contextlib
import itertools
import json
import logging
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.distributed as dist
from diffusers.models.transformers.transformer_minimax_h3 import (
    MiniMaxH3Transformer3DModel as DiffusersMiniMaxH3Transformer3DModel,
)
from diffusers.modular_pipelines.minimax_h3.before_denoise import (
    MiniMaxH3PrepareLayoutStep,
    patchify_video_latents,
)
from diffusers.modular_pipelines.minimax_h3.before_encoder import MiniMaxH3ResizeStep
from diffusers.modular_pipelines.minimax_h3.modular_pipeline import (
    MINIMAX_H3_AUDIO_CHANNELS,
    MINIMAX_H3_AUDIO_TAG,
    MINIMAX_H3_FPS,
    MINIMAX_H3_TEXT_TAG,
    MINIMAX_H3_VIDEO_TAG,
    MiniMaxH3ModularPipeline,
    align_num_frames,
    audio_latent_num_frames,
    resolve_canvas_size,
    video_latent_num_frames,
)
from diffusers.schedulers import MiniMaxH3Scheduler
from diffusers.utils.torch_utils import randn_tensor
from PIL import Image
from torch import nn
from transformers import AutoTokenizer, Qwen3VLProcessor
from vllm.distributed.parallel_state import get_tp_group
from vllm_omni.diffusion.data import DiffusionOutput
from vllm_omni.diffusion.distributed.parallel_state import get_world_group
from vllm_omni.diffusion.distributed.utils import get_local_device
from vllm_omni.diffusion.forward_context import (
    set_forward_context_denoise_step_idx,
    set_forward_context_denoise_total_steps,
)
from vllm_omni.quantization.component_config import resolve_component_quant_config

from vllm_omni_neuron.diffusion.device import await_device_tensor
from vllm_omni_neuron.diffusion.distributed.autoencoders.autoencoder_kl_minimax_h3 import (
    DistributedAutoencoderKLMiniMaxH3,
    NeuronAutoencoderKLMiniMaxH3,
)
from vllm_omni_neuron.diffusion.distributed.autoencoders.autoencoder_kl_minimax_h3_audio import (
    AUDIO_WINDOW,
    NeuronAutoencoderKLMiniMaxH3Audio,
    audio_windows,
)
from vllm_omni_neuron.diffusion.models.minimax_h3.encoders import (
    MINIMAX_H3_TEXT_SEQ_BUCKET,
    NeuronQwen3VLTextEncoder,
)
from vllm_omni_neuron.diffusion.models.minimax_h3.minimax_h3_transformer import (
    MiniMaxH3Transformer3DModel,
    _packed_sources,
)

logger = logging.getLogger(__name__)

PIPELINE_REGISTRY = [
    {
        "model_arch": "MiniMaxH3ModularPipeline",
        "class_name": "NeuronMiniMaxH3Pipeline",
        "post_process_func_name": "get_neuron_minimax_h3_post_process_func",
    },
]

# The reference's canvas (16:9), frame count and step count when a request leaves them unset.
DEFAULT_HEIGHT = 768
DEFAULT_WIDTH = 1344
DEFAULT_NUM_FRAMES = 124
DEFAULT_NUM_STEPS = 50
# _to_uint8_frames: frames per thread-pool task, and the pool's size.
_FRAMES_PER_TASK = 4
_HOST_THREADS = 32
# The durations the checkpoint was released for.
MIN_DURATION_S = 5.0
MAX_DURATION_S = 15.0
MAX_AUDIO_WINDOWS = len(
    audio_windows(audio_latent_num_frames(int(MAX_DURATION_S * MINIMAX_H3_FPS)))
)
# The video VAE's chunking (``clip_length``, ``tokens_chunk_size``) and spatial compression.
VAE_FRAMES_PER_CHUNK = 17
VAE_LATENTS_PER_CHUNK = 5
VAE_SPATIAL_COMPRESSION = 16
# Every audio VAE window length a request reaches: each short clip's own, then AUDIO_WINDOW.
AUDIO_WINDOW_LENGTHS = (
    *itertools.takewhile(
        lambda n: n < AUDIO_WINDOW,
        map(audio_latent_num_frames, itertools.count(VAE_LATENTS_PER_CHUNK, VAE_FRAMES_PER_CHUNK)),
    ),
    AUDIO_WINDOW,
)
# The video VAE's pixel convention: ImageNet-normalized RGB over [0, 1].
PIXEL_MEAN = (0.485, 0.456, 0.406)
PIXEL_STD = (0.229, 0.224, 0.225)

TEXT_ENCODER_COMPILER_ARGS = [
    "--model-type=transformer",
    "--auto-cast=none",
    "-O1",
    "--hbm-scratchpad-page-size=2048",
]
TRANSFORMER_COMPILER_ARGS = [
    "--model-type=transformer",
    "--auto-cast=none",
    "-O2",
    "--hbm-scratchpad-page-size=2048",
]
VAE_COMPILER_ARGS = [
    "--model-type=unet-inference",
    "--auto-cast=none",
    "--internal-max-instruction-limit=15000000",
    "-O1",
    "--hbm-scratchpad-page-size=2048",
]
AUDIO_VAE_COMPILER_ARGS = [
    "--model-type=unet-inference",
    "--auto-cast=none",
    "-O1",
    "--hbm-scratchpad-page-size=2048",
]


def get_neuron_minimax_h3_post_process_func(od_config):
    """The tails of the reference's decode steps: the video as the uint8 frames the pipeline
    already returns (see _to_uint8_frames), and the soundtrack with its sample rate."""
    sampling_rate = NeuronAutoencoderKLMiniMaxH3Audio.load_config(
        od_config.model, subfolder="audio_vae", local_files_only=os.path.isdir(od_config.model)
    )["sampling_rate"]

    def post_process_func(output: tuple[torch.Tensor, torch.Tensor], output_type: str = "np"):
        # The pipeline returns uint8 (B, T, H, W, C) frames (see _to_uint8_frames).
        video, audio = output
        if output_type == "np":
            video, audio = video.numpy(), audio.numpy()
        return {
            "video": video,
            "audio": audio,
            "audio_sample_rate": sampling_rate,
            "fps": MINIMAX_H3_FPS,
        }

    return post_process_func


def encode_keyframe_condition(vae, keyframe, device, encode_seed: int) -> torch.Tensor:
    """The reference's ``encode_vae_condition`` for one keyframe: normalized ``(1, C, 1, H, W)``
    latents on the host.

    The pixels are normalized on the host: a host-to-device copy cannot also cast.
    """
    pixel_mean = torch.tensor(PIXEL_MEAN).view(1, -1, 1, 1, 1)
    pixel_std = torch.tensor(PIXEL_STD).view(1, -1, 1, 1, 1)
    pixels = torch.from_numpy(np.array(keyframe)).permute(2, 0, 1)[None, :, None]
    pixels = (pixels.float().div(255.0) - pixel_mean) / pixel_std
    posterior = vae.encode(pixels.to(device), return_dict=False)[0]
    latents = posterior.sample(generator=torch.Generator().manual_seed(encode_seed))
    # On the host first: an untiled single-rank encode leaves the moments on the device.
    latents = latents.cpu().to(torch.float16).float()
    latents_mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1)
    latents_std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1)
    return (latents - latents_mean) / latents_std


def _quantize_frames(clip: torch.Tensor) -> torch.Tensor:
    """An ImageNet-normalized ``(B, 3, t, H, W)`` clip as ``(B, t, H, W, 3)`` uint8 frames,
    quantized as vllm-omni's MiniMax-H3 pipeline does (``clamp(0, 1) * 255``, rounded), on the
    clip's device."""
    mean = torch.tensor(PIXEL_MEAN, device=clip.device).view(1, -1, 1, 1, 1)
    std = torch.tensor(PIXEL_STD, device=clip.device).view(1, -1, 1, 1, 1)
    clip = clip.float() * std + mean
    return clip.clamp(0, 1).mul(255).round().permute(0, 2, 3, 4, 1).to(torch.uint8)


def _to_uint8_frames(video: torch.Tensor) -> torch.Tensor:
    """The VAE's ImageNet-normalized ``(B, 3, T, H, W)`` video as ``(B, T, H, W, 3)`` uint8 frames
    (``_quantize_frames``).

    Done on the output rank so the worker hands the engine 1 byte per value instead of 2, and
    the engine has nothing left to convert. It runs a few frames per task on a thread pool, in
    the caller's inference mode: the workers run one intra-op thread. An empty tensor (a VAE rank
    that does not hold the video) passes through."""
    if video.numel() == 0:
        return video
    batch, channels, num_frames, height, width = video.shape
    frames = torch.empty((batch, num_frames, height, width, channels), dtype=torch.uint8)
    inference, grad = torch.is_inference_mode_enabled(), torch.is_grad_enabled()

    def convert(start: int) -> None:
        with torch.inference_mode(inference), torch.set_grad_enabled(grad):
            frames[:, start : start + _FRAMES_PER_TASK] = _quantize_frames(
                video[:, :, start : start + _FRAMES_PER_TASK]
            )

    starts = range(0, num_frames, _FRAMES_PER_TASK)
    workers = min(_HOST_THREADS, len(os.sched_getaffinity(0)), len(starts))
    with ThreadPoolExecutor(max(workers, 1)) as pool:
        for future in [pool.submit(convert, start) for start in starts]:
            future.result()
    return frames


def step_coefficients(scheduler) -> torch.Tensor:
    """Each step's ``(1 - t, r, 1 - r)``, ``r = sigma_next / sigma``, in float32 as
    ``MiniMaxH3Scheduler.step`` computes them: ``[num_steps, 3]``."""
    ratio = scheduler.sigmas[1:] / scheduler.sigmas[:-1]
    return torch.stack([1 - scheduler.timesteps, ratio, 1.0 - ratio], dim=-1)


def denoise_update(
    noise_pred, audio_noise_pred, video_rows, audio_rows, coefficients, condition_rows, dtype
):
    """``MiniMaxH3Scheduler.step`` (``eta = 0``, float32) for both schedules, and the DiT's next
    inputs in ``dtype``.

    ``coefficients`` is ``[2, 3]``: the video and audio schedules' ``step_coefficients`` row. The
    conditioning rows, None without keyframes, lead ``noise_pred`` and are never stepped. Returns
    the stepped video and audio rows and the DiT's next ``hidden_states`` and
    ``audio_hidden_states``.
    """
    num_condition = 0 if condition_rows is None else condition_rows.shape[0]
    stepped = []
    for index, (sample, velocity) in enumerate(
        ((video_rows, noise_pred[0, num_condition:]), (audio_rows, audio_noise_pred[0]))
    ):
        sigma_t, ratio, one_minus_ratio = coefficients[index].unbind()
        denoised = sample + sigma_t * velocity.float()
        stepped.append(ratio * sample + one_minus_ratio * denoised)
    video_rows, audio_rows = stepped
    hidden_states = video_rows.to(dtype)
    if condition_rows is not None:
        hidden_states = torch.cat([condition_rows, hidden_states])
    return video_rows, audio_rows, hidden_states[None], audio_rows[None].to(dtype)


class NeuronMiniMaxH3Pipeline(nn.Module):
    """MiniMax-H3 t2va and fl2va on Neuron: TP conditioner, TP/CP DiT, video VAE on rank 0 or
    patch-parallel over ``vae_patch_parallel_size`` ranks, audio VAE window by window on ranks
    1..``MAX_AUDIO_WINDOWS``.

    The scheduler and the packed-sequence bookkeeping run on the host in float32, as in the
    reference; only the DiT inputs cross to the device each step.
    """

    dummy_run_num_frames = 0

    def __init__(self, *, od_config, prefix: str = ""):
        super().__init__()
        self.od_config = od_config
        self.device = get_local_device()
        self.dtype = getattr(od_config, "dtype", torch.bfloat16)
        model = od_config.model
        local_files_only = os.path.isdir(model)

        self.tokenizer = AutoTokenizer.from_pretrained(
            model, subfolder="tokenizer", local_files_only=local_files_only
        )
        # Only a keyframe request reads it, so a t2va deployment needs no ``processor``.
        self._processor = None
        self._resize_keyframes = MiniMaxH3ModularPipeline(blocks=MiniMaxH3ResizeStep())
        model_config = dict(od_config.model_config or {})
        # Pipeline-level options (not DiT config fields); see the single-device notes in
        # MiniMaxH3Config and NeuronQwen3VLTextModel.
        stream_layers = int(model_config.pop("text_encoder_stream_layers", 0) or 0)
        host_weights_dir = model_config.pop("host_weights_dir", None)
        self._host_weights_dir = host_weights_dir
        # One device: the video decoder (4.85 GB, replicated) does not fit beside the DiT and
        # its per-block graphs' DMA rings, so it lives on the host and the last
        # `vae_swap_dit_blocks` DiT blocks move out while it decodes (see _swap_for_decode).
        self._vae_swap_dit_blocks = int(model_config.pop("vae_swap_dit_blocks", 0) or 0)
        self._swap = None
        # The video decoder's 36 ViT blocks on fused NKI kernels (qkv_cte with QK RMSNorm and
        # RoPE, attention_cte, output_projection_cte, mlp_cte); see minimax_h3_vit_block.
        self._vae_fused_vit = bool(model_config.pop("vae_fused_vit", False))
        # The TP group, not WORLD: under CP the world is tp * cp, which the vision tower's 16
        # heads do not divide.
        self.text_encoder = NeuronQwen3VLTextEncoder(
            model_path=model,
            dtype=self.dtype,
            tp_group=get_tp_group().device_group,
            stream_layers=stream_layers,
            host_weights_dir=host_weights_dir,
        )

        cfg = DiffusersMiniMaxH3Transformer3DModel.load_config(
            model, subfolder="transformer", local_files_only=local_files_only
        )
        cfg.update(model_config)
        quant_config = resolve_component_quant_config(od_config.quantization_config, "transformer")
        # Built in the loader's default dtype and not cast: a cast would round the FP32
        # rope.inv_freq buffer to BF16 before load_weights promotes it back.
        self.transformer = MiniMaxH3Transformer3DModel(**cfg, quant_config=quant_config)
        # (conditioned, video timesteps, audio timesteps) -> each step's timesteps and
        # block_modulations, on the device.
        self._adaln_cache: (
            tuple[tuple, list[torch.Tensor], list[tuple[torch.Tensor, ...]]] | None
        ) = None
        # Eager until compile_denoise_update.
        self._denoise_update = denoise_update

        self.scheduler = MiniMaxH3Scheduler.from_pretrained(
            model, subfolder="scheduler", local_files_only=local_files_only
        )
        self.audio_scheduler = MiniMaxH3Scheduler.from_pretrained(
            model, subfolder="audio_scheduler", local_files_only=local_files_only
        )

        self.is_output_rank = dist.get_rank() == 0
        vae_ranks = od_config.parallel_config.vae_patch_parallel_size
        # new_group is collective: the ranks outside the group call it too.
        vae_group = dist.new_group(ranks=list(range(vae_ranks))) if vae_ranks > 1 else None
        self.vae = None
        if dist.get_rank() < vae_ranks:
            vae_cls = (
                NeuronAutoencoderKLMiniMaxH3
                if vae_group is None
                else DistributedAutoencoderKLMiniMaxH3
            )
            vae_config = vae_cls.load_config(
                model, subfolder="vae", local_files_only=local_files_only
            )
            # Cast before load_weights, which promotes the encoder half back to FP32 first.
            self.vae = vae_cls.from_config(vae_config).to(self.dtype)
            if vae_group is not None:
                self.vae.init_distributed(group=vae_group)
                self.vae.set_parallel_size(vae_ranks)
                if self._vae_swap_dit_blocks:
                    # One device: rank 0 stitches the tiles on the host (see merge_on_device).
                    self.vae.merge_on_device = False
                else:
                    # The device merge returns the frames already quantized.
                    self.vae.frame_fn = _quantize_frames
        self._vae_ranks = vae_ranks
        # Off rank 0 when there are other ranks: rank 0's HBM goes to the video VAE merge.
        num_audio_ranks = min(dist.get_world_size() - 1, MAX_AUDIO_WINDOWS)
        self._audio_ranks = list(range(1, 1 + num_audio_ranks)) or [0]
        if isinstance(self.vae, DistributedAutoencoderKLMiniMaxH3):
            # The video tiles go elsewhere first, so the windows decode beside them.
            self.vae.distributed_executor.tile_ranks = [
                rank for rank in range(vae_ranks) if rank not in self._audio_ranks
            ]
        # This request's audio windows, when they decode before the video (_decode_audio_first).
        self._audio_pieces: dict[int, torch.Tensor] | None = None
        audio_vae_config = NeuronAutoencoderKLMiniMaxH3Audio.load_config(
            model, subfolder="audio_vae", local_files_only=local_files_only
        )
        self._audio_hop = math.prod(audio_vae_config["decoder_rates"])
        self.audio_vae = None
        if dist.get_rank() in self._audio_ranks:
            self.audio_vae = NeuronAutoencoderKLMiniMaxH3Audio.from_config(audio_vae_config)

        self._collect_perf = bool(os.environ.get("WORKLOAD_OUTPUT_RW"))

    def to(self, *args, **kwargs):
        """Move the text encoder, transformer and, on the ranks that hold them, the VAEs. With
        ``vae_swap_dit_blocks`` the video VAE stays on the host until a decode (see
        ``_swap_for_decode``)."""
        modules = [self.text_encoder, self.transformer, self.audio_vae]
        if not self._vae_swap_dit_blocks:
            modules.append(self.vae)
        for module in modules:
            if module is not None:
                module.to(*args, **kwargs)
        return self

    def _swap_for_decode(self):
        """``vae_swap_dit_blocks``: a context that moves the DiT's last blocks out and the VAE
        in, and back after. Both directions read from host copies taken once (file-backed with
        ``host_weights_dir``), so leaving the device copies nothing back."""
        from vllm_omni_neuron.diffusion.models.minimax_h3.host_weights import HostSwap

        if self._swap is None:
            blocks = list(self.transformer.transformer_blocks)[-self._vae_swap_dit_blocks :]
            rank, world = dist.get_rank(), dist.get_world_size()
            tag = os.path.basename(os.path.abspath(self.od_config.model))
            directory = self._host_weights_dir
            dit = HostSwap(blocks, self.device, directory, f"minimax_h3_dit_{tag}_r{rank}of{world}")
            vae = None
            if self.vae is not None:
                # Replicated: every rank maps the same file.
                vae = HostSwap(
                    [self.vae], self.device, directory, f"minimax_h3_vae_{tag}", on_device=False
                )
            self._swap = (dit, vae)
        return HostSwap.exchange(*self._swap)

    def load_weights(self, weights=None):
        """Load the conditioner, DiT and VAE weights from the model directory."""
        model_path = self.od_config.model
        if not os.path.isdir(model_path):
            from huggingface_hub import snapshot_download

            model_path = snapshot_download(
                model_path,
                allow_patterns=[
                    "text_encoder/*",
                    "processor/*",
                    "transformer/*",
                    "vae/*",
                    "audio_vae/*",
                ],
            )
        self.text_encoder.load_weights(model_path)
        self.transformer.load_weights(os.path.join(model_path, "transformer"))
        if self.vae is not None:
            self.vae.load_weights(os.path.join(model_path, "vae"))
            if self._vae_fused_vit:
                from vllm_omni_neuron.diffusion.distributed.autoencoders.minimax_h3_vit_block import (
                    fuse_decoder,
                )

                with torch.no_grad():
                    fuse_decoder(self.vae.decoder)
        if self.audio_vae is not None:
            self.audio_vae.load_weights(os.path.join(model_path, "audio_vae"))

    @property
    def processor(self) -> Qwen3VLProcessor:
        """The conditioner's processor, for the keyframes' vision inputs."""
        if self._processor is None:
            model = self.od_config.model
            self._processor = Qwen3VLProcessor.from_pretrained(
                model, subfolder="processor", local_files_only=os.path.isdir(model)
            )
        return self._processor

    def compile_text_encoder(self, *args, **kwargs):
        options = {**kwargs.pop("options", {}), "model_name": "minimax_h3_text_encoder"}
        options["compiler_args"] = TEXT_ENCODER_COMPILER_ARGS
        kwargs.setdefault("fullgraph", True)
        self.text_encoder.compile(*args, options=options, **kwargs)

    def compile_vae(self, *args, **kwargs):
        if self.vae is None:
            return
        options = {**kwargs.pop("options", {}), "model_name": "minimax_h3_vae"}
        options["compiler_args"] = VAE_COMPILER_ARGS
        # Decoder tiles use one fixed spatial shape.
        kwargs.setdefault("fullgraph", True)
        # Compiled lazily, so a t2va request never builds the keyframe encoder.
        self.vae.compile(*args, options=options, compile_encoder=True, **kwargs)

    def compile_audio_vae(self, *args, **kwargs):
        if self.audio_vae is None:
            return
        options = {**kwargs.pop("options", {}), "model_name": "minimax_h3_audio_vae"}
        options["compiler_args"] = AUDIO_VAE_COMPILER_ARGS
        kwargs.setdefault("fullgraph", True)
        # Its graph instances share a Dynamo cache, where a second shape would turn symbolic.
        kwargs.setdefault("dynamic", False)
        self.audio_vae.compile(
            *args, window_lengths=AUDIO_WINDOW_LENGTHS, options=options, **kwargs
        )

    def compile_transformer(self, *args, **kwargs):
        """Compile the DiT at ``-O2``.

        ``-O1`` deadlocks the DiT NEFF between collectives inside a block: POOL parks on a DMA
        semaphore that never fires while PE runs the attention / FFN matmul chain. ``-O2``
        schedules the DMA producer differently, and the graph and its numerics are unchanged.
        """
        options = {**kwargs.pop("options", {}), "model_name": "minimax_h3_transformer"}
        options["compiler_args"] = TRANSFORMER_COMPILER_ARGS
        kwargs.setdefault("fullgraph", True)
        # The packed sequence carries the prompt's real token count, so each new count compiles
        # its own static graph rather than a symbolic-shape one.
        kwargs.setdefault("dynamic", False)
        self.transformer.compile(*args, options=options, **kwargs)

    def compile_denoise_update(self, *args, **kwargs):
        """Compile ``denoise_update``: eager device ops each launch a graph of their own."""
        options = {**kwargs.pop("options", {}), "model_name": "minimax_h3_denoise_update"}
        kwargs.setdefault("fullgraph", True)
        kwargs.setdefault("dynamic", False)
        self._denoise_update = torch.compile(denoise_update, *args, options=options, **kwargs)

    def compile(self, *args, **kwargs):
        """Compile the text encoder, VAEs, DiT and the denoise update for Neuron."""
        self.compile_text_encoder(*args, **kwargs)
        self.compile_vae(*args, **kwargs)
        self.compile_audio_vae(*args, **kwargs)
        self.compile_transformer(*args, **kwargs)
        self.compile_denoise_update(*args, **kwargs)
        return self

    def resolve_geometry(
        self, params, first_keyframe: Image.Image | None = None
    ) -> tuple[int, int, int]:
        """``(height, width, num_frames)`` as the reference's resize and prepare-layout steps
        resolve them: an unset canvas follows the first keyframe's aspect ratio, if there is one.

        A duration outside the released 5-15 s warns rather than raising, so short smokes run.
        """
        if (params.height is None) != (params.width is None):
            raise ValueError("`height` and `width` have to be passed together, or neither of them.")
        multiple = VAE_SPATIAL_COMPRESSION * self.transformer.config.patch_size[2]
        if params.height is None and first_keyframe is not None:
            height, width = resolve_canvas_size(
                *first_keyframe.size,
                multiple,
                self._resize_keyframes.config.canvas_short_edge,
                self._resize_keyframes.config.canvas_max_pixels,
            )
        else:
            height = params.height or DEFAULT_HEIGHT
            width = params.width or DEFAULT_WIDTH
        if height % multiple or width % multiple:
            raise ValueError(
                f"`height` and `width` must be multiples of {multiple}, got {height}x{width}."
            )
        # 1 is the sampling params' image-model default, i.e. unset.
        num_frames = params.num_frames if params.num_frames > 1 else DEFAULT_NUM_FRAMES
        num_frames = align_num_frames(num_frames, VAE_FRAMES_PER_CHUNK, VAE_LATENTS_PER_CHUNK)
        duration = num_frames / MINIMAX_H3_FPS
        if not MIN_DURATION_S <= duration <= MAX_DURATION_S:
            logger.warning(
                "MiniMax-H3 was released for %.0f-%.0f s; generating %d frames (%.2f s) anyway.",
                MIN_DURATION_S,
                MAX_DURATION_S,
                num_frames,
                duration,
            )
        return height, width, num_frames

    def encode_prompt(
        self, prompt: str, keyframes: list[Image.Image] | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The conditioner's ``[1, T, text_dim]`` embedding of the presentation, on the host,
        and the modality tag of each of its rows.

        t2va presents the prompt verbatim, with no special tokens or chat template; fl2va puts a
        ``"<Picture i>: "`` label and a vision block, tagged video, per keyframe before it. The
        presentation is right-padded to the encoder's bucket, and the encoder trims its output
        to the presented tokens.
        """
        token_ids, token_tags, vision = [], [], {}
        if keyframes:
            vision = self.processor.image_processor(images=keyframes, return_tensors="pt")
            merge = self.processor.image_processor.merge_size**2
            for index, grid in enumerate(vision["image_grid_thw"]):
                num_image_tokens = int(grid.prod()) // merge
                label = f"<Picture {index + 1}>: "
                label_ids = self.tokenizer(label, add_special_tokens=False)["input_ids"]
                vision_ids = (
                    [self.tokenizer.convert_tokens_to_ids("<|vision_start|>")]
                    + [self.tokenizer.convert_tokens_to_ids("<|image_pad|>")] * num_image_tokens
                    + [self.tokenizer.convert_tokens_to_ids("<|vision_end|>")]
                )
                token_ids += label_ids + vision_ids
                token_tags += [MINIMAX_H3_TEXT_TAG] * len(label_ids)
                token_tags += [MINIMAX_H3_VIDEO_TAG] * len(vision_ids)
        token_ids += self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        token_tags += [MINIMAX_H3_TEXT_TAG] * (len(token_ids) - len(token_tags))
        text_inputs = self.tokenizer.pad(
            {"input_ids": [token_ids]},
            pad_to_multiple_of=MINIMAX_H3_TEXT_SEQ_BUCKET,
            padding_side="right",
            return_attention_mask=True,
            return_tensors="pt",
        )
        prompt_embeds = self.text_encoder(
            text_inputs["input_ids"],
            text_inputs["attention_mask"],
            vision.get("pixel_values"),
            vision.get("image_grid_thw"),
        ).last_hidden_state.cpu()
        return prompt_embeds, torch.tensor(token_tags, dtype=torch.long)

    def encode_keyframe(self, keyframe: Image.Image, latent_height, latent_width) -> torch.Tensor:
        """``encode_keyframe_condition`` for the fitted keyframe, on every rank. Ranks outside
        the VAE group get the latents from rank 0.
        """
        condition = torch.empty(
            1,
            self.transformer.config.in_channels,
            1,
            latent_height,
            latent_width,
            dtype=torch.float32,
        )
        if self.vae is not None:
            condition = encode_keyframe_condition(
                self.vae, keyframe, self.device, self._resize_keyframes.keyframe_encode_seed
            )
        if self._vae_ranks < dist.get_world_size():
            # A device broadcast is dropped under Lite; the CPU group carries it.
            dist.broadcast(condition, src=0, group=get_world_group().cpu_group)
        return condition

    def block_modulations(self, timestep: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """The blocks' AdaLN projections for ``timestep``: the DiT's own graph (see its
        ``compile``), one all-gather for all of them. With ``adaln_on_host`` they are computed
        on the host and returned there."""
        return self.transformer.block_modulations(timestep)

    def _step_timestep(self, t, audio_t, conditioned: bool) -> torch.Tensor:
        """A step's DiT timesteps on the device: video, audio and, with keyframes, their
        conditioning rows at ``max(t, keyframe_noise_aug)``."""
        timestep = [t, audio_t]
        if conditioned:
            timestep.append(t.clamp(min=self._resize_keyframes.keyframe_noise_aug))
        return torch.stack(timestep).to(self.device)

    def _step_timesteps(self, conditioned: bool) -> list[torch.Tensor]:
        """Every step's DiT timesteps (``_step_timestep``) for the schedulers' current timesteps,
        on the device, all copied before the first step."""
        return [
            self._step_timestep(t, audio_t, conditioned)
            for t, audio_t in zip(self.scheduler.timesteps, self.audio_scheduler.timesteps)
        ]

    def _cached_block_modulations(
        self, conditioned: bool
    ) -> tuple[list[torch.Tensor], list[tuple[torch.Tensor, ...]]]:
        """Every step's DiT timesteps and ``block_modulations`` for the schedulers' current
        timesteps, on the device; ``conditioned`` adds the keyframes' timestep (see
        ``_step_timestep``).

        The AdaLN projections depend on the timestep alone, so a schedule's are computed once
        and reused by every request that shares it: the DiT then runs no AdaLN projection or
        gather per step. One schedule is kept, 0.87 GB per rank at 50 blocks and 49 steps (measured
        at 768p t2va; keyframes' third timestep adds half); a request with other timesteps, or
        that differs in having keyframes, replaces it.

        The tables are computed from the loaded weights. ``load_weights`` reloads the same
        checkpoint and H3 has no LoRA path, so they never go stale today; anything that changes
        the weights in place must reset ``_adaln_cache`` to None.
        """
        key = (
            conditioned,
            tuple(self.scheduler.timesteps.tolist()),
            tuple(self.audio_scheduler.timesteps.tolist()),
        )
        if self._adaln_cache is not None and self._adaln_cache[0] == key:
            return self._adaln_cache[1:]
        # Free the old schedule's tables before computing the new one's.
        self._adaln_cache = None
        timesteps = self._step_timesteps(conditioned)
        tables = []
        for timestep in timesteps:
            modulations = self.block_modulations(timestep)
            # Bounds the Lite runtime's queue of graphs in flight.
            await_device_tensor(modulations[0])
            tables.append(modulations)
        self._adaln_cache = (key, timesteps, tables)
        return timesteps, tables

    def denoise(self, prompt_embeds, layout, video_rows, audio_rows, num_steps):
        """The reference's dual-schedule loop on the host, one compiled DiT forward per step.

        The reference's row plan holds the distinct timesteps of the sequence. Both schedules
        start at ``t = 0``, so that set shrinks at the first step and would compile a second DiT
        graph. One entry per schedule keeps the shape fixed: video, audio and, with keyframes,
        their conditioning rows at ``max(t, keyframe_noise_aug)``. Text rows follow the video
        schedule, as in the reference, and every row's embedding is unchanged. The conditioning
        rows lead the video rows and are never stepped.

        The latents stay on the device, and each step's scheduler update is a graph of its own
        (``denoise_update``). Every step's timesteps and update coefficients go to the device
        before the first step: a host-to-device copy waits for the queued work, so one copy per
        step would hold the host until the previous step ends. The host then queues the steps
        without waiting on them.

        Returns the denoised generated video rows and audio rows, on the host, and the per-step
        seconds: the time between two steps' completions.
        """
        position_ids, token_tags, video_indices, audio_indices, text_indices, num_condition, _ = (
            layout
        )
        self.scheduler.set_timesteps(num_steps)
        self.audio_scheduler.set_timesteps(num_steps)
        # set_timesteps collapses float32 sigma collisions, which can differ between the shifts.
        if len(self.scheduler.timesteps) != len(self.audio_scheduler.timesteps):
            raise ValueError(
                f"{num_steps} steps give {len(self.scheduler.timesteps)} video and "
                f"{len(self.audio_scheduler.timesteps)} audio timesteps"
            )
        # Constant across steps, so copied once. A host-to-device copy cannot also cast, so each
        # tensor is cast on the host first.
        timestep_indices = (token_tags == MINIMAX_H3_AUDIO_TAG).long()
        # The conditioning rows read the third timestep, which the loop appends.
        timestep_indices[video_indices[:num_condition]] = 2
        dit_inputs = {
            "encoder_hidden_states": prompt_embeds.to(self.dtype).to(self.device),
            "timestep_indices": timestep_indices.to(self.device),
            "token_tags": token_tags.to(self.device),
            "position_ids": position_ids.float().to(self.device),
            "video_indices": video_indices.to(self.device),
            "audio_indices": audio_indices.to(self.device),
            "packed_sources": _packed_sources(text_indices, video_indices, audio_indices).to(
                self.device
            ),
        }
        if self.transformer.config.adaln_cache:
            timesteps, cached = self._cached_block_modulations(num_condition > 0)
        else:
            timesteps, cached = self._step_timesteps(num_condition > 0), None
        condition_rows = None
        if num_condition:
            condition_rows = video_rows[:num_condition].to(self.dtype).to(self.device)
        hidden_states = video_rows.to(self.dtype)[None].to(self.device)
        audio_hidden_states = audio_rows[None].to(self.dtype).to(self.device)
        video_rows = video_rows[num_condition:].to(self.device)
        audio_rows = audio_rows.to(self.device)
        coefficients = torch.stack(
            [step_coefficients(self.scheduler), step_coefficients(self.audio_scheduler)], dim=1
        )
        coefficients = [step.to(self.device) for step in coefficients]
        step_seconds = []
        previous = None
        # One device runs within ~1 GB of HBM: one step in flight, from an emptied cache.
        max_in_flight = 1 if self._vae_swap_dit_blocks else 2
        if self._vae_swap_dit_blocks:
            from vllm_omni_neuron.diffusion.models.minimax_h3.host_weights import (
                release_device_cache,
            )

            release_device_cache()
        t0 = time.perf_counter()
        for index, timestep in enumerate(timesteps):
            # Where the loop is, published as upstream's MiniMax-H3 loop does. A cache backend
            # reads it (Spectrum): the loop runs one step fewer than the request asks for, because
            # the scheduler counts the terminal grid point.
            set_forward_context_denoise_step_idx(index)
            set_forward_context_denoise_total_steps(len(timesteps))
            # adaln_on_host computes them on the host; to(device) is a no-op otherwise.
            block_modulations = tuple(
                m.to(self.device)
                for m in (cached[index] if cached is not None else self.block_modulations(timestep))
            )
            noise_pred, audio_noise_pred = self.transformer(
                hidden_states=hidden_states,
                audio_hidden_states=audio_hidden_states,
                timestep=timestep,
                block_modulations=block_modulations,
                return_dict=False,
                **dit_inputs,
            )
            video_rows, audio_rows, hidden_states, audio_hidden_states = self._denoise_update(
                noise_pred,
                audio_noise_pred,
                video_rows,
                audio_rows,
                coefficients[index],
                condition_rows,
                self.dtype,
            )
            if max_in_flight == 1:
                await_device_tensor(video_rows)
                step_seconds.append(time.perf_counter() - t0)
                t0 = time.perf_counter()
            elif previous is not None:
                # At most two steps in flight: bounds the Lite runtime's queue of graphs.
                await_device_tensor(previous)
                step_seconds.append(time.perf_counter() - t0)
                t0 = time.perf_counter()
            previous = video_rows
        set_forward_context_denoise_step_idx(None)
        set_forward_context_denoise_total_steps(None)
        video_rows, audio_rows = video_rows.cpu(), audio_rows.cpu()
        if max_in_flight > 1:
            step_seconds.append(time.perf_counter() - t0)
        return video_rows, audio_rows, step_seconds

    def unpack_video(self, video_rows, num_latent_frames, latent_height, latent_width):
        """The reference's after-denoise unpack: ``(1, C, T, H, W)`` video latents."""
        patch_t, patch_h, patch_w = self.transformer.config.patch_size
        channels = self.transformer.config.in_channels
        rows = video_rows.reshape(
            -1,
            num_latent_frames // patch_t,
            latent_height // patch_h,
            latent_width // patch_w,
            channels,
            patch_t,
            patch_h,
            patch_w,
        ).permute(0, 4, 1, 5, 2, 6, 3, 7)
        return rows.reshape(
            -1, channels, num_latent_frames, latent_height, latent_width
        ).contiguous()

    def decode(self, latents: torch.Tensor) -> torch.Tensor | None:
        """Denormalize the latents and decode them on the VAE ranks, to ``(1, 3, T, H, W)`` on
        rank 0's host, or the VAE's ``frame_fn`` frames.

        The video is ImageNet-normalized; ``decode_frames`` turns it into uint8 frames.
        """
        if self.vae is None:
            return None
        latents_mean = torch.tensor(self.vae.config.latents_mean).view(1, -1, 1, 1, 1)
        latents_std = torch.tensor(self.vae.config.latents_std).view(1, -1, 1, 1, 1)
        z = (latents * latents_std + latents_mean).to(self.vae.dtype).to(self.device)
        return self.vae.decode(z, return_dict=False)[0].cpu()

    def _decode_audio_first(self, latent_shape: tuple[int, ...]) -> bool:
        """Whether this rank decodes its audio windows before the video: it holds no video tile."""
        if self.audio_vae is None:
            return False
        if not isinstance(self.vae, DistributedAutoencoderKLMiniMaxH3):
            return self.vae is None
        return self.vae.distributed_executor.rank not in self.vae.decode_tile_ranks(latent_shape)

    def decode_audio_windows(
        self, audio_rows: torch.Tensor, num_audio_latents: int
    ) -> dict[int, torch.Tensor]:
        """This rank's audio windows, decoded: ``{window index: (2, 1, samples)}`` on its host.

        The rows are channel-major, and the mono audio VAE takes the two channels as two batch
        items. Window ``i`` decodes on audio rank ``i % len(audio ranks)``.
        """
        windows = audio_windows(num_audio_latents)
        owners = [self._audio_ranks[i % len(self._audio_ranks)] for i in range(len(windows))]
        rank = dist.get_rank()
        pieces = {}
        if self.audio_vae is not None:
            latents = audio_rows.reshape(MINIMAX_H3_AUDIO_CHANNELS, num_audio_latents, -1)
            latents = latents.permute(0, 2, 1).float()
            latents_mean = torch.tensor(self.audio_vae.config.latents_mean).view(1, -1, 1)
            latents_std = torch.tensor(self.audio_vae.config.latents_std).view(1, -1, 1)
            latents = latents * latents_std + latents_mean
            for i, window in enumerate(windows):
                if owners[i] == rank:
                    pieces[i] = self.audio_vae.decode_window(latents, window).float()
        return pieces

    def decode_audio(self, audio_rows: torch.Tensor, num_audio_latents: int) -> torch.Tensor | None:
        """The reference's audio unpack, denormalization and decode: the stereo soundtrack as
        ``(1, 2, samples)`` on rank 0's host, ``None`` elsewhere.

        Each window decodes on its owner (``decode_audio_windows``, already when it decoded before
        the video), and its core goes to rank 0 over the CPU group (a device send is dropped
        under Lite).
        """
        pieces, self._audio_pieces = self._audio_pieces, None
        if pieces is None:
            pieces = self.decode_audio_windows(audio_rows, num_audio_latents)
        windows = audio_windows(num_audio_latents)
        owners = [self._audio_ranks[i % len(self._audio_ranks)] for i in range(len(windows))]
        cpu_group = get_world_group().cpu_group
        if not self.is_output_rank:
            for piece in pieces.values():
                dist.send(piece.contiguous(), dst=0, group=cpu_group)
            return None
        for i, (_, core_start, core_end) in enumerate(windows):
            if i not in pieces:
                samples = (core_end - core_start) * self._audio_hop
                pieces[i] = torch.empty((MINIMAX_H3_AUDIO_CHANNELS, 1, samples))
                dist.recv(pieces[i], src=owners[i], group=cpu_group)
        audio = torch.cat([pieces[i] for i in range(len(windows))], dim=-1)
        return audio.permute(1, 0, 2)

    def decode_frames(self, latents: torch.Tensor) -> torch.Tensor | None:
        """``decode``, as the ``(1, T, H, W, 3)`` uint8 frames the engine takes."""
        video = self.decode(latents)
        if video is None or video.dtype == torch.uint8:
            return video
        return _to_uint8_frames(video)

    def _decode_frames_swapped(self, latents):
        """``decode_frames`` around ``_swap_for_decode``; every rank swaps (the DiT is sharded).

        The decoded video is copied to the host inside the swap, and the cache emptied after it,
        so the decode's activations do not stay behind in Lite's caching allocator and fragment
        the HBM the next denoise needs."""
        from vllm_omni_neuron.diffusion.models.minimax_h3.host_weights import (
            release_device_cache,
        )

        with self._swap_for_decode():
            frames = self.decode_frames(latents)
        release_device_cache()
        return frames

    @torch.no_grad()
    def forward(self, req) -> list[DiffusionOutput]:
        """Generate one video and its soundtrack for one request: encode, denoise the packed
        sequence, decode both."""
        t_start = time.perf_counter()
        if req.num_reqs != 1:
            raise NotImplementedError(
                "NeuronMiniMaxH3Pipeline runs one request per batch (max_num_seqs: 1)"
            )
        params = req.sampling_params_list[0]
        raw_prompt = req.prompts[0]
        multi_modal_data = {}
        if isinstance(raw_prompt, str):
            prompt = raw_prompt
        else:
            multi_modal_data = dict(raw_prompt.get("multi_modal_data") or {})
            prompt = raw_prompt.get("prompt")
        # Each keyframe by input name, in packed order, and the end of the video it is anchored to.
        keyframe_inputs, keyframe_anchors = {}, []
        for anchor, key in (("first", "image"), ("last", "last_image")):
            keyframe = multi_modal_data.pop(key, None)
            if keyframe is not None:
                if not isinstance(keyframe, Image.Image):
                    raise ValueError(
                        f"MiniMax-H3 keyframe `{key}` must be a PIL image, got "
                        f"{type(keyframe).__name__}"
                    )
                # The VAE takes three channels.
                keyframe_inputs[key] = keyframe.convert("RGB")
                keyframe_anchors.append(anchor)
        if multi_modal_data:
            raise NotImplementedError(
                "MiniMax-H3 on Neuron supports t2va and fl2va keyframes (`image`, `last_image`) "
                f"only, got {sorted(multi_modal_data)}"
            )
        if not prompt:
            raise ValueError("MiniMax-H3 requires a text prompt")
        if params.num_outputs_per_prompt > 1:
            raise NotImplementedError("MiniMax-H3 on Neuron generates one video per request")

        height, width, num_frames = self.resolve_geometry(
            params, next(iter(keyframe_inputs.values()), None)
        )
        num_steps = params.num_inference_steps or DEFAULT_NUM_STEPS
        num_latent_frames = video_latent_num_frames(
            num_frames, VAE_FRAMES_PER_CHUNK, VAE_LATENTS_PER_CHUNK
        )
        latent_height = height // VAE_SPATIAL_COMPRESSION
        latent_width = width // VAE_SPATIAL_COMPRESSION
        num_audio_latents = audio_latent_num_frames(num_frames)
        patch_size = tuple(self.transformer.config.patch_size)
        keyframes = []
        if keyframe_inputs:
            keyframes = self._resize_keyframes(
                **keyframe_inputs, height=height, width=width, output="keyframes"
            )

        t0 = time.perf_counter()
        prompt_embeds, text_token_tags = self.encode_prompt(prompt, keyframes)
        text_encode_seconds = time.perf_counter() - t0

        t0 = time.perf_counter()
        # With vae_swap_dit_blocks the video VAE is on the host; swap it in once for every keyframe.
        swap = (
            self._swap_for_decode()
            if keyframes and self._vae_swap_dit_blocks
            else contextlib.nullcontext()
        )
        with swap:
            conditions = [
                self.encode_keyframe(keyframe, latent_height, latent_width)
                for keyframe in keyframes
            ]
        vae_encode_seconds = time.perf_counter() - t0

        layout = MiniMaxH3PrepareLayoutStep.build_packed_sequence(
            text_token_tags,
            num_latent_frames,
            latent_height,
            latent_width,
            num_audio_latents,
            patch_size,
            MINIMAX_H3_AUDIO_CHANNELS,
            MINIMAX_H3_AUDIO_TAG,
            MINIMAX_H3_VIDEO_TAG,
            keyframe_anchors=tuple(keyframe_anchors),
        )

        # The reference's draw order on the request's generator: each keyframe's noise
        # augmentation in packed order, then the video noise as a latent tensor, then the audio
        # noise in row layout.
        generator = (req.collate_request_generators(1, None) or [None])[0]
        condition_rows = []
        for condition in conditions:
            noise = randn_tensor(condition.shape, generator=generator, dtype=torch.float32)
            condition_rows.append(
                patchify_video_latents(
                    self.scheduler.scale_noise(
                        condition, self._resize_keyframes.keyframe_noise_aug, noise
                    ),
                    patch_size,
                )
            )
        latents = randn_tensor(
            (
                1,
                self.transformer.config.in_channels,
                num_latent_frames,
                latent_height,
                latent_width,
            ),
            generator=generator,
            dtype=torch.float32,
        )
        audio_rows = randn_tensor(
            (
                num_audio_latents * MINIMAX_H3_AUDIO_CHANNELS,
                self.transformer.config.audio_in_channels,
            ),
            generator=generator,
            dtype=torch.float32,
        )

        video_rows = torch.cat([*condition_rows, patchify_video_latents(latents, patch_size)])

        t0 = time.perf_counter()
        video_rows, audio_rows, step_seconds = self.denoise(
            prompt_embeds, layout, video_rows, audio_rows, num_steps
        )
        denoise_seconds = time.perf_counter() - t0

        t0 = time.perf_counter()
        latent_shape = (
            1,
            self.transformer.config.in_channels,
            num_latent_frames,
            latent_height,
            latent_width,
        )
        if self._decode_audio_first(latent_shape):
            self._audio_pieces = self.decode_audio_windows(audio_rows, num_audio_latents)
        audio_first_seconds = time.perf_counter() - t0

        t0 = time.perf_counter()
        decode = self._decode_frames_swapped if self._vae_swap_dit_blocks else self.decode_frames
        video = decode(
            self.unpack_video(video_rows, num_latent_frames, latent_height, latent_width)
        )
        vae_decode_seconds = time.perf_counter() - t0

        t0 = time.perf_counter()
        audio = self.decode_audio(audio_rows, num_audio_latents)
        audio_decode_seconds = audio_first_seconds + time.perf_counter() - t0
        if self._vae_swap_dit_blocks:
            from vllm_omni_neuron.diffusion.models.minimax_h3.host_weights import (
                release_device_cache,
            )

            # One device: the audio decode's cached activations would leave the next request's
            # denoise short of HBM.
            release_device_cache()

        if not self.is_output_rank:
            return [DiffusionOutput(output=None)]
        e2e_forward_seconds = time.perf_counter() - t_start
        logger.info(
            "MiniMax-H3 %s %dx%dx%d, %d steps: text encode %.2fs, VAE encode %.2fs, denoise "
            "%.2fs, VAE decode %.2fs, audio decode %.2fs, total %.2fs",
            "fl2va " + "+".join(keyframe_anchors) if keyframes else "t2va",
            height,
            width,
            num_frames,
            len(step_seconds),
            text_encode_seconds,
            vae_encode_seconds,
            denoise_seconds,
            vae_decode_seconds,
            audio_decode_seconds,
            e2e_forward_seconds,
        )
        if self._collect_perf:
            metrics = {
                "text_encode_seconds": text_encode_seconds,
                "vae_encode_seconds": vae_encode_seconds,
                "denoise_seconds": denoise_seconds,
                "denoise_step_seconds": step_seconds,
                "vae_decode_seconds": vae_decode_seconds,
                "audio_decode_seconds": audio_decode_seconds,
                "e2e_forward_seconds": e2e_forward_seconds,
                "frames_per_second": num_frames / e2e_forward_seconds,
                "num_frames": num_frames,
                "height": height,
                "width": width,
                "num_steps": len(step_seconds),
            }
            metrics_dir = os.path.join(os.environ["WORKLOAD_OUTPUT_RW"], "metrics")
            os.makedirs(metrics_dir, exist_ok=True)
            with open(os.path.join(metrics_dir, "pipeline_perf_metrics.json"), "w") as f:
                json.dump(metrics, f, indent=2)
        return [DiffusionOutput(output=(video, audio))]
