# SPDX-License-Identifier: Apache-2.0
"""YuE2-3B acoustic stage on Neuron: codec tokens in, 48 kHz stereo audio out.

YuE2 writes a song in three steps: an AR transformer writes an ABC score and then one codec
token per 40 ms frame, a NAR flow-matching pass over the same stack turns those tokens into
acoustic latents, and a VAE decodes the latents. Upstream vLLM-Omni runs all three inside
one AR stage with CUDA graphs. On Neuron the song is two stages:

* stage 0 - the AR stack in vLLM-Neuron (the checkpoint's AR branch is a plain Qwen3
  decoder, so vLLM-Neuron's ``Qwen3ForCausalLM`` serves it unchanged);
* stage 1 - this pipeline: NAR + VAE, compiled for one NeuronCore.

``stage_input.ar2acoustic`` hands stage 0's tokens to stage 1.

The clip length is compiled into the graphs: every request must carry exactly
``model_config.frames`` codec frames (25 per second). The stage config pins stage 0 to
generate that many (``min_tokens == max_tokens``).
"""

from __future__ import annotations

from typing import ClassVar

import torch
import torch.nn as nn
from vllm.logger import init_logger
from vllm_omni.diffusion.data import DiffusionOutput, OmniDiffusionConfig
from vllm_omni.diffusion.distributed.utils import get_local_device
from vllm_omni.diffusion.models.interface import SupportAudioOutput

from vllm_omni_neuron.diffusion.models.yue2.stage_input import (
    CODEC_SIZE,
    KEY_CODEC,
    KEY_PREFIX,
    MUSIC_START,
)
from vllm_omni_neuron.diffusion.models.yue2.yue2_transformer import Yue2NAR
from vllm_omni_neuron.diffusion.models.yue2.yue2_vae import Yue2VaeDecoder

logger = init_logger(__name__)

PIPELINE_REGISTRY = [
    {
        "model_arch": "NeuronYue2AcousticPipeline",
        "class_name": "NeuronYue2AcousticPipeline",
        "post_process_func_name": "get_yue2_post_process_func",
    },
]

SAMPLE_RATE = 48000
DEFAULT_SEED = 831001
DEFAULT_VAE = "m-a-p/YuE2-Vae"


def get_yue2_post_process_func(od_config: OmniDiffusionConfig):
    """Audio [1, 2, samples] as float32, with its sample rate."""

    def post_process_func(audio: torch.Tensor, output_type: str = "np"):
        if output_type in ("pt", "latent"):
            return audio
        return {"audio": audio.cpu().float().numpy(), "audio_sample_rate": SAMPLE_RATE}

    return post_process_func


class NeuronYue2AcousticPipeline(nn.Module, SupportAudioOutput):
    """NAR flow matching + VAE decode for clips of a fixed length, on one NeuronCore.

    ``model_config`` keys (stage YAML):
        frames (int): codec frames per clip, 25 per second. Default 3750 (2.5 minutes).
        ar_bucket (int): padded length of the AR sequence the NAR attends to (text + ABC
            score + frames + 1). Default 8192.
        vae_path (str): the VAE checkpoint. Default ``m-a-p/YuE2-Vae``.
        layers_per_graph (int): transformer layers per compiled graph. Default 7.
        query_tile (int): attention rows per matmul; raise it when the core has memory to
            spare (LNC 2). Used by the ``torch`` attention only. Default 1024.
        attention (str): the NAR's velocity attention. ``torch`` (default) is explicit
            matmul + additive mask + softmax; ``flash`` runs vLLM-Neuron's
            ``flash_attention``, which takes the AR cache as a prefix of runtime length and
            needs no mask (11 ms against 49 ms per velocity attention of a 2.5-minute clip on
            one LNC 1 core, and closer to an fp32 reference: cosine 0.999962 against
            0.99983). It falls back to torch where the kernel cannot run.
        vae_window (int): latent frames per decoder call. Default 160.
    """

    supports_request_batch = False
    audio_sample_rate: ClassVar[int] = SAMPLE_RATE
    # The checkpoint is read by Yue2NAR / Yue2VaeDecoder, not by vllm-omni's loader.
    weights_sources: list = []
    vae = None  # satisfies vllm-omni's vae_use_slicing / tiling checks

    def __init__(self, *, od_config: OmniDiffusionConfig, prefix: str = ""):
        super().__init__()
        self.od_config = od_config
        self.device = get_local_device()
        options = dict(getattr(od_config, "model_config", None) or {})
        self.frames = int(options.get("frames", 3750))
        dtype = getattr(od_config, "dtype", None) or torch.bfloat16
        self.nar = Yue2NAR(
            od_config.model,
            frames=self.frames,
            ar_bucket=int(options.get("ar_bucket", 8192)),
            dtype=dtype,
            layers_per_graph=int(options.get("layers_per_graph", 7)),
            query_tile=int(options.get("query_tile", 1024)),
            attention=str(options.get("attention", "torch")),
        )
        self.vae_decoder = Yue2VaeDecoder(
            options.get("vae_path") or DEFAULT_VAE, window=int(options.get("vae_window", 160))
        )

    def to(self, *args, **kwargs):
        device = kwargs.get("device", args[0] if args else None)
        if isinstance(device, (str, torch.device)):
            self.device = torch.device(device)
            self.nar.to(self.device)
            self.vae_decoder.to(self.device)
        return self

    def compile(self, *args, **kwargs):
        self.nar.compile(**dict(kwargs))
        self.vae_decoder.compile(**dict(kwargs))
        return self

    def load_weights(self, weights: object = None) -> set[str]:
        """No-op: both components load their own checkpoints at construction."""
        return set()

    def _request(self, req) -> tuple[list[int], list[int], int]:
        prompt = req.prompts[0] if req.prompts else {}
        prompt = prompt if isinstance(prompt, dict) else {}
        params = getattr(req, "sampling_params", None)
        if params is None:
            params = req.sampling_params_list[0]
        extra = {**(getattr(params, "extra_args", None) or {}), **(prompt.get("extra") or {})}
        seed = prompt.get("seed")
        if seed is None:
            seed = getattr(params, "seed", None)
        if KEY_CODEC not in extra:
            # Warm-up or a request without an AR stage in front: any clip of the right
            # length compiles and warms the graphs.
            generator = torch.Generator().manual_seed(0)
            codec = torch.randint(0, CODEC_SIZE, (self.frames,), generator=generator).tolist()
            return [MUSIC_START], codec, 0
        return extra[KEY_PREFIX], extra[KEY_CODEC], DEFAULT_SEED if seed is None else int(seed)

    @torch.no_grad()
    def forward(self, req) -> DiffusionOutput:
        prefix, codec, seed = self._request(req)
        if len(codec) != self.frames:
            return DiffusionOutput(
                error=f"this YuE2 deployment is compiled for {self.frames} codec frames, got {len(codec)}",
                error_status_code=400,
            )
        latents = self.nar.synthesize(prefix, codec, seed)
        audio = self.vae_decoder.decode(latents)
        if not torch.isfinite(audio).all():
            raise FloatingPointError("the VAE produced non-finite audio")
        return DiffusionOutput(output=audio[None])
