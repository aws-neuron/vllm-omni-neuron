# SPDX-License-Identifier: Apache-2.0
"""The DreamZero observation encoder on Neuron: the encoder of the checkpoint's Wan2.1 VAE, run
as the plugin's streaming ``NeuronAutoencoderKLWan``.

    window start: frame [1, 3, 1, H, W] + num_frames - 1 zero frames -> latents [1, 16, T, h, w]
        -> ys [1, 20, T, h, w]: 4 mask channels (1 on the first latent frame), then the latents
    every request: its newest frame joins the session's stream, whose first frame encodes alone
        and whose later frames encode 4 at a time -> the stream's last latents [1, 16, F, h, w]

The encoder is one graph in two shapes, 1 frame and 4 frames. A session's stream outlives the
attention window: its causal convolution caches stay on the device, the frames that wait for a
chunk of 4 and the latent frames a request reads stay on the host.

Tensor parallelism: none. Every rank holds the whole encoder and computes the same latents.

Precision: the plugin class's. The convolutions are in the weight dtype and the mean square of
the RMS norms is float32. The host normalises the posterior mean in float32 and returns it in the
dtype of the frames it was given (bfloat16 after vLLM-Omni's video preprocessing). vLLM-Omni
takes the norms and the normalisation in the weight dtype.
"""

import collections

import torch
from torch import nn
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm_omni.diffusion.models.dreamzero.pipeline_dreamzero import DreamZeroPipeline

from vllm_omni_neuron.diffusion.distributed.autoencoders.autoencoder_kl_wan import (
    NeuronAutoencoderKLWan,
)
from vllm_omni_neuron.diffusion.distributed.autoencoders.wan_streaming import (
    WanStreamingEncodeState,
)

from .checkpoint import VAE, DreamZeroCheckpoint, assign

#: neuronx-cc flags of the encoder graph (the Wan image-to-video pipeline's VAE set).
COMPILER_ARGS: tuple[str, ...] = (
    "--model-type=unet-inference",
    "--auto-cast=none",
    "--internal-max-instruction-limit=15000000",
    "-O1",
    "--hbm-scratchpad-page-size=2048",
)
MASK_CHANNELS = 4
#: Pixel frames per latent frame after a stream's first, and pixels per latent pixel.
TEMPORAL, SPATIAL = 4, 8


class ObservationStream:
    """One session's encoder stream, which the pipeline keeps between the session's requests and
    resets with the session; an attention-window restart leaves it as it is.

    ``encoder`` holds the causal convolution caches on the device (603 MiB in bfloat16 at
    352x640), ``pending`` the frames ``[1, 3, 1, H, W]`` that wait for a chunk of 4, and
    ``latents`` the newest latent frames ``[1, 16, 1, h, w]`` (float32, host), at most
    ``num_frame_per_block`` of them.
    """

    def __init__(self, session_id: str, num_frame_per_block: int):
        self.encoder = WanStreamingEncodeState(session_id)
        self.pending: list[torch.Tensor] = []
        self.latents: collections.deque[torch.Tensor] = collections.deque(
            maxlen=num_frame_per_block
        )

    def reset(self) -> None:
        """Back to a session that has encoded no frame."""
        self.encoder.release()
        self.pending.clear()
        self.latents.clear()


class WanObservationEncoder(nn.Module):
    """Stitched camera frames to the DiT's image conditioning and clean latents.

    Frames are ``height x width`` in [-1, 1]; a window is conditioned on ``num_frames`` frames
    and a request reads ``num_frame_per_block`` latent frames. ``dtype`` is the weight dtype.
    """

    def __init__(
        self,
        height: int,
        width: int,
        num_frames: int,
        num_frame_per_block: int,
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.num_frame_per_block = num_frame_per_block
        with set_default_torch_dtype(dtype):
            vae = NeuronAutoencoderKLWan()
        # The pipeline never decodes.
        vae.decoder = vae.post_quant_conv = None
        self.vae = vae.eval()
        self.register_buffer(
            "zeros", torch.zeros(1, 3, num_frames - 1, height, width, dtype=dtype), persistent=False
        )
        mask = torch.zeros(
            1,
            MASK_CHANNELS,
            1 + (num_frames - 1) // TEMPORAL,
            height // SPATIAL,
            width // SPATIAL,
            dtype=torch.float32,
        )
        mask[:, :, 0] = 1.0
        self._mask = mask  # host
        mean = torch.tensor(vae.config.latents_mean, dtype=torch.float32)
        std = torch.tensor(vae.config.latents_std, dtype=torch.float32)
        self._mean = mean.view(1, -1, 1, 1, 1)  # host
        self._inv_std = (1.0 / std).view(1, -1, 1, 1, 1)  # host

    def load_weights(self, checkpoint: DreamZeroCheckpoint) -> None:
        """Load the encoder and its ``quant_conv``, the same on every rank; vLLM-Omni's key map
        takes the checkpoint's original Wan names to the plugin class's."""
        state = {}
        for name in checkpoint.names(VAE):
            key = DreamZeroPipeline._remap_vae_key(name)
            if key.startswith(("encoder.", "quant_conv.")):
                state[key] = checkpoint.tensor(name)
        assign(self.vae, state)

    def compile(self, *args, **kwargs) -> None:
        """Wrap the encoder in lazy ``torch.compile``; the NEFF of each of its two shapes builds
        on first use."""
        options = {
            **(kwargs.pop("options", None) or {}),
            "model_name": "dreamzero_vae",
            "compiler_args": list(COMPILER_ARGS),
        }
        kwargs.setdefault("fullgraph", True)
        self.vae.compile(*args, compile_encoder=True, dynamic=False, options=options, **kwargs)

    def new_stream(self, session_id: str) -> ObservationStream:
        """The stream of a session that has encoded no frame."""
        return ObservationStream(session_id, self.num_frame_per_block)

    def _encode(self, frames: torch.Tensor, state: WanStreamingEncodeState) -> torch.Tensor:
        """The next frames ``[1, 3, T, H, W]`` of ``state``'s stream, on the device in the weight
        dtype -> their normalised latents ``[1, 16, T', h, w]`` (float32, host)."""
        moments = self.vae.encode_chunk(frames, state)
        # To the host before the cast; the posterior mean is the first half of the channels.
        mean = moments.chunk(2, dim=1)[0].cpu().to(torch.float32)
        return (mean - self._mean) * self._inv_std

    def _append(self, stream: ObservationStream, frame: torch.Tensor) -> None:
        """Add ``frame`` ``[1, 3, 1, H, W]`` (weight dtype, host) to the session's stream. The
        session's first frame encodes at once, later frames when 4 of them wait."""
        stream.pending.append(frame)
        if not stream.encoder.started or len(stream.pending) == TEMPORAL:
            frames = torch.cat(stream.pending, dim=2).to(self.vae.device)
            stream.pending.clear()
            stream.latents.append(self._encode(frames, stream.encoder))

    def start_window(
        self, stream: ObservationStream, frame: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The first request of a session or of an attention window.

        frame: ``[1, 3, 1, H, W]`` (host), the request's newest frame -> ys ``[1, 20, T, h, w]``
        and the frame's latent ``[1, 16, 1, h, w]`` (host, in the dtype of ``frame``). ys encodes
        the frame followed by zero frames as a clip of its own; the frame also joins the session's
        stream.
        """
        pixels = frame.to(self.vae.dtype)
        clip = self.vae.new_encode_state(stream.encoder.session_id)
        latents = [self._encode(pixels.to(self.vae.device), clip), self._encode(self.zeros, clip)]
        # The clip is over: its caches leave the device before the stream encodes.
        clip.release()
        self._append(stream, pixels)
        ys = torch.cat([self._mask, torch.cat(latents, dim=2)], dim=1).to(frame.dtype)
        return ys, ys[:, MASK_CHANNELS:, :1]

    def observe(self, stream: ObservationStream, video: torch.Tensor) -> torch.Tensor:
        """A later request of an attention window.

        video: ``[1, 3, T, H, W]`` (host), the request's frames, of which the newest joins the
        session's stream -> the stream's last ``num_frame_per_block`` latent frames
        ``[1, 16, F, h, w]`` (host, in the dtype of ``video``). While the stream has fewer, its
        newest latent frame fills the front.
        """
        self._append(stream, video[:, :, -1:].to(self.vae.dtype))
        latents = list(stream.latents)
        pad = [latents[-1]] * (self.num_frame_per_block - len(latents))
        return torch.cat(pad + latents, dim=2).to(video.dtype)
