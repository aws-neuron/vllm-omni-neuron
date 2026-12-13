# SPDX-License-Identifier: Apache-2.0
"""YuE2's VAE decoder on a NeuronCore: 64-dim latents at 25 frames/s to 48 kHz stereo.

The decoder is upstream's ``YuE2VAE`` (``vllm_omni.model_executor.models.yue2``), an
Oobleck convolutional decoder, in FP32. It is compiled once for a fixed window of latent
frames and a clip is decoded window by window, each window's core stitched as upstream's
``decode_tiled`` does. Weight norm is folded into the weights first, so the graph holds
constants instead of recomputing ``g * v / |v|`` on every call.
"""

from __future__ import annotations

import torch


class Yue2VaeDecoder:
    """Fixed-window decoder. Build on the host, then `to(device)` and `compile(...)`."""

    def __init__(self, vae_path: str, *, window: int = 160, halo: int = 16):
        from torch.nn.utils import parametrize
        from vllm_omni.model_executor.models.yue2.yue2 import YuE2VAE

        vae = YuE2VAE.from_pretrained(vae_path, decoder_only=True, device="cpu")
        self.ratio = int(vae.config.downsampling_ratio)
        self.natural_length = vae.natural_output_length
        if halo < vae.required_halo(window - 2 * halo):
            raise ValueError("halo is smaller than the decoder's receptive field needs")
        decoder = vae.decoder.float().eval()
        for module in decoder.modules():
            if parametrize.is_parametrized(module, "weight"):
                parametrize.remove_parametrizations(module, "weight", leave_parametrized=True)
            elif hasattr(module, "weight_g"):
                torch.nn.utils.remove_weight_norm(module)
        self.decoder = decoder
        self.window, self.halo, self.core = window, halo, window - 2 * halo
        self.device = torch.device("cpu")

    def to(self, device):
        self.device = torch.device(device)
        self.decoder = self.decoder.to(self.device)
        return self

    def compile(self, **kwargs):
        options = {**(kwargs.pop("options", None) or {}), "model_name": "yue2_vae_decoder"}
        self.decoder = torch.compile(
            self.decoder, fullgraph=True, dynamic=False, options=options, **kwargs
        )
        return self

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """[frames, 64] latents -> [2, samples] FP32 audio in [-1, 1] on the host."""
        z = latents.float().T.unsqueeze(0).contiguous()
        frames = z.shape[-1]
        if frames < self.window:
            raise ValueError(f"need at least {self.window} frames for the compiled window")
        total = self.natural_length(frames)
        audio = torch.empty((1, 2, total), dtype=torch.float32)
        for start in range(0, frames, self.core):
            end = min(frames, start + self.core)
            # Slide the window so that it never runs past the clip: a window touching an
            # edge then sees the decoder's own zero padding there, exactly as a full decode.
            left = min(max(0, start - self.halo), frames - self.window)
            tile = self.decoder(z[..., left : left + self.window].to(self.device)).cpu()
            out_start, out_end = start * self.ratio, min(end * self.ratio, total)
            crop_start = (start - left) * self.ratio
            audio[..., out_start:out_end] = tile[..., crop_start : crop_start + out_end - out_start]
        return audio[0].clamp(-1, 1)
