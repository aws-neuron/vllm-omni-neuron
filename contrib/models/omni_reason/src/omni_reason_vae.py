# SPDX-License-Identifier: Apache-2.0
"""Neuron video VAE for Omni-Reason-1: the plugin's LTX-2 piecewise encoder / decoder on its own weights.

Omni-Reason-1's VAE is the LTX-2.3 video VAE architecture (``vae/config.json`` ``architecture``)
stored as a diffusers component (``encoder.*`` / ``decoder.*`` keys). The plugin's Neuron VAE
(``ltx2_video_vae`` + ``ltx2_neuron_vae``) reads an LTX-format single file (``vae.encoder.*``,
``vae.decoder.*``, ``vae.per_channel_statistics.*`` and the ``config`` metadata). ``ltx_format_vae``
writes that file once from the Omni-Reason component (a key rename, same tensors).

Decode matches the reference ``VideoVAE.decode``: temporal tiles of 48 frames with 24 overlap
(``tiling.TemporalTilingConfig``) -- at the shipped 25/49/97 frames the latent has 4/7/13 frames;
one tile holds 6 latent frames (48 pixel frames), so 25 and 49 frames decode as one piece and
97 frames as overlapping tiles. Here every tile is decoded on Neuron by the plugin's
``PiecewiseDecoder`` and blended with the reference's own trapezoid weights on the host
(the reference ``tiled_decode`` with ``forward`` swapped).

Encode: the plugin's ``PiecewiseEncoder`` on the whole clip (no spatial windows at 256x448:
8x14 latent), on rank 0's core.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from pathlib import Path

import torch

logger = logging.getLogger(__name__)


def ltx_format_vae(component_dir: str | Path, cache_dir: str | Path) -> str:
    """``vae/`` (diffusers component) -> LTX-format safetensors for the plugin loader (cached)."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    component_dir = Path(component_dir)
    cfg = json.loads((component_dir / "config.json").read_text())
    weights = component_dir / "diffusion_pytorch_model.safetensors"
    tag = hashlib.sha256(f"{weights.stat().st_size}:{weights.stat().st_mtime_ns}".encode()).hexdigest()[:16]
    out = Path(cache_dir) / f"omni_reason_vae_ltx_{tag}.safetensors"
    if out.exists():
        return str(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sd = {}
    with safe_open(str(weights), framework="pt") as f:
        for k in f.keys():
            t = f.get_tensor(k)
            if k.startswith(("encoder.per_channel_statistics.", "decoder.per_channel_statistics.")):
                sd["vae." + k.split(".", 1)[1]] = t           # one shared copy under vae.
            elif k.startswith(("encoder.", "decoder.")):
                sd["vae." + k] = t
            else:
                raise ValueError(f"unexpected VAE key {k}")
    tmp = out.with_suffix(".tmp")
    save_file(sd, str(tmp), metadata={"config": json.dumps({"vae": cfg["architecture"]})})
    os.replace(tmp, out)
    logger.info("[OmniReason] wrote LTX-format VAE (%d tensors) to %s", len(sd), out)
    return str(out)


def _release_cached_blocks() -> None:
    """Return the Lite caching allocator's free blocks to the runtime.

    The VAE stages allocate large, shape-specific activations on rank 0's core (which also holds
    a DiT shard and a Gemma shard). Freed blocks stay cached per size, so alternating 25/49/97-frame
    requests grow the core until an allocation fails (measured 15.8 -> 23.3 GB of 24 GB). The VAE
    runs once per request, so releasing after it costs nothing measurable."""
    try:
        from libtorch_neuronx_lite._compiler import empty_cache

        empty_cache()
    except Exception:  # noqa: BLE001 - best effort
        pass


class NeuronVAE:
    """Encoder / decoder pair on one NeuronCore (rank 0's), compiled per input shape on first use."""

    def __init__(self, component_dir: str | Path, cache_dir: str | Path, device: torch.device,
                 dtype: torch.dtype = torch.bfloat16):
        # The temporal tiles of the shipped lengths have 4-7 latent frames (4 shapes), and the
        # encoder sees 3 clip lengths + 1-frame images. The plugin sizes the dynamo cache for one
        # shape per piece; above the limit a piece runs eager, which fails on Neuron. Allow 8.
        import torch._dynamo as dynamo

        dynamo.config.cache_size_limit = max(dynamo.config.cache_size_limit, 8 * 64)
        dynamo.config.accumulated_cache_size_limit = max(dynamo.config.accumulated_cache_size_limit, 16 * 64)
        self.path = ltx_format_vae(component_dir, cache_dir)
        self.device, self.dtype = device, dtype
        self._dec = self._enc = None

    def _decoder(self):
        if self._dec is None:
            from vllm_neuron.envs import get_compile_backend_name

            from vllm_omni_neuron.diffusion.models.ltx2.ltx2_neuron_vae import PiecewiseDecoder
            from vllm_omni_neuron.diffusion.models.ltx2.ltx2_video_vae import LTX2VideoDecoder

            dec = LTX2VideoDecoder.from_safetensors(self.path, dtype=self.dtype, device="cpu")
            self._dec = PiecewiseDecoder(dec.to(self.device), get_compile_backend_name())
        return self._dec

    def _encoder(self):
        if self._enc is None:
            from vllm_neuron.envs import get_compile_backend_name

            from vllm_omni_neuron.diffusion.models.ltx2.ltx2_neuron_vae import _HEAD_DTYPE, PiecewiseEncoder
            from vllm_omni_neuron.diffusion.models.ltx2.ltx2_video_vae import LTX2VideoEncoder

            enc = LTX2VideoEncoder.from_safetensors(self.path, dtype=self.dtype, device="cpu")
            enc.conv_in.to(_HEAD_DTYPE)            # as the plugin's image encoder (host cast)
            run = PiecewiseEncoder(enc.to(self.device), get_compile_backend_name())
            run.head = self._banded_head(enc, get_compile_backend_name())
            run.blocks = self._banded_downsamples(enc, run.blocks, get_compile_backend_name())
            self._enc = run
        return self._enc

    #: Pixel frames per head band. The encoder head (patchify + a 3x3x3 conv, fp32) on a whole
    #: 97-frame 256x448 clip overflows the state buffer (NCC_IBIR229); 25 and 49 frames compile.
    HEAD_BAND = 25

    def _banded_head(self, enc, backend):
        """The head as compiled frame bands with a 2-frame causal halo (exact: one 3-tap causal
        time conv, so each output frame reads itself and the 2 frames before)."""
        from vllm_omni_neuron.diffusion.models.ltx2.ltx2_neuron_vae import VAE_COMPILER_ARGS
        from vllm_omni_neuron.diffusion.models.ltx2.ltx2_video_vae import patchify

        head_dtype = enc.conv_in.weight.dtype

        def head(s):
            return enc.conv_in(patchify(s, patch_size_hw=enc.patch_size, patch_size_t=1).to(head_dtype),
                               causal=True).to(s.dtype).contiguous()

        compiled = torch.compile(head, backend=backend, options={"model_name": "omni_reason_vae_enc_head",
                                                                 "compiler_args": VAE_COMPILER_ARGS})
        band, halo = self.HEAD_BAND, 2

        dev = self.device

        def run(x):
            # x is the host clip (bands are sliced on the host: Lite takes contiguous tensors only)
            f = x.shape[2]
            if f <= band:
                return compiled(x.contiguous().to(dev))
            outs = []
            for lo in range(0, f, band):
                hi = min(f, lo + band)
                a = max(0, lo - halo)
                y = compiled(x[:, :, a:hi].contiguous().to(dev)).cpu()
                outs.append(y[:, :, lo - a:])
            return torch.cat(outs, dim=2).contiguous().to(dev)

        return run

    #: Input frames per band of a time-downsampling block (stride 2 in time). At 97 frames the
    #: compress_all block at 512 channels (49 frames, 32x56) overflows the state buffer.
    DOWN_BAND = 25

    def _banded_downsamples(self, enc, blocks, backend):
        """Replace time-downsampling SpaceToDepthDownsample pieces by frame-band runs (exact).

        The block prepends one copy of frame 0 (causal pad) and then pairs frames (p1=2); its
        3-tap causal conv reads 2 earlier frames. A band starting at input frame ``a`` (odd, so
        pairs align with the padded sequence) is run on [a-3, hi) without the frame-0 pad: the 3
        leading frames (1 to complete the first pair, 2 for the conv) are dropped from the output
        as 2 output frames... computed below on the host to keep slicing exact."""
        from vllm_omni_neuron.diffusion.models.ltx2.ltx2_neuron_vae import VAE_COMPILER_ARGS
        from vllm_omni_neuron.diffusion.models.ltx2.ltx2_video_vae import SpaceToDepthDownsample

        pieces = []
        for b in enc.down_blocks:
            rb = getattr(b, "res_blocks", None)
            pieces += [b] if rb is None else list(rb)
        assert len(pieces) == len(blocks)
        out = []
        dev = self.device
        for mod, piece in zip(pieces, blocks):
            if not (isinstance(mod, SpaceToDepthDownsample) and mod.stride[0] == 2):
                out.append(piece)
                continue

            def body(s, m=mod):
                # s already has its leading frames (pad or real history): run the block without its
                # own frame-0 pad, then return.
                p1, p2, p3 = m.stride
                B, C, D, H, W = s.shape
                x_in = s.reshape(B, C, D // p1, p1, H // p2, p2, W // p3, p3).permute(0, 1, 3, 5, 7, 2, 4, 6)
                x_in = x_in.reshape(B, -1, m.group_size, D // p1, H // p2, W // p3).mean(dim=2)
                x = m.conv(s, causal=True)
                B2, C2, D2, H2, W2 = x.shape
                x = x.reshape(B2, C2, D2 // p1, p1, H2 // p2, p2, W2 // p3, p3).permute(0, 1, 3, 5, 7, 2, 4, 6)
                x = x.reshape(B2, C2 * p1 * p2 * p3, D2 // p1, H2 // p2, W2 // p3)
                return (x + x_in).contiguous()

            compiled = torch.compile(body, backend=backend, options={
                "model_name": "omni_reason_vae_enc_down_t", "compiler_args": VAE_COMPILER_ARGS})
            band = self.DOWN_BAND

            def run(x, c=compiled, full=piece, band=band):
                f = x.shape[2]
                if f <= band:
                    return full(x)
                xh = x.cpu()
                padded = torch.cat([xh[:, :, :1], xh], dim=2)          # the block's causal pad
                n = padded.shape[2]                                      # even
                step = band + (band % 2)                                 # even band of padded frames
                outs = []
                for lo in range(0, n, step):
                    hi = min(n, lo + step)
                    a = max(0, lo - 2)                                   # 2 frames of conv history
                    # the conv's own causal pad repeats frame a; history frames replace it for a>0
                    y = c(padded[:, :, a:hi].contiguous().to(dev)).cpu()
                    outs.append(y[:, :, (lo - a) // 2:])
                return torch.cat(outs, dim=2).contiguous().to(dev)

            out.append(run)
        return out

    @torch.no_grad()
    def encode(self, video: torch.Tensor) -> torch.Tensor:
        """(B,3,F,H,W) [-1,1] host -> (B,128,F',H',W') normalized latent, fp32 host (== VideoVAE.encode)."""
        # The plugin's encoder takes the model dtype (its head conv runs fp32 internally and
        # returns the input dtype), as NeuronImageEncoder does.
        x = video.to(self.dtype).contiguous()               # host; the head uploads its bands
        out = self._encoder()(x).cpu().float()
        _release_cached_blocks()
        return out

    def _decode_tile(self, lat: torch.Tensor, *_args, **_kw) -> torch.Tensor:
        # The tiler passes a strided time slice; Lite takes only contiguous host tensors.
        out = self._decoder()(lat.to(self.dtype).contiguous().to(self.device))
        return out.cpu().contiguous()

    @torch.no_grad()
    def decode(self, host_vae, latent: torch.Tensor) -> torch.Tensor:
        """(B,128,F',H',W') -> (B,3,F,H,W) fp32 host, with the reference temporal tiling.

        ``host_vae`` is the reference ``OmniReasonVAE`` (its decoder supplies the tile plan and the
        blend; only the per-tile ``forward`` runs here)."""
        from omni_reason._vendor.ltx.model.video_vae.tiling import TemporalTilingConfig, TilingConfig
        from omni_reason._vendor.reason.model.vae.video_vae import _TILE_FRAMES, _TILE_OVERLAP

        dec = host_vae.decoder
        cfg = TilingConfig(temporal_config=TemporalTilingConfig(tile_size_in_frames=_TILE_FRAMES,
                                                                tile_overlap_in_frames=_TILE_OVERLAP))
        orig = dec.forward
        dec.forward = self._decode_tile
        t0 = time.perf_counter()
        try:
            chunks = [c.cpu() for c in dec.tiled_decode(latent.to(torch.bfloat16).contiguous(), tiling_config=cfg)]
        finally:
            dec.forward = orig
        _release_cached_blocks()
        logger.info("[OmniReason] Neuron VAE decode %s: %.2fs", tuple(latent.shape), time.perf_counter() - t0)
        return torch.cat(chunks, dim=2).float()
