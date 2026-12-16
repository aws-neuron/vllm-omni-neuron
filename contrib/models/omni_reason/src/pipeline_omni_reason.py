# SPDX-License-Identifier: Apache-2.0
"""Omni-Reason-1 video-to-video pipeline on Neuron (vLLM-Omni diffusion stage).

Request (``Omni.generate`` or ``/v1/videos``)::

    prompt                                   the task instruction
    multi_modal_data["video"]                source video(s): a path / frame list, or a list of them
    multi_modal_data["image"]                optional reference image(s)
    multi_modal_data["reference_video"]      optional reference video(s)  (Omni-Reason extension)
    sampling: height/width (bucket), num_frames (8n+1), num_inference_steps, guidance_scale, seed
    extra_args: source_frames / reference_frames / source_start / reference_start (Omni-Reason windows)

Stages (defaults; ``model_config`` switches each to the reference host placement):
  * text: Gemma-3 on Neuron, TP over the stage's ranks (``omni_reason_text``), then the frozen LTX
    text connector on the host (cached per instruction); ``text_device: host`` runs Gemma on rank 0's host;
  * VAE: encode of the source / reference videos on the last rank's NeuronCore and decode of the answer
    on rank 0's (``omni_reason_vae``); still images encode on the host; ``video_vae: host`` moves both;
  * packing: the reference packer (``omni_reason._vendor.reason.data.packing.build_example``),
    shipped length buckets 1008 / 2704 / 3696 -- padding is attended, so the bucket is part of
    the trained computation and must not change;
  * DiT: TP over the stage's ranks (``OmniReasonTransformer3DModel``), compiled per shape with
    the Neuron backend; masked self-attention through ``attention_cte`` key bounds;
  * sampling: the reference flow-match schedule, CFG in velocity space (sequential, or across two
    TP replicas with ``cfg_parallel_size: 2``), fp32 Euler state on the device, condition tokens
    restored every step, noise drawn on the host from the request seed.

The Omni-Reason reference package (https://github.com/hokindeng/omni-reason, Apache-2.0; ``model/``)
must be importable as ``omni_reason``; this module reuses its packer, scheduler, VAE, connectors and
media loader unchanged (imported, not copied). The DiT in ``omni_reason_transformer`` re-implements
the architecture of its ``model/omni_reason/_vendor/reason/model/`` on vLLM-Omni layers.
"""

from __future__ import annotations

import logging
import os
import time
from collections import OrderedDict
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn
from vllm_omni.diffusion.data import DiffusionOutput
from vllm_omni.diffusion.distributed.utils import get_local_device

from vllm_omni_neuron.diffusion.device import await_device_tensor

from .omni_reason_attention import Q_TILE, install_omni_reason_attention, kernel_bounds, row_bounds_from_mask
from .omni_reason_transformer import OmniReasonTransformer3DModel, rope_tables

logger = logging.getLogger(__name__)


DEFAULT_HEIGHT, DEFAULT_WIDTH, DEFAULT_FRAMES = 256, 448, 25
DEFAULT_STEPS, DEFAULT_CFG, DEFAULT_SEED = 50, 1.5, 42
FPS = 24.0

TRANSFORMER_COMPILER_ARGS = [
    "--model-type=transformer",
    "--auto-cast=none",
    "-O1",
    "--hbm-scratchpad-page-size=2048",
]


def get_omni_reason_post_process_func(od_config):
    def post_process(output, output_type: str = "np"):
        # (B, 3, F, H, W) in [-1, 1] -> (B, F, H, W, 3) float in [0, 1] (the video serving contract)
        if output is None or isinstance(output, dict):
            return output
        video = ((output.float().clamp(-1, 1) + 1) / 2).permute(0, 2, 3, 4, 1).contiguous()
        return video.numpy() if output_type == "np" else video
    return post_process


def _as_list(x, images=False):
    """A single input or a list of inputs -> list.

    Under ``video``, a list of PIL frames is one decoded video. Under ``image``, a list holds
    separate reference images."""
    if x is None:
        return []
    if isinstance(x, (list, tuple)):
        if x and hasattr(x[0], "convert") and not images:   # list of PIL frames = one video
            return [list(x)]
        return list(x)
    return [x]


class NeuronOmniReasonPipeline(nn.Module):
    """Omni-Reason-1 on Neuron: host text/VAE, TP DiT, reference sampler."""

    weights_sources: list = []   # load_weights reads the component checkpoint itself
    dummy_run_num_frames = 0

    def __init__(self, *, od_config, prefix: str = ""):
        super().__init__()
        import json

        from omni_reason.components import OmniReasonScheduler  # noqa: F401  (import check)

        self.od_config = od_config
        self.device = get_local_device()
        self.dtype = getattr(od_config, "dtype", torch.bfloat16)
        self.model_path = od_config.model
        mc = dict(od_config.model_config or {})
        self.random_weights = bool(mc.pop("random_weights", False))
        self.text_mode = mc.pop("text_encoder", "host")       # host | synthetic (tests, no Gemma)
        self.vae_mode = mc.pop("vae", "host")      # host | none (latent in, latent out) | encode_only (latent out)
        # "reuse" (exact reference sampling) | "fast" (opt-in prefix reuse for the unconditioned
        # pass; a request can override with extra_params {"optimization": ...}).
        self.optimization = mc.pop("optimization", "reuse")
        # Video VAE placement: "neuron" (rank 0's core, the plugin's LTX-2 piecewise VAE) or "host".
        self.video_vae = mc.pop("video_vae", os.environ.get("OMNI_REASON_VIDEO_VAE", "neuron"))
        self._nvae = None
        # Gemma placement: "neuron" (TP over the DiT ranks) or "host" (rank 0's CPU, the reference).
        self.text_device = mc.pop("text_device", os.environ.get("OMNI_REASON_TEXT_DEVICE", "neuron"))
        self._ngemma = None
        # Startup warm-up: a list of [frames, n_ref_video, n_ref_image] request shapes (or "default"
        # = the three shipped buckets) compiled at load so the first request does not compile.
        self.warmup = mc.pop("warmup", os.environ.get("OMNI_REASON_WARMUP", ""))
        # DiT FeedForward: "torch" (vLLM parallel linears + GELU) | "nki" (the plugin's hf_ffn kernel) | "nki_fp8"
        self.ffn = mc.pop("ffn", os.environ.get("OMNI_REASON_FFN", "torch"))
        cfg = OmniReasonTransformer3DModel.load_config(os.path.join(self.model_path, "transformer"))
        cfg.update({k: v for k, v in mc.items() if k in ("layers",)})
        self.transformer = OmniReasonTransformer3DModel(**cfg)
        index = Path(self.model_path) / "model_index.json"
        self.index = json.loads(index.read_text()) if index.is_file() else {}
        self.is_output_rank = (not dist.is_initialized()) or dist.get_rank() == 0
        self._encoder = self._vae = self._connectors = None
        self._compiled = None
        self._compiled_gather = None
        from collections import OrderedDict

        self._text_cache = OrderedDict()   # instruction -> (embeds, mask); the reference keeps 4

    # ------------------------------------------------------------------ placement / weights
    def to(self, *args, **kwargs):
        self.transformer.to(*args, **kwargs)
        return self

    def load_weights(self, weights=None):
        from safetensors import safe_open

        from omni_reason.weights import transformer_weights

        if self.random_weights:
            g = torch.Generator().manual_seed(1234)
            loaded = set()
            with torch.no_grad():
                for name, p in self.transformer.named_parameters():
                    t = torch.randn(p.shape, generator=g) * 0.02 if p.dim() >= 2 else 0.02 * torch.randn(p.shape, generator=g)
                    p.copy_(t.to(p.dtype))
                    loaded.add(f"transformer.{name}")
            return loaded
        path = transformer_weights(self.model_path)
        files = [path]
        if path.name.endswith(".index.json"):
            import json
            files = sorted({path.parent / f for f in json.loads(path.read_text())["weight_map"].values()})

        def it():
            for f in files:
                with safe_open(str(f), framework="pt", device="cpu") as h:
                    for k in h.keys():
                        yield k, h.get_tensor(k).to(self.dtype)

        names = self.transformer.load_weights(it())
        return {f"transformer.{n}" for n in names}

    # ------------------------------------------------------------------ compile
    def compile_transformer(self, *args, **kwargs):
        install_omni_reason_attention(self.transformer)
        if self.ffn in ("nki", "nki_fp8"):
            self.transformer.install_fused_ffn(fp8=self.ffn == "nki_fp8")
        options = {**kwargs.pop("options", {}), "model_name": "omni_reason_transformer"}
        options["compiler_args"] = TRANSFORMER_COMPILER_ARGS
        kwargs.setdefault("fullgraph", True)
        kwargs.setdefault("dynamic", False)
        # The whole DiT forward is one graph per (length bucket, cond/uncond): under Lite every
        # eager device op is a graph of its own and dtype-changing copies are restricted, so the
        # top level (patchify, AdaLN, output head) must be compiled too, as MiniMax-H3 does.
        self.transformer.compile(*args, options=options, **kwargs)

    def compile(self, *args, **kwargs):
        self.compile_transformer(*args, **kwargs)
        if self.warmup:
            self.run_warmup()
        return self

    WARMUP_DEFAULT = ((25, 0, 0), (25, 0, 1), (97, 0, 0))     # buckets 1008 / 2704 / 3696

    @torch.inference_mode()       # the serving forward runs under inference_mode: same dynamo guards
    def run_warmup(self):
        """Compile every graph of the configured request shapes before serving.

        Runs the real request path (all ranks, collectives): host clip loading is replaced by
        synthetic clips of the real shape, so the Neuron VAE encode (on the last rank), Neuron Gemma,
        packing, the DiT graphs (and the prefix-reuse graphs when optimization="fast"), the update
        graph and the Neuron VAE decode (rank 0) all compile; 2 sampling steps."""
        import json as _json

        shapes = self.WARMUP_DEFAULT if self.warmup in ("default", "1", True, "true") else [
            tuple(x) for x in (_json.loads(self.warmup) if isinstance(self.warmup, str) else self.warmup)]
        t_all = time.perf_counter()
        h, w = DEFAULT_HEIGHT, DEFAULT_WIDTH
        for frames, n_vid, n_img in shapes:
            t0 = time.perf_counter()
            src = [{"omni_reason_warmup_clip": (frames, h, w)}]
            refs = [{"omni_reason_warmup_clip": (frames, h, w)} for _ in range(n_vid)]
            refs += [{"omni_reason_warmup_clip": (1, h, w)} for _ in range(n_img)]
            batch, shape = self._build_batch_rank0("warm-up", src, refs, h, w, frames, {})
            for opt in ("reuse", "fast") if self.optimization == "fast" else ("reuse",):
                x, _ = self.denoise(batch, 2, DEFAULT_CFG, 0, opt)
            if self.vae_mode != "none" and self.video_vae == "neuron" and self.is_output_rank:
                from omni_reason._vendor.reason.inference.pipeline import target_latent

                self._neuron_vae().decode(self._host_vae(), target_latent(x, batch.segment_boundaries, *shape))
            logger.info("[OmniReason] warm-up %s (tokens %d): %.1fs", (frames, n_vid, n_img), batch.tokens.shape[1],
                        time.perf_counter() - t0)
        self._text_cache.pop("warm-up", None)
        self.__dict__.get("_text_seen", {}).pop("warm-up", None)
        logger.info("[OmniReason] warm-up done: %.1fs", time.perf_counter() - t_all)

    # ------------------------------------------------------------------ host stages
    def _host_text(self, prompt: str, gemma_out=None):
        if self.text_mode == "synthetic":
            import hashlib  # not hash(): str hashes are salted per process, and every TP rank must agree

            g = torch.Generator().manual_seed(int(hashlib.sha256(prompt.encode()).hexdigest()[:8], 16))
            return torch.randn(1024, self.transformer.caption_dim, generator=g), torch.ones(1024)
        if self._encoder is None:
            from transformers import Gemma3TextConfig, Gemma3TextModel, GemmaTokenizerFast

            from omni_reason._vendor.reason.data.encode import GemmaTextEncoder, patch_gemma_mask_value
            from omni_reason.components import OmniReasonConnectors

            patch_gemma_mask_value()
            root = Path(self.model_path)
            if self.text_device == "neuron":
                text = None                                      # Gemma runs on Neuron (_neuron_text)
            else:
                cfg = Gemma3TextConfig.from_pretrained(str(root / "text_encoder"), local_files_only=True)
                text = Gemma3TextModel.from_pretrained(str(root / "text_encoder"), config=cfg,
                                                       torch_dtype=torch.bfloat16,
                                                       local_files_only=True).eval().requires_grad_(False)
            tok = GemmaTokenizerFast.from_pretrained(str(root / "tokenizer"), local_files_only=True)
            self._connectors = OmniReasonConnectors.from_pretrained(str(root / "connectors"), torch_dtype=torch.bfloat16,
                                                                    local_files_only=True).eval().requires_grad_(False)
            enc = GemmaTextEncoder.__new__(GemmaTextEncoder)
            enc.model, enc.tokenizer, enc.connector = text, tok, self._connectors
            enc.device, enc.pad_id = torch.device("cpu"), tok.pad_token_id or 0
            self._encoder = enc
        hit = self._text_cache.pop(prompt, None)
        if hit is None and gemma_out is not None:
            # Neuron Gemma hidden states (all ranks computed them) -> the reference feature extractor
            ids_mask = gemma_out
            with torch.inference_mode():
                feats, mask = self._connectors.extract(ids_mask[1].hidden_states, ids_mask[0], padding_side="left")
            hit = (feats[0].to(torch.bfloat16).float(), mask[0].float())
        if hit is None:
            with torch.inference_mode():
                e = self._encoder.encode(prompt)
            hit = (e["video_prompt_embeds"].float(), e["prompt_attention_mask"].float())   # (L, D), (L,)
        self._text_cache[prompt] = hit
        while len(self._text_cache) > int(os.environ.get("OMNI_REASON_TEXT_CACHE", "4")):
            self._text_cache.popitem(last=False)
        return hit

    def _host_vae(self):
        if self._vae is None:
            from omni_reason.components import OmniReasonVAE

            self._vae = OmniReasonVAE.from_pretrained(str(Path(self.model_path) / "vae"), torch_dtype=torch.bfloat16,
                                                      local_files_only=True).eval().requires_grad_(False)
        return self._vae

    def _neuron_vae(self):
        if self._nvae is None:
            from .omni_reason_vae import NeuronVAE

            cache = os.environ.get("OMNI_REASON_CACHE", os.path.expanduser("~/.cache/omni_reason"))
            self._nvae = NeuronVAE(Path(self.model_path) / "vae", cache, self.device, torch.bfloat16)
        return self._nvae

    def _vae_for_encode(self):
        """An object with ``encode(video)`` for the reference ``encode_media`` (called on rank 0).

        With the Neuron VAE and >1 rank, the encode runs on the LAST rank's core (rank 0's core also
        holds the decoder's activations): rank 0 queues the clips here and ``_encode_on_last_rank``
        encodes them collectively. A placeholder latent is returned now and replaced afterwards."""
        if self.video_vae == "neuron" and self.is_output_rank:
            return self._DeferredEncoder(self) if dist.is_initialized() and dist.get_world_size() > 1 \
                else self._SingleRankEncoder(self)
        return self._host_vae()

    class _SingleRankEncoder:
        def __init__(self, pipe):
            self.pipe = pipe

        def encode(self, video):
            vae = self.pipe._host_vae() if video.shape[2] == 1 else self.pipe._neuron_vae()
            return vae.encode(video)

    class _DeferredEncoder:
        def __init__(self, pipe):
            self.pipe = pipe

        def encode(self, video):
            order = self.pipe.__dict__.setdefault("_enc_order", [])
            if video.shape[2] == 1:
                # A still image: the host VAE encodes one frame in ~0.1 s (the Neuron piecewise encoder
                # takes ~2.6 s at one frame: its 512-ch residual graphs are sized for clips) and is the
                # reference path.
                lat = self.pipe._host_vae().encode(video)
                order.append(("host", lat))
                return lat
            order.append(("neuron", None))
            q = self.pipe.__dict__.setdefault("_enc_queue", [])
            q.append(video.detach().cpu().contiguous())
            b, _, f, h, w = video.shape
            ph = torch.zeros(b, 128, (f - 1) // 8 + 1, h // 32, w // 32)
            ph._omni_reason_slot = len(q) - 1
            self.pipe.__dict__.setdefault("_enc_placeholders", []).append(ph)
            return ph

    def _encode_on_last_rank(self, group):
        """Collective: rank 0's queued clips -> Neuron encoder on the last rank -> latents on rank 0."""
        # Clips travel as bf16 tensors point-to-point (rank 0 -> last rank), latents back; only the
        # shapes go through the pickled object broadcast (a 97-frame fp32 clip is 133 MB pickled).
        world = dist.get_world_size()
        last, rank = world - 1, dist.get_rank()
        q = self.__dict__.pop("_enc_queue", []) if rank == 0 else []
        shapes = [[tuple(c.shape) for c in q]] if rank == 0 else [None]
        dist.broadcast_object_list(shapes, src=0, group=group)
        shapes = shapes[0]
        lats = []
        for i, shp in enumerate(shapes):
            if rank == 0:
                dist.send(q[i].to(torch.bfloat16).contiguous(), dst=last, group=group)
            if rank == last:
                clip = torch.empty(shp, dtype=torch.bfloat16)
                dist.recv(clip, src=0, group=group)
                lat = self._neuron_vae().encode(clip).contiguous()
                dist.send(lat, dst=0, group=group)
            if rank == 0:
                b, _, f, h, w = shp
                lat = torch.empty(b, 128, (f - 1) // 8 + 1, h // 32, w // 32)
                dist.recv(lat, src=last, group=group)
                lats.append(lat)
        return lats

    def _encode_media(self, items, frames, start, height, width):
        from omni_reason._vendor.reason.data.encode import encode_media

        out = []
        for item in items:
            if isinstance(item, dict) and "omni_reason_latent" in item:
                item = torch.as_tensor(item["omni_reason_latent"])
            if hasattr(item, "shape") and len(item.shape) == 4 and item.shape[0] == 128:
                out.append(torch.as_tensor(item).float())     # pre-encoded latent (C, F, h, w)
                continue
            if isinstance(item, dict) and "omni_reason_warmup_clip" in item:
                f_, h_, w_ = item["omni_reason_warmup_clip"]
                with torch.inference_mode():
                    out.append(self._vae_for_encode().encode(torch.zeros(1, 3, f_, h_, w_)).squeeze(0))
                continue
            if self.vae_mode == "none":
                raise ValueError(f"vae=none needs pre-encoded latents, got {type(item).__name__}")
            if isinstance(item, list) and getattr(item, "source_path", None) is None:
                # A /v1/videos `input_reference` video arrives as decoded frames (the first
                # `num_frames`, native rate, no file). The reference loader resamples the original file
                # to 24 fps; re-timing decoded frames cannot match it for non-24 fps sources. Upload
                # videos with `input_references` (passed as files) for the reference result.
                logger.warning("[OmniReason] video input arrived as %d decoded frames, not a file: the 24 fps "
                               "resampling of the reference loader is not applied. Send videos with "
                               "input_references to keep the original file.", len(item))
            path = getattr(item, "source_path", None)
            if path:
                item = path                                    # decoded upload: use the original file
            elif isinstance(item, list) or hasattr(item, "convert"):
                item = self._frames_to_file(item)              # frame list / PIL image -> temp file
            with torch.inference_mode():
                out.append(encode_media(self._vae_for_encode(), item, frames, [(height, width)], fps=FPS, start=start))
        return out

    @staticmethod
    def _frames_to_file(item):
        """PIL image or frame list -> a temp .png / .mp4 the reference loader reads (lossless png;
        frames as a 24 fps H.264 clip)."""
        import tempfile

        import numpy as np

        if hasattr(item, "convert"):
            path = tempfile.NamedTemporaryFile(suffix=".png", delete=False).name
            item.convert("RGB").save(path)
            return path
        import av

        path = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name
        frames = [np.asarray(f.convert("RGB")) for f in item]
        with av.open(path, "w") as c:
            st = c.add_stream("libx264", rate=int(FPS))
            st.height, st.width, st.pix_fmt = frames[0].shape[0], frames[0].shape[1], "yuv444p"
            st.options = {"crf": "0"}
            for fr in frames:
                for pk in st.encode(av.VideoFrame.from_ndarray(fr, format="rgb24")):
                    c.mux(pk)
            for pk in st.encode():
                c.mux(pk)
        return path

    # ------------------------------------------------------------------ request -> packed batch
    def build_batch(self, prompt, sources, references, height, width, frames, windows, gemma_out=None):
        from omni_reason._vendor.reason.data.packing import AlignmentType, Condition, RoleType, build_example, collate
        from omni_reason.media_plan import media_plan

        plan = media_plan(frames, **windows)
        t0 = time.perf_counter()
        conds = []
        for lat in self._encode_media(references, plan["reference"]["num_frames"], plan["reference"]["start"], height, width):
            conds.append(Condition(lat, role=RoleType.REF, alignment=AlignmentType.UNALIGNED))
        for lat in self._encode_media(sources, plan["source"]["num_frames"], plan["source"]["start"], height, width):
            conds.append(Condition(lat, role=RoleType.SOURCE, alignment=AlignmentType.ALIGNED))
        t1 = time.perf_counter()
        text, text_mask = self._host_text(prompt, gemma_out)
        logger.info("[OmniReason] host: media encode %.2fs, text encode %.2fs", t1 - t0, time.perf_counter() - t1)
        shape = ((frames - 1) // 8 + 1, height // 32, width // 32)
        ix = self.index
        ex = build_example(torch.zeros(128, *shape), conds, text=text, text_mask=text_mask, fps=FPS,
                           null_ref=tuple(ix.get("null_ref", (8, 14))), pad_to=ix.get("pad_to") or None,
                           pad_to_buckets=ix.get("pad_to_buckets", [1008, 2704, 3696]),
                           ref_offset_sec=ix.get("ref_offset_sec", 2.0), offset_step=ix.get("offset_step", 1.0))
        batch = collate([ex])
        if self.text_mode != "synthetic":
            t_r = time.perf_counter()
            key = (prompt, tuple(batch.context.shape))
            hit = self._refine_cache.get(key) if hasattr(self, "_refine_cache") else None
            if hit is None:
                # The frozen connector (8-layer 1-D transformer on the 1024-token padded text) depends only on the
                # instruction: cache its output with the instruction (same LRU size as the text cache).
                ctx, cm = self._connectors.refine(batch.context, batch.context_mask)
                cache = self.__dict__.setdefault("_refine_cache", OrderedDict())
                cache[key] = (ctx, cm)
                while len(cache) > int(os.environ.get("OMNI_REASON_TEXT_CACHE", "4")):
                    cache.popitem(last=False)
            else:
                self._refine_cache.move_to_end(key)
                ctx, cm = hit
            batch.context, batch.context_mask = ctx, cm
            logger.info("[OmniReason] text connector %s: %.2fs", "cached" if hit is not None else "run",
                        time.perf_counter() - t_r)
        else:
            batch.context_mask = None
        return batch, shape

    def _neuron_text(self, prompt):
        """Neuron Gemma on every TP rank (collective): (mask, output) in the reference tokenizer
        contract, or None (host text, synthetic text, or a cached instruction)."""
        if self.text_mode == "synthetic" or self.text_device != "neuron":
            return None
        # Every rank keeps the same LRU of instructions (all ranks see the same request order), so
        # every rank takes the same skip/run decision for the collective encoder; rank 0's
        # _text_cache holds the matching contexts.
        seen = self.__dict__.setdefault("_text_seen", OrderedDict())
        if prompt in seen:
            seen.move_to_end(prompt)
            return None
        seen[prompt] = True
        while len(seen) > int(os.environ.get("OMNI_REASON_TEXT_CACHE", "4")):
            seen.popitem(last=False)
        from transformers import GemmaTokenizerFast

        from omni_reason._vendor.reason.data.packing import GEMMA_PAD_LEN

        from .omni_reason_text import NeuronGemma

        if self._ngemma is None:
            root = Path(self.model_path)
            self._ngemma = (NeuronGemma(str(root / "text_encoder"), self.device),
                            GemmaTokenizerFast.from_pretrained(str(root / "tokenizer"), local_files_only=True))
        gemma, tok = self._ngemma
        tok.padding_side = "left"
        enc = tok(prompt.strip(), padding="max_length", max_length=GEMMA_PAD_LEN, truncation=True, return_tensors="pt")
        return enc.attention_mask, gemma.hidden_states(enc.input_ids, enc.attention_mask)

    def _build_batch_rank0(self, prompt, sources, references, height, width, frames, windows):
        """Rank 0 runs Gemma + the VAE encoder and packs; the other ranks receive the batch.

        Gemma-3-12B and the VAE in every TP rank would need ~4x their host memory. The packed batch
        is small (latent tokens, positions, mask, text context), so it travels over the CPU group.
        """
        t_g = time.perf_counter()
        gemma_out = self._neuron_text(prompt)
        t_g = time.perf_counter() - t_g
        if not dist.is_initialized() or dist.get_world_size() == 1:
            return self.build_batch(prompt, sources, references, height, width, frames, windows, gemma_out)
        from vllm_omni.diffusion.distributed.parallel_state import get_world_group

        group = get_world_group().cpu_group
        payload = [None]
        deferred = self.video_vae == "neuron"
        if dist.get_rank() == 0:
            threads = torch.get_num_threads()
            # 4 threads, as the reference conditioning process: the bf16 CPU text encoder's reduction
            # order (hence its exact output) depends on the thread count.
            torch.set_num_threads(int(os.environ.get("OMNI_REASON_HOST_THREADS", "4")))
            try:
                if deferred:
                    # Pass 1: load + resize the clips (queued for the last rank), encode text.
                    self._defer_pack = (prompt, sources, references, height, width, frames, windows, gemma_out)
                    self.build_batch(prompt, sources, references, height, width, frames, windows, gemma_out)
                    self.__dict__.pop("_enc_placeholders", None)
                else:
                    payload[0] = self.build_batch(prompt, sources, references, height, width, frames, windows, gemma_out)
            finally:
                torch.set_num_threads(threads)
        if deferred:
            t_enc = time.perf_counter()
            lats = self._encode_on_last_rank(group)
            if dist.get_rank() == 0:
                logger.info("[OmniReason] last-rank encode (transfer + encode): %.2fs", time.perf_counter() - t_enc)
            if dist.get_rank() == 0:
                # Pass 2: pack with the real latents (pre-encoded latents bypass the VAE).
                p_, s_, r_, h_, w_, f_, win_, g_ = self._defer_pack
                # media order of pass 1 (references, then sources): host-encoded latents kept, Neuron ones from the last rank
                it = iter(lats)
                order = iter(self.__dict__.pop("_enc_order", []))

                def next_latent():
                    kind, lat = next(order)
                    return (lat if kind == "host" else next(it))[0]

                wrap = lambda items: [{"omni_reason_latent": next_latent()} if not self._is_latent(x) else x for x in items]
                refs, srcs = wrap(r_), wrap(s_)
                payload[0] = self.build_batch(p_, srcs, refs, h_, w_, f_, win_, g_)
        t_b = time.perf_counter()
        dist.broadcast_object_list(payload, src=0, group=group)
        if dist.get_rank() == 0:
            logger.info("[OmniReason] prepare stages: neuron text %.2fs, batch broadcast %.2fs", t_g, time.perf_counter() - t_b)
        return payload[0]

    @staticmethod
    def _is_latent(item):
        if isinstance(item, dict) and "omni_reason_latent" in item:
            return True
        return hasattr(item, "shape") and len(item.shape) == 4 and item.shape[0] == 128

    # ------------------------------------------------------------------ sampling
    def _prepare_static(self, batch):
        """Per-request host-side tensors -> device: RoPE, structural embedding, mask + kernel bounds, context."""
        dev, dt = self.device, self.dtype
        tf = self.transformer
        cos, sin = rope_tables(batch.positions, tf.heads, tf.head_dim, torch.float32)
        rope = (cos.to(dt).to(dev), sin.to(dt).to(dev))
        struct = tuple(t.to(dev) for t in (batch.roles, batch.role_position_ids, batch.alignments,
                                           batch.modality_ids))
        mask = batch.attention_mask                       # (B,1,T,T) bool, host
        lo, hi = row_bounds_from_mask(mask[:, 0])
        T = mask.shape[-1]
        s_pad = -(-T // Q_TILE) * Q_TILE
        heads_local = tf.blocks[0].attn1.heads
        bmin, bmax = kernel_bounds(lo, hi, heads_local, s_pad)
        self_mask = {"mask": mask.to(dev), "kv_bounds": (bmin.to(dev), bmax.to(dev))}
        context = context_mask = None
        if batch.context is not None:
            context = batch.context.to(dt).to(dev)
            if batch.context_mask is not None:
                context_mask = batch.context_mask.to(dt).to(dev)
        return rope, struct, self_mask, (context, context_mask)

    def denoise(self, batch, steps, cfg_scale, seed, optimization="reuse"):
        """Reference sampler: fp32 Euler state, CFG in velocity space, conditions restored each step.

        The state stays on the device; the CFG combine + Euler step + condition restore is one
        compiled graph (``_update``), so a step is two DiT launches and one small update launch
        with no host round trip. Noise is drawn on the host from the request seed (every TP rank
        draws the same tensor).
        """
        from omni_reason._vendor.reason.model.diffusion import FlowMatchScheduler
        from omni_reason.components import OmniReasonScheduler

        sched_dir = Path(self.model_path) / "scheduler"
        scheduler = (OmniReasonScheduler.from_pretrained(str(sched_dir), local_files_only=True)
                     if sched_dir.is_dir() else FlowMatchScheduler())
        dev, dt = self.device, self.dtype
        rope, struct, self_mask, context = self._prepare_static(batch)
        dm = batch.denoise_mask.float()                                  # (B,T) host
        g = torch.Generator().manual_seed(int(seed))
        # Reference numerics (``inference.pipeline.generate`` + ``sample``): the packed tokens and the
        # noise are bf16 on the device, so the initial state and the restored conditions are the
        # bf16 values widened to fp32.
        noise = torch.randn(batch.tokens.shape, generator=g, dtype=torch.float32).to(dt)
        tokens = batch.tokens.to(dt)
        x_host = torch.where(dm.unsqueeze(-1).bool(), noise, tokens).float()
        cond_host = x_host
        sig = scheduler.sigmas(steps, int(dm[0].sum().item()), "cpu")
        x = x_host.to(dev)                                               # fp32 state on device
        cond = cond_host.to(dev)
        keep = dm.unsqueeze(-1).to(dev)                                  # 1 = target, 0 = condition
        dm_dev = dm.to(dev)
        use_cfg = context[0] is not None and cfg_scale != 1.0
        update = self._get_update()
        tf = self.transformer
        sig_dev = [sig[i:i + 1].clone().to(dev) for i in range(steps + 1)]   # uploaded once
        fast = None
        if optimization == "fast" and use_cfg:
            fast = self._prefix_plan(batch, rope, struct)
        cfg_par = self._cfg_parallel_size()
        if cfg_par == 2 and use_cfg:
            if fast is not None:
                raise ValueError("optimization=fast is single-replica only; use reuse with cfg_parallel_size=2")
            return self._denoise_cfg_parallel(x, dm_dev, sig_dev, steps, rope, struct, self_mask, context, cond,
                                              keep, cfg_scale, update)
        step_s, previous, t0 = [], None, time.perf_counter()
        kv = None
        for i in range(steps):
            xin, ts = self._prep(x, dm_dev, sig_dev[i])
            with torch.inference_mode():
                v_c = tf(xin, ts, rope, struct, self_mask, *context)
                if not use_cfg:
                    v_u = v_c
                elif fast is None:
                    v_u = tf(xin, ts, rope, struct, self_mask, None, None)
                elif kv is None:
                    # step 0: full-length unconditioned pass that records every block's prefix K/V
                    v_u, k_pre, v_pre = fast["capture"](xin, ts, rope, struct, self_mask, fast["P"])
                    kv = (k_pre, v_pre)
                else:
                    xt, tt = fast["slice"](xin, ts)
                    v_u = fast["pad"](fast["cached"](xt, tt, fast["rope_t"], fast["struct_t"], *kv))
            x = update(x, v_c, v_u, cond, keep, sig_dev[i], sig_dev[i + 1], cfg_scale if use_cfg else 1.0)
            # The Lite runtime queue holds 8 executions. The default step is 4 graphs (prep, cond,
            # uncond, update), so two steps may be in flight; the prefix-reuse step is 6 graphs
            # (prep, cond, slice, cached, pad, update), so wait on every step there.
            if fast is not None:
                await_device_tensor(x)
                step_s.append(time.perf_counter() - t0)
                t0 = time.perf_counter()
                continue
            if previous is not None:
                await_device_tensor(previous)
                step_s.append(time.perf_counter() - t0)
                t0 = time.perf_counter()
            previous = x
        x = x.cpu()
        step_s.append(time.perf_counter() - t0)
        return x, step_s

    @staticmethod
    def _cfg_parallel_size():
        try:
            from vllm_omni.diffusion.distributed.parallel_state import get_classifier_free_guidance_world_size

            return get_classifier_free_guidance_world_size()
        except Exception:  # noqa: BLE001 - groups not initialized (tests)
            return 1

    def _denoise_cfg_parallel(self, x, dm_dev, sig_dev, steps, rope, struct, self_mask, context, cond, keep,
                              cfg_scale, update):
        """CFG on two TP replicas: CFG rank 0 runs the conditioned pass, rank 1 the unconditioned
        pass; one compiled all-gather over the CFG group brings both velocities to every rank,
        which then applies the same (bit-identical) update. One DiT launch per step per rank."""
        from vllm_omni.diffusion.distributed.parallel_state import get_cfg_group, get_classifier_free_guidance_rank

        tf = self.transformer
        branch = get_classifier_free_guidance_rank()
        if self._compiled_gather is None:
            from vllm_neuron.envs import get_compile_backend_name

            def gather(v):
                g = get_cfg_group().all_gather(v, separate_tensors=True)
                return g[0], g[1]

            self._compiled_gather = torch.compile(gather, backend=get_compile_backend_name(), fullgraph=True,
                                                  dynamic=False, options={"model_name": "omni_reason_cfg_gather"})
        step_s, t0 = [], time.perf_counter()
        for i in range(steps):
            xin, ts = self._prep(x, dm_dev, sig_dev[i])
            with torch.inference_mode():
                v = tf(xin, ts, rope, struct, self_mask, *(context if branch == 0 else (None, None)))
                v_c, v_u = self._compiled_gather(v)
            x = update(x, v_c, v_u, cond, keep, sig_dev[i], sig_dev[i + 1], cfg_scale)
            await_device_tensor(x)
            step_s.append(time.perf_counter() - t0)
            t0 = time.perf_counter()
        return x.cpu(), step_s

    def _prefix_plan(self, batch, rope, struct):
        """Prefix reuse (``optimization="fast"``): the unconditioned pass keeps the clean condition
        prefix's per-block K/V from step 0 and afterwards runs only the target rows.

        Valid because condition rows never attend target keys and carry timestep 0, and the
        unconditioned pass has no text: their K/V are the same at every step. Target rows attend
        every key, so the cached pass needs no mask (two-part attention). Not bit-identical to the
        default path (different GEMM shapes); opt-in.
        """
        from vllm_neuron.envs import get_compile_backend_name

        dm = batch.denoise_mask[0].cpu()
        tgt = dm.nonzero().flatten()
        P, T = int(tgt[0]), dm.shape[0]
        if P == 0 or not torch.equal(tgt, torch.arange(P, T)):
            raise ValueError("prefix reuse needs a clean prefix followed by a contiguous target")
        rows = batch.attention_mask[0, 0]
        if rows[:P, P:].any() or not rows[P:].all():
            raise ValueError("prefix reuse needs condition rows isolated from the target and target rows attending all keys")
        key = (P, T)
        cache = self.__dict__.setdefault("_prefix_graphs", {})
        if key not in cache:
            backend = get_compile_backend_name()
            opts = lambda n: {"model_name": f"omni_reason_{n}", "compiler_args": TRANSFORMER_COMPILER_ARGS}
            tf = self.transformer
            cache[key] = dict(
                capture=torch.compile(tf.forward_uncond_capture, backend=backend, fullgraph=True, dynamic=False,
                                      options=opts("uncond_capture")),
                cached=torch.compile(tf.forward_uncond_cached, backend=backend, fullgraph=True, dynamic=False,
                                     options=opts("uncond_cached")),
                slice=torch.compile(lambda x, t, p=P: (x[:, p:].contiguous(), t[:, p:].contiguous()), backend=backend,
                                    fullgraph=True, dynamic=False, options=opts("prefix_slice")),
                pad=torch.compile(lambda v, p=P: torch.nn.functional.pad(v, (0, 0, p, 0)), backend=backend,
                                  fullgraph=True, dynamic=False, options=opts("prefix_pad")),
            )
        g = dict(cache[key])
        g["P"] = P
        # target-row slices of the per-request constants, prepared on the host and uploaded once
        tf = self.transformer
        cos, sin = rope_tables(batch.positions, tf.heads, tf.head_dim, torch.float32)
        g["rope_t"] = tuple(t[:, :, P:].contiguous().to(self.dtype).to(self.device) for t in (cos, sin))
        g["struct_t"] = tuple(t[:, P:].contiguous().to(self.device) for t in
                              (batch.roles, batch.role_position_ids, batch.alignments, batch.modality_ids))
        return g

    @staticmethod
    def _update_fn(x, v_c, v_u, cond, keep, s_i, s_n, cfg: float):
        # CFG combine in the model dtype, then the fp32 Euler step (reference ``Denoiser`` + ``euler_step``).
        v = (v_u + cfg * (v_c - v_u)).float()
        x = x + v * (s_n - s_i)
        return keep * x + (1 - keep) * cond

    @staticmethod
    def _prep_fn(x, dm, s_i, dtype=torch.bfloat16):
        return x.to(dtype), (dm * s_i).to(dtype)

    def _get_update(self):
        if self._compiled is None:
            from vllm_neuron.envs import get_compile_backend_name

            backend = get_compile_backend_name()
            if "neuron" in backend or "lite" in backend:
                self._compiled = (
                    torch.compile(self._update_fn, backend=backend, fullgraph=True, dynamic=False,
                                  options={"model_name": "omni_reason_update"}),
                    torch.compile(self._prep_fn, backend=backend, fullgraph=True, dynamic=False,
                                  options={"model_name": "omni_reason_prep"}),
                )
            else:
                self._compiled = (self._update_fn, self._prep_fn)
        return self._compiled[0]

    def _prep(self, x, dm, s_i):
        self._get_update()
        return self._compiled[1](x, dm, s_i, self.dtype)

    # ------------------------------------------------------------------ forward
    def parity(self, batch, sigma=0.7):
        """One conditioned + one unconditioned forward vs the reference fp32 CPU VideoDiT (rank 0).

        Test hook (``extra_args={"omni_reason_parity": true}``): needs the checkpoint on disk
        (``random_weights`` is not usable here because the reference loads the same file).
        """
        import numpy as np

        rope, struct, self_mask, context = self._prepare_static(batch)
        dm = batch.denoise_mask.float()
        g = torch.Generator().manual_seed(3)
        x = torch.where(dm.unsqueeze(-1).bool(), torch.randn(batch.tokens.shape, generator=g), batch.tokens.float())
        xin = x.to(self.dtype).to(self.device)
        ts = (dm * sigma).to(self.dtype).to(self.device)
        times = {}
        with torch.inference_mode():
            for name, ctx in (("cond", context), ("uncond", (None, None))):
                self.transformer(xin, ts, rope, struct, self_mask, *ctx).cpu()
                t0 = time.perf_counter()
                y = self.transformer(xin, ts, rope, struct, self_mask, *ctx).cpu().float()
                times[name] = (time.perf_counter() - t0, y)
        if not self.is_output_rank:
            return None
        from omni_reason.components import OmniReasonTransformer
        from omni_reason.weights import safe_open, transformer_weights

        ref = OmniReasonTransformer.from_config(OmniReasonTransformer.load_config(
            str(Path(self.model_path) / "transformer"))).float().eval()
        with safe_open(transformer_weights(self.model_path)) as f:
            ref.load_state_dict({k: f.get_tensor(k).float() for k in f.keys()}, strict=True)
        torch.set_num_threads(min(32, os.cpu_count() or 1))
        st = dict(roles=batch.roles, role_position_ids=batch.role_position_ids, alignments=batch.alignments,
                  modality_ids=batch.modality_ids)
        cmp = lambda y, yr: dict(cos=torch.nn.functional.cosine_similarity(y.flatten(), yr.flatten(), dim=0).item(),
                                 rel_l2=((y - yr).norm() / yr.norm()).item())
        out = {}
        ref_bf = None
        if os.environ.get("OMNI_REASON_PARITY_BF16_FLOOR", "1") == "1":
            ref_bf = OmniReasonTransformer.from_config(OmniReasonTransformer.load_config(
                str(Path(self.model_path) / "transformer"))).to(torch.bfloat16).eval()
            ref_bf.load_state_dict({k: v.to(torch.bfloat16) for k, v in ref.state_dict().items()}, strict=True)
        with torch.inference_mode():
            for name, ctx in (("cond", batch.context), ("uncond", None)):
                kw = dict(mask=batch.attention_mask, context=None if ctx is None else ctx.float(),
                          context_mask=None if ctx is None else batch.context_mask, **st)
                yr = ref(x, dm * sigma, batch.positions, **kw)
                y = times[name][1]
                out[name] = dict(device_vs_fp32=cmp(y, yr), finite=bool(torch.isfinite(y).all()),
                                 device_forward_s=times[name][0])
                if ref_bf is not None:
                    kwb = dict(kw, context=None if ctx is None else ctx.to(torch.bfloat16))
                    yb = ref_bf(x.to(torch.bfloat16), (dm * sigma).to(torch.bfloat16), batch.positions, **kwb).float()
                    out[name]["cpu_bf16_vs_fp32"] = cmp(yb, yr)
        return out

    def forward(self, req) -> list[DiffusionOutput]:
        from omni_reason._vendor.reason.inference.pipeline import target_latent

        t_start = time.perf_counter()
        if req.num_reqs != 1:
            raise NotImplementedError("Omni-Reason on Neuron runs one request per batch (max_num_seqs: 1)")
        params = req.sampling_params_list[0]
        raw = req.prompts[0]
        mm = {} if isinstance(raw, str) else dict(raw.get("multi_modal_data") or {})
        prompt = raw if isinstance(raw, str) else raw.get("prompt")
        if not prompt:
            raise ValueError("Omni-Reason requires a task instruction (prompt)")
        logger.info("[OmniReason] request inputs: %s", {k: type(v).__name__ for k, v in mm.items()})
        sources = _as_list(mm.pop("video", None))
        references = _as_list(mm.pop("image", None), images=True) + _as_list(mm.pop("reference_video", None))
        extra = dict(getattr(params, "extra_args", None) or {})
        # /v1/videos carries the uploads as multi_modal_data["video"] (video files, in upload order)
        # and ["image"] (images). It has no role field. extra_params {"num_sources": N} marks the
        # first N videos as sources and the remaining videos as reference videos (default: every
        # video is a source). Images are always references.
        n_src = extra.get("num_sources")
        if n_src is not None:
            n_src = int(n_src)
            if not 1 <= n_src <= len(sources):
                raise ValueError(f"num_sources={n_src} but {len(sources)} video inputs were sent")
            references = references + sources[n_src:]
            sources = sources[:n_src]
        logger.info("[OmniReason] roles: %d source(s), %d reference(s)", len(sources), len(references))
        if mm:
            raise NotImplementedError(f"Omni-Reason: unsupported multi_modal_data keys {sorted(mm)}")
        if not sources:
            raise ValueError("Omni-Reason requires at least one source video (multi_modal_data['video'])")
        height = params.height or DEFAULT_HEIGHT
        width = params.width or DEFAULT_WIDTH
        frames = params.num_frames if params.num_frames and params.num_frames > 1 else DEFAULT_FRAMES
        steps = params.num_inference_steps or DEFAULT_STEPS
        cfg = params.guidance_scale if params.guidance_scale_provided and params.guidance_scale is not None else DEFAULT_CFG
        seed = params.seed if params.seed is not None else DEFAULT_SEED
        windows = {k: extra[k] for k in ("source_frames", "reference_frames", "source_start", "reference_start") if k in extra}

        t0 = time.perf_counter()
        batch, shape = self._build_batch_rank0(prompt, sources, references, height, width, frames, windows)
        prep_s = time.perf_counter() - t0
        if extra.get("omni_reason_parity"):
            res = self.parity(batch)
            logger.info("[OmniReason] parity %s", res)
            return [DiffusionOutput(output=None if res is None else {"parity": res, "tokens": batch.tokens.shape[1]})]
        if extra.get("omni_reason_sampling_parity"):
            x, step_s = self.denoise(batch, steps, cfg, seed)
            dev_lat = target_latent(x, batch.segment_boundaries, *shape)
            if not self.is_output_rank:
                return [DiffusionOutput(output=None)]
            from omni_reason._vendor.reason.inference.pipeline import generate
            from omni_reason.components import OmniReasonScheduler, OmniReasonTransformer
            from omni_reason.weights import safe_open, transformer_weights

            ref = OmniReasonTransformer.from_config(OmniReasonTransformer.load_config(
                str(Path(self.model_path) / "transformer"))).float().eval()
            with safe_open(transformer_weights(self.model_path)) as f:
                ref.load_state_dict({k: f.get_tensor(k).float() for k in f.keys()}, strict=True)
            torch.set_num_threads(min(32, os.cpu_count() or 1))
            sched = OmniReasonScheduler.from_pretrained(str(Path(self.model_path) / "scheduler"), local_files_only=True)
            with torch.inference_mode():
                ref_lat, _ = generate(ref, None, batch, tuple(shape), steps=steps, cfg_scale=cfg, scheduler=sched,
                                      seed=seed, log=lambda *a, **k: None)
            ref_lat = ref_lat.float()
            res = dict(cos=torch.nn.functional.cosine_similarity(dev_lat.flatten(), ref_lat.flatten(), dim=0).item(),
                       rel_l2=((dev_lat - ref_lat).norm() / ref_lat.norm()).item(), steps=steps, cfg=cfg,
                       tokens=batch.tokens.shape[1], dev_std=dev_lat.std().item(), ref_std=ref_lat.std().item())
            logger.info("[OmniReason] sampling parity %s", res)
            return [DiffusionOutput(output={"sampling_parity": res})]
        t0 = time.perf_counter()
        x, step_s = self.denoise(batch, steps, cfg, seed, extra.get("optimization", self.optimization))
        denoise_s = time.perf_counter() - t0
        latent = target_latent(x, batch.segment_boundaries, *shape)
        dump = os.environ.get("OMNI_REASON_DUMP_LATENT")
        if dump and self.is_output_rank:
            stamp = f"{int(time.time() * 1000)}{('_' + extra['tag']) if extra.get('tag') else ''}"
            torch.save(latent.float(), os.path.join(dump, f"latent_{frames}f_{stamp}.pt"))
            torch.save({k: v for k, v in vars(batch).items() if isinstance(v, torch.Tensor)},
                       os.path.join(dump, f"batch_{frames}f_{stamp}.pt"))
        t0 = time.perf_counter()
        if self.vae_mode in ("none", "encode_only"):
            video = latent                     # latent output (tests): no decode
        elif self.is_output_rank:
            # The plugin pins each worker to one host thread (one Lite worker per core); the VAE
            # decode runs on rank 0's host after sampling, so give it the reference's decode pool.
            threads = torch.get_num_threads()
            torch.set_num_threads(int(os.environ.get("OMNI_REASON_DECODE_THREADS", "6")))   # reference default
            try:
                with torch.inference_mode():
                    if self.video_vae == "neuron":
                        video = self._neuron_vae().decode(self._host_vae(), latent)
                    else:
                        video = self._host_vae().decode(latent.to(torch.bfloat16)).float()
            finally:
                torch.set_num_threads(threads)
        else:
            video = None
        decode_s = time.perf_counter() - t0
        logger.info("[OmniReason] %dx%dx%d tokens=%d steps=%d cfg=%.2f: prepare %.2fs, denoise %.2fs "
                    "(warm step %.3fs), decode %.2fs, total %.2fs", height, width, frames, batch.tokens.shape[1],
                    steps, cfg, prep_s, denoise_s, sorted(step_s)[len(step_s) // 2], decode_s,
                    time.perf_counter() - t_start)
        if not self.is_output_rank:
            return [DiffusionOutput(output=None)]
        return [DiffusionOutput(output=video)]
