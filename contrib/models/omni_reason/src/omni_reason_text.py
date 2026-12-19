# SPDX-License-Identifier: Apache-2.0
"""Gemma-3 text encoder of Omni-Reason-1 on Neuron (TP over the DiT's TP group).

Reuses the plugin's ``ltx2_gemma_te.Gemma3TextEncoderTP`` (the Gemma-3-12B text model as one
compiled graph: fp32 RMSNorm / Q.K / softmax, TP-split heads and MLP) loaded from the Omni-Reason
``text_encoder/`` component. Every TP rank must call ``hidden_states`` at the same time.

Contract with the reference ``GemmaTextEncoder._hidden_states``: the reference left-pads the
instruction to 1024 tokens and runs Gemma with the padding mask. Gemma is causal and a pad key is
never attended, so the real tokens' hidden states do not depend on the padding; this encoder runs
only the real tokens (right-padded to the smallest bucket) and scatters them into the
left-padded 1024 layout with zeros on the pad rows. The reference feature extractor normalizes
per token with the mask, so pad rows do not influence real rows. The result is compared with the
host encoder at the context level (after the feature extractor).
"""

from __future__ import annotations

import logging
import time
from types import SimpleNamespace

import torch

logger = logging.getLogger(__name__)


from vllm_omni_neuron.diffusion.models.ltx2.ltx2_gemma_te import Gemma3TextEncoderTP as _GemmaTP  # noqa: E402


class EmbeddedGemmaTP(_GemmaTP):
    """Gemma3TextEncoderTP (one stage) from host-embedded tokens [1, L, HIDDEN].

    Module level so that dynamo's caching precompile can pickle the class."""

    def forward(self, x, cos_full, sin_full, cos_sliding, sin_sliding, mask):
        from vllm_omni_neuron.diffusion.models.ltx2.ltx2_gemma_te import is_sliding

        hs = [x]
        for j, layer in enumerate(self.layers):
            if is_sliding(j):
                x = layer(x, cos_sliding, sin_sliding, mask, self._reduce)
            else:
                x = layer(x, cos_full, sin_full, mask, self._reduce)
            hs.append(x)
        hs[-1] = self.norm(x)
        return torch.stack(hs, dim=0)


class NeuronGemma:
    def __init__(self, text_encoder_dir: str, device: torch.device, dtype: torch.dtype = torch.bfloat16):
        from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
        from vllm.distributed import tensor_model_parallel_all_reduce

        from vllm_omni_neuron.diffusion.models.ltx2 import ltx2_gemma_te as gte

        self.gte = gte
        tp = get_tensor_model_parallel_world_size()
        rank = get_tensor_model_parallel_rank() if tp > 1 else 0
        prev = torch.get_default_dtype()
        # Build the parameters in the weight dtype: load_state_dict keeps the parameter dtype, so an
        # fp32 build would hold fp32 weights (2x the HBM: measured +13.8 GB per core instead of ~6.5).
        torch.set_default_dtype(dtype)
        self.model = gte.Gemma3TextEncoderTP(tp=tp, tp_group=None,
                                             all_reduce=lambda x, g: tensor_model_parallel_all_reduce(x)).eval()
        orig = gte._weight_files

        def weight_files(root):
            # Omni-Reason's text_encoder/ is a bare Gemma3TextModel: keys have no prefix
            # ("embed_tokens.weight", "layers.0..."); the plugin expects an LTX/transformers prefix.
            try:
                return orig(root)
            except ValueError:
                import json
                import os

                idx = os.path.join(root, "model.safetensors.index.json")
                wmap = json.load(open(idx))["weight_map"]
                files = {k: os.path.join(root, f) for k, f in wmap.items()}
                if "embed_tokens.weight" not in files:
                    raise
                return files, ""

        gte._weight_files = weight_files
        try:
            gte.load_gemma_shard(self.model, text_encoder_dir, rank, dtype)
            files, pref = weight_files(text_encoder_dir)
        finally:
            gte._weight_files = orig
            torch.set_default_dtype(prev)
        # The 262208 x 3840 embedding table (1.9 GB) would be replicated on every core. Embed on
        # the host instead (the plugin's _HostEmbedding contract: rows * sqrt(HIDDEN) in fp32, then
        # the weight dtype) and run the layers from embedded tokens: the "pp > 1" input of
        # Gemma3TextEncoderTP, here with one stage (stage_owner = [True]).
        self._embed_file, self._embed_key = files[pref + "embed_tokens.weight"], pref + "embed_tokens.weight"
        del self.model.embed_tokens
        self.model.__class__ = EmbeddedGemmaTP
        self._dtype = dtype
        self.model.to(device)
        self.device = device
        self._compiled = None

    def _run(self, *args):
        if self._compiled is None:
            from vllm_neuron.envs import get_compile_backend_name

            # dynamic=False: one graph per bucket; without it dynamo recompiles (and the first real
            # request pays a 16 s compile after the warm-up) when only the token count changes.
            self._compiled = torch.compile(self.model, backend=get_compile_backend_name(), fullgraph=True,
                                           dynamic=False, options={"model_name": "omni_reason_gemma"})
        return self._compiled(*args)

    @torch.no_grad()
    def hidden_states(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        """Left-padded (1, L) ids/mask (the reference tokenizer contract) -> transformers-style output
        with ``.hidden_states`` = 49 tensors (1, L, 3840), fp32 host, zeros on pad rows."""
        gte = self.gte
        t0 = time.perf_counter()
        keep = attention_mask[0].bool().cpu()
        real = input_ids[0].cpu()[keep]
        n = int(real.numel())
        length = gte.bucket_for(n)
        padded = torch.cat([real, real.new_zeros(length - n)])
        rope = gte.rope_tables(length, torch.float32)
        tables = [*rope["full"], *rope["sliding"], gte.causal_mask(length, n)]
        from safetensors import safe_open

        with safe_open(self._embed_file, "pt") as f:
            table = f.get_slice(self._embed_key)
            rows = torch.stack([table[int(i):int(i) + 1][0] for i in padded.tolist()])
        x = (rows.float() * torch.tensor(gte.HIDDEN ** 0.5, dtype=torch.float32)).to(self._dtype)[None]
        hs = self._run(x.to(self.device), *(t.to(self.device) for t in tables))   # (49, 1, Lb, D)
        hs = hs.cpu().float()[:, 0, :n]
        L = input_ids.shape[1]
        out = torch.zeros(hs.shape[0], 1, L, hs.shape[-1])
        out[:, 0, keep] = hs
        logger.info("[OmniReason] Neuron Gemma: %d tokens (bucket %d), %.2fs", n, length, time.perf_counter() - t0)
        return SimpleNamespace(hidden_states=tuple(out.unbind(0)))
