# SPDX-License-Identifier: Apache-2.0
"""Omni-Reason-1 video DiT on vLLM-Omni's LTX-2 building blocks.

Omni-Reason-1 (https://github.com/hokindeng/omni-reason) is an LTX-2.3-derived, video-only DiT
(48 blocks, dim 4096, 32 heads x 128, gated attention, 9-row AdaLN with text cross-attention
modulation, prompt modulation of the text context). It differs from the LTX-2 pipeline in
vLLM-Omni in four ways, all handled here:

  1. Video only: no audio stream, no AV cross-attention.
  2. Conditioning by packing: clean condition tokens (sources, references) and the noisy target
     share one sequence, ``[ref | source | target]``, with per-token timesteps (0 on conditions)
     and a 4-axis structural embedding (role, role position, alignment, modality) added after the
     patch projection.
  3. A boolean self-attention mask isolates the conditions from the target (condition rows attend
     only condition keys; target rows attend all keys). vLLM-Omni's LTX-2 transformer drops its
     ``self_attention_mask`` before the blocks; this transformer passes it to ``attn1``, and on
     Neuron ``omni_reason_attention`` runs it through ``attention_cte`` with per-query key bounds.
  4. Text padding is consumed by 128 tiled learnable registers, so cross-attention is unmasked.

Weights load from the Omni-Reason diffusers component checkpoint (``transformer/``, the
``omni_reason.components.OmniReasonTransformer`` key names) and are TP-sharded at load time by the
vLLM parallel linears (column for Q/K/V/gate/FFN-in, row for output/FFN-out).
"""

from __future__ import annotations

import json
import logging
import math
import os
from collections.abc import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F
from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.models.ltx2.ltx2_transformer import (
    LTX2Attention,
    LTX2AudioVideoAttnProcessor,
    LTX2FeedForward,
    apply_split_rotary_emb,
)

logger = logging.getLogger(__name__)

#: RoPE position bounds (time s, height px, width px), Omni-Reason ``rope.MAX_POS``.
ROPE_MAX_POS = (20, 2048, 2048)
#: Text-padding registers of the base checkpoint's connector (``text_pad.TiledRegisters``).
NUM_REGISTERS = 128
#: Structural table sizes (roles TARGET/SOURCE/REF, 4 role positions, 2 alignments, VIDEO/MASK/NULL).
STRUCTURAL_SIZES = {"role_embed": 3, "role_pos_embed": 4, "align_embed": 2, "modality_embed": 3}


def rope_tables(positions: torch.Tensor, heads: int, head_dim: int, dtype=torch.float32):
    """Omni-Reason 3-axis RoPE: ``positions`` (B, 3, T, 2) [start, end) -> (cos, sin) (B, H, T, dh/2).

    Bit-for-bit the reference ``rope_freqs`` (fp32 math, midpoints, identity front padding).
    Evaluated on the host once per request.
    """
    dim = heads * head_dim
    mid = positions.float().mean(-1)
    n_axes = mid.shape[1]
    n_f = dim // (2 * n_axes)
    idx = (math.pi / 2) * 10000.0 ** torch.linspace(0, 1, n_f, device=mid.device)
    frac = torch.stack([mid[:, a] / ROPE_MAX_POS[a] for a in range(n_axes)], -1)
    freqs = (idx * (frac.unsqueeze(-1) * 2 - 1)).transpose(-1, -2).flatten(2)
    cos, sin = freqs.cos(), freqs.sin()
    pad = dim // 2 - freqs.shape[-1]
    if pad:
        cos = torch.cat([torch.ones_like(cos[..., :pad]), cos], -1)
        sin = torch.cat([torch.zeros_like(sin[..., :pad]), sin], -1)
    shape = (cos.shape[0], cos.shape[1], heads, -1)
    return cos.view(shape).transpose(1, 2).to(dtype), sin.view(shape).transpose(1, 2).to(dtype)


class TimestepEmbedding(nn.Module):
    """sigma -> sinusoid (cos-first, 256) -> Linear-SiLU-Linear; per token."""

    def __init__(self, dim: int, timestep_scale: float = 1000.0, freq_dim: int = 256):
        super().__init__()
        self.timestep_scale = timestep_scale
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, tau: torch.Tensor) -> torch.Tensor:
        half = self.freq_dim // 2
        t = tau.flatten().float() * self.timestep_scale
        w = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
        e = t[:, None] * w
        e = torch.cat([e.cos(), e.sin()], -1)
        return self.mlp(e.to(self.mlp[0].weight.dtype)).view(*tau.shape, -1)


class AdaLNSingle(nn.Module):
    def __init__(self, dim: int, n_params: int):
        super().__init__()
        self.emb = TimestepEmbedding(dim)
        self.out = nn.Linear(dim, n_params * dim)

    def forward(self, tau):
        t_emb = self.emb(tau)
        return self.out(F.silu(t_emb)), t_emb


class OmniReasonAttnProcessor(LTX2AudioVideoAttnProcessor):
    """Upstream LTX-2 processor (per-head gate, split RoPE, global Q/K norm) with the packed mask.

    ``attention_mask`` is ``{"mask": (B,1,T,T) bool, "kv_bounds": (bmin, bmax)}`` for the video
    self-attention, else None. It is handed to the attention core unchanged as
    ``AttentionMetadata(attn_mask=mask, extra={"kv_bounds": ...})``: the Neuron core runs the
    bounds kernel, every other core (CPU, SDPA fallback) the dense mask.
    """

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None,
                 query_rotary_emb=None, key_rotary_emb=None, prefix=None):
        """``prefix`` (video self-attention of the unconditioned pass, prefix reuse):
        ``("capture", P)`` also returns this rank's K/V of the first P tokens;
        ``("cached", (k, v))`` attends the query rows (the target) to cat(cached prefix K/V,
        own K/V) with no mask -- every target row attends every key."""
        if prefix is not None:
            return self._prefix_call(attn, hidden_states, query_rotary_emb, attention_mask, prefix)
        is_self = encoder_hidden_states is None
        gate_logits = attn.to_gate_logits(hidden_states)
        if is_self:
            encoder_hidden_states = hidden_states
        query, key, value = self._project_qkv(attn=attn, hidden_states=hidden_states,
                                              encoder_hidden_states=encoder_hidden_states,
                                              is_self_attention=is_self)
        query = attn.norm_q(query).to(dtype=value.dtype)
        key = attn.norm_k(key).to(dtype=value.dtype)
        if query_rotary_emb is not None:
            rope = self._slice_rope_for_tp(query_rotary_emb, attn)
            query = apply_split_rotary_emb(query, rope, head_dim=attn.head_dim).to(dtype=value.dtype)
            key = apply_split_rotary_emb(key, rope, head_dim=attn.head_dim).to(dtype=value.dtype)
        query = query.unflatten(2, (attn.heads, attn.head_dim))
        key = key.unflatten(2, (attn.heads, attn.head_dim))
        value = value.unflatten(2, (attn.heads, attn.head_dim))
        meta = None
        if attention_mask is not None:
            meta = AttentionMetadata(attn_mask=attention_mask["mask"],
                                     extra={"kv_bounds": attention_mask["kv_bounds"]})
        out = attn.attn(query, key, value, meta)                          # [B, S, H, D]
        gates = 2.0 * torch.sigmoid(gate_logits)                          # [B, S, H]
        out = (out * gates.unsqueeze(-1).to(out.dtype)).flatten(2, 3).to(query.dtype)
        out = attn.to_out[0](out)
        if isinstance(out, tuple):
            out = out[0]
        return attn.to_out[1](out)


def _two_part_attention(q, k_pre, v_pre, k, v, scale):
    """softmax(q [k_pre; k]^T) [v_pre; v] as two unmasked parts merged by log-sum-exp (fp32 stats).

    All [B, S, H, D]. Avoids a per-block K/V concatenation; measured on trn2, the cat +
    masked non-square SDPA cost more than the work prefix reuse saves.
    """
    q, k_pre, v_pre, k, v = (t.transpose(1, 2) for t in (q, k_pre, v_pre, k, v))   # [B, H, S, D]
    s1 = (q @ k_pre.transpose(-1, -2)).float() * scale
    s2 = (q @ k.transpose(-1, -2)).float() * scale
    m = torch.maximum(s1.amax(-1, keepdim=True), s2.amax(-1, keepdim=True))
    e1, e2 = torch.exp(s1 - m), torch.exp(s2 - m)
    den = e1.sum(-1, keepdim=True) + e2.sum(-1, keepdim=True)
    o = ((e1.to(v.dtype) @ v_pre).float() + (e2.to(v.dtype) @ v).float()) / den
    return o.to(v.dtype).transpose(1, 2)                                              # [B, S, H, D]


def _prefix_call(self, attn, hidden_states, query_rotary_emb, attention_mask, prefix):
    mode, arg = prefix
    gate_logits = attn.to_gate_logits(hidden_states)
    query, key, value = self._project_qkv(attn=attn, hidden_states=hidden_states,
                                          encoder_hidden_states=hidden_states, is_self_attention=True)
    query = attn.norm_q(query).to(dtype=value.dtype)
    key = attn.norm_k(key).to(dtype=value.dtype)
    rope = self._slice_rope_for_tp(query_rotary_emb, attn)
    query = apply_split_rotary_emb(query, rope, head_dim=attn.head_dim).to(dtype=value.dtype)
    key = apply_split_rotary_emb(key, rope, head_dim=attn.head_dim).to(dtype=value.dtype)
    query, key, value = (t.unflatten(2, (attn.heads, attn.head_dim)) for t in (query, key, value))
    kv = None
    if mode == "capture":
        kv = (key[:, :arg].contiguous(), value[:, :arg].contiguous())
        # The capture graph (step 0 only) runs the masked attention through SDPA, not the bounded
        # attention_cte kernel. Measured on trn2 / SDK 2.34 (Lite): when a graph calls the bounded
        # kernel AND also returns slices of the kernel's K/V inputs, the block output is wrong
        # (rel 0.87 vs CPU fp32; the same graph without the extra outputs, or with SDPA, is rel 0.006).
        meta = AttentionMetadata(attn_mask=attention_mask["mask"], extra={})
        out = attn.attn(query, key, value, meta)
    else:
        k_pre, v_pre = arg
        out = _two_part_attention(query, k_pre, v_pre, key, value, attn.attn.softmax_scale
                                  if hasattr(attn.attn, "softmax_scale") else attn.head_dim ** -0.5)
    gates = 2.0 * torch.sigmoid(gate_logits)
    out = (out * gates.unsqueeze(-1).to(out.dtype)).flatten(2, 3).to(query.dtype)
    out = attn.to_out[0](out)
    if isinstance(out, tuple):
        out = out[0]
    out = attn.to_out[1](out)
    return (out, kv) if mode == "capture" else out


OmniReasonAttnProcessor._prefix_call = _prefix_call


class OmniReasonBlock(nn.Module):
    """Self-attn (RoPE, masked) -> text cross-attn (AdaLN rows 6-8, prompt-modulated context) -> FFN."""

    def __init__(self, dim, heads, head_dim, ffn_mult, eps, context_dim, prefix=""):
        super().__init__()
        self.eps = eps
        self.context_dim = context_dim
        common = dict(heads=heads, kv_heads=heads, dim_head=head_dim, bias=True, out_bias=True,
                      qk_norm="rms_norm_across_heads", norm_eps=eps, rope_type="split",
                      apply_gated_attention=True)
        # Omni-Reason evaluates Q/K/V as separate projections (as the official LTX checkpoint).
        self.attn1 = LTX2Attention(query_dim=dim, cross_attention_dim=None, pack_qkv=False,
                                   prefix=f"{prefix}.attn1", processor=OmniReasonAttnProcessor(), **common)
        self.attn2 = LTX2Attention(query_dim=dim, cross_attention_dim=context_dim,
                                   prefix=f"{prefix}.attn2", disable_kv_quant=True,
                                   processor=OmniReasonAttnProcessor(), **common)
        self.ff = LTX2FeedForward(dim, mult=ffn_mult, activation_fn="gelu-approximate",
                                  prefix=f"{prefix}.ff")
        self.scale_shift_table = nn.Parameter(torch.zeros(9, dim))
        self.prompt_scale_shift_table = nn.Parameter(torch.zeros(2, context_dim))

    @staticmethod
    def _rms(x, eps):
        return F.rms_norm(x, (x.shape[-1],), eps=eps)

    def _mod(self, x, scale, shift):
        return self._rms(x, self.eps) * (1 + scale) + shift

    def forward(self, x, ada, rope, self_mask, context, prompt_ada):
        """x (B,T,D); ada (9,B,T,D) split layout; rope (cos,sin) (B,H,T,dh/2) full heads;
        self_mask: AttentionMetadata-ready dict {"mask","kv_bounds"} or None; context (B,L,Dctx)
        or None (unconditioned pass); prompt_ada (B,1,2*Dctx)."""
        sst = self.scale_shift_table
        shift, scale, gate = (sst[i] + ada[i] for i in range(0, 3))
        x = x + gate * self.attn1(self._mod(x, scale, shift), encoder_hidden_states=None,
                                  attention_mask=self_mask, query_rotary_emb=rope)
        if context is not None:
            shift, scale, gate = (sst[i] + ada[i] for i in range(6, 9))
            b = context.shape[0]
            kv_shift, kv_scale = (self.prompt_scale_shift_table[None, None]
                                  + prompt_ada.view(b, -1, 2, self.context_dim)).unbind(2)
            ctx = context * (1 + kv_scale) + kv_shift
            x = x + gate * self.attn2(self._mod(x, scale, shift), encoder_hidden_states=ctx)
        shift, scale, gate = (sst[i] + ada[i] for i in range(3, 6))
        return x + gate * self._ff(self._mod(x, scale, shift))

    def _ff(self, x):
        """FeedForward: the plugin's hf_ffn NKI kernel when installed (``install_fused_ffn``), else torch."""
        packed = getattr(self, "_fused_ff", None)
        if packed is not None:
            from vllm_omni_neuron.diffusion.models.ltx2.ltx2_fused_ffn import feed_forward_eligible, fused_feed_forward

            if feed_forward_eligible(x, packed):
                return fused_feed_forward(x, packed)
        return self.ff(x)

    def forward_prefix(self, x, ada, rope, self_mask, prefix):
        """Unconditioned pass with prefix reuse (no cross-attention). ``prefix`` as in
        ``OmniReasonAttnProcessor``; returns (x, kv) for "capture", x for "cached"."""
        sst = self.scale_shift_table
        shift, scale, gate = (sst[i] + ada[i] for i in range(0, 3))
        out = self.attn1.processor(self.attn1, self._mod(x, scale, shift), None, self_mask, rope, None, prefix=prefix)
        kv = None
        if prefix[0] == "capture":
            out, kv = out
        x = x + gate * out
        shift, scale, gate = (sst[i] + ada[i] for i in range(3, 6))
        x = x + gate * self._ff(self._mod(x, scale, shift))
        return (x, kv) if kv is not None else x


class OmniReasonTransformer3DModel(nn.Module):
    """Omni-Reason-1 DiT. ``forward`` returns the flow velocity (B, T, C_out)."""

    def __init__(self, dim=4096, layers=48, heads=32, head_dim=128, in_channels=128, out_channels=128,
                 ffn_mult=4, eps=1e-6, caption_dim=4096, text_padding="tiled_registers",
                 ada_layout="split", **_unused):
        super().__init__()
        if text_padding != "tiled_registers" or ada_layout != "split":
            raise NotImplementedError("Omni-Reason-1 release config: tiled_registers + split AdaLN")
        self.config = dict(dim=dim, layers=layers, heads=heads, head_dim=head_dim, in_channels=in_channels,
                           out_channels=out_channels, caption_dim=caption_dim)
        self.dim, self.heads, self.head_dim, self.caption_dim = dim, heads, head_dim, caption_dim
        self.patchify_proj = nn.Linear(in_channels, dim)
        self.adaln = AdaLNSingle(dim, 9)
        self.prompt_adaln = AdaLNSingle(caption_dim, 2)
        self.text_registers = nn.Parameter(torch.zeros(NUM_REGISTERS, caption_dim))
        self.structural = nn.ModuleDict({k: nn.Embedding(n, dim) for k, n in STRUCTURAL_SIZES.items()})
        self.blocks = nn.ModuleList(
            OmniReasonBlock(dim, heads, head_dim, ffn_mult, eps, caption_dim, prefix=f"blocks.{i}")
            for i in range(layers))
        self.norm_out = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.scale_shift_table = nn.Parameter(torch.zeros(2, dim))
        self.proj_out = nn.Linear(dim, out_channels)

    @classmethod
    def load_config(cls, path: str) -> dict:
        with open(os.path.join(path, "config.json")) as f:
            return {k: v for k, v in json.load(f).items() if not k.startswith("_")}

    # ---------------------------------------------------------------- request-invariant prep
    def structural_embedding(self, roles, role_position_ids, alignments, modality_ids):
        s = self.structural
        return (s["role_embed"](roles) + s["role_pos_embed"](role_position_ids)
                + s["align_embed"](alignments) + s["modality_embed"](modality_ids))

    def pad_text(self, context, context_mask):
        """TiledRegisters: padded rows take the register at their own offset (mask consumed)."""
        if context_mask is None:
            return context
        seq_len = context.shape[1]
        reps = -(-seq_len // NUM_REGISTERS)
        regs = self.text_registers.to(context.dtype).repeat(reps, 1)[:seq_len]
        m = context_mask.to(context.dtype)[..., None]
        return m * context + (1.0 - m) * regs

    # ---------------------------------------------------------------- forward
    def forward(self, tokens, timesteps, rope, structural_ids, self_mask=None, context=None, context_mask=None):
        """tokens (B,T,Cin); timesteps (B,T) (0 on conditions); rope (cos,sin) (B,H,T,dh/2) full
        heads (sliced per TP rank inside the attention processor); structural_ids (roles,
        role_position_ids, alignments, modality_ids) each (B,T) long, or None; self_mask: the mask
        dict (see OmniReasonAttnProcessor) or None; context (B,L,Dctx) text context (None = the
        unconditioned CFG pass) and context_mask its {0,1} padding mask (None once the frozen
        connector consumed it)."""
        x = self.patchify_proj(tokens)
        if structural_ids is not None:
            x = x + self.structural_embedding(*structural_ids).to(x.dtype)
        if context is not None:
            context = self.pad_text(context, context_mask)
        ada, t_emb = self.adaln(timesteps)
        b, t, _ = ada.shape
        ada = ada.view(b, t, 9, self.dim).permute(2, 0, 1, 3).contiguous()
        prompt_ada = None
        if context is not None:
            prompt_ada, _ = self.prompt_adaln(timesteps.amax(dim=1))
            prompt_ada = prompt_ada.view(prompt_ada.shape[0], 1, -1)
        for block in self.blocks:
            x = block(x, ada, rope, self_mask, context, prompt_ada)
        shift, scale = (self.scale_shift_table[None, None] + t_emb[:, :, None]).unbind(2)
        x = self.norm_out(x) * (1 + scale) + shift
        return self.proj_out(x)

    def forward_uncond_capture(self, tokens, timesteps, rope, structural_ids, self_mask, n_prefix: int):
        """Full-length unconditioned pass that also returns every block's prefix K/V (this rank's heads)."""
        x = self.patchify_proj(tokens)
        if structural_ids is not None:
            x = x + self.structural_embedding(*structural_ids).to(x.dtype)
        ada, t_emb = self.adaln(timesteps)
        b, t, _ = ada.shape
        ada = ada.view(b, t, 9, self.dim).permute(2, 0, 1, 3).contiguous()
        ks, vs = [], []
        for block in self.blocks:
            x, (k, v) = block.forward_prefix(x, ada, rope, self_mask, ("capture", n_prefix))
            ks.append(k)
            vs.append(v)
        shift, scale = (self.scale_shift_table[None, None] + t_emb[:, :, None]).unbind(2)
        return self.proj_out(self.norm_out(x) * (1 + scale) + shift), torch.stack(ks), torch.stack(vs)

    def forward_uncond_cached(self, tokens_t, timesteps_t, rope_t, structural_ids_t, k_pre, v_pre):
        """Unconditioned pass over the target rows only, attending the cached prefix K/V.

        All inputs are already sliced to the target rows; k_pre/v_pre are (layers, B, P, H, D)."""
        x = self.patchify_proj(tokens_t)
        if structural_ids_t is not None:
            x = x + self.structural_embedding(*structural_ids_t).to(x.dtype)
        ada, t_emb = self.adaln(timesteps_t)
        b, t, _ = ada.shape
        ada = ada.view(b, t, 9, self.dim).permute(2, 0, 1, 3).contiguous()
        for i, block in enumerate(self.blocks):
            x = block.forward_prefix(x, ada, rope_t, None, ("cached", (k_pre[i], v_pre[i])))
        shift, scale = (self.scale_shift_table[None, None] + t_emb[:, :, None]).unbind(2)
        return self.proj_out(self.norm_out(x) * (1 + scale) + shift)

    def install_fused_ffn(self, fp8: bool = False) -> int:
        """Pack every block's FeedForward for the plugin's hf_ffn kernel (``ltx2_fused_ffn``).

        Run eagerly after the weights are on the device. The module weights are kept (torch
        fallback for inputs the kernel does not take)."""
        from vllm.distributed import get_tensor_model_parallel_world_size

        from vllm_omni_neuron.diffusion.device import can_run_kernel
        from vllm_omni_neuron.diffusion.models.ltx2.ltx2_fused_ffn import pack_feed_forward

        param = next(self.parameters())
        if not can_run_kernel(param):
            return 0
        tp = get_tensor_model_parallel_world_size()
        for block in self.blocks:
            block._fused_ff = pack_feed_forward(block.ff, tp, fp8=fp8).to(block.ff.net[0].proj.weight.device)
        logger.info("[OmniReason] hf_ffn kernel on %d FeedForwards (tp=%d, fp8=%s)", len(self.blocks), tp, fp8)
        return len(self.blocks)

    # ---------------------------------------------------------------- weights
    @staticmethod
    def map_name(name: str) -> str | None:
        """Reference (``omni_reason.components.OmniReasonTransformer``) name -> this module's name."""
        if name.startswith("text_pad.registers"):
            return "text_registers"
        if name.startswith("structural."):
            return name
        if name.startswith("blocks."):
            parts = name.split(".")
            i, sub, rest = parts[1], parts[2], parts[3:]
            if sub in ("attn", "attn2"):
                tgt = "attn1" if sub == "attn" else "attn2"
                leaf = rest[0]
                ren = {"q_norm": "norm_q", "k_norm": "norm_k"}
                if leaf == "to_out":
                    return f"blocks.{i}.{tgt}.to_out.0.{rest[-1]}"
                return f"blocks.{i}.{tgt}.{ren.get(leaf, leaf)}.{'.'.join(rest[1:])}"
            if sub == "ff":
                # Sequential(Linear, GELU, Linear) -> LTX2FeedForward.net[0].proj / net[2]
                idx = rest[0]
                if idx == "0":
                    return f"blocks.{i}.ff.net.0.proj.{rest[-1]}"
                if idx == "2":
                    return f"blocks.{i}.ff.net.2.{rest[-1]}"
            return name
        return name

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters())
        tp, rank = get_tensor_model_parallel_world_size(), (get_tensor_model_parallel_rank()
                                                            if get_tensor_model_parallel_world_size() > 1 else 0)
        loaded, skipped = set(), []
        for name, w in weights:
            new = self.map_name(name)
            if new not in params:
                skipped.append(name)
                continue
            p = params[new]
            loader = getattr(p, "weight_loader", None)
            if loader is not None:
                loader(p, w)
            else:
                if tp > 1 and w.shape != p.shape:
                    # Per-rank shards with no weight_loader (TensorParallelRMSNorm gains of the
                    # global Q/K norm): take this rank's contiguous chunk, as upstream does.
                    if w.dim() == 1 and w.numel() == p.numel() * tp:
                        w = w.chunk(tp, dim=0)[rank]
                    else:
                        raise ValueError(f"unexpected shape for {new}: {tuple(w.shape)} vs {tuple(p.shape)}")
                default_weight_loader(p, w)
            loaded.add(new)
        missing = sorted(set(params) - loaded)
        if missing:
            raise RuntimeError(f"[OmniReason] {len(missing)} params got no weight, e.g. {missing[:6]}")
        if skipped:
            raise RuntimeError(f"[OmniReason] {len(skipped)} unmapped checkpoint tensors, e.g. {skipped[:6]}")
        logger.info("[OmniReason] transformer: %d params loaded (tp=%d rank=%d)", len(loaded), tp, rank)
        return loaded
