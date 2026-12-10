# SPDX-License-Identifier: Apache-2.0
"""LTX-2.3 transformer subclasses for the raw ltx-core ``ltx-2.3-22b-dev`` checkpoint.

Upstream has the gate, the 9-row AdaLN and the STG blend under other config keys
(``gated_attn``, ``cross_attn_mod``, ``perturbed_attn``) and other parameter names. This
checkpoint uses the ltx-core config keys and tensor names, so this file implements four
features for it:

  1. ``cross_attention_adaln``: the per-block AdaLN table has 9 rows, not 6. Rows 6-8
     modulate and gate the text cross-attention. ``prompt_scale_shift_table`` modulates
     the text context before the K/V projection.
  2. ``apply_gated_attention``: a per-head gate ``2 * sigmoid(x @ W_g + b_g)`` on the
     attention output, before the output projection.
  3. STG (Spatio-Temporal Guidance): a per-block mask blends the self-attention output
     with the V projection.
  4. Checkpoint naming: ltx-core key names differ from the diffusers names.

This file also fixes two silent divergences:

  * Crossed AV-cross conditioning. The audio sigma drives the video cross-attention
    AdaLN params, and the video sigma drives the audio ones.
    Upstream crosses only the gates.
    The results differ only when the two sigmas differ.
  * ``av_ca_timestep_scale_multiplier`` is the ltx-core spelling of
    ``cross_attn_timestep_scale_multiplier``. The ``inspect.signature`` config filter
    drops unknown keys, so ``__init__`` accepts this spelling explicitly.

Where each feature lives:

  * Gate and STG: in the processor of the unfused path, installed through
    ``set_processor()``. A fused path applies the gate in the kernel or in
    ``_fused_attn1_forward`` and ``_fused_cross_forward``.
    ``LTX2Attention.forward`` passes each kwarg that the processor ``__call__`` declares,
    so ``stg_mask`` reaches it without a fork of ``LTX2Attention``. The STG branch with no
    masks (``stg_skip_blocks``) uses ``_stg_value_passthrough`` in the STG blocks.
  * Gate parameters: a ``to_gate_logits`` linear added to each ``LTX2Attention`` after
    construction.
  * 9-row AdaLN and prompt modulation: in the block subclass, with a forked ``forward``.
  * Crossed conditioning, prompt temb, and STG masks: in the transformer subclass, with
    a forked ``forward``.

The ``LTX-2.3:`` comments mark each divergence in a forked ``forward``.

The ``install_fused_*`` functions route the attentions, the output projections and the
FeedForwards through fused NKI kernels. A fused attention does not call
``attn.attn(q, k, v)``. Where it needs SP communication, the kernel does it (attn1), or
``merge_sp_partials`` does it (video_to_audio_attn). Only the unfused path uses the SP
communication in ltx2_attention.py. The file also holds ``install_global_qk_norm`` (the
Q/K RMS norm over all heads under TP) and ``install_host_coord_prep`` (the RoPE grids on
the host).
"""

from __future__ import annotations

import logging
from typing import Any, Iterable

import torch
import torch.nn as nn

# The gate projection uses the same ColumnParallelLinear as upstream to_q/to_k/to_v, so
# upstream's load_weights shards it the same way.
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.model_executor.layers.linear import ColumnParallelLinear
from vllm_omni.diffusion.distributed.parallel_state import get_sp_group
from vllm_omni.diffusion.distributed.sp_sharding import sp_shard
from vllm_omni.diffusion.models.ltx2.ltx2_transformer import (
    AudioVisualModelOutput,
    LTX2AdaLayerNormSingle,
    LTX2AudioVideoAttnProcessor,
    LTX2AudioVideoRotaryPosEmbed,
    LTX2VideoTransformer3DModel,
    LTX2VideoTransformerBlock,
)

from vllm_omni_neuron import envs
from vllm_omni_neuron.diffusion.distributed.parallel_state import (
    cfg_folded_into_cp,
    get_active_cp_group,
    register_replica_groups,
)
from vllm_omni_neuron.diffusion.models.ltx2.ltx2_precision import ffn_fp8, qkv_fp8
from vllm_omni_neuron.kernels.kernel_choice import device_reason, record_kernel_choice

logger = logging.getLogger(__name__)


def _mod(x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
    """AdaLN modulation ``x * (1 + scale) + shift`` in fp32, with one cast back.

    A bf16 modulation rounds two times. This function rounds one time.
    """
    return (x.float() * (1 + scale.float()) + shift.float()).to(x.dtype)


# ltx-core stores the DiT under this prefix inside the single-file checkpoint.
LTX_CORE_PREFIX = "model.diffusion_model"


# ---------------------------------------------------------------------------------
# 1. Processor: per-head gate + STG blend
# ---------------------------------------------------------------------------------
class NeuronLTX2AudioVideoAttnProcessor(LTX2AudioVideoAttnProcessor):
    """Upstream processor with a per-channel gate and the ``stg_mask`` STG blend.

    Both run after ``attn.attn(...)``, so the SP communication is complete. The STG blend
    comes before the gate, as in ltx-core and upstream. Thus the gate also scales the V
    passthrough.

    The upstream gate takes one logit per head. ``load_weights`` expands the logits of
    this checkpoint to one logit per channel, so this gate needs no head reshape.
    """

    def __call__(
        self,
        attn,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        query_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
        key_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
        stg_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        is_self_attention = encoder_hidden_states is None
        batch_size, sequence_length, _ = (
            hidden_states.shape if is_self_attention else encoder_hidden_states.shape
        )

        attention_mask = self._prepare_attention_mask(
            attn=attn,
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            attention_mask=attention_mask,
            batch_size=batch_size,
            sequence_length=sequence_length,
        )

        if is_self_attention:
            encoder_hidden_states = hidden_states

        query, key, value = self._project_qkv(
            attn=attn,
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            is_self_attention=is_self_attention,
        )

        query = attn.norm_q(query)
        key = attn.norm_k(key)

        if query_rotary_emb is not None:
            query_rotary_emb = self._slice_rope_for_tp(query_rotary_emb, attn)
            if key_rotary_emb is not None:
                key_rotary_emb = self._slice_rope_for_tp(key_rotary_emb, attn)
            query, key = self._apply_rope(attn, query, key, query_rotary_emb, key_rotary_emb)

        query = query.unflatten(2, (attn.heads, -1))
        key = key.unflatten(2, (attn.heads, -1))
        value = value.unflatten(2, (attn.heads, -1))

        attn_metadata = self._build_attn_metadata(attention_mask)
        hidden_out = attn.attn(query, key, value, attn_metadata)
        hidden_out = hidden_out.flatten(2, 3)
        hidden_out = hidden_out.to(query.dtype)

        # --- STG: blend attention output with the raw V projection ---------------
        # ``value`` is the V projection of the modulated input. Under SP, ``value`` and the
        # output have the same sequence shard, so the blend needs no narrowing.
        if stg_mask is not None:
            mask = stg_mask.to(hidden_out.dtype)
            hidden_out = hidden_out * mask + value.flatten(2, 3).to(hidden_out.dtype) * (1 - mask)

        # --- apply_gated_attention: the gate, before the output projection ---
        # The gate reads the normed and modulated ``hidden_states``, not the raw residual.
        hidden_out = _apply_attention_gate(
            getattr(attn, "to_gate_logits", None), hidden_states, hidden_out
        )

        hidden_out = attn.to_out[0](hidden_out)
        if isinstance(hidden_out, tuple):
            hidden_out = hidden_out[0]
        hidden_out = attn.to_out[1](hidden_out)
        return hidden_out

    # -- small shims so the copied body above stays close to upstream's ------------
    @staticmethod
    def _apply_rope(attn, query, key, query_rotary_emb, key_rotary_emb):
        # Import at call time. pipeline_ltx2._patch_split_rope_out_of_place replaces
        # apply_split_rotary_emb in the upstream module after this module loads.
        from vllm_omni.diffusion.models.ltx2.ltx2_transformer import (
            apply_interleaved_rotary_emb,
            apply_split_rotary_emb,
        )

        key_rope = key_rotary_emb if key_rotary_emb is not None else query_rotary_emb
        if attn.rope_type == "interleaved":
            return (
                apply_interleaved_rotary_emb(query, query_rotary_emb),
                apply_interleaved_rotary_emb(key, key_rope),
            )
        if attn.rope_type == "split":
            # head_dim is a required keyword argument. Without it, Dynamo fails with
            # "failed to bind arguments when attempting to inline".
            return (
                apply_split_rotary_emb(query, query_rotary_emb, head_dim=attn.head_dim),
                apply_split_rotary_emb(key, key_rope, head_dim=attn.head_dim),
            )
        return query, key

    @staticmethod
    def _build_attn_metadata(attention_mask):
        if attention_mask is None:
            return None
        from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata

        return AttentionMetadata(attn_mask=attention_mask)


#: The megakernel needs a query shard of at least one 128-token tile, above the qkv_cte
#: threshold (96 tokens). The last tile can be ragged (3520 tokens at 1280x704 and SP4).
_FUSED_ATTN1_TILE = 128
#: The largest query shard (tokens) that the RoPE zero buffer covers. See _fused_attn1_forward.
_FUSED_ATTN1_MAX_SQ = 8192
#: The QKV projection of the megakernel (qkv_cte) takes at most this many output columns on a
#: rank: 10 heads of 128. The 32 heads of LTX-2.3 thus need TP 4 or more.
_FUSED_ATTN1_MAX_QKV_COLS = 4096


def _fused_attn1_eligible(hidden_states: torch.Tensor, rope: Any) -> bool:
    """True when the video self-attention can run the ``attention_ltx2`` megakernel.

    Each decision reports through ``record_kernel_choice``. The function branches with
    ``if``, so that each reason is a constant at trace time.
    """
    if hidden_states.shape[0] != 1:
        return record_kernel_choice("ltx2_video_self_attention", False, "batch is not 1")
    if rope is None:
        return record_kernel_choice("ltx2_video_self_attention", False, "no video RoPE")
    if hidden_states.shape[1] < _FUSED_ATTN1_TILE:
        return record_kernel_choice(
            "ltx2_video_self_attention",
            False,
            f"query shard is shorter than one {_FUSED_ATTN1_TILE}-token tile",
        )
    if hidden_states.shape[1] > _FUSED_ATTN1_MAX_SQ:
        return record_kernel_choice(
            "ltx2_video_self_attention",
            False,
            f"query shard is longer than the {_FUSED_ATTN1_MAX_SQ}-token RoPE zero buffer",
        )
    return record_kernel_choice("ltx2_video_self_attention", True, "eligible")


def _fused_attn1_forward(
    attn,
    fused,
    hidden_states,
    norm_hidden_states,
    scale,
    shift,
    rope,
    out_gate=None,
    premodulated=False,
):
    """Run the video self-attention through ``attention_ltx2``, then the gate and ``to_out``.

    By default, the kernel takes the raw block input and applies the AdaLN-modulated RMS
    norm itself. The per-head gate reads the modulated input, as in the unfused processor.

    ``premodulated`` (image-to-video): the kernel folds a ``[1, D]`` modulation only, so
    it gets ``norm_hidden_states`` (modulated per token) with no fused norm. The kernel
    then does not apply its gate columns, and the gate runs here.
    """
    from vllm_omni_neuron.diffusion.models.ltx2.ltx2_fused_attention import (
        fused_video_self_attention,
    )

    cos_h, sin_h = _rope_with_zero(rope, attn, fused["rope_zero"], hidden_states.dtype)
    # While the CFG replicas are folded into the SP ring, the K/V ring spans the merged groups.
    groups = fused["folded_groups"] if cfg_folded_into_cp() else fused["groups"]
    if premodulated:
        out = fused_video_self_attention(
            norm_hidden_states,
            fused["packed"],
            cos_h,
            sin_h,
            None,
            None,
            groups,
            gate_skip=True,
        )
    else:
        out = fused_video_self_attention(
            hidden_states,
            fused["packed"],
            cos_h,
            sin_h,
            scale.reshape(1, -1),
            shift.reshape(1, -1),
            groups,
        )
    out = out.reshape(hidden_states.shape[0], hidden_states.shape[1], -1)
    kernel_gated = fused["packed"].gate_cols and not premodulated
    out = _apply_attention_gate(
        None if kernel_gated else getattr(attn, "to_gate_logits", None), norm_hidden_states, out
    )
    return attn.to_out[1](_output_projection(attn, out, out_gate))


def _use_fused_self_attention(block, stg_mask: torch.Tensor | None) -> bool:
    """True when a fused self-attention of ``block`` applies: no STG mask in an STG block.

    The kernels apply no STG mask. An STG block with a mask uses the module path, which
    blends the attention output with V. In the other blocks, the mask row is all ones.
    """
    return stg_mask is None or not getattr(block, "_ltx2_stg_block", False)


def _stg_value_passthrough(attn, hidden_states: torch.Tensor) -> torch.Tensor:
    """Return the STG branch of a self-attention: ``to_out(gate(V))``, with no attention.

    STG replaces the attention output of an STG block with the V projection. The processor
    blend with an all-zero mask gives the same result, but it also runs the attention.
    ``hidden_states`` is the normed and modulated input. The caller applies the AdaLN gate.

    Example::

        out = _stg_value_passthrough(block.attn1, norm_hidden_states) * gate_msa
    """
    if getattr(attn, "_ltx2_weights_released", False):
        raise ValueError(
            "The STG branch needs the module weights of this self-attention, but the "
            "pipeline released them. Give the same STG blocks to the kernel installers."
        )
    _, _, value = NeuronLTX2AudioVideoAttnProcessor._project_qkv(
        attn=attn,
        hidden_states=hidden_states,
        encoder_hidden_states=hidden_states,
        is_self_attention=True,
    )
    out = _apply_attention_gate(getattr(attn, "to_gate_logits", None), hidden_states, value)
    out = attn.to_out[0](out)
    out = out[0] if isinstance(out, tuple) else out
    return attn.to_out[1](out)


def install_fused_self_attention(transformer, stg_blocks: Iterable[int] = ()) -> int:
    """Route each video self-attention (attn1) through the ``attention_ltx2`` megakernel.

    Packs the weights once on the host, because Neuron eager mode has no ``contiguous()``
    on a device view. The kernel has no V passthrough, so an STG block also keeps its module
    path. The STG blocks get the kernel too, for the branches with no STG mask (see
    ``_use_fused_self_attention``). Run it eagerly, after the weights are on the device.

    Example::

        install_fused_self_attention(pipe.transformer, stg_blocks=(28,))
    """
    from vllm_omni_neuron.diffusion.models.ltx2.ltx2_attention import can_run_kernel

    param = next(transformer.parameters())
    if not can_run_kernel(param):
        record_kernel_choice("ltx2_video_self_attention", False, device_reason(param))
        return 0

    from vllm_omni_neuron.diffusion.distributed.parallel_state import (
        get_folded_cp_replica_groups,
        get_replica_groups,
    )
    from vllm_omni_neuron.diffusion.models.ltx2.ltx2_fused_attention import (
        FusedAttentionGroups,
        pack_self_attention,
        prepare_kernel,
        qkv_fp8_max,
        quantize_qkv_fp8,
    )

    prepare_kernel()
    tp_size = get_tensor_model_parallel_world_size()
    sp_size = get_sp_group().world_size
    tp_groups, sp_groups = get_replica_groups(tp_size, sp_size)
    groups = FusedAttentionGroups(
        tp_groups=tp_groups if tp_size > 1 else (),
        sp_groups=sp_groups if sp_size > 1 else (),
    )
    # The groups of a phase that folds the CFG replicas into the SP ring (see
    # fold_cfg_into_cp), or None when this world cannot fold. The ranks of a merged ring
    # have the same TP rank, so they hold the same packed weights.
    merged = get_folded_cp_replica_groups(tp_size, sp_size)
    folded_groups = (
        FusedAttentionGroups(tp_groups=groups.tp_groups, sp_groups=merged) if merged else None
    )
    skip = set(stg_blocks)
    # The kernel applies the gate from extra QKV columns only with SP and TP. The kernel path
    # applies no STG blend, so no block here blends V before the gate.
    gate_in_qkv = tp_size > 1 and sp_size > 1
    # The kernel runs the fp8 QKV projection only with SP.
    fp8_max = qkv_fp8_max() if qkv_fp8() and sp_size > 1 else None
    installed = 0
    rope_zero = None
    for idx, block in enumerate(getattr(transformer, "transformer_blocks", [])):
        block._ltx2_stg_block = idx in skip
        attn = block.attn1
        device = _self_attention_device(attn)
        packed = pack_self_attention(_host_view(attn), gate_in_qkv=gate_in_qkv)
        if packed.w_qkv.shape[1] > _FUSED_ATTN1_MAX_QKV_COLS:
            # Each block has the same width, so no block gets the kernel.
            record_kernel_choice(
                "ltx2_video_self_attention",
                False,
                f"QKV width {packed.w_qkv.shape[1]} on this rank is larger than "
                f"{_FUSED_ATTN1_MAX_QKV_COLS}",
            )
            return 0
        if fp8_max is not None:
            packed = quantize_qkv_fp8(packed, fp8_max)
        packed = packed.to(device)
        if rope_zero is None:
            # One shared buffer for every block. Allocate on the host, then move.
            rope_zero = torch.zeros(
                (packed.num_heads, _FUSED_ATTN1_MAX_SQ, packed.d_head // 2),
                dtype=packed.w_qkv.dtype,
            ).to(device)
        block._fused_attn1 = {
            "packed": packed,
            "groups": groups,
            "folded_groups": folded_groups,
            "rope_zero": rope_zero,
        }
        installed += 1
    # The kernel groups must agree with the engine process groups. Otherwise a collective
    # mixes data across groups.
    import torch.distributed as dist
    from vllm.distributed import get_tp_group

    rank = dist.get_rank() if dist.is_initialized() else 0
    engine_tp = tuple(get_tp_group().ranks)
    engine_sp = tuple(get_sp_group().ranks)
    mine_tp = next((g for g in groups.tp_groups if rank in g), ())
    mine_sp = next((g for g in groups.sp_groups if rank in g), ())
    agree = (tp_size == 1 or tuple(mine_tp) == engine_tp) and (
        sp_size == 1 or tuple(mine_sp) == engine_sp
    )
    if merged:
        # The merged ring must list its members in the order of the nested SP and CFG gather.
        from vllm_omni.diffusion.distributed.parallel_state import get_cfg_group

        from vllm_omni_neuron.diffusion.distributed.parallel_state import FoldedCPGroup

        engine_folded = tuple(FoldedCPGroup(get_sp_group(), get_cfg_group()).ranks)
        agree = agree and next((g for g in merged if rank in g), ()) == engine_folded
    logger.debug(
        "[NeuronLTX2][groups] rank %d: engine tp %s sp %s | kernel tp %s sp %s | agree=%s",
        rank,
        engine_tp,
        engine_sp,
        mine_tp,
        mine_sp,
        agree,
    )
    if not agree:
        raise RuntimeError(
            "[NeuronLTX2] The kernel replica groups do not agree with the engine process "
            f"groups on rank {rank} (engine tp {engine_tp} sp {engine_sp}, kernel tp "
            f"{mine_tp} sp {mine_sp}). Make both from mesh_tp_cp_cfg_groups (see "
            "diffusion/distributed/parallel_state.py)."
        )
    logger.info(
        "[NeuronLTX2] attention_ltx2 megakernel on %d video self-attentions "
        "(STG blocks %s also keep the module path, tp=%d, sp=%d)",
        installed,
        sorted(skip),
        groups.tp_size,
        groups.sp_size,
    )
    return installed


def _output_projection(
    attn, out: torch.Tensor, out_gate: torch.Tensor | None = None
) -> torch.Tensor:
    """Return ``attn.to_out[0](out) * out_gate``.

    Use the ``output_projection_cte`` kernel when it is installed. The kernel applies a
    per-channel gate and the bias (see ``project_and_reduce``). For a gate of a different
    shape, multiply the gate after the projection.
    """
    packed = getattr(attn, "_fused_oproj", None)
    if packed is not None:
        from vllm_omni_neuron.diffusion.models.ltx2.ltx2_fused_oproj import project_and_reduce

        if out_gate is None or out_gate.numel() == packed.weight_t.shape[1]:
            return project_and_reduce(out, packed, out_gate)
        return project_and_reduce(out, packed) * out_gate
    out = attn.to_out[0](out)
    out = out[0] if isinstance(out, tuple) else out
    return out if out_gate is None else out * out_gate


def _apply_attention_gate(
    to_gate: nn.Module | None, gate_input: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """Return ``out * 2 * sigmoid(to_gate(gate_input))``, or ``out`` when there is no gate."""
    if to_gate is None:
        return out
    return out * (2.0 * torch.sigmoid(to_gate(gate_input).to(out.dtype)))


def _rope_with_zero(rope, attn, zero: torch.Tensor, dtype: torch.dtype):
    """Return the split-RoPE tables ``(cos, sin)`` of this rank, with a graph-input zero added.

    Each table is ``[num_heads, N, d_head // 2]``. Return None when ``rope`` is None. The
    zero makes an ordinary op write the full kernel operand. Without it, neuronx-cc does
    not write the constant pad of the RoPE cache, and the attention of head 0 becomes NaN.
    """
    if rope is None:
        return None
    cos, sin = NeuronLTX2AudioVideoAttnProcessor._slice_rope_for_tp(rope, attn)
    cos, sin = cos[0].to(dtype), sin[0].to(dtype)
    z = zero[: cos.shape[0], : cos.shape[1], : cos.shape[2]]
    return cos + z, sin + z


def _fused_cross_forward(attn, fused, hidden_q, hidden_kv, q_rope, k_rope, out_gate=None):
    """Run one attention through ``audio_cross_attention_ltx2``, then the gate and ``to_out``."""
    from vllm_omni_neuron.diffusion.models.ltx2.ltx2_fused_audio_cross import (
        fused_audio_cross_attention,
    )

    dtype = hidden_q.dtype
    packed = fused["packed"]
    k_rope_z = _rope_with_zero(k_rope, attn, fused["rope_zero"], dtype)
    q_rope_z = _rope_with_zero(q_rope, attn, fused["rope_zero"], dtype)
    kv_projected = k_sqsum = None
    if fused["kv_sharded"]:
        # V2A: K/V come from this rank's video shard. Attend over the local shard and merge
        # the softmax partials across SP. The partials are much smaller than a K|V gather.
        from vllm_omni_neuron.diffusion.models.ltx2.ltx2_fused_audio_cross import (
            merge_sp_partials,
        )

        inner = packed.k_bias.shape[-1]
        bias = torch.cat([packed.k_bias, packed.v_bias], dim=-1)
        kv_projected = (hidden_kv @ packed.w_kv + bias).contiguous()
        k_sqsum = kv_projected[..., :inner].float().pow(2).sum(dim=-1, keepdim=True)
        # Pass kv_projected as hidden_kv too. The kernel does not read hidden_kv when it
        # gets kv_projected (see audio_cross_attention_ltx2).
        partials = fused_audio_cross_attention(
            hidden_q,
            kv_projected,
            packed,
            q_rope_z,
            k_rope_z,
            fused["groups"],
            kv_projected=kv_projected,
            k_sqsum_partial=k_sqsum,
            sp_partial=True,
        )
        out = merge_sp_partials(*partials, get_active_cp_group())
    else:
        out = fused_audio_cross_attention(
            hidden_q,
            hidden_kv,
            packed,
            q_rope_z,
            k_rope_z,
            fused["groups"],
        )
    out = out.reshape(hidden_q.shape[0], hidden_q.shape[1], -1)
    out = _apply_attention_gate(
        None if packed.gate_in_q else getattr(attn, "to_gate_logits", None), hidden_q, out
    )
    return attn.to_out[1](_output_projection(attn, out, out_gate))


#: The audio RoPE zero buffer covers up to this many tokens (the A2V query is a video shard).
_FUSED_CROSS_MAX_TOKENS = 8192


#: The cross-attentions that ``install_fused_audio_cross`` routes by default.
_AUDIO_CROSS_NAMES = ("audio_attn2", "audio_to_video_attn", "video_to_audio_attn")
#: The text cross-attentions: their mask is the text mask.
_TEXT_CROSS_NAMES = ("audio_attn2", "attn2")
#: The self-attentions that STG replaces with the V projection in the STG blocks.
_STG_SELF_NAMES = ("attn1", "audio_attn1")


def install_fused_audio_cross(
    transformer,
    text_mask_is_zero: bool,
    names: tuple[str, ...] = _AUDIO_CROSS_NAMES,
    stg_blocks: Iterable[int] = (),
) -> int:
    """Route the cross-attentions ``names`` of each block through ``audio_cross_attention_ltx2``.

    The default is the three audio cross-attentions. ``attn2`` and ``audio_attn1`` can also
    use the kernel. The kernel takes no mask, so a text cross-attention is fused only when
    ``text_mask_is_zero`` is True (an all-zero additive bias). The ``audio_attn1`` of a block
    in ``stg_blocks`` gets the kernel, and it also keeps the module path. Run it eagerly, after
    the weights are on the device.

    Example::

        install_fused_audio_cross(pipe.transformer, text_mask_is_zero=True)
        install_fused_audio_cross(pipe.transformer, True, names=("attn2",))
        install_fused_audio_cross(pipe.transformer, True, names=("audio_attn1",), stg_blocks=(28,))
    """
    from vllm_omni_neuron.diffusion.models.ltx2.ltx2_attention import can_run_kernel

    param = next(transformer.parameters())
    if not can_run_kernel(param):
        record_kernel_choice(
            "ltx2_audio_cross", False, f"{', '.join(names)}: {device_reason(param)}"
        )
        return 0
    for name in names:
        if name in _TEXT_CROSS_NAMES and not text_mask_is_zero:
            record_kernel_choice(
                "ltx2_audio_cross",
                False,
                f"{name}: the text mask is not zero, and the kernel takes no mask",
                by_design=True,
            )

    from vllm_omni_neuron.diffusion.distributed.parallel_state import get_replica_groups
    from vllm_omni_neuron.diffusion.models.ltx2.ltx2_fused_attention import FusedAttentionGroups
    from vllm_omni_neuron.diffusion.models.ltx2.ltx2_fused_audio_cross import (
        pack_cross_attention,
        prepare_kernel,
    )

    prepare_kernel()
    tp_size = get_tensor_model_parallel_world_size()
    tp_groups, _ = get_replica_groups(tp_size, get_sp_group().world_size)
    groups = FusedAttentionGroups(tp_groups=tp_groups if tp_size > 1 else (), sp_groups=())
    rope_zeros: dict[tuple[int, int], torch.Tensor] = {}
    installed = 0
    skip = set(stg_blocks)
    for index, block in enumerate(getattr(transformer, "transformer_blocks", [])):
        for name in names:
            ignore_mask = name in _TEXT_CROSS_NAMES and text_mask_is_zero
            attn = getattr(block, name, None)
            projection = getattr(attn, "to_q", None) or getattr(attn, "to_qkv", None)
            if attn is None or projection is None:
                continue
            if name in _TEXT_CROSS_NAMES and not text_mask_is_zero:
                continue
            if name == "audio_attn1" and index in skip:
                block._ltx2_stg_block = True
            device = projection.weight.device
            # The V2A path merges softmax partials, which the kernel returns ungated, so its
            # gate stays in torch.
            packed = pack_cross_attention(
                _host_view_cross(attn), fuse_gate=name != "video_to_audio_attn"
            ).to(device)
            # One RoPE zero buffer for each (heads, d_head) geometry, shared by the blocks.
            geometry = (packed.num_heads, packed.d_head // 2)
            if geometry not in rope_zeros:
                rope_zeros[geometry] = torch.zeros(
                    (packed.num_heads, _FUSED_CROSS_MAX_TOKENS, packed.d_head // 2),
                    dtype=packed.w_q.dtype,
                ).to(device)
            rope_zero = rope_zeros[geometry]
            setattr(
                block,
                f"_fused_{name}",
                {
                    "packed": packed,
                    "groups": groups,
                    "rope_zero": rope_zero,
                    "ignore_mask": ignore_mask,
                    "kv_sharded": name == "video_to_audio_attn" and get_sp_group().world_size > 1,
                },
            )
            installed += 1
    text_mask = ""
    if any(name in _TEXT_CROSS_NAMES for name in names):
        text_mask = ", text mask " + (
            "dropped (zero bias)" if text_mask_is_zero else "kept, text-cross unfused"
        )
    logger.info(
        "[NeuronLTX2] audio_cross_attention_ltx2 on %d cross-attentions %s (tp=%d%s)",
        installed,
        list(names),
        tp_size,
        text_mask,
    )
    return installed


def _host(t: torch.Tensor | None) -> torch.Tensor | None:
    """Return a detached host copy of ``t``, or None."""
    return t.detach().cpu() if t is not None else None


def _release_weight(linear: nn.Module) -> int:
    """Replace the weight of ``linear`` with an empty parameter and return the bytes freed.

    Allocate on the host, then move, because Neuron eager mode cannot create a device
    tensor. The vLLM parameter does not accept set_data with an empty device tensor.
    """
    weight = getattr(linear, "weight", None)
    if weight is None or weight.numel() == 0:
        return 0
    linear.weight = nn.Parameter(
        torch.empty(0, dtype=weight.dtype).to(weight.device), requires_grad=False
    )
    return weight.numel() * weight.element_size()


def _host_view_cross(attn):
    """Return a stand-in for ``attn`` with host copies of its tensors, for packing.

    ``attn`` is a cross-attention (``to_q``, ``to_k``, ``to_v``) or the audio
    self-attention (``to_q``, ``to_k``, ``to_v`` in vLLM-Omni 0.32, else ``to_qkv``).
    """
    from types import SimpleNamespace

    def _linear(m):
        return SimpleNamespace(weight=_host(m.weight), bias=_host(m.bias))

    gate = getattr(attn, "to_gate_logits", None)
    if getattr(attn, "to_q", None) is not None:
        to_q, to_k, to_v = _linear(attn.to_q), _linear(attn.to_k), _linear(attn.to_v)
    else:
        # A self-attention with one to_qkv: QKVParallelLinear stores this rank's weight as
        # [q; k; v].
        weight, bias = _host(attn.to_qkv.weight), _host(attn.to_qkv.bias)
        weights = weight.chunk(3, dim=0)
        biases = bias.chunk(3, dim=0) if bias is not None else (None, None, None)
        to_q, to_k, to_v = (SimpleNamespace(weight=w, bias=b) for w, b in zip(weights, biases))
    return SimpleNamespace(
        to_gate_logits=_linear(gate) if gate is not None else None,
        to_q=to_q,
        to_k=to_k,
        to_v=to_v,
        to_out=[SimpleNamespace(weight=_host(attn.to_out[0].weight))],
        norm_q=SimpleNamespace(weight=_host(attn.norm_q.weight), eps=attn.norm_q.eps),
        norm_k=SimpleNamespace(weight=_host(attn.norm_k.weight), eps=attn.norm_k.eps),
        head_dim=attn.head_dim,
    )


#: The attentions that can have a fused path. The output projection installer and the weight
#: release read this list.
_OPROJ_ATTN_NAMES = (
    "attn1",
    "attn2",
    "audio_attn1",
    "audio_attn2",
    "audio_to_video_attn",
    "video_to_audio_attn",
)


def install_fused_output_projections(transformer) -> int:
    """Route the output projection of each fused attention through ``output_projection_cte``.

    Only the attentions with a ``_fused_<name>`` entry on the block get the kernel. Run it
    eagerly, after the other kernel installers.

    Example::

        install_fused_output_projections(pipe.transformer)
    """
    from types import SimpleNamespace

    from vllm_omni_neuron.diffusion.models.ltx2.ltx2_fused_oproj import (
        output_projection_eligible,
        pack_output_projection,
    )

    installed = 0
    for block in getattr(transformer, "transformer_blocks", []):
        for name in _OPROJ_ATTN_NAMES:
            attn = getattr(block, name, None)
            if attn is None or getattr(block, f"_fused_{name}", None) is None:
                continue
            linear = attn.to_out[0]
            bias = getattr(linear, "bias", None)
            host = SimpleNamespace(weight=_host(linear.weight), bias=_host(bias))
            packed = pack_output_projection(host, d_head=attn.head_dim)
            if not output_projection_eligible(packed):
                continue
            attn._fused_oproj = packed.to(linear.weight.device)
            # The attention kernels check only the shape of w_o. Share the projection weight,
            # so that the device holds one copy of it.
            getattr(block, f"_fused_{name}")["packed"].w_o = attn._fused_oproj.weight_t
            installed += 1
    logger.info("[NeuronLTX2] output_projection_cte on %d attention output projections", installed)
    return installed


#: The error message when an attention needs its module path after the release of its weights.
_RELEASED_WEIGHTS_ERROR = (
    "The {name} of block {block} cannot use its fused kernel ({why}), and the pipeline "
    "released its module weights. Set VLLM_OMNI_NEURON_LTX2_RELEASE_FUSED_WEIGHTS=0 to keep "
    "the weights."
)


def release_weights_default(two_stage: bool = False) -> bool:
    """Return True when the pipeline releases the module weights of the fused attentions.

    An explicit VLLM_OMNI_NEURON_LTX2_RELEASE_FUSED_WEIGHTS has priority. The default is
    True on trn2 (24 GiB HBM for each core) and for the two-stage pipeline (two DiTs).
    There, the DiT, the text encoder and the video decode do not fit with two copies of
    the attention weights.

    Example::

        if release_weights_default(): release_fused_module_weights(pipe.transformer)
    """
    explicit = envs.VLLM_OMNI_NEURON_LTX2_RELEASE_FUSED_WEIGHTS
    if explicit is not None:
        return explicit
    if two_stage:
        return True
    return on_trn2()


def on_trn2() -> bool:
    """True when the platform target is trn2 (24 GiB HBM for each core).

    Example::

        skip = {0} if on_trn2() else set()
    """
    try:
        from vllm_omni_neuron.lite_compat import get_platform_target

        return get_platform_target().startswith("trn2")
    except Exception:  # no platform API (for example in CPU mode)
        logger.warning(
            "[NeuronLTX2] The platform target is unknown. The pipeline uses the "
            "non-trn2 defaults. Set VLLM_OMNI_NEURON_LTX2_VAE_SKIP_RANKS and "
            "VLLM_OMNI_NEURON_LTX2_RELEASE_FUSED_WEIGHTS to select other values."
        )
        return False


def release_fused_module_weights(transformer) -> int:
    """Free the module weights of each attention that a fused kernel runs.

    The kernels use packed copies: ``attention_ltx2`` (attn1), ``audio_cross_attention_ltx2``
    (the cross-attentions and the audio self-attention) and ``output_projection_cte`` (the
    output projection). The module Q/K/V weights, and the output weight when the output
    projection kernel is installed, are then a second copy. The biases, the norms and the
    gates stay. An unfused fallback of a released attention raises an error. The
    self-attentions of an STG block keep their weights, because the STG branch uses the
    module path. Run it after the kernel installers. Returns the number of bytes freed on
    each rank.

    Example::

        freed = release_fused_module_weights(pipe.transformer)
    """
    freed = 0
    for index, block in enumerate(getattr(transformer, "transformer_blocks", [])):
        block._ltx2_index = index
        for name in _OPROJ_ATTN_NAMES:
            attn = getattr(block, name, None)
            if attn is None or getattr(block, f"_fused_{name}", None) is None:
                continue
            if name in _STG_SELF_NAMES and getattr(block, "_ltx2_stg_block", False):
                continue
            for proj in ("to_qkv", "to_q", "to_k", "to_v"):
                if getattr(attn, proj, None) is not None:
                    freed += _release_weight(getattr(attn, proj))
            if getattr(attn, "_fused_oproj", None) is not None:
                freed += _release_weight(attn.to_out[0])
            attn._ltx2_weights_released = True
    logger.info(
        "[NeuronLTX2] released %.2f GiB of module attention weights on each rank", freed / 2**30
    )
    return freed


def install_fused_feed_forward(transformer) -> int:
    """Route the video and the audio FeedForward of each block through the hf_ffn kernel.

    Packs the weights once and releases the module weights, so the device holds one copy.
    Run it eagerly, after the weights are on the device.

    Example::

        install_fused_feed_forward(pipe.transformer)
    """
    from vllm_omni_neuron.diffusion.models.ltx2.ltx2_attention import can_run_kernel

    param = next(transformer.parameters())
    if not can_run_kernel(param):
        record_kernel_choice("ltx2_ffn", False, device_reason(param))
        return 0

    from vllm_omni_neuron.diffusion.models.ltx2.ltx2_fused_ffn import pack_feed_forward

    tp_size = get_tensor_model_parallel_world_size()
    installed = 0
    for block in getattr(transformer, "transformer_blocks", []):
        for name in ("ff", "audio_ff"):
            ff = getattr(block, name, None)
            if ff is None:
                continue
            device = ff.net[0].proj.weight.device
            # The fp8 precision gives the video FeedForward e4m3 weights. The audio
            # FeedForward stays bf16.
            fp8 = name == "ff" and ffn_fp8()
            setattr(block, f"_fused_{name}", pack_feed_forward(ff, tp_size, fp8=fp8).to(device))
            for linear in (ff.net[0].proj, ff.net[2]):
                _release_weight(linear)
            installed += 1
    logger.info(
        "[NeuronLTX2] hf_ffn kernel on %d FeedForwards (tp=%d, fp8 video FeedForward %s)",
        installed,
        tp_size,
        ffn_fp8(),
    )
    return installed


def _self_attention_qkv(attn) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return host copies of the ``[q; k; v]`` weight and bias of the self-attention ``attn``.

    vLLM-Omni 0.32 builds the video and audio self-attentions with separate ``to_q``,
    ``to_k`` and ``to_v`` projections, and earlier versions with one ``to_qkv``. For one TP
    rank, ``QKVParallelLinear`` stores ``[q; k; v]``. The rows of the three
    ``ColumnParallelLinear`` shards in that order give the same layout.

    Example::

        weight, bias = _self_attention_qkv(block.attn1)  # weight: [3 * inner_rank, D_model]
    """
    if getattr(attn, "to_qkv", None) is not None:
        return _host(attn.to_qkv.weight), _host(attn.to_qkv.bias)
    parts = (attn.to_q, attn.to_k, attn.to_v)
    weight = torch.cat([_host(part.weight) for part in parts], dim=0)
    biases = [_host(part.bias) for part in parts]
    bias = None if any(b is None for b in biases) else torch.cat(biases, dim=0)
    return weight, bias


def _self_attention_device(attn) -> torch.device:
    """Return the device of the QKV weight of the self-attention ``attn``."""
    projection = getattr(attn, "to_qkv", None)
    return (projection if projection is not None else attn.to_q).weight.device


def _host_view(attn):
    """Return a stand-in for the self-attention ``attn`` with host copies of its tensors.

    The stand-in always has one ``to_qkv`` (see ``_self_attention_qkv``).
    """
    from types import SimpleNamespace

    gate = getattr(attn, "to_gate_logits", None)
    qkv_weight, qkv_bias = _self_attention_qkv(attn)
    return SimpleNamespace(
        to_qkv=SimpleNamespace(weight=qkv_weight, bias=qkv_bias),
        to_out=[SimpleNamespace(weight=_host(attn.to_out[0].weight))],
        norm_q=SimpleNamespace(weight=_host(attn.norm_q.weight), eps=attn.norm_q.eps),
        norm_k=SimpleNamespace(weight=_host(attn.norm_k.weight), eps=attn.norm_k.eps),
        head_dim=attn.head_dim,
        to_gate_logits=(
            SimpleNamespace(weight=_host(gate.weight), bias=_host(getattr(gate, "bias", None)))
            if gate is not None
            else None
        ),
    )


def _install_gate(attn: nn.Module, dtype: torch.dtype | None = None) -> None:
    """Attach a per-channel gate projection to an existing ``LTX2Attention``.

    ltx-core stores one logit per head. ``load_weights`` expands it to one logit per
    channel, so the runtime op is one matmul with no ``repeat_interleave``. The expansion
    keeps the head order, so each TP rank gets the logits of its own heads.
    """
    if getattr(attn, "to_gate_logits", None) is not None:
        return
    # ColumnParallelLinear shards the full inner_dim across TP, as for to_q/to_k/to_v.
    attn.to_gate_logits = ColumnParallelLinear(
        attn.query_dim,
        attn.inner_dim,
        bias=True,
        gather_output=False,
        return_bias=False,
        params_dtype=dtype,
    )


# ---------------------------------------------------------------------------------
# 2. Block: 9-row AdaLN, prompt modulation, gated text cross-attn, STG threading
# ---------------------------------------------------------------------------------
class NeuronLTX2VideoTransformerBlock(LTX2VideoTransformerBlock):
    """Upstream block for the ltx-core keys ``cross_attention_adaln`` and ``apply_gated_attention``.

    ``__init__`` replaces the two 6-row modulation tables with 9-row tables. It also adds
    the prompt tables and the gate projections, and it sets the processor. ``forward``
    passes the STG masks to the self-attentions. All other submodules come from upstream.
    """

    def __init__(
        self,
        *args: Any,
        cross_attention_adaln: bool = False,
        apply_gated_attention: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)

        self.cross_attention_adaln = cross_attention_adaln

        v_dim = self.scale_shift_table.shape[1]
        a_dim = self.audio_scale_shift_table.shape[1]
        dtype = self.scale_shift_table.dtype

        if cross_attention_adaln:
            # Rows 0-5 keep upstream's meaning (msa shift/scale/gate, mlp shift/scale/gate);
            # rows 6-8 are the text cross-attention shift/scale/gate.
            self.scale_shift_table = nn.Parameter(torch.randn(9, v_dim, dtype=dtype) / v_dim**0.5)
            self.audio_scale_shift_table = nn.Parameter(
                torch.randn(9, a_dim, dtype=dtype) / a_dim**0.5
            )
            # This table modulates the text context before the K/V projection. Row 0 is the
            # shift, and row 1 is the scale.
            self.prompt_scale_shift_table = nn.Parameter(torch.randn(2, v_dim, dtype=dtype))
            self.audio_prompt_scale_shift_table = nn.Parameter(torch.randn(2, a_dim, dtype=dtype))

        for attn in (
            self.attn1,
            self.attn2,
            self.audio_attn1,
            self.audio_attn2,
            self.audio_to_video_attn,
            self.video_to_audio_attn,
        ):
            attn.set_processor(NeuronLTX2AudioVideoAttnProcessor())
            if apply_gated_attention:
                _install_gate(attn, dtype=dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        audio_hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        audio_encoder_hidden_states: torch.Tensor,
        temb: torch.Tensor,
        temb_audio: torch.Tensor,
        temb_ca_scale_shift: torch.Tensor,
        temb_ca_audio_scale_shift: torch.Tensor,
        temb_ca_gate: torch.Tensor,
        temb_ca_audio_gate: torch.Tensor,
        video_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
        audio_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
        ca_video_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
        ca_audio_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
        encoder_attention_mask: torch.Tensor | None = None,
        audio_encoder_attention_mask: torch.Tensor | None = None,
        a2v_cross_attention_mask: torch.Tensor | None = None,
        v2a_cross_attention_mask: torch.Tensor | None = None,
        temb_prompt: torch.Tensor | None = None,
        temb_prompt_audio: torch.Tensor | None = None,
        v_stg_mask: torch.Tensor | None = None,
        a_stg_mask: torch.Tensor | None = None,
        xmod_skip: torch.Tensor | None = None,
        temb_cond: torch.Tensor | None = None,
        token_keep: torch.Tensor | None = None,
        stg_skip: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forked from upstream ``LTX2VideoTransformerBlock.forward``.

        ``LTX-2.3:`` comments mark the divergences: the 9-row AdaLN, the modulated and
        gated text cross-attention, and the STG masks. The order of the sublayers also
        diverges. The audio self-attention comes before the video self-attention, v2a
        comes before a2v, and the audio FeedForward comes before the video FeedForward.
        The result does not change, because v2a and a2v read the same norms. On a fused
        path, the output projection also applies the AdaLN gate of the sublayer.

        Image-to-video: ``token_keep`` ``[B, T, 1]`` is 0 for the conditioned video tokens.
        These tokens take their video AdaLN values from ``temb_cond`` (timestep 0).

        ``stg_skip`` (the STG branch in an STG block): the video and the audio
        self-attentions give the V projection, and the attention does not run (see
        ``_stg_value_passthrough``). This is a Python value, so the ranks of the STG branch
        compile their own graph.
        """
        batch_size = hidden_states.size(0)

        # 1a. Audio self-attention first. It reads only the audio stream, so the compiler
        # can overlap it with the video self-attention.
        norm_audio_hidden_states = self.audio_norm1(audio_hidden_states)

        audio_ada = self.get_mod_params(self.audio_scale_shift_table, temb_audio, batch_size)
        (
            audio_shift_msa,
            audio_scale_msa,
            audio_gate_msa,
            audio_shift_mlp,
            audio_scale_mlp,
            audio_gate_mlp,
        ) = audio_ada[:6]
        norm_audio_hidden_states = _mod(norm_audio_hidden_states, audio_scale_msa, audio_shift_msa)

        attn_audio_hidden_states = self._run_audio_self(
            norm_audio_hidden_states, audio_rotary_emb, audio_gate_msa, a_stg_mask, stg_skip
        )
        audio_hidden_states = audio_hidden_states + attn_audio_hidden_states

        # 1b. Video self-attention
        norm_hidden_states = self.norm1(hidden_states)

        # LTX-2.3: 9 rows when cross_attention_adaln, else upstream's 6.
        ada = self.get_mod_params(self.scale_shift_table, temb, batch_size)
        if token_keep is not None:
            # Select per token between the rows at the step sigma and at timestep 0.
            ada_cond = self.get_mod_params(self.scale_shift_table, temb_cond, batch_size)
            keep = token_keep > 0.5
            ada = tuple(torch.where(keep, a, c) for a, c in zip(ada, ada_cond))
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = ada[:6]
        norm_hidden_states = _mod(norm_hidden_states, scale_msa, shift_msa)

        attn_hidden_states = self._run_video_self(
            hidden_states,
            norm_hidden_states,
            (scale_msa, shift_msa, gate_msa),
            video_rotary_emb,
            v_stg_mask,
            stg_skip,
            premodulated=token_keep is not None,
        )
        hidden_states = hidden_states + attn_hidden_states

        # 2. Video and Audio Cross-Attention with the text embeddings
        # LTX-2.3: with cross_attention_adaln, modulate the query and the text context,
        # and gate the result.
        if self.cross_attention_adaln:
            shift_ca, scale_ca, gate_ca = ada[6:9]
            norm_hidden_states = _mod(self.norm2(hidden_states), scale_ca, shift_ca)
            context = self._modulate_context(
                encoder_hidden_states, temb_prompt, self.prompt_scale_shift_table
            )
            attn_hidden_states = self._run_cross(
                "attn2",
                norm_hidden_states,
                context,
                None,
                None,
                attention_mask=encoder_attention_mask,
                out_gate=gate_ca,
            )
            hidden_states = hidden_states + attn_hidden_states
        else:
            norm_hidden_states = self.norm2(hidden_states)
            attn_hidden_states = self.attn2(
                norm_hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                query_rotary_emb=None,
                attention_mask=encoder_attention_mask,
            )
            hidden_states = hidden_states + attn_hidden_states

        if self.cross_attention_adaln:
            audio_shift_ca, audio_scale_ca, audio_gate_ca = audio_ada[6:9]
            norm_audio_hidden_states = _mod(
                self.audio_norm2(audio_hidden_states), audio_scale_ca, audio_shift_ca
            )
            audio_context = self._modulate_context(
                audio_encoder_hidden_states, temb_prompt_audio, self.audio_prompt_scale_shift_table
            )
            attn_audio_hidden_states = self._run_cross(
                "audio_attn2",
                norm_audio_hidden_states,
                audio_context,
                None,
                None,
                attention_mask=audio_encoder_attention_mask,
                out_gate=audio_gate_ca,
            )
            audio_hidden_states = audio_hidden_states + attn_audio_hidden_states
        else:
            norm_audio_hidden_states = self.audio_norm2(audio_hidden_states)
            attn_audio_hidden_states = self.audio_attn2(
                norm_audio_hidden_states,
                encoder_hidden_states=audio_encoder_hidden_states,
                query_rotary_emb=None,
                attention_mask=audio_encoder_attention_mask,
            )
            audio_hidden_states = audio_hidden_states + attn_audio_hidden_states

        # 3. Video-to-audio (v2a), then audio-to-video (a2v) cross-attention.
        norm_hidden_states = self.audio_to_video_norm(hidden_states)
        norm_audio_hidden_states = self.video_to_audio_norm(audio_hidden_states)

        video_ca_scale_shift_table = (
            self.video_a2v_cross_attn_scale_shift_table[:4, :].to(temb_ca_scale_shift.dtype)
            + temb_ca_scale_shift.reshape(batch_size, temb_ca_scale_shift.shape[1], 4, -1)
        ).unbind(dim=2)
        video_ca_gate = (
            self.video_a2v_cross_attn_scale_shift_table[4:, :].to(temb_ca_gate.dtype)
            + temb_ca_gate.reshape(batch_size, temb_ca_gate.shape[1], 1, -1)
        ).unbind(dim=2)

        video_a2v_ca_scale, video_a2v_ca_shift, video_v2a_ca_scale, video_v2a_ca_shift = (
            video_ca_scale_shift_table
        )
        a2v_gate = video_ca_gate[0].squeeze(2)

        audio_ca_scale_shift_table = (
            self.audio_a2v_cross_attn_scale_shift_table[:4, :].to(temb_ca_audio_scale_shift.dtype)
            + temb_ca_audio_scale_shift.reshape(
                batch_size, temb_ca_audio_scale_shift.shape[1], 4, -1
            )
        ).unbind(dim=2)
        audio_ca_gate = (
            self.audio_a2v_cross_attn_scale_shift_table[4:, :].to(temb_ca_audio_gate.dtype)
            + temb_ca_audio_gate.reshape(batch_size, temb_ca_audio_gate.shape[1], 1, -1)
        ).unbind(dim=2)

        audio_a2v_ca_scale, audio_a2v_ca_shift, audio_v2a_ca_scale, audio_v2a_ca_shift = (
            audio_ca_scale_shift_table
        )
        v2a_gate = audio_ca_gate[0].squeeze(2)

        mod_norm_hidden_states = _mod(
            norm_hidden_states, video_v2a_ca_scale.squeeze(2), video_v2a_ca_shift.squeeze(2)
        )
        mod_norm_audio_hidden_states = _mod(
            norm_audio_hidden_states, audio_v2a_ca_scale.squeeze(2), audio_v2a_ca_shift.squeeze(2)
        )

        # Modality guidance: xmod_skip is a [B,1,1] mask (1=keep, 0=skip). A zero removes
        # the audio-video coupling for that batch row (the isolated-modality pass).
        v2a_out_gate = v2a_gate if xmod_skip is None else v2a_gate * xmod_skip
        v2a_attn_hidden_states = self._run_cross(
            "video_to_audio_attn",
            mod_norm_audio_hidden_states,
            mod_norm_hidden_states,
            ca_audio_rotary_emb,
            ca_video_rotary_emb,
            attention_mask=v2a_cross_attention_mask,
            out_gate=v2a_out_gate,
        )
        audio_hidden_states = audio_hidden_states + v2a_attn_hidden_states

        mod_norm_hidden_states = _mod(
            norm_hidden_states, video_a2v_ca_scale.squeeze(2), video_a2v_ca_shift.squeeze(2)
        )
        mod_norm_audio_hidden_states = _mod(
            norm_audio_hidden_states, audio_a2v_ca_scale.squeeze(2), audio_a2v_ca_shift.squeeze(2)
        )

        a2v_out_gate = a2v_gate if xmod_skip is None else a2v_gate * xmod_skip
        a2v_attn_hidden_states = self._run_cross(
            "audio_to_video_attn",
            mod_norm_hidden_states,
            mod_norm_audio_hidden_states,
            ca_video_rotary_emb,
            ca_audio_rotary_emb,
            attention_mask=a2v_cross_attention_mask,
            out_gate=a2v_out_gate,
        )
        hidden_states = hidden_states + a2v_attn_hidden_states

        # 4. Audio FeedForward, then video FeedForward, with the hf_ffn kernel when installed.
        norm_audio_hidden_states = _mod(
            self.audio_norm3(audio_hidden_states), audio_scale_mlp, audio_shift_mlp
        )
        audio_hidden_states = (
            audio_hidden_states
            + self._run_ff("audio_ff", norm_audio_hidden_states) * audio_gate_mlp
        )

        norm_hidden_states = _mod(self.norm3(hidden_states), scale_mlp, shift_mlp)
        hidden_states = hidden_states + self._run_ff("ff", norm_hidden_states) * gate_mlp

        return hidden_states, audio_hidden_states

    def _run_audio_self(
        self,
        norm_audio_hidden_states: torch.Tensor,
        audio_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None,
        audio_gate_msa: torch.Tensor,
        a_stg_mask: torch.Tensor | None,
        stg_skip: bool,
    ) -> torch.Tensor:
        """Run the audio self-attention (``audio_attn1``) and apply its AdaLN gate.

        The STG branch of an STG block (``stg_skip``) gives the V projection. The fused
        kernel runs when ``_use_fused_self_attention`` allows it. Else the module path runs
        and blends with the STG mask.
        """
        fused = getattr(self, "_fused_audio_attn1", None)
        if stg_skip:
            # LTX-2.3: the STG branch uses the V projection.
            if fused is not None:
                record_kernel_choice(
                    "ltx2_audio_cross",
                    False,
                    "audio_attn1: STG branch: the V projection replaces the attention",
                    by_design=True,
                )
            return (
                _stg_value_passthrough(self.audio_attn1, norm_audio_hidden_states) * audio_gate_msa
            )
        if fused is not None:
            if _use_fused_self_attention(self, a_stg_mask):
                # The STG mask here is None or all ones.
                record_kernel_choice("ltx2_audio_cross", True, "audio_attn1: eligible")
                return _fused_cross_forward(
                    self.audio_attn1,
                    fused,
                    norm_audio_hidden_states,
                    norm_audio_hidden_states,
                    audio_rotary_emb,
                    audio_rotary_emb,
                    out_gate=audio_gate_msa,
                )  # gated in _output_projection
            record_kernel_choice(
                "ltx2_audio_cross",
                False,
                "audio_attn1: STG mask in an STG block: the kernel has no STG blend",
                by_design=True,
            )
        return (
            self.audio_attn1(
                hidden_states=norm_audio_hidden_states,
                encoder_hidden_states=None,
                query_rotary_emb=audio_rotary_emb,
                stg_mask=a_stg_mask,  # LTX-2.3
            )
            * audio_gate_msa
        )

    def _run_video_self(
        self,
        hidden_states: torch.Tensor,
        norm_hidden_states: torch.Tensor,
        ada_msa: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        video_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None,
        v_stg_mask: torch.Tensor | None,
        stg_skip: bool,
        premodulated: bool = False,
    ) -> torch.Tensor:
        """Run the video self-attention (``attn1``) and apply its AdaLN gate.

        ``ada_msa`` is ``(scale, shift, gate)`` of the AdaLN rows. The STG branch of an STG
        block (``stg_skip``) gives the V projection. The ``attention_ltx2`` kernel runs when
        ``_use_fused_self_attention`` allows it and the shard is eligible. Else the module
        path runs and blends with the STG mask.
        """
        scale_msa, shift_msa, gate_msa = ada_msa
        fused = getattr(self, "_fused_attn1", None)
        if stg_skip:
            # LTX-2.3: the STG branch uses the V projection.
            if fused is not None:
                record_kernel_choice(
                    "ltx2_video_self_attention",
                    False,
                    "STG branch: the V projection replaces the attention",
                    by_design=True,
                )
            return _stg_value_passthrough(self.attn1, norm_hidden_states) * gate_msa
        if fused is not None:
            if not _use_fused_self_attention(self, v_stg_mask):
                record_kernel_choice(
                    "ltx2_video_self_attention",
                    False,
                    "STG mask in an STG block: the kernel has no STG blend",
                    by_design=True,
                )
            elif _fused_attn1_eligible(hidden_states, video_rotary_emb):
                return _fused_attn1_forward(
                    self.attn1,
                    fused,
                    hidden_states,
                    norm_hidden_states,
                    scale_msa,
                    shift_msa,
                    video_rotary_emb,
                    out_gate=gate_msa,
                    premodulated=premodulated,
                )  # gated in _output_projection
        if getattr(self.attn1, "_ltx2_weights_released", False):
            raise ValueError(
                _RELEASED_WEIGHTS_ERROR.format(
                    name="attn1",
                    block=getattr(self, "_ltx2_index", "?"),
                    why=f"query shard {tuple(hidden_states.shape)}",
                )
            )
        return (
            self.attn1(
                hidden_states=norm_hidden_states,
                encoder_hidden_states=None,
                query_rotary_emb=video_rotary_emb,
                stg_mask=v_stg_mask,  # LTX-2.3: STG blends inside the processor
            )
            * gate_msa
        )

    def _run_cross(
        self, name, hidden_q, hidden_kv, q_rope, k_rope, attention_mask=None, out_gate=None
    ):
        """Run the cross-attention ``name`` through the audio cross-attention kernel when
        it is installed for this block, else through the module.

        Each decision of an installed kernel reports through ``record_kernel_choice``.
        """
        fused = getattr(self, f"_fused_{name}", None)
        attn = getattr(self, name)
        if fused is None:
            why = "the kernel is not installed"
        elif attention_mask is not None and not fused["ignore_mask"]:
            why = "an attention mask"
            record_kernel_choice(
                "ltx2_audio_cross",
                False,
                f"{name}: attention mask: the kernel takes no mask",
                by_design=True,
            )
        # The RoPE zero buffer of the kernel covers _FUSED_CROSS_MAX_TOKENS tokens.
        elif q_rope is not None and hidden_q.shape[1] > _FUSED_CROSS_MAX_TOKENS:
            why = f"more than {_FUSED_CROSS_MAX_TOKENS} RoPE query tokens"
            record_kernel_choice("ltx2_audio_cross", False, f"{name}: {why}")
        elif k_rope is not None and hidden_kv.shape[1] > _FUSED_CROSS_MAX_TOKENS:
            why = f"more than {_FUSED_CROSS_MAX_TOKENS} RoPE key tokens"
            record_kernel_choice("ltx2_audio_cross", False, f"{name}: {why}")
        else:
            record_kernel_choice("ltx2_audio_cross", True, f"{name}: eligible")
            return _fused_cross_forward(attn, fused, hidden_q, hidden_kv, q_rope, k_rope, out_gate)
        if getattr(attn, "_ltx2_weights_released", False):
            raise ValueError(
                _RELEASED_WEIGHTS_ERROR.format(
                    name=name,
                    block=getattr(self, "_ltx2_index", "?"),
                    why=why,
                )
            )
        out = attn(
            hidden_q,
            encoder_hidden_states=hidden_kv,
            query_rotary_emb=q_rope,
            key_rotary_emb=k_rope,
            attention_mask=attention_mask,
        )
        return out if out_gate is None else out * out_gate

    def _run_ff(self, name: str, x: torch.Tensor) -> torch.Tensor:
        """Run the FeedForward ``name`` through the hf_ffn kernel when it is installed."""
        packed = getattr(self, f"_fused_{name}", None)
        if packed is None:
            return getattr(self, name)(x)
        from vllm_omni_neuron.diffusion.models.ltx2.ltx2_fused_ffn import (
            feed_forward_eligible,
            fused_feed_forward,
        )

        if not feed_forward_eligible(x, packed):
            # The installer released the module weights, so there is no torch fallback.
            raise ValueError(
                f"The hf_ffn kernel does not accept the {name} input of shape {tuple(x.shape)}. "
                "Set VLLM_NEURON_DISABLE_NKI_KERNELS=1 to use the torch FeedForward."
            )
        return fused_feed_forward(x, packed)

    @staticmethod
    def _modulate_context(
        context: torch.Tensor, temb_prompt: torch.Tensor | None, table: torch.Tensor
    ) -> torch.Tensor:
        """Return ``context * (1 + scale_kv) + shift_kv``.

        Return ``context`` when ``temb_prompt`` is None. The table row order is (shift, scale),
        as in the ltx-core checkpoint.
        """
        if temb_prompt is None:
            return context
        dim = table.shape[1]
        shift_kv = temb_prompt[..., :dim] + table[0:1]
        scale_kv = temb_prompt[..., dim : 2 * dim] + table[1:2]
        return _mod(context, scale_kv, shift_kv)


# ---------------------------------------------------------------------------------
# 3. Transformer: prompt AdaLN, crossed AV conditioning, STG mask threading
# ---------------------------------------------------------------------------------
class NeuronLTX2VideoTransformer3DModel(LTX2VideoTransformer3DModel):
    """Upstream transformer, adapted to the raw ltx-2.3 checkpoint.

    ``__init__`` accepts the ltx-core config keys, so the ``inspect.signature`` filter of
    ``create_transformer_from_config`` does not drop them.
    """

    @staticmethod
    def _build_sp_plan(rope_type: str) -> dict[str, Any]:
        """Return the video-only sequence-parallel plan.

        Upstream also shards only the video stream. Shard the video latent and
        ``video_token_keep``, and gather ``proj_out``. The plan does not shard the video RoPE,
        because the RoPE cache of the pipeline gives the tables of each rank
        (``install_rope_table_cache``). Thus ``rope_type`` does not change the plan. Audio and
        text stay full on each rank. The audio sequence is short and is not divisible by
        sp_size. Only attn1 and video_to_audio_attn read K/V from the video shard. Their
        fused paths, or ``ltx2_attention._neuron_run_local_attention``, do the SP
        communication.
        """
        from vllm_omni.diffusion.distributed.sp_plan import (
            SequenceParallelInput,
            SequenceParallelOutput,
        )

        plan = {
            "": {
                "hidden_states": SequenceParallelInput(
                    split_dim=1, expected_dims=3, split_output=False
                ),
                # Image-to-video: the per-token selector follows the video tokens.
                "video_token_keep": SequenceParallelInput(
                    split_dim=1, expected_dims=3, split_output=False
                ),
            },
            "proj_out": SequenceParallelOutput(gather_dim=1, expected_dims=3),
        }
        return plan

    def __init__(
        self,
        *args: Any,
        cross_attention_adaln: bool = False,
        apply_gated_attention: bool = False,
        av_ca_timestep_scale_multiplier: int | None = None,
        **kwargs: Any,
    ) -> None:
        # Translate the ltx-core spelling into upstream's key.
        if av_ca_timestep_scale_multiplier is not None:
            kwargs["cross_attn_timestep_scale_multiplier"] = av_ca_timestep_scale_multiplier

        super().__init__(*args, **kwargs)

        # Register the TP/CP replica-group partitions before the first collective. The
        # Neuron backend needs them for SPMD compilation. Without them, compilation fails
        # with "replica id #N not seen in replica groups".
        register_replica_groups(
            tp_size=get_tensor_model_parallel_world_size(),
            cp_size=get_sp_group().world_size,
        )

        self.config.cross_attention_adaln = cross_attention_adaln
        self.config.apply_gated_attention = apply_gated_attention
        if av_ca_timestep_scale_multiplier is not None:
            self.config.av_ca_timestep_scale_multiplier = av_ca_timestep_scale_multiplier

        inner_dim = self.config.num_attention_heads * self.config.attention_head_dim
        audio_inner_dim = (
            self.config.audio_num_attention_heads * self.config.audio_attention_head_dim
        )

        # With cross_attention_adaln, each block takes 9 modulation params, not 6.
        if cross_attention_adaln:
            self.time_embed = LTX2AdaLayerNormSingle(
                inner_dim, num_mod_params=9, use_additional_conditions=False
            )
            self.audio_time_embed = LTX2AdaLayerNormSingle(
                audio_inner_dim, num_mod_params=9, use_additional_conditions=False
            )
            # Prompt (text-context) modulation: 2 params, shift and scale.
            self.prompt_time_embed = LTX2AdaLayerNormSingle(
                inner_dim, num_mod_params=2, use_additional_conditions=False
            )
            self.audio_prompt_time_embed = LTX2AdaLayerNormSingle(
                audio_inner_dim, num_mod_params=2, use_additional_conditions=False
            )

        # Swap in blocks that carry the extra tables, gate params, and STG threading.
        self.transformer_blocks = nn.ModuleList(
            [
                NeuronLTX2VideoTransformerBlock(
                    dim=inner_dim,
                    num_attention_heads=self.config.num_attention_heads,
                    attention_head_dim=self.config.attention_head_dim,
                    cross_attention_dim=self.config.cross_attention_dim,
                    audio_dim=audio_inner_dim,
                    audio_num_attention_heads=self.config.audio_num_attention_heads,
                    audio_attention_head_dim=self.config.audio_attention_head_dim,
                    audio_cross_attention_dim=self.config.audio_cross_attention_dim,
                    qk_norm=self.config.qk_norm,
                    activation_fn=self.config.activation_fn,
                    attention_bias=self.config.attention_bias,
                    attention_out_bias=self.config.attention_out_bias,
                    eps=self.config.norm_eps,
                    elementwise_affine=self.config.norm_elementwise_affine,
                    rope_type=self.config.rope_type,
                    cross_attention_adaln=cross_attention_adaln,
                    apply_gated_attention=apply_gated_attention,
                )
                for _ in range(self.config.num_layers)
            ]
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        audio_hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        audio_encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        audio_timestep: torch.Tensor | None = None,
        encoder_attention_mask: torch.Tensor | None = None,
        audio_encoder_attention_mask: torch.Tensor | None = None,
        num_frames: int | None = None,
        height: int | None = None,
        width: int | None = None,
        fps: float = 24.0,
        audio_num_frames: int | None = None,
        video_coords: torch.Tensor | None = None,
        audio_coords: torch.Tensor | None = None,
        attention_kwargs: dict[str, Any] | None = None,
        return_dict: bool = True,
        v_stg_perturbation_mask: torch.Tensor | None = None,
        a_stg_perturbation_mask: torch.Tensor | None = None,
        xmod_skip_mask: torch.Tensor | None = None,
        video_token_keep: torch.Tensor | None = None,
        video_cond_temb: torch.Tensor | None = None,
        video_cond_embedded: torch.Tensor | None = None,
        dit_out: tuple[torch.Tensor, torch.Tensor] | None = None,
        stg_skip_blocks: tuple[int, ...] = (),
    ) -> Any:
        """Forked from upstream ``LTX2VideoTransformer3DModel.forward``.

        ``LTX-2.3:`` comments mark the divergences: the crossed AV-cross conditioning, the
        prompt-modulation temb, and the per-layer STG masks. The caller must scale
        ``timestep`` by ``timestep_scale_multiplier``.

        Image-to-video: ``video_token_keep`` ``[B, Tv, 1]`` is 0 for the conditioned video
        tokens. These tokens use ``video_cond_temb`` and ``video_cond_embedded`` (the
        ``time_embed`` outputs at timestep 0) for the video AdaLN and the output
        modulation. The SP plan shards ``video_token_keep`` as the video tokens.

        ``dit_out`` ``(video, audio)``: buffers of the output shapes. The forward writes the
        outputs into them and returns them, so that the outputs keep their device addresses
        from step to step (see ``pipeline_ltx2._StableDitIO``).

        ``stg_skip_blocks``: the STG branch, without the STG masks. These blocks replace the
        video and the audio self-attention with the V projection.
        """
        audio_timestep = audio_timestep if audio_timestep is not None else timestep

        if encoder_attention_mask is not None and encoder_attention_mask.ndim == 2:
            encoder_attention_mask = (1 - encoder_attention_mask.to(hidden_states.dtype)) * -10000.0
            encoder_attention_mask = encoder_attention_mask.unsqueeze(1)

        if audio_encoder_attention_mask is not None and audio_encoder_attention_mask.ndim == 2:
            audio_encoder_attention_mask = (
                1 - audio_encoder_attention_mask.to(audio_hidden_states.dtype)
            ) * -10000.0
            audio_encoder_attention_mask = audio_encoder_attention_mask.unsqueeze(1)

        batch_size = hidden_states.size(0)

        # 1. RoPE
        if video_coords is None:
            video_coords = self.rope.prepare_video_coords(
                batch_size, num_frames, height, width, hidden_states.device, fps=fps
            )
        if audio_coords is None:
            audio_coords = self.audio_rope.prepare_audio_coords(
                batch_size, audio_num_frames, audio_hidden_states.device
            )

        video_rotary_emb = self.rope(video_coords, device=hidden_states.device)
        audio_rotary_emb = self.audio_rope(audio_coords, device=audio_hidden_states.device)
        video_cross_attn_rotary_emb = self.cross_attn_rope(
            video_coords[:, 0:1, :], device=hidden_states.device
        )
        audio_cross_attn_rotary_emb = self.cross_attn_audio_rope(
            audio_coords[:, 0:1, :], device=audio_hidden_states.device
        )

        # 2. Patchify input projections
        hidden_states = self.proj_in(hidden_states)
        audio_hidden_states = self.audio_proj_in(audio_hidden_states)

        # 3. Timestep embeddings and modulation params
        gate_scale = (
            self.config.cross_attn_timestep_scale_multiplier / self.config.timestep_scale_multiplier
        )

        v_sigma = timestep.flatten()
        a_sigma = audio_timestep.flatten()

        temb, embedded_timestep = self.time_embed(
            v_sigma, batch_size=batch_size, hidden_dtype=hidden_states.dtype
        )
        temb = temb.view(batch_size, -1, temb.size(-1))
        embedded_timestep = embedded_timestep.view(batch_size, -1, embedded_timestep.size(-1))

        temb_audio, audio_embedded_timestep = self.audio_time_embed(
            a_sigma, batch_size=batch_size, hidden_dtype=audio_hidden_states.dtype
        )
        temb_audio = temb_audio.view(batch_size, -1, temb_audio.size(-1))
        audio_embedded_timestep = audio_embedded_timestep.view(
            batch_size, -1, audio_embedded_timestep.size(-1)
        )

        # LTX-2.3: prompt modulation params. Each modality uses its own sigma (not crossed).
        temb_prompt = temb_prompt_audio = None
        if self.config.cross_attention_adaln:
            temb_prompt, _ = self.prompt_time_embed(
                v_sigma, batch_size=batch_size, hidden_dtype=hidden_states.dtype
            )
            temb_prompt = temb_prompt.view(batch_size, -1, temb_prompt.size(-1))
            temb_prompt_audio, _ = self.audio_prompt_time_embed(
                a_sigma, batch_size=batch_size, hidden_dtype=audio_hidden_states.dtype
            )
            temb_prompt_audio = temb_prompt_audio.view(batch_size, -1, temb_prompt_audio.size(-1))

        # LTX-2.3: crossed AV-cross conditioning. The audio sigma drives the video
        # cross-attention params, and the video sigma drives the audio ones.
        video_cross_attn_scale_shift, _ = self.av_cross_attn_video_scale_shift(
            a_sigma, batch_size=batch_size, hidden_dtype=hidden_states.dtype
        )
        video_cross_attn_a2v_gate, _ = self.av_cross_attn_video_a2v_gate(
            a_sigma * gate_scale if gate_scale != 1.0 else a_sigma,
            batch_size=batch_size,
            hidden_dtype=hidden_states.dtype,
        )
        video_cross_attn_scale_shift = video_cross_attn_scale_shift.view(
            batch_size, -1, video_cross_attn_scale_shift.shape[-1]
        )
        video_cross_attn_a2v_gate = video_cross_attn_a2v_gate.view(
            batch_size, -1, video_cross_attn_a2v_gate.shape[-1]
        )

        audio_cross_attn_scale_shift, _ = self.av_cross_attn_audio_scale_shift(
            v_sigma, batch_size=batch_size, hidden_dtype=audio_hidden_states.dtype
        )
        audio_cross_attn_v2a_gate, _ = self.av_cross_attn_audio_v2a_gate(
            v_sigma * gate_scale if gate_scale != 1.0 else v_sigma,
            batch_size=batch_size,
            hidden_dtype=audio_hidden_states.dtype,
        )
        audio_cross_attn_scale_shift = audio_cross_attn_scale_shift.view(
            batch_size, -1, audio_cross_attn_scale_shift.shape[-1]
        )
        audio_cross_attn_v2a_gate = audio_cross_attn_v2a_gate.view(
            batch_size, -1, audio_cross_attn_v2a_gate.shape[-1]
        )

        # 4. Prompt embeddings
        # LTX-2.3: the caption projection is in the connectors, so the DiT can have no
        # caption_projection (use_prompt_embeddings=False, see _build_transformer).
        if hasattr(self, "caption_projection"):
            encoder_hidden_states = self.caption_projection(encoder_hidden_states)
        encoder_hidden_states = encoder_hidden_states.view(batch_size, -1, hidden_states.size(-1))
        if hasattr(self, "audio_caption_projection"):
            audio_encoder_hidden_states = self.audio_caption_projection(audio_encoder_hidden_states)
        audio_encoder_hidden_states = audio_encoder_hidden_states.view(
            batch_size, -1, audio_hidden_states.size(-1)
        )

        # 5. Transformer blocks
        for idx, block in enumerate(self.transformer_blocks):
            hidden_states, audio_hidden_states = block(
                hidden_states,
                audio_hidden_states,
                encoder_hidden_states,
                audio_encoder_hidden_states,
                temb,
                temb_audio,
                video_cross_attn_scale_shift,
                audio_cross_attn_scale_shift,
                video_cross_attn_a2v_gate,
                audio_cross_attn_v2a_gate,
                video_rotary_emb,
                audio_rotary_emb,
                video_cross_attn_rotary_emb,
                audio_cross_attn_rotary_emb,
                encoder_attention_mask,
                audio_encoder_attention_mask,
                temb_prompt=temb_prompt,
                temb_prompt_audio=temb_prompt_audio,
                # LTX-2.3: masks are [num_layers, B, 1, 1]; each block gets its own row.
                v_stg_mask=_stg_row(v_stg_perturbation_mask, idx),
                a_stg_mask=_stg_row(a_stg_perturbation_mask, idx),
                xmod_skip=xmod_skip_mask,  # per-batch [B,1,1]; same for every block
                temb_cond=video_cond_temb,
                token_keep=video_token_keep,
                stg_skip=idx in stg_skip_blocks,  # LTX-2.3: the STG branch, see the block
            )

        # 6. Output layers: the upstream body, plus the image-to-video selection and the
        # fp32 modulation.
        scale_shift_values = self.scale_shift_table[None, None] + embedded_timestep[:, :, None]
        shift, scale = scale_shift_values[:, :, 0], scale_shift_values[:, :, 1]
        if video_token_keep is not None:
            cond_values = self.scale_shift_table[None, None] + video_cond_embedded[:, :, None]
            keep = video_token_keep > 0.5
            shift = torch.where(keep, shift, cond_values[:, :, 0])
            scale = torch.where(keep, scale, cond_values[:, :, 1])
        hidden_states = _mod(self.norm_out(hidden_states), scale, shift)
        output = self.proj_out(hidden_states)

        audio_scale_shift_values = (
            self.audio_scale_shift_table[None, None] + audio_embedded_timestep[:, :, None]
        )
        audio_shift, audio_scale = (
            audio_scale_shift_values[:, :, 0],
            audio_scale_shift_values[:, :, 1],
        )
        audio_hidden_states = _mod(
            self.audio_norm_out(audio_hidden_states), audio_scale, audio_shift
        )
        audio_output = self.audio_proj_out(audio_hidden_states)

        if dit_out is not None and all(
            b.shape == o.shape and b.dtype == o.dtype
            for b, o in zip(dit_out, (output, audio_output))
        ):
            dit_out[0].copy_(output)
            dit_out[1].copy_(audio_output)
            output, audio_output = dit_out

        if not return_dict:
            return (output, audio_output)
        return AudioVisualModelOutput(sample=output, audio_sample=audio_output)

    # -----------------------------------------------------------------------------
    # 4. ltx-core -> upstream checkpoint naming
    # -----------------------------------------------------------------------------
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Rename ltx-core keys to this module's names, then call upstream's loader.

        Upstream does the QKV fusion and the TP sharding. The gate weight has one row per
        head. This function repeats each row ``dim_head`` times before the TP sharding, so
        each rank gets the rows of its own heads.
        """
        dim_head = self.config.attention_head_dim
        audio_dim_head = self.config.audio_attention_head_dim

        # Upstream's loader logs a warning for each name that it does not own.
        # The ltx-core file also holds VAE and text-encoder tensors, so filter
        # the unknown keys here. Add the unfused QKV names, because upstream
        # fuses them after this generator.
        known = {n for n, _ in self.named_parameters()}
        unfused = {
            n.replace(fused, fused.replace(".to_qkv", split))
            for n in known
            for fused in (".attn1.to_qkv", ".audio_attn1.to_qkv")
            if fused in n
            for split in (".to_q", ".to_k", ".to_v")
        }
        known |= unfused
        skipped: list[str] = []

        def translated() -> Iterable[tuple[str, torch.Tensor]]:
            for name, weight in weights:
                new_name = _rename_ltx_core_key(name)
                if new_name not in known:
                    skipped.append(name)
                    continue
                if ".to_gate_logits." in new_name:
                    # Expand per-head to per-channel. dim=0 is the head dim of both the
                    # weight and the bias.
                    per_head = audio_dim_head if _is_audio_side(new_name) else dim_head
                    weight = weight.repeat_interleave(per_head, dim=0)
                yield new_name, weight

        loaded = super().load_weights(translated())
        # Report params that got no weight and stay at random init. The base loader does
        # not report them. Group them by suffix to show a systematic rename gap.
        real = {n for n, _ in self.named_parameters()}
        uninit = sorted(real - set(loaded or ()))
        if uninit:
            from collections import Counter

            suffix = Counter(".".join(n.split(".")[-3:]) for n in uninit)
            logger.warning(
                "[NeuronLTX2] %d transformer parameters got no checkpoint weight and keep their "
                "random values. Suffixes: %s. Examples: %s. Add the missing ltx-core names to "
                "_LTX_CORE_RENAMES.",
                len(uninit),
                dict(suffix.most_common(15)),
                uninit[:8],
            )
        else:
            logger.info(
                "[NeuronLTX2] transformer: all %d params initialized from checkpoint", len(real)
            )
        if skipped:
            logger.info(
                "[NeuronLTX2] loaded %d transformer tensors; skipped %d not owned by the "
                "DiT (e.g. %s)",
                len(loaded),
                len(skipped),
                ", ".join(skipped[:3]),
            )
        return loaded


def _stg_row(mask: torch.Tensor | None, idx: int) -> torch.Tensor | None:
    """Row ``idx`` of a ``[num_layers, B, 1, 1]`` STG mask, or None when STG is off."""
    if mask is None:
        return None
    return mask[idx]


def _is_audio_side(name: str) -> bool:
    """Return True when the attention has the audio head_dim.

    The head_dim sets the gate expansion factor, so the query stream does not decide the
    side. For example, the a2v query is video, but the a2v heads have the audio head_dim,
    so ``to_out`` takes the audio width. ``audio_embeddings_connector`` blocks are
    ``attn1`` but have the audio head_dim (64, not 128). ``load_weights`` drops the
    connector keys before it calls this function, so a model load does not reach the
    connector case.
    """
    return (
        ".audio_attn" in name
        or ".video_to_audio_attn" in name
        or ".audio_to_video_attn" in name
        or "audio_embeddings_connector." in name
    )


# ltx-core name -> upstream name, for keys whose spelling differs. Everything not listed
# shares a name with upstream and passes through unchanged.
_LTX_CORE_RENAMES: tuple[tuple[str, str], ...] = (
    # QK-norm, for all attentions. Without these renames, the QK-norm weights stay at
    # random init and the video is incoherent.
    (".q_norm.", ".norm_q."),
    (".k_norm.", ".norm_k."),
    ("patchify_proj.", "proj_in."),
    ("audio_patchify_proj.", "audio_proj_in."),
    ("adaln_single.", "time_embed."),
    ("audio_adaln_single.", "audio_time_embed."),
    ("prompt_adaln_single.", "prompt_time_embed."),
    ("audio_prompt_adaln_single.", "audio_prompt_time_embed."),
    ("av_ca_video_scale_shift_adaln_single.", "av_cross_attn_video_scale_shift."),
    ("av_ca_audio_scale_shift_adaln_single.", "av_cross_attn_audio_scale_shift."),
    ("av_ca_a2v_gate_adaln_single.", "av_cross_attn_video_a2v_gate."),
    ("av_ca_v2a_gate_adaln_single.", "av_cross_attn_audio_v2a_gate."),
    ("scale_shift_table_a2v_ca_video", "video_a2v_cross_attn_scale_shift_table"),
    ("scale_shift_table_a2v_ca_audio", "audio_a2v_cross_attn_scale_shift_table"),
)


def _rename_ltx_core_key(name: str) -> str:
    """Map one ltx-core checkpoint key onto this module's parameter name.

    Strips the checkpoint prefix and applies the rename table. The caller filters keys
    that this transformer does not own.
    """
    if name.startswith(LTX_CORE_PREFIX + "."):
        name = name[len(LTX_CORE_PREFIX) + 1 :]
    elif name.startswith("transformer."):
        name = name[len("transformer.") :]

    # Try the longest pattern first, so that audio_prompt_adaln_single wins over
    # prompt_adaln_single.
    for src, dst in sorted(_LTX_CORE_RENAMES, key=lambda kv: -len(kv[0])):
        if src in name:
            return name.replace(src, dst)
    return name


def install_global_qk_norm(transformer) -> int:
    """Make the Q/K RMSNorm use the global RMS across all heads under TP.

    LTX-2 normalizes Q and K across all heads. This checkpoint sets ``qk_norm`` to
    ``"rms_norm"``, so upstream builds a per-rank ``torch.nn.RMSNorm`` with no all-reduce.
    The softmax then becomes too flat, and the error increases with the key count.

    Replace each plain norm with ``TensorParallelRMSNorm`` and copy its weight. The
    parameter names do not change, so the call can come before or after
    ``load_weights``. With TP 1, or on a second call, the function replaces nothing.
    Return the number of replaced norms.

    Example::

        install_global_qk_norm(pipe.transformer)  # before load_weights, as the pipeline does
    """
    # Import at call time, so that the unit tests can patch these names.
    from vllm.distributed import get_tensor_model_parallel_world_size
    from vllm_omni.diffusion.models.ltx2.ltx2_transformer import (
        LTX2Attention,
        TensorParallelRMSNorm,
    )

    tp_size = get_tensor_model_parallel_world_size()
    if tp_size <= 1:
        return 0

    replaced = 0
    for module in transformer.modules():
        if not isinstance(module, LTX2Attention):
            continue
        for name in ("norm_q", "norm_k"):
            norm = getattr(module, name, None)
            if norm is None or isinstance(norm, TensorParallelRMSNorm):
                continue
            weight = getattr(norm, "weight", None)
            hidden = weight.shape[0] if weight is not None else norm.normalized_shape[0]
            new = TensorParallelRMSNorm(
                hidden,
                eps=getattr(norm, "eps", 1e-6) or 1e-6,
                elementwise_affine=weight is not None,
                tp_size=tp_size,
            )
            if weight is not None:
                with torch.no_grad():
                    new.weight.copy_(weight)
            new.to(
                device=weight.device if weight is not None else None,
                dtype=weight.dtype if weight is not None else None,
            )
            setattr(module, name, new)
            replaced += 1

    logger.info(
        "[NeuronLTX2] global Q/K RMSNorm installed on %d norms (tp_size=%d)", replaced, tp_size
    )
    return replaced


def _call_on_host(fn, args: tuple, kwargs: dict) -> Any:
    """Call ``fn`` with each ``torch.device`` argument set to the host. Move a tensor result back.

    Example::

        coords = _call_on_host(rope_prepare, (batch, frames, height, width, device), {})
    """
    target = kwargs.get("device")
    args = list(args)
    for i, a in enumerate(args):
        if isinstance(a, torch.device):
            target = a
            args[i] = torch.device("cpu")
    if "device" in kwargs:
        kwargs = {**kwargs, "device": torch.device("cpu")}
    out = fn(*args, **kwargs)
    if isinstance(out, torch.Tensor) and target is not None:
        return out.to(target)
    return out


class _HostCoordRotaryPosEmbed(LTX2AudioVideoRotaryPosEmbed):
    """The upstream RoPE module, with the coordinate grids on the host.

    ``install_host_coord_prep`` sets this class on the RoPE modules of the DiT. The methods are
    on a module-level class, not on one instance, so the Dynamo caching precompile can save the
    guards of the DiT graph.
    """

    def prepare_video_coords(self, *args: Any, **kwargs: Any) -> Any:
        """Run the upstream ``prepare_video_coords`` on the host (see ``_call_on_host``)."""
        return _call_on_host(super().prepare_video_coords, args, kwargs)

    def prepare_audio_coords(self, *args: Any, **kwargs: Any) -> Any:
        """Run the upstream ``prepare_audio_coords`` on the host (see ``_call_on_host``)."""
        return _call_on_host(super().prepare_audio_coords, args, kwargs)


def rope_sp_dim(table: torch.Tensor) -> int:
    """Return the sequence dim of a RoPE table: 2 for split ``[B, H, S, D/2]``, else 1."""
    return 2 if table.dim() == 4 else 1


class _RopeTableCacheMixin:
    """A mixin for a RoPE module: the cached ``(cos, sin)`` tables for a known shape.

    ``_ltx2_rope_cache`` is ``(coords_shape, (cos, sin))``. The pipeline fills it one time for
    each request (``_fill_rope_cache`` in ``pipeline_ltx2``). For another shape, the module
    computes the tables. A video module then keeps the shard of this SP rank
    (``_ltx2_rope_sharded``).
    """

    _ltx2_rope_cache = None
    _ltx2_rope_sharded = False

    def forward(self, coords, device=None, out_dtype=None):
        """Return the cached tables for ``coords``, else compute them."""
        cache = self._ltx2_rope_cache
        if cache is not None and cache[0] == tuple(coords.shape):
            return cache[1]
        out = super().forward(coords, device=device, out_dtype=out_dtype)
        if not self._ltx2_rope_sharded:
            return out
        if not cfg_folded_into_cp():
            return tuple(sp_shard(t, rope_sp_dim(t), validate=False) for t in out)
        # Upstream reads the SP group. Take the block of the merged ring index.
        sp_group = get_active_cp_group()
        return tuple(
            t.chunk(sp_group.world_size, dim=rope_sp_dim(t))[sp_group.rank_in_group] for t in out
        )

    def _ltx2_full_tables(self, coords, device=None, out_dtype=None):
        """Return the full tables, with no cache and no SP shard."""
        return super().forward(coords, device=device, out_dtype=out_dtype)


class _CachedRotaryPosEmbed(_RopeTableCacheMixin, LTX2AudioVideoRotaryPosEmbed):
    """The upstream RoPE module, with the table cache."""


class _HostCoordCachedRotaryPosEmbed(_RopeTableCacheMixin, _HostCoordRotaryPosEmbed):
    """The upstream RoPE module, with the table cache and the coordinate grids on the host."""


#: The module-level class for each known class. The Dynamo caching precompile can save the
#: guards of a class that has a module-level name.
_ROPE_CACHE_CLASSES: dict[type, type] = {
    LTX2AudioVideoRotaryPosEmbed: _CachedRotaryPosEmbed,
    _HostCoordRotaryPosEmbed: _HostCoordCachedRotaryPosEmbed,
}
_HOST_COORD_CLASSES: dict[type, type] = {
    LTX2AudioVideoRotaryPosEmbed: _HostCoordRotaryPosEmbed,
    _CachedRotaryPosEmbed: _HostCoordCachedRotaryPosEmbed,
}


def with_mixin(mixin: type, cls: type, known: dict[type, type]) -> type:
    """Return a class that puts ``mixin`` before ``cls``. Use the class in ``known`` if it is there.

    Another class (for example a test double) gets a new class, which ``known`` then keeps.
    Dynamo cannot save the guards of a class with no module-level name, so a compiled graph
    with that class cannot use the caching precompile. The LTX-2 DiT uses only the known
    classes.

    Example::

        module.__class__ = with_mixin(_RopeTableCacheMixin, type(module), _ROPE_CACHE_CLASSES)
    """
    if cls not in known:
        name = f"{mixin.__name__.lstrip('_')}{cls.__name__}"
        known[cls] = type(name, (mixin, cls), {"__module__": __name__})
    return known[cls]


def install_rope_table_cache(module: nn.Module, sharded: bool) -> None:
    """Add the table cache of ``_RopeTableCacheMixin`` to the RoPE module ``module``.

    Set ``sharded`` for a RoPE module of the video stream. Its tables are the shard of this SP
    rank. A second call does nothing.

    Example::

        install_rope_table_cache(transformer.rope, sharded=True)
    """
    if isinstance(module, _RopeTableCacheMixin):
        return
    module.__class__ = with_mixin(_RopeTableCacheMixin, type(module), _ROPE_CACHE_CLASSES)
    module._ltx2_rope_sharded = sharded


class _HookForwardRef:
    """Hold the original forward of a module with vLLM-Omni hooks, in a module-level class.

    ``HookRegistry.register_hook`` of vLLM-Omni 0.32 keeps the original forward in an object of
    a class that it defines inside the function. Dynamo guards on the type of that object. The
    caching precompile cannot save a guard on a local class, and the compile then fails with
    "check_fn.guards_state must not be None". ``install_savable_hook_refs`` replaces the object
    with an object of this class.
    """

    def __init__(self, original_forward: Any) -> None:
        self.original_forward = original_forward


def install_savable_hook_refs(module: nn.Module) -> int:
    """Give each vLLM-Omni hook under ``module`` a forward holder of a module-level class.

    The model registry of vLLM-Omni installs the sequence-parallel hooks at load, for
    ``sequence_parallel_size > 1``. Call this function after that, and before the first compile
    of ``module``. The holder keeps the same forward, so the hooks run the same code. A second
    call changes nothing. Returns the number of replaced holders.

    Example::

        install_savable_hook_refs(pipe.transformer)
    """
    replaced = 0
    for sub in module.modules():
        registry = getattr(sub, "_hook_registry", None)
        for hook in getattr(registry, "_hooks", {}).values():
            ref = getattr(hook, "fn_ref", None)
            if ref is None or isinstance(ref, _HookForwardRef):
                continue
            if "<locals>" in type(ref).__qualname__:
                hook.fn_ref = _HookForwardRef(ref.original_forward)
                replaced += 1
    if replaced:
        logger.info("[NeuronLTX2] module-level forward holders on %d vLLM-Omni hook(s)", replaced)
    return replaced


def install_host_coord_prep(transformer) -> int:
    """Run the RoPE coordinate grids on the host.

    ``prepare_video_coords`` stacks the expanded views of ``torch.meshgrid``. This fails on
    the Neuron backend with "Expected self.is_contiguous() to be true". The pipeline
    computes the grids once for each generation, so the host cost is small.

    The function changes the class of ``transformer.rope`` and ``transformer.audio_rope`` to
    ``_HostCoordRotaryPosEmbed``, or to a subclass of it for a module with the table cache. Its
    methods replace the ``device`` argument with the host and move the result back. Returns the
    number of changed modules.

    Example::

        install_host_coord_prep(pipe.transformer)
    """
    patched = 0
    for holder in ("rope", "audio_rope"):
        module = getattr(transformer, holder, None)
        if module is None or isinstance(module, _HostCoordRotaryPosEmbed):
            continue
        host_class = _HOST_COORD_CLASSES.get(type(module))
        if host_class is None:
            logger.warning(
                "[NeuronLTX2] %s is a %s, not an LTX2AudioVideoRotaryPosEmbed. Its coordinate "
                "grids stay on the device.",
                holder,
                type(module).__name__,
            )
            continue
        module.__class__ = host_class
        patched += 1

    logger.info("[NeuronLTX2] host-side coord prep installed on %d module(s)", patched)
    return patched
