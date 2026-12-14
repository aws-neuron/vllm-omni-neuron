# SPDX-License-Identifier: Apache-2.0
"""GQA-aware tensor parallelism for the Qwen2.5-VL text encoder.

Q/O are zero-padded to a multiple of the TP degree and each KV head is replicated across its GQA
group up to the padded-Q width, so K/V shard with the same column split as Q. The shards are the
shared ``vllm_neuron.nn`` TP layers (``ColumnParallelLinear``, ``RowParallelLinear``).
"""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn as nn
from vllm_neuron.nn.cpl import ColumnParallelLinear
from vllm_neuron.nn.rpl import RowParallelLinear

# The power-of-two collective group sizes up to 128 that Trn2's nrt_load_collectives accepts
# (it accepts only 1, 2, 4, 8, 16 or a multiple of 32).
_VALID_COLLECTIVE_SIZES = (1, 2, 4, 8, 16, 32, 64, 128)


def check_text_encoder_tp_size(tp_size: int) -> None:
    """Validate the text-encoder TP degree; the encoder shards over the world group.

    Args:
        tp_size: TP degree. Must be the world size and one of ``_VALID_COLLECTIVE_SIZES``.

    Raises:
        ValueError: ``tp_size`` does not divide the world, exceeds it, or is not in
            ``_VALID_COLLECTIVE_SIZES``.
        NotImplementedError: ``tp_size`` is below the world size.
    """
    # World group only: the runtime does not support a group spanning several chips but not the world
    # alongside the CP16 DiT ring (see the pipeline's _build_qwen_encoder).
    world_size = dist.get_world_size() if (dist.is_available() and dist.is_initialized()) else 1
    if tp_size > world_size or world_size % tp_size != 0:
        raise ValueError(
            f"text-encoder tp_size={tp_size} must divide world_size={world_size} and not exceed it"
        )
    if tp_size not in _VALID_COLLECTIVE_SIZES:
        raise ValueError(
            f"text-encoder tp_size={tp_size} is not one of the supported collective sizes "
            f"{_VALID_COLLECTIVE_SIZES}"
        )
    if tp_size != world_size:
        raise NotImplementedError(
            f"text-encoder tp_size={tp_size} below world_size={world_size}: only the world group is built"
        )


def _padded_q_heads(num_q_heads: int, tp_size: int) -> int:
    """Round ``num_q_heads`` up to a multiple of ``tp_size`` so each rank owns whole query heads."""
    return ((num_q_heads + tp_size - 1) // tp_size) * tp_size


def _pad_qo_heads(attn, num_q_heads: int, padded_q_heads: int, head_dim: int) -> None:
    """Zero-pad ``q_proj`` rows and ``o_proj`` columns up to ``padded_q_heads`` in place."""
    if padded_q_heads == num_q_heads:
        return

    old_q = attn.q_proj
    new_q = nn.Linear(
        old_q.in_features,
        padded_q_heads * head_dim,
        bias=old_q.bias is not None,
        dtype=old_q.weight.dtype,
        device=old_q.weight.device,
    )
    with torch.no_grad():
        new_q.weight.zero_()
        new_q.weight[: num_q_heads * head_dim, :].copy_(old_q.weight)
        if old_q.bias is not None:
            new_q.bias.zero_()
            new_q.bias[: num_q_heads * head_dim].copy_(old_q.bias)
    attn.q_proj = new_q

    old_o = attn.o_proj
    new_o = nn.Linear(
        padded_q_heads * head_dim,
        old_o.out_features,
        bias=old_o.bias is not None,
        dtype=old_o.weight.dtype,
        device=old_o.weight.device,
    )
    with torch.no_grad():
        new_o.weight.zero_()
        new_o.weight[:, : num_q_heads * head_dim].copy_(old_o.weight)
        if old_o.bias is not None:
            new_o.bias.copy_(old_o.bias)
    attn.o_proj = new_o


def _default_rope_parameters(rotary: nn.Module):
    """Return ``(inv_freq, attention_scaling)`` from ``rotary``'s config-driven RoPE init (on CPU),
    or None if the module exposes no init function."""
    fn = getattr(rotary, "compute_default_rope_parameters", None) or getattr(
        rotary, "rope_init_fn", None
    )
    if fn is None:
        return None
    return fn(rotary.config, device="cpu")


def recompute_rotary_buffers(model: nn.Module, dtype: torch.dtype) -> None:
    """Recompute every non-persistent ``inv_freq`` buffer in ``model`` from its config, in place.

    Args:
        model: Model whose rotary buffers to rewrite.
        dtype: dtype for the recomputed buffers.
    """
    for module in model.modules():
        if "inv_freq" not in getattr(module, "_non_persistent_buffers_set", ()):
            continue
        rope_params = _default_rope_parameters(module)
        if rope_params is None:
            continue
        inv_freq, attention_scaling = rope_params
        inv_freq = inv_freq.to(dtype)
        module.register_buffer("inv_freq", inv_freq, persistent=False)
        module.attention_scaling = attention_scaling
        if "original_inv_freq" in module._non_persistent_buffers_set:
            module.register_buffer("original_inv_freq", inv_freq.clone(), persistent=False)


def _expand_kv_heads(attn, config, padded_q_heads: int, head_dim: int) -> None:
    """Expand ``k_proj``/``v_proj`` in place to ``padded_q_heads`` by replicating each KV head
    across its GQA group, so K/V match Q's layout and shard like Q."""
    num_kv_heads = config.num_key_value_heads
    group_size = config.num_attention_heads // num_kv_heads

    def _expand(t: torch.Tensor) -> torch.Tensor:
        heads = t.reshape(num_kv_heads, head_dim, *t.shape[1:]).repeat_interleave(group_size, dim=0)
        if padded_q_heads > heads.shape[0]:
            # Pad heads take the last KV group; any value works, as their o_proj columns are zero.
            pad = heads[-1:].expand(padded_q_heads - heads.shape[0], *heads.shape[1:])
            heads = torch.cat([heads, pad], dim=0)
        return heads.reshape(padded_q_heads * head_dim, *t.shape[1:])

    for name in ("k_proj", "v_proj"):
        old_proj = getattr(attn, name)
        new_proj = nn.Linear(
            old_proj.in_features,
            padded_q_heads * head_dim,
            bias=old_proj.bias is not None,
            dtype=old_proj.weight.dtype,
            device=old_proj.weight.device,
        )
        with torch.no_grad():
            new_proj.weight.copy_(_expand(old_proj.weight))
            if old_proj.bias is not None:
                new_proj.bias.copy_(_expand(old_proj.bias))
        setattr(attn, name, new_proj)


def shard_text_encoder_on_meta(model, tp_size: int, group) -> None:
    """Replace each layer's projections, in place on the meta device, with this rank's TP shards.

    q/k/v (at padded-Q width) and gate/up become ``ColumnParallelLinear``, o/down
    ``RowParallelLinear``. Structure only: load the padded/expanded weights afterwards. Apply once per
    model; a second call replaces the shards (and any loaded weights) with fresh meta ones.

    Args:
        model: Text-encoder model on the meta device.
        tp_size: TP degree.
        group: the TP process group; None for the world group (or no process group).

    Raises:
        ValueError: a sharded width does not divide by ``tp_size``.
    """
    num_q_heads = model.config.num_attention_heads
    hidden_size = model.config.hidden_size
    head_dim = hidden_size // num_q_heads
    padded_width = _padded_q_heads(num_q_heads, tp_size) * head_dim
    intermediate_size = model.config.intermediate_size
    if intermediate_size % tp_size:
        raise ValueError(
            f"intermediate_size={intermediate_size} does not divide by tp_size={tp_size}"
        )

    def column(in_features, out_features, bias):
        # tp_size checks that ``group`` has tp_size ranks (tp_size=1: replicated, no collective).
        return ColumnParallelLinear(
            in_features, out_features, bias=bias, tp_group=group, tp_size=tp_size
        )

    def row(in_features, out_features, bias):
        return RowParallelLinear(
            in_features, out_features, bias=bias, input_is_parallel=True, tp_group=group
        )

    for layer in model.layers:
        attn, mlp = layer.self_attn, layer.mlp
        # K/V are rebuilt at padded-Q width too: their staged weights are already expanded. Bias
        # flags are read before overwriting.
        has_bias = {
            name: getattr(attn, name).bias is not None
            for name in ("q_proj", "k_proj", "v_proj", "o_proj")
        }
        mlp_bias = {
            name: getattr(mlp, name).bias is not None
            for name in ("gate_proj", "up_proj", "down_proj")
        }
        with torch.device("meta"):
            for name in ("q_proj", "k_proj", "v_proj"):
                setattr(attn, name, column(hidden_size, padded_width, has_bias[name]))
            attn.o_proj = row(padded_width, hidden_size, has_bias["o_proj"])
            for name in ("gate_proj", "up_proj"):
                setattr(mlp, name, column(hidden_size, intermediate_size, mlp_bias[name]))
            mlp.down_proj = row(intermediate_size, hidden_size, mlp_bias["down_proj"])
        # Each rank holds one KV head per Q head after the expansion, so attention must not
        # repeat K/V.
        attn.num_key_value_groups = 1
