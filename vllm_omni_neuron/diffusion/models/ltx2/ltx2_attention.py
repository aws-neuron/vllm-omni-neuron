# SPDX-License-Identifier: Apache-2.0
"""Neuron local attention for the unfused LTX-2 attention path.

Replace only the local attention kernel. The call chain is::

    NeuronLTX2AudioVideoAttnProcessor.__call__  # mask prep, QKV proj, QK-norm, RoPE
      -> LTX2Attention.attn(...)                # == vllm_omni Attention.forward
           strategy.pre_attention(...)          # Ulysses all-to-all
           _run_local_attention(...)            # <<< the only swap point
           strategy.post_attention(...)         # reverse all-to-all

The override keeps the rest of ``Attention.forward`` from upstream. The processor is the
fork in ltx2_transformer.py. The fused kernels in ltx2_transformer.py do not use this
path.

The Ulysses all-to-all does not run on the Neuron fabric. Under sequence parallelism
(``ulysses_degree`` in the stage config), the pipeline disables it. In the unfused path,
attn1 uses ring attention, and video_to_audio_attn gathers K/V.

This module imports ``nki`` and ``nkilib`` at load time. Import it only in an environment that
has the Neuron SDK. The plugin imports this module for each model, so the module does not build
the kernel launcher at load time. ``install_neuron_ltx2_attention`` builds it before the compile
(see ``_get_ltx2_attention_launch``).
"""

from __future__ import annotations

import logging
from collections.abc import Callable

import nki
import nki.language as nl
import torch
from nkilib.core.attention.attention_cte import attention_cte
from vllm_omni.diffusion.models.ltx2.ltx2_transformer import _LTX2ParallelAttention

# The tests patch can_run_kernel in this module, and ltx2_transformer imports it from here.
from vllm_omni_neuron.diffusion.device import can_run_kernel
from vllm_omni_neuron.kernels.kernel_choice import device_reason, record_kernel_choice
from vllm_omni_neuron.lite_compat import wrap_nki_kernel

logger = logging.getLogger(__name__)


#: The logical NeuronCore counts (LNC) that an NKI launch supports.
#: ``NEURON_LOGICAL_NC_CONFIG`` sets the LNC of the launch and of the compiler, so the two agree.
SUPPORTED_LNC = (2,)


@nki.jit
def _ltx2_attention_kernel(q, k, v):
    """Run non-causal attention_cte on a pre-scaled Q.

    Layout: q is [BH, S_q, D], k is [BH, S_kv, D], and out is [BH, S_q, D].
    ``scale=1.0`` because the caller multiplies Q by ``softmax_scale``.
    """
    return attention_cte(
        q=q,
        k=k,
        v=v,
        scale=1.0,
        causal_mask=False,
        tp_q=True,
        tp_k=True,
        tp_out=False,
        cache_softmax=False,
        softmax_dtype=nl.float32,
        mm_out_dtype=nl.float32,
    )


#: The Lite HOP that launches ``_ltx2_attention_kernel``. It is None until
#: ``_get_ltx2_attention_launch`` builds it.
_ltx2_attention_launch: Callable[..., torch.Tensor] | None = None


def _get_ltx2_attention_launch() -> Callable[..., torch.Tensor]:
    """Return the Lite HOP that launches ``_ltx2_attention_kernel``. Build it on the first call.

    The build needs the Lite ``nki_hop`` module and a supported ``NEURON_LOGICAL_NC_CONFIG``.
    If the module is missing, this function raises ``ImportError``. For an unsupported value,
    it raises ``ValueError``. ``install_neuron_ltx2_attention`` calls this function before the
    compile, so the compiled forward only reads the launcher.

    Keep this ``wrap_nki`` call out of the traced forward. In a traced forward, Dynamo guards on
    ``__wrapped__`` of the ``nki.jit`` object, and a precompile warm start restores that
    attribute as ``_Missing``. Do not use ``functools.cache`` for this function: Dynamo ignores
    the cache wrapper and traces the wrapped function.

    Example::

        out = _get_ltx2_attention_launch()(q, k, v)
    """
    global _ltx2_attention_launch
    if _ltx2_attention_launch is None:
        _ltx2_attention_launch = wrap_nki_kernel(
            _ltx2_attention_kernel, supported_lnc=SUPPORTED_LNC
        )
    return _ltx2_attention_launch


def _ltx2_nki_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    # Use the traceable HOP, not ``_ltx2_attention_kernel[lnc](...)``. See
    # _get_ltx2_attention_launch.
    return _get_ltx2_attention_launch()(q, k, v)


def _ltx2_ring_attend(query, key, value, replica_groups, num_workers, scale):
    """Run ring attention on a sequence-sharded input with the const-max ring kernel.

    The kernel rings K/V across the SP group and requires ``head_dim=128``.
    The input is ``[B, local_S, H, D]``. The output is ``[B, H, local_S, D]``.
    """
    from vllm_omni_neuron.kernels.nkilib.experimental.attention.ring_attention_const_max_fwd import (
        ring_attention_const_max_fwd,
    )

    return wrap_nki_kernel(ring_attention_const_max_fwd, supported_lnc=SUPPORTED_LNC)(
        q=query,
        k=key,
        v=value,
        replica_groups=replica_groups,
        num_workers=num_workers,
        softmax_scale=scale,
        training=False,
    )


#: In the compiled DiT, attention_cte needs at least one full 128-row K/V tile. See _nki_attend.
_MIN_KV_TOKENS = 128


def _nki_attend(query, key, value, scale: float):
    """Run per-head attention with the nki ``attention_cte`` kernel.

    The inputs are ``[B, S, H, D]``. The kernel folds ``B*H`` into its batch dimension,
    so the code moves H next to B. The kernel supports ``S_kv != S_q``.
    """
    B, S_q, H, D = query.shape
    S_kv = key.shape[1]
    if S_kv < _MIN_KV_TOKENS:
        # In the compiled DiT, attention_cte gives a wrong result when K/V is shorter than
        # one 128-row tile. Repeat K and V to fill the tile. A duplicate key gets the same
        # weight as its original, so the softmax output does not change.
        repeats = -(-_MIN_KV_TOKENS // S_kv)
        key = key.repeat(1, repeats, 1, 1)
        value = value.repeat(1, repeats, 1, 1)
        S_kv = key.shape[1]

    # [B, S, H, D] -> [B, H, S, D] -> [B*H, S, D]
    q_3d = (query.transpose(1, 2).reshape(B * H, S_q, D) * scale).contiguous()
    k_3d = key.transpose(1, 2).reshape(B * H, S_kv, D).contiguous()
    v_3d = value.transpose(1, 2).reshape(B * H, S_kv, D).contiguous()

    out = _ltx2_nki_attention(q_3d, k_3d, v_3d)
    # [B*H, S_q, D] -> [B, H, S_q, D] -> back to [B, S_q, H, D]
    return out.reshape(B, H, S_q, D).transpose(1, 2)


def _local_attention_path(attn, query: torch.Tensor, attn_metadata) -> str:
    """Return the path of one unfused local attention: ``"upstream"``, ``"ring"`` or ``"cte"``.

    A float32 query and a masked attention take the upstream path by design. Upstream sends
    float32 to SDPA, and ``attention_cte`` has no mask input. Each decision reports through
    ``record_kernel_choice``. A ``can_run_kernel`` refusal also takes the upstream path, so
    CPU mode keeps working, but the refusal is not by design.

    Example::

        path = _local_attention_path(attn, query, attn_metadata)
    """
    attn_mask = getattr(attn_metadata, "attn_mask", None) if attn_metadata is not None else None
    if query.dtype == torch.float32:
        record_kernel_choice(
            "ltx2_attention_cte", False, "float32 query: upstream sends it to SDPA", by_design=True
        )
        return "upstream"
    if attn_mask is not None:
        record_kernel_choice(
            "ltx2_attention_cte",
            False,
            "attention mask: attention_cte takes no mask",
            by_design=True,
        )
        return "upstream"
    if getattr(attn, "_ring_replica_groups", None) is not None:
        if not can_run_kernel(query):
            record_kernel_choice("ltx2_ring_attention", False, device_reason(query))
            return "upstream"
        record_kernel_choice("ltx2_ring_attention", True, "eligible")
        return "ring"
    if not can_run_kernel(query):
        record_kernel_choice("ltx2_attention_cte", False, device_reason(query))
        return "upstream"
    record_kernel_choice("ltx2_attention_cte", True, "eligible")
    return "cte"


def _neuron_run_local_attention(self, query, key, value, attn_metadata):
    """Run the local attention of ``_NeuronLTX2ParallelAttention``.

    The nki kernels accumulate the softmax in fp32. The upstream torch path uses bf16, and its
    error grows with the key count, which damages long videos. ``_local_attention_path``
    selects the path. The upstream path gets the full K/V.
    """
    path = _local_attention_path(self, query, attn_metadata)

    # Under SP, each rank has only its shard of the video sequence. Gather K/V over the SP
    # group of the active layout (see fold_cfg_into_cp), or the frames split at the shard
    # boundary. Q and the output stay sharded. Only the ring kernel rings K/V itself, so
    # every other path needs the gathered K/V.
    if path != "ring" and getattr(self, "_sp_gather_kv", False):
        from vllm_omni_neuron.diffusion.distributed.parallel_state import get_active_cp_group

        sp_group = get_active_cp_group()
        key = sp_group.all_gather(key.contiguous(), dim=1)
        value = sp_group.all_gather(value.contiguous(), dim=1)

    if path == "upstream":
        return self._upstream_run_local_attention(query, key, value, attn_metadata)

    # Under SP, the video self-attention uses the ring kernel. The ring keeps K/V local, so
    # the graph has no K/V all-gather. The replica groups are static, so the compiled
    # forward does not recompile at each step.
    if path == "ring":
        from vllm_omni_neuron.diffusion.distributed.parallel_state import cfg_folded_into_cp

        groups, num_workers = self._ring_replica_groups, self._ring_num_workers
        if cfg_folded_into_cp():
            # The ring spans the merged groups of the SP ranks and the CFG replicas.
            groups = self._ring_folded_groups
            num_workers = len(groups[0])
        # q/k/v are [B, local_S, H, D]. The ring output is [B, H, local_S, D].
        ring_out = _ltx2_ring_attend(query, key, value, groups, num_workers, self.softmax_scale)
        return ring_out.transpose(1, 2)

    return _nki_attend(query, key, value, scale=self.softmax_scale)


class _NeuronLTX2ParallelAttention(_LTX2ParallelAttention):
    """The upstream LTX-2 attention core, with the nki local attention.

    ``install_neuron_ltx2_attention`` sets this class on each ``LTX2Attention.attn``. The methods
    are on a module-level class, not on one instance, so the Dynamo caching precompile can save
    the guards of the DiT graph.
    """

    def _upstream_run_local_attention(self, query, key, value, attn_metadata):
        """Run the upstream local attention. The fallback paths use it."""
        return super()._run_local_attention(query, key, value, attn_metadata)

    def _run_local_attention(self, query, key, value, attn_metadata):
        """Run ``_neuron_run_local_attention``."""
        return _neuron_run_local_attention(self, query, key, value, attn_metadata)


def install_neuron_ltx2_attention(transformer) -> int:
    """Use the nki local attention on each LTX2Attention and return the patched count.

    The function sets ``_NeuronLTX2ParallelAttention`` as the class of each ``attn`` core. The
    class keeps the upstream method as ``_upstream_run_local_attention`` for the fallback paths.
    The function builds the launcher of the attention kernel one time, before the compile
    (see ``_get_ltx2_attention_launch``). For an unsupported ``NEURON_LOGICAL_NC_CONFIG``, it
    raises ``ValueError``. If the Lite ``nki_hop`` module is missing, it raises ``ImportError``.
    The function also increases the Dynamo cache_size_limit and recompile_limit to at least
    128. It tags the attentions that need the SP K/V gather or the ring kernel. Set
    VLLM_OMNI_NEURON_REQUIRE_NKI_KERNELS=1 to make a ``can_run_kernel`` refusal of an
    unmasked bf16 attention fail the compile (see ``_local_attention_path``). A second call
    for the same transformer patches no module again and returns 0. A later call does not
    build the launcher again.

    Example::

        install_neuron_ltx2_attention(pipe.transformer)
    """
    # Build the launcher here, in eager code, so that the compiled forward only reads it.
    _get_ltx2_attention_launch()

    # SP and multi-branch guidance call small helpers with many (dtype, shape) combinations.
    # The default cache_size_limit of 8 evicts them, and they recompile at each step.
    # recompile_limit is the hard-fail threshold under fullgraph. Raise both.
    import torch._dynamo
    from vllm_omni.diffusion.models.ltx2.ltx2_transformer import LTX2Attention

    if torch._dynamo.config.cache_size_limit < 128:
        torch._dynamo.config.cache_size_limit = 128
    if torch._dynamo.config.recompile_limit < 128:
        torch._dynamo.config.recompile_limit = 128

    n = 0
    for module in transformer.modules():
        if not isinstance(module, LTX2Attention):
            continue
        attn = getattr(module, "attn", None)
        if attn is None or isinstance(attn, _NeuronLTX2ParallelAttention):
            continue
        if type(attn) is not _LTX2ParallelAttention:
            logger.warning(
                "[NeuronLTX2] The attention core of %s is a %s, not an _LTX2ParallelAttention. "
                "It keeps the upstream local attention.",
                type(module).__name__,
                type(attn).__name__,
            )
            continue
        attn.__class__ = _NeuronLTX2ParallelAttention
        # Disable the Ulysses all-to-all, which the Neuron fabric does not support.
        # The SP plan still shards the sequence.
        attn.skip_sequence_parallel = True
        n += 1

    # Under SP, use ring attention for attn1 (video self-attention, head_dim 128).
    # Compute the replica groups once here, so the compiled forward reads a static value.
    from vllm_omni.diffusion.distributed.parallel_state import get_sp_group

    sp_size = get_sp_group().world_size
    ring_groups = folded_groups = None
    if sp_size > 1:
        from vllm.distributed import get_tensor_model_parallel_world_size

        from vllm_omni_neuron.diffusion.distributed.parallel_state import (
            get_cp_replica_groups,
            get_folded_cp_replica_groups,
        )

        tp_size = get_tensor_model_parallel_world_size()
        ring_groups = get_cp_replica_groups(tp_size, sp_size)
        # The ring of a phase that folds the CFG replicas in (see fold_cfg_into_cp), or None.
        folded_groups = get_folded_cp_replica_groups(tp_size, sp_size)

    tagged = 0
    gathered = 0
    if sp_size > 1:
        # Only attn1 and video_to_audio_attn take K/V from the sharded video sequence.
        for block in getattr(transformer, "transformer_blocks", []):
            for name in ("attn1", "video_to_audio_attn"):
                attn_mod = getattr(block, name, None)
                inner = getattr(attn_mod, "attn", None) if attn_mod is not None else None
                if inner is not None:
                    inner._sp_gather_kv = True
                    gathered += 1
    if ring_groups is not None:
        for block in getattr(transformer, "transformer_blocks", []):
            attn_mod = getattr(block, "attn1", None)
            inner = getattr(attn_mod, "attn", None) if attn_mod is not None else None
            if inner is not None:
                inner._ring_replica_groups = ring_groups
                inner._ring_folded_groups = folded_groups
                inner._ring_num_workers = sp_size
                tagged += 1

    logger.info(
        "[NeuronLTX2] nki attention installed on %d modules; sp_size=%d, "
        "K/V gather tagged on %d, ring tagged on %d (attn1)",
        n,
        sp_size,
        gathered,
        tagged,
    )
    return n
