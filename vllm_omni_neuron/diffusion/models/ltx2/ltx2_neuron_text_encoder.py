# SPDX-License-Identifier: Apache-2.0
"""Run the LTX-2 Gemma-3 text encoder on Neuron, on all ranks.

``ltx2_gemma_te.Gemma3TextEncoderTP`` runs on the DiT ranks, with this parallel
layout:

- Gemma uses TP over the DiT TP group.
- The ranks with the same TP rank form the SP x guidance grid. These ranks split the 48
  layers into equal stages. After each stage, an all-reduce over the grid keeps the
  output of the rank that owns the stage.
- The all-reduce runs over the SP group and then over the guidance group. Thus the
  encoder needs no new process group.
- At TP 4 and a 4 x 4 grid, each rank holds 3 layers. Each rank runs its 3 layers one
  time for each of the 16 stages.
- Gemma computes RMSNorm, the Q.K scores and the softmax in fp32.

The pipeline calls ``encode_contexts`` for a text prompt. This call also runs the
embeddings processor on Neuron, and it gives the connector outputs.

The other requests use the upstream
``_get_gemma_prompt_embeds``. It calls the encoder as the transformers Gemma model, with
the left-padded ``input_ids`` and ``attention_mask``. The call returns ``.hidden_states``:
49 tensors ``[B, S, 3840]`` on the host. Each row runs at the smallest bucket that holds
its real tokens (128 to 1024). The pad positions get zeros. The host connectors replace
the pad tokens with their learnable registers.

Each rank must call the encoder at the same time, because the encoder has collectives.
``encoder_ranks_all_true`` lets these ranks take one decision, for example to skip the
encode on all of them. ``encoder_ranks_agree`` checks that a setting has the same value on
these ranks.

Example::

    te = NeuronGemmaTextEncoder(gemma_root)
    te.to("neuron:0")
    hidden = te(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states
"""

from __future__ import annotations

import logging
import time
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn

from vllm_omni_neuron.diffusion.models.ltx2 import ltx2_gemma_te as gte

logger = logging.getLogger(__name__)

#: The name of the all-reduce over the SP x guidance grid (the SP group, then the guidance
#: group). The stages of Gemma3TextEncoderTP and the connector blocks of the processor use it.
_PP_GROUP = "sp_then_guidance"
#: The name of the TP all-reduce of the embeddings processor features.
_TP_GROUP = "tp"


def _cfg_group() -> Any:
    """The guidance group if it has more than one rank, else None."""
    from vllm_omni.diffusion.distributed.parallel_state import (
        get_cfg_group,
        get_classifier_free_guidance_world_size,
    )

    try:
        return get_cfg_group() if get_classifier_free_guidance_world_size() > 1 else None
    except AssertionError:
        return None


def _group_layout() -> tuple[int, int, int, int]:
    """``(tp, tp_rank, pp, pp_rank)``. ``pp`` is the SP size times the guidance size."""
    from vllm.distributed import (
        get_tensor_model_parallel_rank,
        get_tensor_model_parallel_world_size,
    )
    from vllm_omni.diffusion.distributed.parallel_state import get_sp_group

    tp = get_tensor_model_parallel_world_size()
    sp = get_sp_group()
    cfg = _cfg_group()
    cfg_size, cfg_rank = (cfg.world_size, cfg.rank_in_group) if cfg is not None else (1, 0)
    pp = sp.world_size * cfg_size
    pp_rank = cfg_rank * sp.world_size + sp.rank_in_group
    return tp, get_tensor_model_parallel_rank() if tp > 1 else 0, pp, pp_rank


def _all_reduce(x: torch.Tensor, group: Any) -> torch.Tensor:
    """The all-reduce of the encoder and the processor: the TP group (``None`` or
    ``_TP_GROUP``), or the SP x guidance grid (``_PP_GROUP``)."""
    if group == _PP_GROUP:
        from vllm_omni.diffusion.distributed.parallel_state import get_sp_group

        sp = get_sp_group()
        if sp.world_size > 1:
            x = sp.all_reduce(x)
        cfg = _cfg_group()
        if cfg is not None:
            x = cfg.all_reduce(x)
        return x
    from vllm.distributed import tensor_model_parallel_all_reduce

    return tensor_model_parallel_all_reduce(x)


def _encoder_ranks_min(values: list[int]) -> list[int]:
    """The MIN of each item of ``values`` over the ranks that run the encode with this rank.

    One host all-reduce on each group reduces all the items (see ``encoder_ranks_all_true``).
    """
    if not torch.distributed.is_initialized():
        return [int(v) for v in values]
    from vllm.distributed.parallel_state import get_tp_group
    from vllm_omni.diffusion.distributed.parallel_state import get_sp_group

    # Gloo takes host tensors only. The model loader can set a default device.
    tensor = torch.tensor(values, dtype=torch.int32, device="cpu")
    for group in (get_tp_group(), get_sp_group(), _cfg_group()):
        if group is not None and group.world_size > 1:
            torch.distributed.all_reduce(
                tensor, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group
            )
    return [int(v) for v in tensor.tolist()]


def encoder_ranks_all_true(flag: bool) -> bool:
    """Return True only if ``flag`` is True on each rank that runs the encode with this rank.

    These ranks are the TP x SP x guidance grid of this rank. The function runs a host
    (gloo) all-reduce with MIN on the TP group, the SP group and the guidance group in
    turn. Thus each rank of the grid gets the same result. A data-parallel replica runs
    its own requests, so the function does not include the other replicas.

    Each of these ranks must call the function at the same point, as for an encode.
    Without torch.distributed, the result is ``flag``.

    Example::

        if encoder_ranks_all_true(cache_hit):
            return cached_contexts
    """
    (low,) = _encoder_ranks_min([int(bool(flag))])
    return bool(low)


def encoder_ranks_agree(flag: bool) -> bool:
    """Return True only if ``flag`` has the same value on each rank of the encode.

    These ranks are the ranks of ``encoder_ranks_all_true``. One all-reduce with MIN of
    ``flag`` and ``-flag`` gives the MIN and the MAX over these ranks, so each rank gets
    the same result. Each of these ranks must call the function at the same point.

    Example::

        if not encoder_ranks_agree(cache_on):
            raise RuntimeError("The cache switch is not the same on all ranks.")
    """
    value = int(bool(flag))
    low, negative_high = _encoder_ranks_min([value, -value])
    return low == -negative_high


class _HostEmbedding:
    """The rows of the Gemma token embedding, read from the safetensors file for each prompt.

    With pp > 1 the model takes the embedded tokens. The full table is 262208 x 3840, so a
    rank reads only the rows of its prompt tokens. With pp == 1 the model embeds the tokens.
    """

    def __init__(self, gemma_root: str) -> None:
        files, pref = gte._weight_files(gemma_root)
        self._file = files[pref + "embed_tokens.weight"]
        self._key = pref + "embed_tokens.weight"

    def __call__(self, ids: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        from safetensors import safe_open

        with safe_open(self._file, "pt") as f:
            table = f.get_slice(self._key)
            rows = torch.stack([table[int(i) : int(i) + 1][0] for i in ids.tolist()])
        # Multiply the rows by sqrt(HIDDEN) in fp32, then cast them to the encoder dtype.
        # Gemma3TextEncoderTP does the same in its graph for pp == 1.
        rows = rows.float() * torch.tensor(gte.HIDDEN**0.5, dtype=torch.float32)
        return rows.to(dtype)[None]


class NeuronGemmaTextEncoder(nn.Module):
    """The Gemma-3 12B text encoder on Neuron. See the module docstring.

    ``dtype`` is the weight dtype. ``checkpoint`` is the LTX-2 checkpoint file. With it, the
    encoder also builds the embeddings processor, which ``encode_contexts`` needs.

    Example::

        te = NeuronGemmaTextEncoder("/ckpt/gemma", checkpoint="/ckpt/ltx-2.3-22b-dev.safetensors")
    """

    def __init__(
        self, gemma_root: str, dtype: torch.dtype = torch.bfloat16, checkpoint: str | None = None
    ) -> None:
        super().__init__()
        tp, tp_rank, pp, pp_rank = _group_layout()
        self.weight_dtype = dtype
        # Build the parameters in ``dtype``. The model loader sets the default dtype to the
        # pipeline dtype (bf16), and load_state_dict keeps the dtype of the parameters.
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(dtype)
        try:
            self._build(gemma_root, dtype, checkpoint, tp, tp_rank, pp, pp_rank)
        finally:
            torch.set_default_dtype(default_dtype)
        log = logger.info if tp_rank == 0 and pp_rank == 0 else logger.debug
        log(
            "[NeuronLTX2] Gemma text encoder on Neuron: tp %d (rank %d), %d stages (stage %d), "
            "%s, embeddings processor %s",
            tp,
            tp_rank,
            pp,
            pp_rank,
            dtype,
            "on Neuron" if self.processor is not None else "on the host",
        )

    def _build(self, gemma_root, dtype, checkpoint, tp, tp_rank, pp, pp_rank) -> None:
        self.model = gte.Gemma3TextEncoderTP(
            tp=tp,
            tp_group=None,
            all_reduce=_all_reduce,
            pp=pp,
            pp_rank=pp_rank,
            pp_group=_PP_GROUP,
        ).eval()
        gte.load_gemma_shard(self.model, gemma_root, tp_rank, dtype)
        self._embed = _HostEmbedding(gemma_root)
        self._compiled = None
        # Build the embeddings processor (the Gemma features and the two connectors) on
        # the same ranks. The connector heads and the feed-forward split over the SP x
        # guidance grid. The feature input channels split over the TP group.
        self.processor = None
        if checkpoint is not None:
            from vllm_omni_neuron.diffusion.models.ltx2 import ltx2_text_connector as tc

            proc = tc.EmbeddingsProcessorTP(
                ws=tp,
                rank=tp_rank,
                tp=pp,
                tp_rank=pp_rank,
                tp_group=_PP_GROUP,
                pp=1,
                pp_rank=0,
                pp_group=None,
                world_group=_TP_GROUP,
                all_reduce=_all_reduce,
            ).eval()
            # The processor runs in the encoder dtype (bf16 by default).
            self.processor = tc.load_processor_shard(proc, checkpoint).to(dtype)
        self._compiled_features: dict[int, Any] = {}
        self._compiled_connect = None

    @property
    def dtype(self) -> torch.dtype:
        """The dtype that upstream reads for the prompt embeddings."""
        return self.weight_dtype

    @property
    def device(self) -> torch.device:
        """The device of the encoder weights."""
        return next(self.model.parameters()).device

    def _run(self, x, *tables):
        if self._compiled is None:
            self._compiled = torch.compile(
                self.model,
                backend=self._backend(),
                fullgraph=True,
                options={"model_name": "ltx2_gemma_te"},
            )
        return self._compiled(x, *tables)

    def _backend(self) -> str:
        from vllm_neuron.envs import get_compile_backend_name

        return get_compile_backend_name()

    @torch.no_grad()
    def encode_contexts(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The connector outputs of the real tokens ``ids``: video ``[1, 1024, 4096]`` and
        audio ``[1, 1024, 2048]``, float32 on the host. The hidden states stay on the device.

        The features and the connectors are two graphs. One graph for both gives a
        different result on each call at the 256-token bucket.

        Example::

            video, audio = te.encode_contexts(torch.tensor([2, 651, 3001]))
        """
        if self.processor is None:
            raise RuntimeError(
                "The Neuron text encoder has no embeddings processor. Give the LTX-2 "
                "checkpoint file to NeuronGemmaTextEncoder(checkpoint=...)."
            )
        hs, n = self._hidden_states(ids)
        device = self.device
        fn = self._compiled_features.get(hs.shape[2])
        if fn is None:
            fn = torch.compile(
                self.processor.features,
                backend=self._backend(),
                fullgraph=True,
                options={"model_name": "ltx2_text_features"},
            )
            self._compiled_features[hs.shape[2]] = fn
        video, audio = fn(hs, torch.tensor([n]).to(device))
        if self._compiled_connect is None:
            self._compiled_connect = torch.compile(
                self.processor.connect,
                backend=self._backend(),
                fullgraph=True,
                options={"model_name": "ltx2_text_connectors"},
            )
        video, audio = self._compiled_connect(video, audio)
        return video.cpu().float(), audio.cpu().float()

    def _hidden_states(self, ids: torch.Tensor) -> tuple[torch.Tensor, int]:
        """The 49 hidden states ``[49, 1, L, 3840]`` on the device, for the real tokens ``ids``
        right-padded to their bucket ``L``, and the real token count."""
        n = int(ids.numel())
        length = gte.bucket_for(n)
        padded = torch.cat([ids, ids.new_zeros(length - n)])
        device = self.device
        if self.model.pp == 1:
            x = padded[None].to(device)
        else:
            x = self._embed(padded, self.weight_dtype).to(device)
        # Use fp32 RoPE tables. With bf16 weights, the RoPE then makes q and k fp32, so the
        # Q.K scores are in fp32.
        rope = gte.rope_tables(length, torch.float32)
        tables = [*rope["full"], *rope["sliding"], gte.causal_mask(length, n)]
        return self._run(x, *(t.to(device) for t in tables)), n

    @torch.no_grad()
    def encode_tokens(self, ids: torch.Tensor) -> torch.Tensor:
        """The 49 hidden states ``[49, n, 3840]`` (host, float32) of the real tokens ``ids``.

        Example::

            hs = te.encode_tokens(torch.tensor([2, 651, 3001]))
        """
        hs, n = self._hidden_states(ids)  # [49, 1, L, D]
        return hs.cpu().float()[:, 0, :n]

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        output_hidden_states: bool = True,
        **kwargs: Any,
    ):
        """The transformers call: left-padded ``[B, S]`` ids -> ``.hidden_states``.

        Example::

            out = te(input_ids=ids, attention_mask=mask, output_hidden_states=True)
        """
        start = time.perf_counter()
        ids = input_ids.cpu()
        mask = torch.ones_like(ids) if attention_mask is None else attention_mask.cpu()
        b, s = ids.shape
        out = torch.zeros(gte.N_LAYERS + 1, b, s, gte.HIDDEN, dtype=torch.float32)
        for row in range(b):
            keep = mask[row].bool()
            real = ids[row][keep]
            hs = self.encode_tokens(real)
            out[:, row, keep] = hs
        first = not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0
        (logger.info if first else logger.debug)(
            "[NeuronLTX2] Neuron text encode: %d prompt(s), %s tokens, %.2f s",
            b,
            [int(m.sum()) for m in mask],
            time.perf_counter() - start,
        )
        return SimpleNamespace(hidden_states=tuple(out.unbind(0)))
