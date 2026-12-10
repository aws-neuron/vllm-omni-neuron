# SPDX-License-Identifier: Apache-2.0
"""NeuronPi05Model: pi0.5 model inputs to an action chunk, as three graphs driven from the host.

  images -> SiglipVisionEncoder -> image tokens                      (1 graph run)
  image tokens + text embeddings -> GemmaPrefix -> keys, values      (1 graph run)
  noise -> ActionExpert x num_steps -> actions                       (num_steps graph runs)

The host looks up the text embeddings, builds the RoPE tables and attention masks of the
request's padding, and supplies the AdaRMS modulations of each step. Every graph has one static
shape, or with ``camera_buckets`` and ``text_buckets`` one per bucket: a request then leaves out
the absent camera slots and the text padding that its buckets do not hold.
"""

import collections
from typing import Callable, NamedTuple

import torch
from torch import nn
from vllm_omni.diffusion.models.pi05 import (
    Pi05Config,
    get_gemma_config,
    make_att_2d_masks,
    prepare_attention_masks_4d,
)

from .checkpoint import EMBEDDING, Pi05Checkpoint
from .gemma import ActionExpert, GemmaPrefix, TimeConditioning, rope_tables
from .vision import IMAGE, TOKENS, SiglipVisionEncoder

#: The Lite runtime holds at most this many submitted executions; one more fails with
#: "Execution Queue Full".
MAX_INFLIGHT_GRAPHS = 8
PADDING_CACHE_SIZE = 8
COMPILER_ARGS: tuple[str, ...] = (
    "--model-type=transformer",
    "--auto-cast=none",
    "-O1",
    "--hbm-scratchpad-page-size=2048",
    "--internal-hlo2tensorizer-options=--hierarchy-splitter=false --layers-per-module=0",
)


class PaddingTables(NamedTuple):
    """What the graphs need of one request's padding (absent cameras, text length)."""

    cos: torch.Tensor  # [1, S, 256] RoPE of the prefix positions
    sin: torch.Tensor
    mask: torch.Tensor  # [1, 1, S, S] additive: a token attends to the real prefix tokens
    action_cos: torch.Tensor  # [1, H, 256] RoPE of the action positions
    action_sin: torch.Tensor
    action_mask: (
        torch.Tensor
    )  # [1, 1, H, S + H]: an action attends to the real prefix and all actions


def padding_tables(pad: torch.Tensor, horizon: int) -> PaddingTables:
    """Return the position tables and attention masks of prefix padding mask ``pad`` (``[1, S]``
    bool, True for a real token).

    Positions count the real tokens only, and the actions continue after the last real prefix
    token.
    """
    pad = pad.to(torch.bool)
    size = pad.shape[1]
    mask = prepare_attention_masks_4d(make_att_2d_masks(pad, torch.zeros_like(pad)))
    cos, sin = rope_tables(torch.cumsum(pad, dim=1) - 1)

    action_pad = torch.ones(1, horizon, dtype=torch.bool)
    # The first action opens a block; the others attend within it in both directions.
    action_att = torch.tensor([1] + [0] * (horizon - 1), dtype=torch.float32)[None]
    action_mask = torch.cat(
        [pad[:, None, :].expand(1, horizon, size), make_att_2d_masks(action_pad, action_att)], dim=2
    )
    positions = torch.sum(pad, dim=-1)[:, None] + torch.cumsum(action_pad, dim=1) - 1
    action_cos, action_sin = rope_tables(positions)
    return PaddingTables(
        cos,
        sin,
        mask.to(torch.float32),
        action_cos,
        action_sin,
        prepare_attention_masks_4d(action_mask).to(torch.float32),
    )


def bucket_sizes(configured, maximum: int, name: str) -> tuple[int, ...]:
    """The ascending sizes of ``configured`` (a list of ints, or None for no buckets), with
    ``maximum`` as the last one."""
    sizes = () if configured is None else configured
    if not isinstance(sizes, (list, tuple)) or any(
        isinstance(b, bool) or not isinstance(b, int) or not 1 <= b <= maximum for b in sizes
    ):
        raise ValueError(
            f"{name} must be a list of integers from 1 to {maximum}, got {configured!r}"
        )
    return tuple(sorted({*sizes, maximum}))


def bucket_for(count: int, buckets: tuple[int, ...]) -> int:
    """The smallest of the ascending ``buckets`` that holds ``count``."""
    return next(b for b in buckets if count <= b)


def kept_tokens(
    image_masks: list[torch.Tensor],
    lang_masks: torch.Tensor,
    camera_buckets: tuple[int, ...],
    text_buckets: tuple[int, ...],
) -> tuple[list[int], int]:
    """Return the camera slots and the number of text tokens that a request with these masks
    runs.

    Absent slots are dropped from the last one back, down to the smallest camera bucket that
    holds the present cameras, and the text is cut to the smallest text bucket that holds its last
    real token. A dropped token is padding: no real token and no action attends to it, and the
    position of a real token is the count of the real tokens before it. So the kept tokens have
    the :func:`padding_tables` they had, and the actions are the same up to rounding (the
    attention sums run over fewer terms).
    """
    present = [bool(m) for m in image_masks]
    slots = bucket_for(sum(present), camera_buckets)
    absent = [slot for slot, real in enumerate(present) if not real]
    dropped = absent[len(absent) - (len(present) - slots) :]
    real = lang_masks.reshape(-1).nonzero()
    text_len = bucket_for(int(real[-1]) + 1 if len(real) else 0, text_buckets)
    return [slot for slot in range(len(present)) if slot not in dropped], text_len


def worker_tp_layout() -> tuple[int, int, Callable | None]:
    """``(tp, tp_rank, all_reduce)`` of this process's TP group; one rank and no all-reduce in a
    process without ``torch.distributed`` (a script or a single-process test)."""
    if not torch.distributed.is_initialized():
        return 1, 0, None
    from vllm.distributed import (
        get_tensor_model_parallel_rank,
        get_tensor_model_parallel_world_size,
        tensor_model_parallel_all_reduce,
    )

    return (
        get_tensor_model_parallel_world_size(),
        get_tensor_model_parallel_rank(),
        tensor_model_parallel_all_reduce,
    )


def compile_unit(fn: Callable, model_name: str, *args, **kwargs) -> Callable:
    """``torch.compile`` one fixed-shape unit under its own NEFF ``model_name``."""
    options = {
        **(kwargs.pop("options", None) or {}),
        "model_name": model_name,
        "compiler_args": list(COMPILER_ARGS),
    }
    kwargs.setdefault("fullgraph", True)
    return torch.compile(fn, *args, dynamic=False, options=options, **kwargs)


class NeuronPi05Model(nn.Module):
    """pi0.5 for one robot observation at a time.

    ``dtype`` is the weight dtype of the two Gemma models and ``vision_dtype`` that of the vision
    tower. ``tp`` ranks run the model together: ``tp_rank`` is this rank and ``all_reduce(x)``
    adds ``x`` over them. ``camera_buckets`` and ``text_buckets`` list the camera-slot counts and
    the text lengths, below ``max_cameras`` and ``tokenizer_max_length``, that get graphs of
    their own (:func:`kept_tokens`); without them every request runs the maximum shape.
    ``output_rank_denoiser`` builds the action expert on rank 0 only: it is replicated, so the
    other ranks then run the vision and prefix graphs, whose all-reduces span the TP group, and
    return no actions.
    """

    def __init__(
        self,
        config: Pi05Config,
        model_dir: str,
        dtype: torch.dtype = torch.bfloat16,
        vision_dtype: torch.dtype = torch.float32,
        tp: int = 1,
        tp_rank: int = 0,
        all_reduce: Callable | None = None,
        camera_buckets: list[int] | None = None,
        text_buckets: list[int] | None = None,
        output_rank_denoiser: bool = False,
    ):
        super().__init__()
        if tuple(config.image_resolution) != (IMAGE, IMAGE):
            raise ValueError(
                f"pi0.5 on Neuron takes {IMAGE}x{IMAGE} images, not {tuple(config.image_resolution)}"
            )
        self.config = config
        self.dtype = dtype
        self.cameras = int(config.max_cameras)
        self.text_len = int(config.tokenizer_max_length)
        self.camera_buckets = bucket_sizes(camera_buckets, self.cameras, "camera_buckets")
        self.text_buckets = bucket_sizes(text_buckets, self.text_len, "text_buckets")
        self.horizon = int(config.chunk_size)
        self.action_dim = int(config.max_action_dim)
        self.checkpoint = Pi05Checkpoint(model_dir)
        vlm = get_gemma_config(config.paligemma_variant)
        expert = get_gemma_config(config.action_expert_variant)
        if vlm.depth != expert.depth or vlm.head_dim != expert.head_dim:
            raise ValueError(
                "the action expert must have the depth and head size of the prefix model"
            )
        self.width = vlm.width

        shards = {"tp": tp, "tp_rank": tp_rank, "all_reduce": all_reduce}
        self.vision = SiglipVisionEncoder(vision_dtype, vlm.width, **shards)
        self.prefix = GemmaPrefix(vlm.width, vlm.mlp_dim, vlm.num_heads, vlm.depth, dtype, **shards)
        self.expert = (
            ActionExpert(
                expert.width, expert.mlp_dim, expert.num_heads, expert.depth, self.action_dim, dtype
            )
            if tp_rank == 0 or not output_rank_denoiser
            else None
        )
        self.conditioning = TimeConditioning(
            self.checkpoint, expert.depth, config.min_period, config.max_period
        )
        self._embedding: torch.Tensor | None = None  # host
        self._vision_graph: Callable = self.vision
        self._prefix_graph: Callable = self.prefix
        self._step_graph: Callable | None = self.expert
        self._inflight: collections.deque[torch.Tensor] = collections.deque()
        self._padding: collections.OrderedDict[bytes, PaddingTables] = collections.OrderedDict()
        self._schedules: dict[int, tuple[torch.Tensor, list[torch.Tensor]]] = {}

    @property
    def device(self) -> torch.device:
        return self.vision.position_embedding.device

    @property
    def shapes(self) -> list[tuple[int, int]]:
        """The ``(camera slots, text tokens)`` of every shape that the graphs run."""
        return [(cameras, text) for cameras in self.camera_buckets for text in self.text_buckets]

    def load_weights(self) -> None:
        """Load this rank's shards of its models; the text embedding table stays on the host."""
        self.vision.load_weights(self.checkpoint)
        self.prefix.load_weights(self.checkpoint)
        if self.expert is not None:
            self.expert.load_weights(self.checkpoint)
        self._embedding = self.checkpoint.tensor(EMBEDDING)

    def compile(self, *args, **kwargs) -> "NeuronPi05Model":
        """Wrap this rank's units in lazy ``torch.compile``; each NEFF builds on first use. Raises
        Dynamo's ``recompile_limit`` so that every shape can compile its own graphs."""
        dynamo = torch._dynamo.config
        dynamo.recompile_limit = max(dynamo.recompile_limit, len(self.shapes))
        self._vision_graph = compile_unit(self.vision, "pi05_vision", *args, **kwargs)
        self._prefix_graph = compile_unit(self.prefix, "pi05_prefix", *args, **kwargs)
        if self.expert is not None:
            self._step_graph = compile_unit(self.expert, "pi05_action_step", *args, **kwargs)
        return self

    def _track(self, output):
        """Bound the executions in flight by waiting on the output submitted
        ``MAX_INFLIGHT_GRAPHS - 2`` ago; ``output`` is a graph's tensor or tuple of tensors."""
        from vllm_omni_neuron.diffusion.device import await_device_tensor

        self._inflight.append(output[0] if isinstance(output, tuple) else output)
        if len(self._inflight) > MAX_INFLIGHT_GRAPHS - 2:
            await_device_tensor(self._inflight.popleft())
        return output

    def embed_text(self, lang_tokens: torch.Tensor) -> torch.Tensor:
        """Token ids ``[1, T]`` -> embeddings ``[1, T, W]`` times ``sqrt(W)``, float32, on the host."""
        rows = torch.nn.functional.embedding(lang_tokens.cpu(), self._embedding).to(torch.float32)
        return rows * torch.tensor(self.width**0.5, dtype=torch.float32)

    def padding(self, image_masks: list[torch.Tensor], lang_masks: torch.Tensor) -> PaddingTables:
        """The device tables of this padding; the last ``PADDING_CACHE_SIZE`` paddings stay uploaded."""
        pad = torch.cat(
            [m.cpu().reshape(1, 1).expand(1, TOKENS) for m in image_masks] + [lang_masks.cpu()],
            dim=1,
        ).to(torch.bool)
        key = pad.numpy().tobytes()
        tables = self._padding.pop(key, None)
        if tables is None:
            device = self.device
            tables = PaddingTables(*(t.to(device) for t in padding_tables(pad, self.horizon)))
            if len(self._padding) >= PADDING_CACHE_SIZE:
                self._padding.popitem(last=False)
        self._padding[key] = tables
        return tables

    def schedule(self, num_steps: int) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """The Euler step size ``[1]`` and each step's AdaRMS modulations, on the device."""
        if num_steps not in self._schedules:
            device = self.device
            dt = torch.tensor([-1.0 / num_steps], dtype=torch.float32).to(device)
            mods = [m.to(device) for m in self.conditioning.schedule(num_steps)]
            self._schedules[num_steps] = (dt, mods)
        return self._schedules[num_steps]

    def encode_prefix(self, images, image_masks, lang_tokens, lang_masks):
        """The request's device tables and the keys and values of its image and text tokens (of
        those that its buckets hold)."""
        if len(images) != self.cameras or len(image_masks) != self.cameras:
            raise ValueError(f"expected {self.cameras} camera slots, got {len(images)}")
        if lang_tokens.shape != (1, self.text_len):
            raise ValueError(
                f"expected token ids of shape (1, {self.text_len}), got {tuple(lang_tokens.shape)}"
            )
        slots, text_len = kept_tokens(
            image_masks, lang_masks, self.camera_buckets, self.text_buckets
        )
        images, image_masks = [images[i] for i in slots], [image_masks[i] for i in slots]
        lang_tokens, lang_masks = lang_tokens[:, :text_len], lang_masks[:, :text_len]
        device = self.device
        tables = self.padding(image_masks, lang_masks)
        pixels = torch.cat([image.cpu().to(torch.float32) for image in images]).to(device)
        text = self.embed_text(lang_tokens).to(device)
        image_tokens = self._track(self._vision_graph(pixels))
        keys, values = self._track(
            self._prefix_graph(image_tokens, text, tables.cos, tables.sin, tables.mask)
        )
        return tables, keys, values

    def denoise(self, tables: PaddingTables, keys, values, noise: torch.Tensor, num_steps: int):
        """Integrate ``noise`` ``[1, horizon, max_action_dim]`` to actions in ``num_steps`` Euler
        steps over the prefix ``keys`` and ``values``; the result is float32 on the host."""
        dt, modulations = self.schedule(num_steps)
        x = noise.cpu().to(torch.float32).to(self.device)
        for step in range(num_steps):
            x = self._track(
                self._step_graph(
                    x,
                    dt,
                    modulations[step],
                    tables.action_cos,
                    tables.action_sin,
                    tables.action_mask,
                    keys,
                    values,
                )
            )
        actions = x.cpu()  # waits for the last step, and so for every graph of the request
        self._inflight.clear()
        return actions

    @torch.no_grad()
    def sample_actions(
        self,
        images: list[torch.Tensor],
        image_masks: list[torch.Tensor],
        lang_tokens: torch.Tensor,
        lang_masks: torch.Tensor,
        noise: torch.Tensor,
        num_steps: int | None = None,
    ) -> torch.Tensor | None:
        """The action chunk ``[1, horizon, max_action_dim]`` (float32, host) of one observation;
        None on a rank without the action expert, once its prefix graph has run.

        images: one ``[1, 3, 224, 224]`` tensor in [-1, 1] per camera slot; image_masks: one
        ``[1]`` bool per slot, False for an absent camera; lang_tokens and lang_masks:
        ``[1, tokenizer_max_length]``; noise: ``[1, horizon, max_action_dim]`` float32.
        """
        num_steps = self.config.num_inference_steps if num_steps is None else num_steps
        tables, keys, values = self.encode_prefix(images, image_masks, lang_tokens, lang_masks)
        if self.expert is None:
            from vllm_omni_neuron.diffusion.device import await_device_tensor

            await_device_tensor(keys)  # waits for the prefix graph, and so for the vision graph
            self._inflight.clear()
            return None
        return self.denoise(tables, keys, values, noise, num_steps)
