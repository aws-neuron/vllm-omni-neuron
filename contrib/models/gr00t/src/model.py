# SPDX-License-Identifier: Apache-2.0
"""NeuronGr00tModel: GR00T N1.7 model inputs to an action chunk, as three graphs driven from the
host.

  image patches -> Qwen3VisionEncoder -> image tokens, DeepStack features    (1 graph run)
  image tokens + text embeddings + state -> Prefix -> vl_embeds, state token (1 graph run)
  noise -> ActionDenoiser x num_inference_timesteps -> actions               (4 graph runs)

A deployment has one embodiment and one camera resolution, so its token sequence is the same for
every request up to the instruction: the instruction and the closing tokens sit at the end, and
the host pads them to a fixed length. The host looks up the text embeddings, builds the masks of
the request's padding, and supplies the RoPE tables and each step's timestep tensors. Every graph
has one static shape.

Two options, both off by default, take work out of a request and leave its arithmetic as it is,
so the actions are the same up to the rounding of sums taken over fewer rows:

  - ``prompt_token_buckets``: a prefix graph per listed instruction length, and a request runs the
    shortest that holds its instruction. The padding follows the last real token under a causal
    mask, so the real tokens' features do not depend on it. A shorter graph pads its vl_embeds
    with zero rows to the full length, so the graphs after the prefix keep one shape.
  - ``cross_attention_kv_cache``: a fourth graph, ``ActionDenoiser.cross_keys``, runs once after
    the prefix and gives each cross-attending block's keys and values over the rows that block
    attends to (text or image). The denoising steps take them in place of vl_embeds.

Three more options, off by default, remove work that every rank repeats and bytes that every
request uploads. The first two leave the arithmetic as it is; the third adds the mergers' results
over the ranks, as the blocks' MLPs are added:

  - ``output_rank_denoiser``: the denoiser is replicated and the request returns the output rank's
    actions, so only that rank builds, loads and runs the denoiser (and the keys/values graph).
    The other ranks run their shards of the vision and prefix graphs.
  - ``compact_uploads``: a request uploads its pixels as uint8, one frame per patch, and its text
    embeddings without the rows at the image positions. The vision graph normalises the pixels
    and repeats the frame over the temporal patch, as the image processor does on the host; the
    prefix graph does not read the rows at the image positions.
  - ``sharded_patch_mergers``: the vision tower's four patch mergers are TP shards under one
    all-reduce (see ``vision``), where each rank otherwise computes all four in full.
"""

import collections
from typing import Callable, NamedTuple

import torch
from torch import nn
from transformers import AutoConfig

from .action_head import ActionDenoiser, FeatureEncoder, TimeConditioning, require_image_blocks
from .checkpoint import LANGUAGE, Gr00tCheckpoint
from .qwen import QwenLanguageModel, mrope_positions, mrope_tables
from .vision import Qwen3VisionEncoder

#: The Lite runtime holds at most this many submitted executions; one more fails with
#: "Execution Queue Full".
MAX_INFLIGHT_GRAPHS = 8
COMPILER_ARGS: tuple[str, ...] = (
    "--model-type=transformer",
    "--auto-cast=none",
    "-O1",
    "--hbm-scratchpad-page-size=2048",
    "--internal-hlo2tensorizer-options=--hierarchy-splitter=false --layers-per-module=0",
)
MASKED = torch.finfo(torch.float32).min


class PaddingMasks(NamedTuple):
    """What the graphs need of one request's padding (instruction length)."""

    key: torch.Tensor  # [1, 1, 1, l] additive: the real tokens of the request's l-token sequence
    # [1, 1, 1, L] additive: the real tokens that are not image tokens. With the key/value cache
    # [1, 1, 1, T], over the T rows that are not image tokens.
    text: torch.Tensor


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


def _additive(keep: torch.Tensor) -> torch.Tensor:
    """A bool mask (True to attend) as an additive float32 mask."""
    return torch.zeros(keep.shape, dtype=torch.float32).masked_fill(~keep, MASKED)


class Prefix(nn.Module):
    """The language model and the action head's encoders of its features, as one graph. The
    vl_embeds of a sequence shorter than ``length`` (a prompt bucket) are padded with zero rows to
    ``length``."""

    def __init__(self, language: QwenLanguageModel, encoder: FeatureEncoder, length: int):
        super().__init__()
        self.language = language
        self.encoder = encoder
        self.length = length

    def forward(self, image_tokens, deepstack, text, cos, sin, mask, key_mask, state):
        features = self.language(image_tokens, deepstack, text, cos, sin, mask)
        vl_embeds, state = self.encoder(features, key_mask, state)
        pad = self.length - vl_embeds.shape[1]
        if pad:
            rows = vl_embeds.new_zeros(1, pad, vl_embeds.shape[2])
            vl_embeds = torch.cat([vl_embeds, rows], dim=1)
        return vl_embeds, state


class NeuronGr00tModel(nn.Module):
    """GR00T N1.7 for one robot observation at a time.

    ``config`` is the checkpoint's ``Gr00tN1d7Config``. ``layout_ids`` are the token ids ``[l]`` of
    an observation of this deployment with an empty instruction and ``grid`` the patch grid (rows,
    columns) of its images; a request's instruction has at most ``max_prompt_tokens`` tokens.
    ``dtype`` is the weight dtype of the language model and the action head and ``vision_dtype``
    that of the vision tower. ``tp`` ranks run the model together: ``tp_rank`` is this rank and
    ``all_reduce(x)`` adds ``x`` over them. ``prompt_token_buckets`` are instruction lengths below
    ``max_prompt_tokens`` that get a prefix graph of their own, and ``cross_attention_kv_cache``
    projects the denoiser's cross-attention keys and values once per request.
    ``output_rank_denoiser`` leaves the denoiser to rank 0, ``compact_uploads`` uploads uint8
    pixels of one frame and the text rows of the embeddings, and ``sharded_patch_mergers`` splits
    the vision tower's patch mergers over the ranks.
    """

    def __init__(
        self,
        config,
        model_dir: str,
        embodiment_id: int,
        layout_ids: torch.Tensor,
        grid: tuple[int, int],
        max_prompt_tokens: int,
        dtype: torch.dtype = torch.bfloat16,
        vision_dtype: torch.dtype = torch.float32,
        tp: int = 1,
        tp_rank: int = 0,
        all_reduce: Callable | None = None,
        prompt_token_buckets: tuple[int, ...] = (),
        cross_attention_kv_cache: bool = False,
        output_rank_denoiser: bool = False,
        compact_uploads: bool = False,
        sharded_patch_mergers: bool = False,
    ):
        super().__init__()
        self.config = config
        self.dtype = dtype
        self.embodiment_id = int(embodiment_id)
        self.horizon = int(config.action_horizon)
        self.action_dim = int(config.max_action_dim)
        self.checkpoint = Gr00tCheckpoint(model_dir)
        # The backbone's configuration comes from its own repository, as in vLLM-Omni.
        backbone = AutoConfig.from_pretrained(config.model_name, trust_remote_code=True)
        text, vision = backbone.text_config, backbone.vision_config

        # The static token sequence: the tokens up to the instruction, then the instruction and
        # the closing tokens, padded to max_prompt_tokens + the closing tokens. A prompt bucket
        # is a shorter sequence of the same tokens.
        layout_ids = layout_ids.cpu().reshape(-1)
        image = layout_ids == backbone.image_token_id
        merge = vision.spatial_merge_size
        self.grid = (int(grid[0]), int(grid[1]))
        self.image_tokens = self.grid[0] * self.grid[1] // merge**2
        starts = torch.nonzero(image & ~torch.roll(image, 1)).flatten().tolist()
        if not starts or int(image.sum()) != len(starts) * self.image_tokens:
            raise ValueError(
                f"the layout has {int(image.sum())} image tokens, not {self.image_tokens} per image"
            )
        self.images = len(starts)
        self.text_start = starts[-1] + self.image_tokens + 1
        self._prefix_ids = layout_ids[: self.text_start].clone()
        buckets = sorted({int(max_prompt_tokens), *(int(b) for b in prompt_token_buckets)})
        if buckets[0] < 0 or buckets[-1] != int(max_prompt_tokens):
            raise ValueError(
                f"prompt_token_buckets {list(prompt_token_buckets)} must lie between 0 and "
                f"max_prompt_tokens ({max_prompt_tokens})"
            )
        self.lengths = tuple(layout_ids.shape[0] + bucket for bucket in buckets)
        self.length = self.lengths[-1]
        self._image = torch.cat(
            [image, torch.zeros(self.length - image.shape[0], dtype=torch.bool)]
        )
        positions = mrope_positions(self._image, (self.grid[0] // merge, self.grid[1] // merge))
        rope = text.rope_parameters
        self._tables = (
            *mrope_tables(positions, text.head_dim, rope["rope_theta"], rope["mrope_section"]),
            _additive(torch.ones(self.length, self.length, dtype=torch.bool).tril()[None, None]),
            _additive(self._image[None, None, None]),
        )

        shards = {"tp": tp, "tp_rank": tp_rank, "all_reduce": all_reduce}
        self.compact_uploads = bool(compact_uploads)
        self.vision = Qwen3VisionEncoder(
            vision,
            self.grid,
            vision_dtype,
            **shards,
            uint8_patches=self.compact_uploads,
            sharded_mergers=bool(sharded_patch_mergers),
        )
        self.prefix = Prefix(
            QwenLanguageModel(
                text, config.select_layer, tuple(starts), dtype, **shards, text_rows=compact_uploads
            ),
            FeatureEncoder(config, self.embodiment_id, dtype, **shards),
            self.length,
        )
        # None on a rank that leaves the denoiser to the output rank.
        self.denoiser = (
            ActionDenoiser(config, self.embodiment_id, dtype, tuple(starts), self.image_tokens)
            if tp_rank == 0 or not output_rank_denoiser
            else None
        )
        self.cross_attention_kv_cache = bool(cross_attention_kv_cache)
        if self.cross_attention_kv_cache:
            require_image_blocks(config)
        self.conditioning = TimeConditioning(self.checkpoint, config)
        self._embedding: torch.Tensor | None = None  # host
        self._vision_graph: Callable = self.vision
        self._prefix_graphs: dict[int, Callable] = dict.fromkeys(self.lengths, self.prefix)
        self._keys_graph: Callable | None = None
        self._step_graph: Callable | None = None
        if self.denoiser is not None:
            self._keys_graph = self.denoiser.cross_keys
            self._step_graph = (
                self.denoiser.cached_step if self.cross_attention_kv_cache else self.denoiser
            )
        self._inflight: collections.deque[torch.Tensor] = collections.deque()
        self._device_tables: dict[int, tuple[torch.Tensor, ...]] = {}
        self._schedule: list[tuple[torch.Tensor, torch.Tensor]] | None = None
        self._padding: dict[int, PaddingMasks] = {}

    @property
    def device(self) -> torch.device:
        return self.vision.position_embedding.device

    def load_weights(self) -> None:
        """Load this rank's shards of the three graphs; the text embedding table stays on the host."""
        self.vision.load_weights(self.checkpoint)
        self.prefix.language.load_weights(self.checkpoint)
        self.prefix.encoder.load_weights(self.checkpoint)
        if self.denoiser is not None:
            self.denoiser.load_weights(self.checkpoint)
        self._embedding = self.checkpoint.tensor(LANGUAGE + "embed_tokens.weight")

    def compile(self, *args, **kwargs) -> "NeuronGr00tModel":
        """Wrap the units in lazy ``torch.compile``; each NEFF builds on first use. A prompt
        bucket's prefix graph is ``gr00t_prefix_<sequence length>``, and Dynamo's
        ``recompile_limit`` is raised so that every bucket can compile its own."""
        dynamo = torch._dynamo.config
        dynamo.recompile_limit = max(dynamo.recompile_limit, len(self.lengths))
        self._vision_graph = compile_unit(self.vision, "gr00t_vision", *args, **kwargs)
        for length in self.lengths:
            name = "gr00t_prefix" if length == self.length else f"gr00t_prefix_{length}"
            self._prefix_graphs[length] = compile_unit(self.prefix, name, *args, **kwargs)
        step = self.denoiser
        if step is None:
            return self
        if self.cross_attention_kv_cache:
            self._keys_graph = compile_unit(step.cross_keys, "gr00t_cross_keys", *args, **kwargs)
            step = step.cached_step
        self._step_graph = compile_unit(step, "gr00t_action_step", *args, **kwargs)
        return self

    def _track(self, output):
        """Bound the executions in flight by waiting on the output submitted
        ``MAX_INFLIGHT_GRAPHS - 2`` ago; ``output`` is a graph's tensor or tuple of tensors."""
        from vllm_omni_neuron.diffusion.device import await_device_tensor

        self._inflight.append(output[0] if isinstance(output, tuple) else output)
        if len(self._inflight) > MAX_INFLIGHT_GRAPHS - 2:
            await_device_tensor(self._inflight.popleft())
        return output

    def tables(self, length: int) -> tuple[torch.Tensor, ...]:
        """The RoPE cos and sin and the causal mask of a ``length``-token sequence, and the
        image-token mask of the full sequence, on the device."""
        if length not in self._device_tables:
            cos, sin, causal, image = self._tables
            tables = (cos[:, :length], sin[:, :length], causal[:, :, :length, :length], image)
            self._device_tables[length] = tuple(t.contiguous().to(self.device) for t in tables)
        return self._device_tables[length]

    def schedule(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Each step's timestep embedding and AdaLayerNorm modulations, on the device."""
        if self._schedule is None:
            device = self.device
            self._schedule = [
                (time.to(device), mods.to(device)) for time, mods in self.conditioning.schedule()
            ]
        return self._schedule

    def padding(self, real: int, length: int) -> PaddingMasks:
        """The device masks of a ``length``-token sequence whose first ``real`` tokens are real."""
        if real not in self._padding:
            keep = torch.arange(self.length) < real
            text = keep[~self._image] if self.cross_attention_kv_cache else keep & ~self._image
            masks = PaddingMasks(
                _additive(keep[None, None, None, :length]), _additive(text[None, None, None])
            )
            self._padding[real] = PaddingMasks(*(m.to(self.device) for m in masks))
        return self._padding[real]

    def embed_text(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, int]:
        """Token ids ``[1, l]`` -> embeddings (float32, host) of the ids padded to the shortest of
        the static lengths that holds them, and ``l``. With ``compact_uploads`` the image tokens,
        whose embeddings the prefix graph does not read, are left out."""
        ids = input_ids.cpu().reshape(-1)
        real = ids.shape[0]
        if real > self.length or not torch.equal(ids[: self.text_start], self._prefix_ids):
            raise ValueError(
                f"the observation tokenizes to {real} tokens; this deployment takes {self.images} "
                f"images of a {self.grid[0]}x{self.grid[1]} patch grid and at most "
                f"{self.length - self.text_start} instruction and closing tokens"
            )
        length = next(length for length in self.lengths if real <= length)
        ids = torch.cat([ids, ids[-1:].expand(length - real)])
        if self.compact_uploads:
            ids = ids[~self._image[:length]]
        return torch.nn.functional.embedding(ids[None], self._embedding).to(torch.float32), real

    def patches(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """``pixel_values`` ``[N * P, patch_dim]`` -> the vision graph's input (host): the float32
        patches ``[N, P, patch_dim]``. With ``compact_uploads``, ``pixel_values`` are uint8, from
        an image processor that neither rescales nor normalises, and the input is the pixels
        ``[N, P, patch_dim / frames]`` of one frame: the processor repeats an image over the
        frames of the temporal patch."""
        count = self.grid[0] * self.grid[1]
        if not self.compact_uploads:
            return pixel_values.to(torch.float32).reshape(self.images, count, -1)
        if pixel_values.dtype != torch.uint8:
            raise ValueError(
                f"compact_uploads takes uint8 pixel_values, not {pixel_values.dtype}: build the "
                "policy with uint8_pixels=True"
            )
        vision = self.vision
        frames = pixel_values.reshape(self.images, count, vision.channels, vision.frames, -1)
        return frames[:, :, :, 0].reshape(self.images, count, -1)

    def encode(self, inputs: dict):
        """The state token of the request's observation, and the denoiser's inputs of its context:
        vl_embeds, the text mask and the image mask, or with the key/value cache the cross-attention
        keys and values and the text mask. A rank without the denoiser returns no context."""
        if int(inputs["embodiment_id"].reshape(-1)[0]) != self.embodiment_id:
            raise ValueError(f"this deployment serves embodiment id {self.embodiment_id}")
        grids = inputs["image_grid_thw"].reshape(-1, 3)[:, 1:].tolist()
        if grids != [list(self.grid)] * self.images:
            raise ValueError(
                f"this deployment takes {self.images} images of a {self.grid[0]}x{self.grid[1]} "
                f"patch grid, not grids {grids}"
            )
        device = self.device
        text, real = self.embed_text(inputs["input_ids"])
        length = text.shape[1]
        if self.compact_uploads:
            length += self.images * self.image_tokens  # the rows the embeddings leave out
        masks = self.padding(real, length)
        patches = self.patches(inputs["pixel_values"].cpu())
        state = inputs["state"].cpu().to(torch.float32).reshape(1, 1, -1)
        cos, sin, causal, image_mask = self.tables(length)
        image_tokens, deepstack = self._track(self._vision_graph(patches.to(device)))
        vl_embeds, state_token = self._track(
            self._prefix_graphs[length](
                image_tokens,
                deepstack,
                text.to(device),
                cos,
                sin,
                causal,
                masks.key,
                state.to(device),
            )
        )
        if self.denoiser is None:
            return state_token, ()
        if self.cross_attention_kv_cache:
            return state_token, (*self._track(self._keys_graph(vl_embeds)), masks.text)
        return state_token, (vl_embeds, masks.text, image_mask)

    def denoise(self, state_token, context: tuple[torch.Tensor, ...], noise: torch.Tensor):
        """Integrate ``noise`` ``[1, horizon, max_action_dim]`` to actions with one Euler step per
        timestep; the result is float32 on the host. A rank without the denoiser waits for its
        graphs of the request and returns None."""
        if self.denoiser is None:
            from vllm_omni_neuron.diffusion.device import await_device_tensor

            await_device_tensor(state_token)
            self._inflight.clear()
            return None
        x = noise.cpu().to(torch.float32).to(self.device)
        for time, modulations in self.schedule():
            x = self._track(self._step_graph(x, time, modulations, state_token, *context))
        actions = x.cpu()  # waits for the last step, and so for every graph of the request
        self._inflight.clear()
        return actions

    @torch.no_grad()
    def get_action(self, inputs: dict, noise: torch.Tensor) -> torch.Tensor:
        """The action chunk ``[1, horizon, max_action_dim]`` (float32, host) of one observation;
        None on a rank without the denoiser, which runs its shards of the other graphs.

        inputs: the collated model inputs of vLLM-Omni's ``Gr00tN1d7Processor`` (``input_ids``
        ``[1, l]``, ``pixel_values`` ``[N * P, patch_dim]``, ``state`` ``[1, 1, max_state_dim]``,
        ``embodiment_id`` ``[1]``); noise: ``[1, horizon, max_action_dim]`` float32.
        """
        return self.denoise(*self.encode(inputs), noise)

    def warm_up(self, inputs: dict) -> None:
        """Run ``inputs``, an observation with an empty instruction, once per prompt bucket, so
        that every graph compiles."""
        noise = torch.zeros(1, self.horizon, self.action_dim)
        ids = inputs["input_ids"].cpu().reshape(1, -1)
        for i, length in enumerate(self.lengths):
            # The shortest bucket takes the ids as they are, a longer one ids of its own length.
            filler = ids[:, -1:].expand(1, length - ids.shape[1] if i else 0)
            self.get_action({**inputs, "input_ids": torch.cat([ids, filler], dim=1)}, noise)
