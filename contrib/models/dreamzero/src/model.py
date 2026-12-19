# SPDX-License-Identifier: Apache-2.0
"""NeuronDreamZeroModel: DreamZero's encoders and its causal diffusion transformer, as graphs
driven from the host.

A session is served in attention windows of ``max_chunk_size`` requests. Each request denoises
the next chunk of ``num_frame_per_block`` latent frames together with its action chunk, after
committing what the session has observed: the window's first request its first frame, a later
request the clean latents of the chunk before.

  prompt -> UMT5TextEncoder -> prompt embeddings                             (once per session)
  window start:
    newest frame -> ClipImageEncoder -> image tokens
    newest frame -> WanObservationEncoder -> image condition, first-frame latent
    prompt embeddings + image tokens -> cross-attention keys and values      (1 run per branch)
    first-frame latent -> commit pass -> its keys and values                 (1 run per branch)
  later requests:
    newest frame -> WanObservationEncoder -> clean latents of the last chunk
    clean latents -> commit pass -> their keys and values                    (1 run per branch)
  every request:
    noise -> denoise pass x num_inference_steps -> chunk latents, actions    (1 run per branch
                                                                              and step)

The branches are those of classifier-free guidance: the prompt and the negative prompt. They run
one after the other through the same graphs, each with its own keys and values, which are graph
outputs that stay on the device and are inputs of the window's later passes. The host holds the
latents between the steps, combines the branches and runs vLLM-Omni's UniPC sampler in float32.
Every graph has one static shape.

With ``device_sampler`` the combination of the branches and the sampler step are a graph too
(:mod:`.sampler`): the latents, the actions and the sampler's memory stay on the device between
the steps, a request's passes are submitted without waiting for one another, and the host reads
the chunk once, at the end.

A commit or denoise pass attends to the first frame and the chunks committed before its own. One
graph of each kind serves every chunk of a window: it takes the keys and values of the most
chunks a pass can see, empty ones for those not committed yet, and a mask that hides them. With
``position_graphs`` each chunk of a window has its own commit graph and its own denoise graph
instead (:meth:`NeuronDreamZeroModel.graph_for`), which take the committed keys and values alone
and no mask.
"""

import collections
import copy
import dataclasses
from typing import Callable, NamedTuple

import torch
from torch import nn
from vllm_omni.diffusion.models.schedulers.scheduling_flow_unipc_multistep import (
    FlowUniPCMultistepScheduler,
)

from .checkpoint import DreamZeroCheckpoint
from .image_encoder import ClipImageEncoder, preprocess
from .sampler import guided_step, unipc_coefficients
from .text_encoder import UMT5TextEncoder
from .transformer import CausalWanTransformer, TimeConditioning, rope_tables
from .vae import ObservationStream, WanObservationEncoder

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


class Branch(NamedTuple):
    """One guidance branch's state of an attention window, on the device."""

    cross: tuple[torch.Tensor, ...]  # every block's text and image keys and values
    #: Every block's keys and values of the first frame, then of each committed chunk.
    segments: list[tuple[torch.Tensor, torch.Tensor]]


@dataclasses.dataclass
class Window:
    """An attention window of a session."""

    image: torch.Tensor  # [1, 20, T, h, w] float32, host: the image condition of its frames
    branches: tuple[Branch, ...]
    chunks: int = 0  # chunks denoised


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


class NeuronDreamZeroModel(nn.Module):
    """DreamZero for one robot observation at a time.

    ``config`` is the checkpoint's action-head configuration and ``frame_size`` the height and
    width of the stitched camera frame. A request takes ``steps`` sampler steps with timestep
    shift ``sigma_shift`` and guidance scale ``cfg_scale``; a scale of 1 or less runs the prompt
    branch alone. ``dtype`` is the weight dtype. ``tp`` ranks run the model together: ``tp_rank``
    is this rank and ``all_reduce(x)`` adds ``x`` over them. ``image_encoder_tp`` splits the image
    encoder over the ranks too, instead of every rank holding all of it. ``text_encoder_offload``
    has the text encoder on the device only while it encodes a prompt. ``position_graphs`` gives
    each chunk of a window its own commit and denoise graphs (:meth:`graph_for`).
    ``device_sampler`` runs the guidance combination and the sampler on the device.
    """

    def __init__(
        self,
        config: dict,
        model_dir: str,
        frame_size: tuple[int, int],
        steps: int,
        cfg_scale: float,
        sigma_shift: float,
        dtype: torch.dtype = torch.bfloat16,
        tp: int = 1,
        tp_rank: int = 0,
        all_reduce: Callable | None = None,
        image_encoder_tp: bool = False,
        text_encoder_offload: bool = False,
        position_graphs: bool = False,
        device_sampler: bool = False,
    ):
        super().__init__()
        dit = config["diffusion_model_cfg"]
        height, width = frame_size
        self.config = config
        self.dtype = dtype
        self.steps = int(steps)
        self.cfg_scale = float(cfg_scale)
        self.sigma_shift = float(sigma_shift)
        self.position_graphs = bool(position_graphs)
        self.device_sampler = bool(device_sampler)
        self.frames = dit["num_frame_per_block"]
        self.chunks = dit["max_chunk_size"]
        self.horizon = config["action_horizon"]
        self.action_dim = config["action_dim"]
        self.state_dim = config["max_state_dim"]
        self.latent_size = (height // 8, width // 8)
        self.grid = (height // 16, width // 16)
        self.tokens = self.grid[0] * self.grid[1]
        self.head_dim = dit["dim"] // dit["num_heads"]
        self.checkpoint = DreamZeroCheckpoint(model_dir)

        self.text_encoder = UMT5TextEncoder(dtype, offload=text_encoder_offload)
        image_tp = (tp, tp_rank, all_reduce) if image_encoder_tp else ()
        self.image_encoder = ClipImageEncoder(dtype, *image_tp)
        self.vae = WanObservationEncoder(height, width, config["num_frames"], self.frames, dtype)
        self.transformer = CausalWanTransformer(config, self.grid, dtype, tp, tp_rank, all_reduce)
        self.conditioning = TimeConditioning(self.checkpoint, config)
        self.scheduler = FlowUniPCMultistepScheduler(
            num_train_timesteps=1000, shift=1, use_dynamic_shifting=False
        )
        self._image_graph: Callable = self.image_encoder
        self._condition_graph: Callable = self.transformer.cross_keys
        self._first_graph: Callable = self.transformer.commit
        self._commit_graph: Callable = self.transformer.commit
        self._denoise_graph: Callable = self.transformer.denoise
        self._graphs: dict[tuple[str, int], Callable] = {}
        self._step_graph: Callable = guided_step
        self._inflight: collections.deque[torch.Tensor] = collections.deque()
        self._tables: dict[tuple[int, bool], tuple[torch.Tensor | None, ...]] = {}
        self._constants: tuple | None = None
        self._schedule: list[tuple] | None = None
        self._sampler_tables: tuple | None = None

    @property
    def device(self) -> torch.device:
        return self.transformer.head.weight.device

    def load_weights(self) -> None:
        """Load this rank's shards of the text encoder and the transformer, the image encoder
        (whole on every rank without ``image_encoder_tp``), and the VAE encoder, which is the
        same on every rank."""
        self.text_encoder.load_weights(self.checkpoint.model_dir)
        self.image_encoder.load_weights(self.checkpoint)
        self.vae.load_weights(self.checkpoint)
        self.transformer.load_weights(self.checkpoint)

    def compile(self, *args, **kwargs) -> "NeuronDreamZeroModel":
        """Wrap the units in lazy ``torch.compile``; each NEFF builds on first use."""
        transformer = self.transformer
        self.text_encoder.compile(*args, **kwargs)
        self.vae.compile(*args, **kwargs)
        self._image_graph = compile_unit(
            self.image_encoder, "dreamzero_image_encoder", *args, **kwargs
        )
        self._condition_graph = compile_unit(
            transformer.cross_keys, "dreamzero_condition", *args, **kwargs
        )
        self._first_graph = compile_unit(
            transformer.commit, "dreamzero_first_frame", *args, **kwargs
        )
        if self.device_sampler:
            self._step_graph = compile_unit(guided_step, "dreamzero_sampler_step", *args, **kwargs)
        if self.position_graphs:
            # A kind's graphs share a code object: room for one Dynamo graph per chunk.
            dynamo = torch._dynamo.config
            dynamo.recompile_limit = max(dynamo.recompile_limit, self.chunks)
            for chunk in range(self.chunks):
                self._graphs["denoise", chunk] = compile_unit(
                    transformer.denoise, f"dreamzero_denoise_{chunk}", *args, **kwargs
                )
            # A window's last chunk is not committed.
            for chunk in range(self.chunks - 1):
                self._graphs["commit", chunk] = compile_unit(
                    transformer.commit, f"dreamzero_commit_{chunk}", *args, **kwargs
                )
            return self
        self._commit_graph = compile_unit(transformer.commit, "dreamzero_commit", *args, **kwargs)
        self._denoise_graph = compile_unit(
            transformer.denoise, "dreamzero_denoise", *args, **kwargs
        )
        return self

    def graph_for(self, kind: str, chunk: int) -> Callable:
        """The ``"commit"`` or ``"denoise"`` graph of chunk ``chunk`` of a window.

        With ``position_graphs`` every chunk has its own (``dreamzero_commit_<chunk>``,
        ``dreamzero_denoise_<chunk>``), whose keys are the first frame, the ``chunk`` chunks
        committed before it and its own tokens. Else the one graph of the kind, whose keys are
        those of the window's last pass of the kind.
        """
        graph = self._commit_graph if kind == "commit" else self._denoise_graph
        return self._graphs.get((kind, chunk), graph)

    def _track(self, output):
        """Bound the executions in flight by waiting on the output submitted
        ``MAX_INFLIGHT_GRAPHS - 2`` ago; ``output`` is a graph's tensor or tuple of tensors."""
        from vllm_omni_neuron.diffusion.device import await_device_tensor

        self._inflight.append(output[0] if isinstance(output, tuple) else output)
        if len(self._inflight) > MAX_INFLIGHT_GRAPHS - 2:
            await_device_tensor(self._inflight.popleft())
        return output

    def _samplers(self) -> tuple[FlowUniPCMultistepScheduler, FlowUniPCMultistepScheduler]:
        """A new video sampler and a new action sampler, set to the request's timesteps."""
        video, action = copy.deepcopy(self.scheduler), copy.deepcopy(self.scheduler)
        video.set_timesteps(self.steps, shift=self.sigma_shift)
        action.set_timesteps(self.steps, shift=self.sigma_shift)
        if self.config["decouple_inference_noise"]:
            # The video stops at video_inference_final_noise; the actions go on to no noise.
            final, top = self.config["video_inference_final_noise"], video.sigmas[0].item()
            video.sigmas = video.sigmas * (top - final) / top + final
            video.timesteps = (video.sigmas[:-1] * 1000).to(torch.int64)
        return video, action

    def schedule(self) -> list[tuple]:
        """Each step's video and action timesteps and, on the device, its action-encoder
        embedding, block modulations and head modulation."""
        if self._schedule is None:
            video, action = self._samplers()
            device, cond = self.device, self.conditioning
            self._schedule = [
                (
                    video_t,
                    action_t,
                    cond.action(action_t).to(device),
                    cond.blocks(video_t, action_t).to(device),
                    cond.head(video_t).to(device),
                )
                for video_t, action_t in zip(video.timesteps.tolist(), action.timesteps.tolist())
            ]
        return self._schedule

    def sampler_tables(self) -> tuple:
        """On the device, for ``device_sampler``: each step's coefficients ``[13]`` of the video
        and of the action sampler, and the zeros that a request's sampler memory starts from,
        three per stream (float32)."""
        if self._sampler_tables is None:
            device = self.device
            video, action = (unipc_coefficients(sampler) for sampler in self._samplers())
            coefficients = [
                (v.contiguous().to(device), a.contiguous().to(device))
                for v, a in zip(video, action)
            ]
            shapes = (
                (1, self.transformer.out_channels, self.frames, *self.latent_size),
                (1, self.horizon, self.action_dim),
            )
            memory = tuple(
                tuple(torch.zeros(shape, dtype=torch.float32).to(device) for _ in range(3))
                for shape in shapes
            )
            self._sampler_tables = (coefficients, memory)
        return self._sampler_tables

    def constants(self) -> tuple:
        """On the device: the block modulations of a commit pass (timestep 0), the group of each
        token of a denoise pass (video; action and state) as one-hot rows, and the keys and
        values of a chunk that is not committed yet (None with ``position_graphs``, whose passes
        take no such chunk)."""
        if self._constants is None:
            device, video = self.device, self.frames * self.tokens
            which = torch.zeros(video + self.horizon + 1, 2)
            which[:video, 0] = 1.0
            which[video:, 1] = 1.0
            empty = None
            if not self.position_graphs:
                blocks = self.transformer.blocks
                shape = (len(blocks), blocks[0].self_attn.heads, video, self.head_dim)
                empty = (
                    torch.zeros(shape, dtype=torch.float32).to(device),
                    torch.zeros(shape, dtype=self.dtype).to(device),
                )
            self._constants = (self.conditioning.blocks(0.0).to(device), which.to(device), empty)
        return self._constants

    def tables(
        self, chunk: int, denoise: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """The device tables of a pass over chunk ``chunk`` of a window: the RoPE cos and sin of
        its tokens and the additive mask ``[1, 1, 1, S]`` of its keys. The keys are the first
        frame, one segment per earlier chunk the pass can see, and its own tokens; the mask hides
        the segments from ``chunk`` on, which are not committed yet. With ``position_graphs`` the
        pass takes the committed segments alone and the mask is None."""
        if (chunk, denoise) not in self._tables:
            first = 1 + chunk * self.frames
            # Action and state tokens count on from those of the chunks before.
            registers = (
                (range(chunk * self.horizon, (chunk + 1) * self.horizon), range(chunk, chunk + 1))
                if denoise
                else ()
            )
            cos, sin = rope_tables(
                self.head_dim, self.grid, range(first, first + self.frames), registers
            )
            mask = None
            if not self.position_graphs:
                segment = self.frames * self.tokens
                slots = self.chunks - (1 if denoise else 2)
                keep = torch.ones(self.tokens + slots * segment + cos.shape[0], dtype=torch.bool)
                keep[self.tokens + chunk * segment : self.tokens + slots * segment] = False
                mask = torch.zeros(1, 1, 1, keep.shape[0]).masked_fill(~keep, MASKED)
                mask = mask.to(self.device)
            self._tables[chunk, denoise] = (cos.to(self.device), sin.to(self.device), mask)
        return self._tables[chunk, denoise]

    def _history(self, branch: Branch, denoise: bool) -> tuple[torch.Tensor, ...]:
        """The keys and values a pass takes: the branch's segments, then empty ones up to the
        pass's static number of segments; with ``position_graphs`` the branch's segments alone."""
        segments = branch.segments
        if not self.position_graphs:
            segments = segments + [self.constants()[2]] * self.chunks
            segments = segments[: self.chunks - (0 if denoise else 1)]
        return tuple(t for segment in segments for t in segment)

    @torch.no_grad()
    def encode_prompt(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Token ids and attention mask ``[1, 512]`` -> prompt embeddings ``[1, 512, 4096]``
        (float32, host), zero at the padded positions."""
        device = self.device
        with self.text_encoder.device_session(device):
            output = self.text_encoder(input_ids.to(device), attention_mask.to(device))
            return output.last_hidden_state.cpu().to(torch.float32)

    @torch.no_grad()
    def start_window(
        self, stream: ObservationStream, frame: torch.Tensor, prompts: tuple[torch.Tensor, ...]
    ) -> Window:
        """Start an attention window of a session at ``frame`` ``[1, 3, 1, H, W]`` in [-1, 1]
        (host); ``prompts`` are the prompt embeddings of each guidance branch, the prompt's
        first. The window's first frame is committed."""
        device = self.device
        tokens = self._track(self._image_graph(preprocess(frame[:, :, 0]).to(device)))
        image, latent = self.vae.start_window(stream, frame)
        cos, sin = (t.to(device) for t in rope_tables(self.head_dim, self.grid, range(0, 1)))
        y = image[:, :, :1].to(device)
        latent = latent.to(device)
        branches = []
        for prompt in prompts:
            cross = self._track(self._condition_graph(prompt.to(device), tokens))
            segment = self._track(
                self._first_graph(latent, y, self.constants()[0], cos, sin, cross)
            )
            branches.append(Branch(cross, [segment]))
        return Window(image, tuple(branches))

    @torch.no_grad()
    def commit(self, window: Window, latents: torch.Tensor) -> None:
        """Commit the clean latents ``[1, 16, F, h, w]`` (float32, host) of the last chunk the
        window denoised."""
        device, chunk = self.device, window.chunks - 1
        first = 1 + chunk * self.frames
        y = window.image[:, :, first : first + self.frames].to(device)
        latents = latents.to(device)
        cos, sin, mask = self.tables(chunk, denoise=False)
        graph = self.graph_for("commit", chunk)
        for branch in window.branches:
            history = self._history(branch, denoise=False)
            segment = graph(latents, y, self.constants()[0], cos, sin, branch.cross, history, mask)
            branch.segments.append(self._track(segment))

    @torch.no_grad()
    def denoise(
        self, window: Window, state: torch.Tensor, noise: torch.Tensor, action_noise: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Denoise the window's next chunk.

        state: the normalised state ``[1, 1, max_state_dim]``; noise: ``[1, 16, F, h, w]``;
        action_noise: ``[1, horizon, action_dim]``. Returns the chunk's latents ``[1, 16, F, h,
        w]`` and its normalised actions ``[1, horizon, action_dim]``. All float32 on the host.
        """
        device, chunk = self.device, window.chunks
        first = 1 + chunk * self.frames
        y = window.image[:, :, first : first + self.frames].to(device)
        state = state.to(torch.float32).to(device)
        cos, sin, mask = self.tables(chunk, denoise=True)
        which = self.constants()[1]
        graph = self.graph_for("denoise", chunk)
        histories = [self._history(branch, denoise=True) for branch in window.branches]

        def velocities(x, actions, action_time, mods, head_mods):
            """Each branch's video and action velocity of ``x`` and ``actions`` (device)."""
            return [
                self._track(
                    graph(
                        x,
                        y,
                        actions,
                        state,
                        action_time,
                        mods,
                        head_mods,
                        which,
                        cos,
                        sin,
                        branch.cross,
                        history,
                        mask,
                    )
                )
                for branch, history in zip(window.branches, histories)
            ]

        x, actions = noise.to(torch.float32), action_noise.to(torch.float32)
        if self.device_sampler:
            # Per stream: the sample, the corrected sample of the step before, and the x0 of
            # the two steps before.
            coefficients, memory = self.sampler_tables()
            video, action = (x.to(device), *memory[0]), (actions.to(device), *memory[1])
            for (_, _, action_time, mods, head_mods), coefs in zip(self.schedule(), coefficients):
                outputs = velocities(video[0], action[0], action_time, mods, head_mods)
                velocity, action_velocity = outputs[0]
                negative = outputs[1][0] if len(outputs) > 1 else None
                out = self._track(
                    self._step_graph(
                        velocity, negative, action_velocity, video, action, *coefs, self.cfg_scale
                    )
                )
                video, action = (*out[:3], video[2]), (*out[3:], action[2])
            x, actions = video[0].cpu(), action[0].cpu()
            self._inflight.clear()
            window.chunks += 1
            return x, actions

        video_sampler, action_sampler = self._samplers()
        for video_t, action_t, action_time, mods, head_mods in self.schedule():
            outputs = velocities(x.to(device), actions.to(device), action_time, mods, head_mods)
            # Guidance is on the video; the actions are the prompt branch's.
            velocity, action_velocity = (t.cpu() for t in outputs[0])
            if len(outputs) > 1:
                negative = outputs[1][0].cpu()
                velocity = negative + self.cfg_scale * (velocity - negative)
            self._inflight.clear()
            x = video_sampler.step(velocity, video_t, x, return_dict=False)[0]
            actions = action_sampler.step(action_velocity, action_t, actions, return_dict=False)[0]
        window.chunks += 1
        return x, actions
