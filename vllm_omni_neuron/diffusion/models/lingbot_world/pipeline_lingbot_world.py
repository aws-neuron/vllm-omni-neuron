# SPDX-License-Identifier: Apache-2.0
"""Neuron LingBot-World-V2 causal-fast pipeline on the paged real-time runtime.

Upstream's ``LingBotWorldCausalDMDPipeline`` with Neuron components, role-aware through
upstream's ``DiffusionStageRole``. FULL / DENOISE run the DiT
(:class:`.lingbot_transformer.LingBotTransformer3DModel`, TP8 x CP8 at LNC 1) through
:class:`.dit_runtime.LingBotDiTRuntime`'s static graphs over the paged KV pool; ENCODE and
DECODE (:mod:`.roles`) run beside it on the role workers (:mod:`.role_workers`), reached through
:class:`.aux_backend.LingBotAuxBackend`. Serving is step execution; request mode runs only the
warm-up rollout, which compiles every DiT graph at load. ``docs/design/ar_diffusion.md``
describes the chunk loop and the ENCODE / DECODE overlap.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field, fields, replace
from typing import Any, ClassVar

import numpy as np
import torch
from torch import nn
from transformers import AutoTokenizer
from vllm_omni.config.stage_config import DiffusionStageRole, resolve_diffusion_stage_role
from vllm_omni.diffusion.data import DiffusionOutput
from vllm_omni.diffusion.distributed.utils import get_local_device
from vllm_omni.diffusion.interaction.modality_handlers.camera import CameraSession
from vllm_omni.diffusion.models.lingbot_world.actions import (
    LINGBOT_CONTROLLER_TRANSLATION_UNIT,
    camera_trajectory_from_absolute_pose,
    integrate_lingbot_camera_actions,
)
from vllm_omni.diffusion.models.lingbot_world.camera import (
    _REFERENCE_HEIGHT,
    _REFERENCE_WIDTH,
    CameraTrajectory,
    _prepare_framewise_poses,
    interpolate_camera_trajectory,
)
from vllm_omni.diffusion.models.lingbot_world.pipeline import (
    _MAX_SEQUENCE_LENGTH,
    LINGBOT_DMD_TIMESTEPS,
    LingBotWorldCausalDMDPipeline,
    _build_shifted_flow_schedule,
    _positive_finite_flow_shift,
    _validate_parallel_config,
    _validate_scheduler_config,
)
from vllm_omni.diffusion.models.utils import _load_json
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.experimental.ar_diffusion.capability import ARDiffusionKVCacheSpec
from vllm_omni.experimental.ar_diffusion.runner import resolve_ar_diffusion_kv_config
from vllm_omni.experimental.ar_diffusion.tick_protocol import (
    ARDiffusionChunkMetadata,
    ARDiffusionTickRequest,
)
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

from vllm_omni_neuron.diffusion.ar_diffusion.capability import SupportsNeuronARDiffusionKV
from vllm_omni_neuron.diffusion.ar_diffusion.kv_cache import paged_inputs_from_contexts
from vllm_omni_neuron.diffusion.models.lingbot_world.dist import (
    broadcast_cpu_from_rank0,
    fatal_on_output_rank,
    is_output_rank,
)
from vllm_omni_neuron.diffusion.models.lingbot_world.dit_runtime import (
    DEFAULT_MAX_INFLIGHT,
    LingBotDiTRuntime,
)
from vllm_omni_neuron.diffusion.models.lingbot_world.role_workers import DEFAULT_AUX
from vllm_omni_neuron.diffusion.models.lingbot_world.roles import LingBotRoles, _tokenize

logger = logging.getLogger(__name__)

#: Extra-args key of the synthetic warm-up requests (one AR chunk each).
WARMUP_KEY = "_neuron_lingbot_warmup_chunk"
#: Warm-up chunks: chunk 0 compiles the DiT graphs of the filling history (chunks 1-4 reuse them:
#: the fill level is values only); chunk 5 is the first with every listed history frame visible
#: (``history_full``), so a runtime with steady-state graph variants compiles them at load too.
WARMUP_CHUNKS = 6
#: Text-encoder outputs / DiT text K/V kept per prompt.
_PROMPT_CACHE_SIZE = 4


class LingBotWarmupError(BaseException):
    """A warm-up chunk failed. A ``BaseException`` so that upstream's warm-up loop, which
    catches ``Exception`` and continues, cannot swallow it and desynchronize the ranks."""


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1e3, 2)


def _lru(cache: OrderedDict, key, make: Callable[[], Any], size: int = _PROMPT_CACHE_SIZE):
    """``cache[key]``, made on a miss; the cache keeps the last ``size`` keys."""
    if key in cache:
        cache.move_to_end(key)
        return cache[key]
    if size == 1:
        cache.clear()  # release the old entry before making the new one
    value = cache[key] = make()
    while len(cache) > size:
        cache.popitem(last=False)
    return value


def _tail(trajectory: CameraTrajectory, stop: int | None = None) -> CameraTrajectory:
    """The pose before frame ``stop`` (default: the last), the next chunk's anchor."""
    stop = int(trajectory.poses.shape[0]) if stop is None else stop
    return CameraTrajectory(
        poses=trajectory.poses[stop - 1 : stop].clone(),
        intrinsics=trajectory.intrinsics[stop - 1 : stop].clone(),
    )


@dataclass(frozen=True)
class LingBotNeuronConfig:
    """The pipeline's ``model_config`` keys."""

    height: int = 480  # ar_diffusion_height
    width: int = 832  # ar_diffusion_width
    num_layers: int | None = None  # lingbot_num_layers (< 40: smoke tests only)
    max_inflight: int = DEFAULT_MAX_INFLIGHT  # lingbot_max_inflight
    aux: dict = field(default_factory=lambda: dict(DEFAULT_AUX))  # lingbot_aux
    timing_file: str | None = None  # lingbot_timing_file: per-chunk timing rows (JSON lines)
    # Live camera interaction (a session without a camera action script or trajectory):
    decode_before_commit: bool = False  # lingbot_decode_before_commit
    camera_lookahead: bool = False  # lingbot_camera_lookahead

    @classmethod
    def from_model_config(cls, model_config: dict) -> LingBotNeuronConfig:
        for key in ("lingbot_reuse_last_step_kv", "lingbot_share_first_block_kv"):
            if model_config.get(key):
                raise NotImplementedError(f"{key} is not supported by the Neuron LingBot pipeline")
        num_layers = model_config.get("lingbot_num_layers")
        return cls(
            height=int(model_config.get("ar_diffusion_height", 480)),
            width=int(model_config.get("ar_diffusion_width", 832)),
            num_layers=int(num_layers) if num_layers else None,
            max_inflight=int(model_config.get("lingbot_max_inflight", DEFAULT_MAX_INFLIGHT)),
            aux={**DEFAULT_AUX, **dict(model_config.get("lingbot_aux") or {})},
            timing_file=model_config.get("lingbot_timing_file"),
            decode_before_commit=bool(model_config.get("lingbot_decode_before_commit", False)),
            camera_lookahead=bool(model_config.get("lingbot_camera_lookahead", False)),
        )


@dataclass
class _StartedChunk:
    """A chunk whose first ``steps`` denoise passes are already on the device."""

    prep: Any
    x_t: torch.Tensor | None  # the last launched step's (x_t, flow)
    flow: torch.Tensor | None
    steps: int
    started: float


@dataclass
class _CameraLookahead:
    """A live chunk's camera, evaluated before its chunk-boundary interaction apply."""

    absolute: torch.Tensor  # the boundary's absolute poses on a snapshot of the camera session
    anchor: CameraTrajectory | None  # the camera tail before the chunk


@dataclass
class _NeuronLingBotSession:
    """Model-owned per-session state (the attention history belongs to the runner's KV pool)."""

    next_chunk_index: int = 0
    prefetched: dict[int, Any] = field(default_factory=dict)  # chunk -> launched ChunkPrep
    # chunk -> its first denoise steps, launched by the previous chunk's post_decode.
    started: dict[int, _StartedChunk] = field(default_factory=dict)
    # chunk -> the camera its prep was launched on ahead of its boundary, which has to apply
    # exactly these poses for the launches to be kept (prepare_next_chunk).
    lookahead: dict[int, _CameraLookahead] = field(default_factory=dict)


class NeuronLingBotWorldPipeline(
    LingBotRoles,
    LingBotWorldCausalDMDPipeline,
    SupportsNeuronARDiffusionKV,
):
    """LingBot-World-V2 real-time generation on Trainium (see the module docstring).

    Every graph is compiled and the DiT's warm-up rollout runs at load: ``enforce_eager`` and
    ``ar_diffusion_kv_config.warmup_cudagraph: false`` are rejected. A role instance gets the
    decoder's VAE (``shared_vae``) and, in CPU tests, ``compile_graphs=False`` from its host.
    """

    supports_step_execution: ClassVar[bool] = True
    supports_chunk_step_grouping: ClassVar[bool] = True
    # Only the DiT is a module of the DiT stage; the VAE and UMT5 run in their own role instances.
    _dit_modules: ClassVar[list[str]] = ["transformer"]
    _encoder_modules: ClassVar[list[str]] = []
    _vae_modules: ClassVar[list[str]] = []
    _AR_BRANCH = "main"

    def __init__(
        self, *, od_config, prefix: str = "", shared_vae=None, compile_graphs: bool = True
    ) -> None:
        # Upstream's __init__ builds the GPU modules; Neuron builds its own.
        nn.Module.__init__(self)
        del prefix
        if getattr(od_config, "enforce_eager", False):
            raise ValueError(
                "NeuronLingBotWorldPipeline requires compiled execution; enforce_eager is not "
                "supported"
            )
        self.od_config = od_config
        self.stage_role = resolve_diffusion_stage_role(
            getattr(od_config, "stage_role", None), getattr(od_config, "model_stage", None)
        )
        is_role = self.stage_role in (DiffusionStageRole.ENCODE, DiffusionStageRole.DECODE)
        if not is_role and not resolve_ar_diffusion_kv_config(od_config).warmup_cudagraph:
            raise ValueError(
                "NeuronLingBotWorldPipeline compiles its DiT graphs in the warm-up rollout; "
                "ar_diffusion_kv_config.warmup_cudagraph: false is not supported"
            )
        model_config = dict(getattr(od_config, "model_config", None) or {})
        config = LingBotNeuronConfig.from_model_config(model_config)
        model = od_config.model
        local_files_only = os.path.isdir(model)
        self._model_path = model
        self._vae_config = _load_json(model, "vae/config.json", local_files_only)
        self.vae_scale_factor_temporal = int(self._vae_config.get("scale_factor_temporal", 4))
        self.vae_scale_factor_spatial = int(self._vae_config.get("scale_factor_spatial", 8))
        self._ar_height, self._ar_width = config.height, config.width
        transformer_config = _load_json(model, "transformer/config.json", local_files_only)
        self._frames_per_chunk = int(transformer_config.get("num_frames_per_block", 3))
        if self.stage_role != DiffusionStageRole.DECODE:
            self.tokenizer = AutoTokenizer.from_pretrained(
                model, subfolder="tokenizer", local_files_only=local_files_only
            )
        if is_role:
            # Its host (the role-worker world) has set up this role's world.
            self.device = getattr(od_config, "device", None) or get_local_device()
            if self.stage_role == DiffusionStageRole.ENCODE:
                self._init_encode_role(model_config, compile_graphs=compile_graphs, vae=shared_vae)
            else:
                self._init_decode_role(model_config, compile_graphs=compile_graphs)
            return
        if self.stage_role == DiffusionStageRole.DENOISE_DECODE:
            raise NotImplementedError("LingBot runs the VAE decode in its own DECODE role")
        _validate_parallel_config(od_config)
        self._lingbot_pixel_output_mode = "native"
        self._lingbot_leased_post_attention = False
        self._reuse_last_step_kv = False
        self._first_block_kv_cpu_limit_bytes = 0
        self.device = get_local_device()
        self.weights_sources: list = []  # load_weights reads the checkpoint itself (TP-sharded)

        from vllm_omni_neuron.diffusion.models.lingbot_world.lingbot_transformer import (
            LingBotTransformer3DModel,
        )

        # The DiT's sequence parallelism is set up for this resolution's chunk tokens.
        self.transformer = LingBotTransformer3DModel.from_config(
            transformer_config, num_layers=config.num_layers, latent_size=self._latent_hw()
        ).to(getattr(od_config, "dtype", torch.bfloat16))

        scheduler_config = _load_json(model, "scheduler/scheduler_config.json", local_files_only)
        _validate_scheduler_config(scheduler_config)
        configured_shift = getattr(od_config, "flow_shift", None)
        checkpoint_shift = scheduler_config.get("flow_shift", scheduler_config.get("shift", 5.0))
        shift = _positive_finite_flow_shift(
            checkpoint_shift if configured_shift is None else configured_shift
        )
        # _parse_request reads scheduler.config.shift; the DMD schedule itself is closed form.
        self.scheduler = nn.Module()
        self.scheduler.config = type("SchedulerConfig", (), {"shift": shift})()

        self._ar_diffusion_kv_state = None
        self._conditioning_projection_revision = 0
        self._ar_sessions: dict[str, _NeuronLingBotSession] = {}
        self._prompt_embeds_cache: OrderedDict = OrderedDict()
        self._text_kv_cache: OrderedDict = OrderedDict()
        self._kv_views: tuple[torch.Tensor, ...] | None = None
        self._max_inflight = config.max_inflight
        self._decode_before_commit = config.decode_before_commit
        self._camera_lookahead = config.camera_lookahead
        self._role_world = None
        if self.stage_role == DiffusionStageRole.FULL:
            from vllm_omni_neuron.diffusion.models.lingbot_world.role_workers import role_world

            # The role workers' placement, validated at load.
            self._role_world = role_world(
                config.aux,
                geometry={"ar_diffusion_height": config.height, "ar_diffusion_width": config.width},
            )
        self._aux = None  # the LingBotAuxBackend on DiT rank 0 (the role workers, or injected)
        self._runtime: LingBotDiTRuntime | None = None
        self._compile_graphs = False
        self._perf_file = config.timing_file
        self.setup_diffusion_pipeline_profiler(
            profiler_targets=[],
            enable_diffusion_pipeline_profiler=od_config.enable_diffusion_pipeline_profiler,
        )

    # -- placement ---------------------------------------------------------------------

    @property
    def _is_dit(self) -> bool:
        role = getattr(self, "stage_role", DiffusionStageRole.FULL)
        return role in (DiffusionStageRole.FULL, DiffusionStageRole.DENOISE)

    def _latent_hw(self) -> tuple[int, int]:
        s = self.vae_scale_factor_spatial
        return self._ar_height // s, self._ar_width // s

    def to(self, *args, **kwargs):
        """Only the DiT lives on the stage's ranks; ENCODE / DECODE are placed when built."""
        if self._is_dit:
            self.transformer.to(*args, **kwargs)
        return self

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]] | None = None):
        del weights
        if not self._is_dit:
            return None  # ENCODE / DECODE components load their weights when built
        path = self._model_path
        if not os.path.isdir(path):
            from huggingface_hub import snapshot_download

            path = snapshot_download(path)
            self._model_path = path
        self.transformer.load_weights(os.path.join(path, "transformer"))
        return None

    def compile(self, *args, **kwargs):
        """The DiT runtime (its graphs compile in the warm-up rollout) and the role workers."""
        del args, kwargs
        if not self._is_dit:
            return self  # ENCODE / DECODE graphs compile when built
        self._compile_graphs = True
        self._runtime = None
        self.runtime  # noqa: B018 - build now, with the stage's device
        self._start_aux()
        return self

    @property
    def runtime(self) -> LingBotDiTRuntime:
        if self._runtime is None:
            latent_h, latent_w = self._latent_hw()
            self._runtime = LingBotDiTRuntime(
                self.transformer,
                device=self.device,
                latent_height=latent_h,
                latent_width=latent_w,
                frames_per_chunk=self._frames_per_chunk,
                compile_graphs=self._compile_graphs,
                max_inflight=self._max_inflight,
                last_update_graph=self._decode_before_commit,
            )
            if self._kv_views is not None:
                self._runtime.bind_kv_cache(self._kv_views)
        return self._runtime

    def _start_aux(self) -> None:
        """FULL: start the role workers on DiT rank 0 (DENOISE gets :meth:`set_aux_backend`)."""
        role = getattr(self, "stage_role", DiffusionStageRole.FULL)
        if role != DiffusionStageRole.FULL or not is_output_rank() or self._aux is not None:
            return
        from vllm_neuron import envs

        if envs.VLLM_NEURON_CPU_MODE:
            logger.warning("LingBot role workers (ENCODE / DECODE) are not started in CPU mode")
            return
        from vllm_omni_neuron.diffusion.models.lingbot_world.role_workers import (
            ROLE_CHANNELS_ATTR,
            LingBotRoleWorkers,
        )

        channels = getattr(self.od_config, ROLE_CHANNELS_ATTR, None)
        if channels is None:
            raise RuntimeError(
                "LingBot role workers are started by the stage executor: set "
                "distributed_executor_backend: vllm_omni_neuron.diffusion.models.lingbot_world."
                "executor.LingBotWorldExecutor (see examples/lingbot_world/)"
            )
        self._aux = LingBotRoleWorkers(self._role_world, channels)

    def set_aux_backend(self, backend) -> None:
        """Inject the ENCODE / DECODE backend (a :class:`.aux_backend.LingBotAuxBackend`)."""
        self._aux = backend

    def _require_aux(self):
        if self._aux is None:
            raise RuntimeError(
                "LingBot ENCODE / DECODE backend (VAE, condition encoder, UMT5) is not running on "
                "DiT rank 0"
            )
        return self._aux

    # -- runtime interface ----------------------------------------------------------------

    def ar_diffusion_kv_cache_spec(self) -> ARDiffusionKVCacheSpec:
        """Upstream's geometry with the Neuron DiT's state: TP-local heads with a CP-replicated
        history, no cross-attention pool (the text K/V is session-owned state)."""
        spec = super().ar_diffusion_kv_cache_spec()
        model = self.transformer
        latent_h, latent_w = self._latent_hw()
        frames = self._frames_per_chunk
        itemsize = torch.empty((), dtype=model.dtype).element_size()
        # Session-owned device state beside the KV pool: the text K/V of its prompt and up to two
        # chunks' prep outputs (the running chunk and the prefetched one: RoPE tables + camera
        # modulation of this rank's tokens), the chunk inputs and the sampler state.
        chunk_tokens = spec.tokens_per_frame * frames
        local_tokens = chunk_tokens // max(model.cp_size, 1)
        text_kv = 2 * model.num_layers * model.num_local_heads * _MAX_SEQUENCE_LENGTH
        text_kv *= model.head_dim * itemsize
        camera = model.num_layers * local_tokens * 2 * model.dim // model.tp_size * itemsize
        rope = 2 * chunk_tokens * model.head_dim * 4
        latent = (16 + 20 + 36) * frames * latent_h * latent_w * 4
        return replace(
            spec,
            num_kv_heads=int(model.num_local_heads),
            head_size=int(model.head_dim),
            cross_attention=(),
            model_owned_state_bytes_per_session=text_kv + 2 * (camera + rope + latent),
            # One session at a time: the role workers hold one session's condition and decode
            # state. Upstream's scheduler runs one request (max_num_seqs: 1) and queues the next;
            # admitting the queued session evicts (and releases) the finished one.
            session_capacity=1,
        )

    def _condition_encoder_cache_bytes(self) -> int:
        return 0  # the condition encoder's history lives on the role workers

    def _streaming_decode_bytes_per_session(self) -> int:
        return 0  # the decoder's state lives on the role workers

    def bind_neuron_kv_cache(self, kv_cache) -> None:
        """Bind the runner's paged pool views into the DiT (once, before the warm-up)."""
        self._kv_views = kv_cache.pool.flat()
        if self._runtime is not None:
            self._runtime.bind_kv_cache(self._kv_views)

    def ar_diffusion_warmup_requests(self, session_id: str) -> Iterator[OmniDiffusionRequest]:
        """A synthetic 6-chunk rollout (into the steady state): every DiT graph compiles at load."""
        for chunk in range(WARMUP_CHUNKS):
            yield OmniDiffusionRequest(
                prompt="warmup",
                sampling_params=OmniDiffusionSamplingParams(
                    seed=0,
                    extra_args={"session_id": session_id, "reset": chunk == 0, WARMUP_KEY: chunk},
                ),
                request_id=f"neuron-lingbot-warmup-{chunk}",
            )

    def _release_streaming_decode_state(self, session_id: str) -> None:
        # Reached from upstream's reset / close after the session's own state is dropped.
        if self._aux is not None and is_output_rank():
            with fatal_on_output_rank("the role workers' session release"):
                self._aux.release(session_id)

    # -- prompt / condition / camera (host side) -------------------------------------

    def encode_prompt(
        self,
        prompt: str,
        *,
        max_sequence_length: int,
        dtype: torch.dtype,
        request_id: str = "prompt",
    ):
        """UMT5 on the role workers (DiT rank 0), broadcast to every DiT rank; cached per prompt."""
        text = " ".join(prompt.strip().split())

        def encode():
            embeds = None
            if is_output_rank():
                with fatal_on_output_rank("the prompt encode"):
                    tokens = _tokenize(self.tokenizer, text, max_sequence_length)
                    aux = self._require_aux()
                    aux.submit_encode(
                        request_id, prompt_tokens=(tokens.input_ids, tokens.attention_mask)
                    )
                    embeds = aux.prompt_embeds(request_id).to(dtype)
            hidden = int(self.transformer.text_embedding[0].in_features)
            return broadcast_cpu_from_rank0(embeds, (1, max_sequence_length, hidden), dtype)

        return _lru(self._prompt_embeds_cache, (text, int(max_sequence_length), dtype), encode)

    def _session_text_kv(self, prompt_embeds: torch.Tensor, key) -> tuple[torch.Tensor, ...]:
        # One prompt's text K/V on the device, as the KV spec counts (the prompt embeddings stay
        # cached on the host), so nothing is allocated past the warm-up.
        return _lru(self._text_kv_cache, key, lambda: self.runtime.text_kv(prompt_embeds), size=1)

    def _vae_latent_stats(self, reference: torch.Tensor):
        """Upstream's, from the VAE config (the VAE itself is on the role workers)."""
        mean, std = (
            torch.as_tensor(self._vae_config[k], device=reference.device, dtype=reference.dtype)
            for k in ("latents_mean", "latents_std")
        )
        return mean.view(1, -1, 1, 1, 1), std.view(1, -1, 1, 1, 1)

    def _chunk_condition(self, session_id: str, chunk: int, dtype) -> torch.Tensor:
        """``[1, 20, F, h, w]`` (mask + normalized image latent) on every DiT rank (host)."""
        shape = (1, int(self.transformer.config.out_channels), self._frames_per_chunk)
        shape += self._latent_hw()
        latent = None
        if is_output_rank():
            with fatal_on_output_rank("the chunk condition"):
                latent = self._require_aux().condition(session_id, chunk).float()
                if tuple(latent.shape) != shape:
                    raise RuntimeError(
                        f"condition encoder returned {tuple(latent.shape)}, want {shape}"
                    )
        latent = broadcast_cpu_from_rank0(latent, shape, torch.float32)
        return self._condition_from_latents(latent, first_frame=chunk == 0, dtype=dtype)

    def _camera_params(
        self,
        inputs,
        *,
        previous: CameraTrajectory | None = None,
        latent_aligned: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, CameraTrajectory]:
        """Upstream ``_prepare_camera`` up to the ray grid (the prep graph builds the rays).

        Returns the prepared ``poses [F, 4, 4]`` and scaled ``intrinsics [F, 4]`` (float64) and
        the latent-aligned trajectory they were prepared from.
        """
        trajectory = inputs.camera_trajectory
        if trajectory is None:
            raise RuntimeError(
                "LingBot camera trajectory was not prepared before camera embedding."
            )
        available = int(trajectory.poses.shape[0])
        aligned = inputs.camera_actions is not None or latent_aligned
        if aligned and available != inputs.num_latent_frames:
            raise ValueError(
                "camera actions must produce exactly one pose per latent frame; "
                f"got camera_frames={available}, latent_frames={inputs.num_latent_frames}."
            )
        if not aligned:
            if available < inputs.num_frames:
                raise ValueError(
                    "camera trajectory frames must be at least num_frames; "
                    f"got camera_frames={available}, num_frames={inputs.num_frames}."
                )
            trajectory = CameraTrajectory(
                poses=trajectory.poses[: inputs.num_frames],
                intrinsics=trajectory.intrinsics[: inputs.num_frames],
            )
            trajectory = interpolate_camera_trajectory(trajectory, inputs.num_latent_frames)
        embedding = trajectory
        # The previous chunk's last pose, or (actions / interaction) the identity pre-action
        # pose, anchors the framewise deltas; its own entry is dropped.
        anchor = previous
        if anchor is None and aligned:
            identity = torch.eye(4, dtype=trajectory.poses.dtype).unsqueeze(0)
            anchor = CameraTrajectory(poses=identity, intrinsics=trajectory.intrinsics[:1])
        if anchor is not None:
            embedding = CameraTrajectory(
                poses=torch.cat((anchor.poses, trajectory.poses), dim=0),
                intrinsics=torch.cat((anchor.intrinsics, trajectory.intrinsics), dim=0),
            )
        poses, intrinsics = self._prepared_camera(
            embedding,
            height=inputs.height,
            width=inputs.width,
            translation_scale=LINGBOT_CONTROLLER_TRANSLATION_UNIT if latent_aligned else None,
        )
        if anchor is not None:
            poses, intrinsics = poses[1:], intrinsics[1:]
        return poses, intrinsics, trajectory

    @staticmethod
    def _prepared_camera(trajectory, *, height, width, translation_scale=None):
        """``build_plucker_embedding``'s pose and intrinsics preparation, in float64."""
        poses = _prepare_framewise_poses(
            trajectory.poses.to(torch.float64), translation_scale=translation_scale
        )
        intrinsics = trajectory.intrinsics.to(torch.float64).clone()
        intrinsics[:, (0, 2)] *= width / _REFERENCE_WIDTH
        intrinsics[:, (1, 3)] *= height / _REFERENCE_HEIGHT
        if torch.any(intrinsics[:, :2] == 0):
            raise ValueError("camera focal lengths fx and fy must be non-zero")
        return poses, intrinsics

    # -- stepwise execution ------------------------------------------------------------

    def prepare_encode(self, state, **kwargs: Any):
        del kwargs
        self._require_bound_ar_state()
        req_inputs = self._parse_request(
            DiffusionRequestBatch(
                requests=[
                    OmniDiffusionRequest(
                        prompt=state.prompt,
                        sampling_params=state.sampling,
                        request_id=state.request_id,
                    )
                ]
            )
        )
        if ARDiffusionTickRequest.from_extra_args(state.sampling.extra_args) is not None:
            raise ValueError("LingBot step execution does not accept AR-Diffusion ticks.")
        if (req_inputs.height, req_inputs.width) != (self._ar_height, self._ar_width):
            raise ValueError(
                "LingBot AR-Diffusion request resolution must match the "
                f"fixed cache geometry {self._ar_height}x{self._ar_width}."
            )
        total_chunks = req_inputs.num_latent_frames // self._frames_per_chunk
        script = req_inputs.camera_action_script
        if script is not None and len(script) != total_chunks:
            raise ValueError(
                "camera_action_script must contain one action list per generated chunk; "
                f"got {len(script)} chunks for {total_chunks} requested chunks."
            )
        # Validated on every rank (a bad request image fails the request on all of them); only the
        # role-worker submit is rank 0's.
        source_image = self._source_image(req_inputs)
        if is_output_rank():
            # The condition encoder starts at session open, before the prompt encode, and works
            # through the sequence (up to the session's chunks) while the DiT runs.
            with fatal_on_output_rank("the session's condition encode"):
                self._require_aux().submit_encode(
                    state.request_id, image=source_image, chunks=total_chunks
                )
        dtype = self.transformer.dtype
        t0 = time.perf_counter()
        prompt_embeds = self.encode_prompt(
            req_inputs.prompt,
            max_sequence_length=req_inputs.max_sequence_length,
            dtype=dtype,
            request_id=state.request_id,
        )
        prompt_ms = _ms(t0)
        text_key = (req_inputs.prompt, int(req_inputs.max_sequence_length), str(dtype))
        # The whole trajectory is prepared once (as upstream embeds it once) and sliced per chunk:
        # per-chunk preparation would normalize each block's translation by its own maximum.
        trajectory = None
        if req_inputs.camera_trajectory is not None:
            trajectory = self._camera_params(req_inputs)
        schedule = _build_shifted_flow_schedule(flow_shift=req_inputs.flow_shift)
        state.prompt_embeds = prompt_embeds
        state.chunk_index = 0
        state.step_index = 0
        state.step_in_chunk = 0
        state.total_chunks = total_chunks
        state.chunk_num_steps = len(LINGBOT_DMD_TIMESTEPS)
        state.extra = {
            "inputs": req_inputs,
            "schedule": schedule,
            "camera_pitch": 0.0,
            "camera_tail": None,
            "camera_action_script": script,
            "trajectory_poses": trajectory,
            "text_kv": self._session_text_kv(prompt_embeds, text_key),
            "constants": self.runtime.session_constants([t for t, _ in schedule]),
            "prompt_wait_ms": prompt_ms,
        }
        self._ar_sessions[state.request_id] = _NeuronLingBotSession()
        return state

    def _source_image(self, inputs) -> torch.Tensor:
        """``[1, 3, 1, H, W]`` in [-1, 1] on the host (upstream's image preparation)."""
        device = self.device
        self.device = torch.device("cpu")
        try:
            image = self._prepare_image_tensor(
                inputs.image, height=inputs.height, width=inputs.width
            )
        finally:
            self.device = device
        if tuple(image.shape) != (1, 3, inputs.height, inputs.width):
            raise ValueError(
                f"LingBot source image must be RGB {inputs.height}x{inputs.width}, got "
                f"{tuple(image.shape)}"
            )
        return image.unsqueeze(2)

    def _chunk_camera(self, state, chunk: int, absolute: torch.Tensor | None = None):
        """Prepared camera of ``chunk`` (upstream ``_prepare_next_chunk``'s camera branches):
        ``(poses, intrinsics, tail, pitch)``. ``absolute``: a live chunk's absolute poses when
        they are not the camera session's last boundary apply (:meth:`_look_ahead`)."""
        extra = state.extra
        inputs = extra["inputs"]
        frames = self._frames_per_chunk
        stop = (chunk + 1) * frames
        temporal = self.vae_scale_factor_temporal
        media_frames = frames * temporal if chunk else (frames - 1) * temporal + 1
        previous = extra.get("camera_tail")
        camera_session = state.interaction_sessions.get("camera")
        interacting = (
            isinstance(camera_session, CameraSession) and camera_session.has_received_input
        )
        if extra.get("camera_action_script") is not None:
            if interacting:
                raise ValueError(
                    "Cannot use mid-generation camera interaction together with "
                    "camera_action_script"
                )
            actions = extra["camera_action_script"][chunk]
            trajectory, pitch = integrate_lingbot_camera_actions(
                actions,
                width=inputs.width,
                height=inputs.height,
                initial_pose=(previous.poses[-1] if previous is not None else None),
                initial_pitch=float(extra.get("camera_pitch", 0.0)),
            )
            chunk_inputs = replace(
                inputs,
                camera_trajectory=trajectory,
                camera_actions=actions,
                num_frames=media_frames,
                num_latent_frames=frames,
            )
            poses, intrinsics, trajectory = self._camera_params(chunk_inputs, previous=previous)
            return poses, intrinsics, _tail(trajectory), pitch
        if extra.get("trajectory_poses") is not None:
            if interacting:
                raise ValueError(
                    "Cannot use mid-generation camera interaction together with a recorded camera "
                    "trajectory (camera_trajectory or action_path)"
                )
            poses, intrinsics, trajectory = extra["trajectory_poses"]
            start = chunk * frames
            return poses[start:stop], intrinsics[start:stop], _tail(trajectory, stop), None
        if self._interaction_coordinator is not None and self._interaction_coordinator.has_modality(
            "camera"
        ):
            if absolute is None:
                if (
                    not isinstance(camera_session, CameraSession)
                    or camera_session.last_absolute_poses is None
                ):
                    raise RuntimeError(
                        "LingBot camera interaction requires apply_interaction_at_chunk_boundary before prepare_next_chunk."
                    )
                absolute = camera_session.last_absolute_poses
            if int(absolute.shape[0]) != frames:
                raise ValueError(
                    "camera interaction must produce exactly one pose per latent frame; "
                    f"got {int(absolute.shape[0])}, expected {frames}."
                )
            chunk_inputs = replace(
                inputs,
                camera_trajectory=camera_trajectory_from_absolute_pose(
                    absolute, width=inputs.width, height=inputs.height
                ),
                camera_actions=None,
                num_frames=media_frames,
                num_latent_frames=frames,
            )
            poses, intrinsics, trajectory = self._camera_params(
                chunk_inputs, previous=previous, latent_aligned=True
            )
            return poses, intrinsics, _tail(trajectory), None
        raise RuntimeError(
            "LingBot step execution is missing a camera trajectory or action script."
        )

    def _camera_known_ahead(self, state) -> bool:
        """Whether the next chunk's camera is fixed before its chunk-boundary interaction apply."""
        extra = state.extra
        if extra.get("camera_action_script") is None and extra.get("trajectory_poses") is None:
            return False
        session = state.interaction_sessions.get("camera")
        return not (isinstance(session, CameraSession) and session.has_received_input)

    def _look_ahead(self, state, chunk: int) -> _CameraLookahead | None:
        """``chunk``'s live camera before its chunk-boundary interaction apply (``None``: not
        evaluated ahead).

        Without playback pacing the runner applies the boundary right after ``post_decode``, in
        the same step call, and interaction events reach the camera session only between step
        calls: the poses the boundary will apply are a function of the session as it is now.
        Upstream's camera handler advances the session it is given, so it runs on a snapshot,
        at the chunk it is evaluated for; :meth:`_settle_lookahead` then requires the real
        apply to give the same poses. A paced boundary takes its window from the engine at the
        boundary and is not evaluated ahead.
        """
        extra = state.extra
        coordinator = self._interaction_coordinator
        camera = state.interaction_sessions.get("camera")
        if (
            not self._camera_lookahead
            or getattr(state.sampling, "streaming_buffer_seconds", None) is not None
            or extra.get("camera_action_script") is not None
            or extra.get("trajectory_poses") is not None
            or coordinator is None
            or not coordinator.has_modality("camera")
            or not isinstance(camera, CameraSession)
        ):
            return None
        with camera.lock:
            timeline = {f.name: getattr(camera, f.name) for f in fields(camera) if f.name != "lock"}
            snapshot = type(camera)(**copy.deepcopy(timeline))
        ahead = replace(state, chunk_index=chunk, interaction_sessions={"camera": snapshot})
        media = self.peek_chunk_media(ahead)
        coordinator.get_handler("camera").apply_at_chunk_boundary(
            ahead,
            # The same on every rank; the handler only keeps it as the session's last boundary.
            boundary_at=camera.last_boundary_at or 0.0,
            chunk_index=chunk,
            num_media_frames=media.num_media_frames,
            fps=media.fps,
            num_latent_frames=media.num_latent_frames,
        )
        return _CameraLookahead(snapshot.last_absolute_poses, extra.get("camera_tail"))

    def _launch_chunk(self, state, chunk: int, absolute: torch.Tensor | None = None):
        """Host prep of ``chunk`` (camera, condition, noise) and its prep-graph launch."""
        extra = state.extra
        generator = getattr(state.sampling, "generator", None)
        if not isinstance(generator, torch.Generator):
            raise ValueError("LingBot World requires the runner-provided torch.Generator.")
        poses, intrinsics, extra["camera_tail"], pitch = self._chunk_camera(state, chunk, absolute)
        if pitch is not None:
            extra["camera_pitch"] = pitch
        t0 = time.perf_counter()
        condition = self._chunk_condition(state.request_id, chunk, torch.float32)
        condition_ms = _ms(t0)
        latent_shape = (1, int(self.transformer.config.out_channels), *condition.shape[2:])
        # Upstream's draw order: the chunk's initial latent, then one re-noise per step.
        noise = torch.stack(
            [
                torch.randn(latent_shape, generator=generator, dtype=torch.float32)
                for _ in range(len(extra["schedule"]))
            ]
        )
        prep = self.runtime.launch_prep(
            start_frame=chunk * self._frames_per_chunk,
            poses=poses,
            intrinsics=intrinsics,
            noise=noise,
            condition=condition,
        )
        prep.condition_ms = condition_ms
        return prep

    def prepare_next_chunk(self, state) -> None:
        if state.request_denoise_completed:
            return
        session = self._ar_sessions[state.request_id]
        if session.next_chunk_index != state.chunk_index:
            raise ValueError("LingBot condition chunks must be contiguous within the session.")
        ahead = session.lookahead.pop(state.chunk_index, None)
        if ahead is not None:
            self._settle_lookahead(state, session, ahead)
        started = session.started.pop(state.chunk_index, None)
        if started is not None:
            prep, chunk_started = started.prep, started.started
        else:
            prep = session.prefetched.pop(state.chunk_index, None)
            if prep is None:
                prep = self._launch_chunk(state, state.chunk_index)
            chunk_started = time.perf_counter()
        state.extra["prep"] = prep
        state.extra["chunk_started"] = chunk_started
        # Steps the previous chunk's post_decode already launched (their step calls launch nothing).
        state.extra["launched_steps"] = started.steps if started is not None else 0
        # The runner's batch bookkeeping only needs host tensors of the right row count; the
        # device latent, condition and noise stay in ``prep`` (no eager device ops per step).
        state.latents = torch.zeros(1, 1)
        state.timesteps = torch.tensor([t for t, _ in state.extra["schedule"]])
        state.step_in_chunk = 0
        state.step_index = 0
        # The previous step's (x_t, flow): the first denoise pass starts from the prep's latent.
        if started is not None:
            state.extra["x_t"], state.extra["flow"] = started.x_t, started.flow
        else:
            state.extra["x_t"], state.extra["flow"] = None, None

    def _settle_lookahead(self, state, session, ahead: _CameraLookahead) -> None:
        """Keep the chunk launched on ``ahead`` only if its boundary applied exactly those poses.

        Otherwise its launches are dropped and its prep graph is launched again on the applied
        camera, from the camera tail before the chunk, with the chunk's own noise and condition
        (the prep's device tensors). The dropped denoise passes wrote nothing to the pool; they
        cannot be recalled from the device queue, so they are waited out first and the chunk
        then starts as one that was not launched ahead.
        """
        extra = state.extra
        chunk = state.chunk_index
        camera = state.interaction_sessions.get("camera")
        applied = camera.last_absolute_poses if isinstance(camera, CameraSession) else None
        extra["camera_ahead"] = applied is not None and torch.equal(ahead.absolute, applied)
        if extra["camera_ahead"]:
            return
        if is_output_rank():
            logger.warning(
                "LingBot %s chunk %d: the chunk-boundary camera differs from the one evaluated "
                "ahead; relaunching the chunk",
                state.request_id,
                chunk,
            )
        started = session.started.pop(chunk, None)
        prep = started.prep if started is not None else session.prefetched.pop(chunk)
        if started is not None and started.flow is not None:
            self.runtime.synchronize(started.flow)
        extra["camera_tail"] = ahead.anchor
        poses, intrinsics, extra["camera_tail"], _ = self._chunk_camera(state, chunk)
        relaunched = self.runtime.relaunch_prep(prep, poses=poses, intrinsics=intrinsics)
        relaunched.condition_ms = prep.condition_ms
        session.prefetched[chunk] = relaunched

    def _history(self, *, commit: bool):
        """One pass's contexts and paged inputs (probe: ``commit=False``; the commit pass)."""
        ctxs = self._ar_diffusion_kv_state.get_kv_caches(
            self._AR_BRANCH,
            seq_len=self._frames_per_chunk * self._tokens_per_frame(),
            commit_current=commit,
        )
        paged = paged_inputs_from_contexts(ctxs, self.device)
        if paged is None:
            raise RuntimeError(
                "the Neuron LingBot DiT needs the Neuron AR-Diffusion runtime's paged KV pool"
            )
        return ctxs, paged

    def _tokens_per_frame(self) -> int:
        _, p_h, p_w = self.transformer.config.patch_size
        latent_h, latent_w = self._latent_hw()
        return (latent_h // p_h) * (latent_w // p_w)

    def denoise_step(self, input_batch, *, states=None, **kwargs: Any):
        del input_batch, kwargs
        if states is None or len(states) != 1:
            raise ValueError(
                "LingBot step execution supports a single request, not a batched request."
            )
        self._require_bound_ar_state()
        state = states[0]
        extra = state.extra
        k = state.step_in_chunk
        if k >= extra.get("launched_steps", 0):
            extra["flow"], extra["x_t"] = self._launch_denoise(
                state, k, extra["prep"], extra["x_t"], extra["flow"]
            )
        return torch.zeros(1, 1)  # host placeholder: the flow stays on the device

    def _launch_denoise(self, state, k: int, prep, x_t, flow):
        """Launch denoise step ``k`` (after step ``k - 1``'s update); returns ``(flow, x_t)``."""
        # Every denoise pass gets its own non-committing context (upstream's scratch blocks; it
        # reads the history through the block table and writes nothing). The pass graph starts
        # with the previous step's DMD update (upstream's apply_transition), so the step's flow
        # and its input latent both stay on the device.
        _, paged = self._history(commit=False)
        extra = state.extra
        return self.runtime.launch_denoise(
            prep, paged, extra["text_kv"], extra["constants"], k, x_t, flow
        )

    def step_scheduler(self, state, noise_pred, **kwargs: Any) -> None:
        """The DMD update runs at the start of the next pass graph; only the step advances."""
        del noise_pred, kwargs
        state.step_in_chunk += 1
        state.step_index = state.step_in_chunk

    def _commit_chunk(self, state) -> torch.Tensor:
        """Launch the commit pass (in-kernel write); returns the graph's sync handle.

        With the clean latent already in ``extra["x0"]`` (:meth:`_launch_clean_latent`) the
        pass takes it as it is; otherwise it applies the last step's update and returns it.
        """
        extra = state.extra
        # Upstream allocates the chunk's blocks here; the kernel writes them via the indices.
        ctxs, paged = self._history(commit=True)
        extra["ctxs"], extra["paged"] = ctxs, paged
        inputs = (extra["x0"],) if "x0" in extra else (extra.pop("x_t"), extra.pop("flow"))
        done, x0 = self.runtime.launch_commit(
            extra["prep"], paged, extra["text_kv"], extra["constants"], *inputs
        )
        extra.setdefault("x0", x0)
        ctxs[0].forward_ctx.mark_written_in_kernel()
        return done

    def _launch_clean_latent(self, state) -> torch.Tensor:
        """Launch the last step's update alone; returns the clean latent (``extra["x0"]``)."""
        extra = state.extra
        extra["x0"] = self.runtime.launch_last_update(
            extra["prep"], extra["constants"], extra.pop("x_t"), extra.pop("flow")
        )
        return extra["x0"]

    def _submit_latents(self, state, chunk: int, x0: torch.Tensor, *, last: bool) -> dict:
        """Hand the chunk's clean latent on: to DECODE (rank 0), or in latent mode as the
        step's payload, which is returned."""
        if state.extra["inputs"].output_type == "latent":
            return {"latents": x0.cpu()}
        if is_output_rank():
            with fatal_on_output_rank("the decode submit"):
                mean, std = self._vae_latent_stats(x0.new_zeros(1, device="cpu"))
                vae_latents = (x0.cpu() * std + mean).to(torch.bfloat16)
                self._require_aux().submit_latents(state.request_id, chunk, vae_latents, last=last)
        return {}

    def _prefetch_chunk(self, state, session, chunk: int) -> None:
        """Launch ``chunk``'s prep before its chunk-boundary interaction apply, when its camera
        is fixed by then: a script or a trajectory, or a live camera evaluated ahead."""
        absolute = None
        if not self._camera_known_ahead(state):
            ahead = self._look_ahead(state, chunk)
            if ahead is None:
                return
            session.lookahead[chunk], absolute = ahead, ahead.absolute
        session.prefetched[chunk] = self._launch_chunk(state, chunk, absolute)

    def post_decode(self, state, **kwargs: Any) -> DiffusionOutput:
        del kwargs
        self._require_bound_ar_state()
        extra = state.extra
        session = self._ar_sessions[state.request_id]
        chunk = state.chunk_index
        last = chunk + 1 >= state.total_chunks
        # A live camera's chunk goes to DECODE before its commit pass: the decode needs only
        # the clean latent and the commit serves the next chunk, so the two overlap instead of
        # running one after the other. With a script or a trajectory the decode already
        # overlaps the next chunk's passes, and the commit pass applies the last update itself.
        decode_first = self._decode_before_commit and not self._camera_known_ahead(state)
        if decode_first:
            x0 = self._launch_clean_latent(state)
        else:
            done = self._commit_chunk(state)
        # Prefetch: the next chunk's host prep and prep graph overlap this chunk's device work
        # when its camera does not wait on a chunk-boundary interaction.
        if not last:
            self._prefetch_chunk(state, session, chunk + 1)
        row = {"chunk": chunk}
        t_sync = time.perf_counter()
        if decode_first:
            self.runtime.synchronize(x0)
            row["latent_wait_ms"] = _ms(t_sync)
            # The commit is launched after the latent's host copy, so that no host read runs
            # under it, and after the decode it overlaps has started.
            payload = self._submit_latents(state, chunk, x0, last=last)
            done = self._commit_chunk(state)
        self.runtime.synchronize(done)  # the chunk's one host sync (decode_first: its second)
        dit_wait_ms = _ms(t_sync)
        self._ar_diffusion_kv_state.commit_paged_context(self._AR_BRANCH)
        x0 = extra.pop("x0")
        if not decode_first:
            payload = self._submit_latents(state, chunk, x0, last=last)
        decoding = extra["inputs"].output_type != "latent" and is_output_rank()
        # Early emission: start the next chunk's DiT before waiting for this chunk's decode, so
        # this step returns this chunk's pixels (one decode after its DiT, not one DiT period).
        # Needs the next chunk's prep already launched (its camera known or evaluated ahead).
        early_steps = 0
        if not last and chunk + 1 in session.prefetched:
            early_steps = self._start_next_chunk(state, session, chunk + 1)
        row["steady"] = bool(extra["paged"].history_full)
        if "camera_ahead" in extra:
            # Whether this chunk's boundary applied the camera it was launched on ahead.
            row["camera_ahead"] = extra.pop("camera_ahead")
        if decoding:
            aux = self._require_aux()
            # Every step returns frames (the realtime video endpoint rejects a chunk output
            # without video): this chunk's own, after its decode. With the next chunk's first
            # steps launched above, the decode overlaps them; otherwise (a live camera whose
            # next chunk waits for its boundary) the decode overlaps this chunk's commit pass
            # (decode_first) or follows the DiT serially.
            t0 = time.perf_counter()
            with fatal_on_output_rank("the decode"):
                frames = [
                    aux.collect_frames(state.request_id, c)
                    for c in aux.pending_chunks(state.request_id)
                ]
            row["decode_stall_ms"] = _ms(t0)
            if frames:
                payload = {
                    "video": np.concatenate(frames, axis=0) if len(frames) > 1 else frames[0]
                }
            row.update(aux.role_timings(state.request_id, chunk))
        if chunk == 0:
            row["prompt_wait_ms"] = extra["prompt_wait_ms"]
        row.update(
            {
                # The next chunk's steps launched before the decode wait (0: a serial decode).
                "early_steps": early_steps,
                "dit_wait_ms": dit_wait_ms,
                "condition_wait_ms": getattr(extra["prep"], "condition_ms", 0.0),
                "chunk_ms": _ms(extra.get("chunk_started", t_sync)),
                # Wall clock when the step returns (consecutive rows give the engine-side period).
                "emitted_at": round(time.time(), 4),
            }
        )
        self._record_timing(state.request_id, row)
        for key in ("ctxs", "paged", "prep"):
            extra.pop(key, None)
        session.next_chunk_index += 1
        state.chunk_index += 1
        state.latents = torch.zeros(1, 1)
        return DiffusionOutput(
            output={
                "payload": payload,
                "metadata": {
                    "ar_diffusion": ARDiffusionChunkMetadata(
                        session_id=state.request_id,
                        request_id=state.request_id,
                        chunk_index=chunk,
                        applied_event_ids=(),
                    ).to_dict()
                },
            },
            stage_durations=getattr(self, "stage_durations", None),
            chunk_index=chunk,
            total_chunks=state.total_chunks,
            finished=state.request_denoise_completed,
        )

    def _start_next_chunk(self, state, session, chunk: int) -> int:
        """Launch ``chunk``'s first denoise steps that fit in the in-flight budget (no waits).

        Called after the previous chunk's commit (the passes read the committed history). The
        budget is the same on every DiT rank, so every rank launches the same steps; the
        runner's step calls of ``chunk`` skip them. Returns the number launched.
        """
        prep = session.prefetched.pop(chunk)
        started = time.perf_counter()
        x_t = flow = None
        steps = 0
        while steps < len(state.extra["schedule"]) and self.runtime.free_launch_slots() >= 1:
            flow, x_t = self._launch_denoise(state, steps, prep, x_t, flow)
            steps += 1
        session.started[chunk] = _StartedChunk(prep, x_t, flow, steps, started)
        return steps

    def _record_timing(self, request_id: str, row: dict) -> None:
        if not is_output_rank():
            return
        logger.debug("LingBot chunk %s %s", request_id, json.dumps(row))
        if self._perf_file:
            with open(self._perf_file, "a") as f:
                f.write(json.dumps({"request_id": request_id, **row}) + "\n")

    def _chunk_media_frame_count(self, state, *, block_frames: int) -> int:
        # By the state's chunk (the session's next chunk between step calls), so that a state
        # at another chunk gets that chunk's count (_look_ahead).
        temporal = self.vae_scale_factor_temporal
        if state.chunk_index > 0:
            return block_frames * temporal
        return (block_frames - 1) * temporal + 1

    # -- request mode: the warm-up rollout (and the ENCODE / DECODE roles) -------------

    def forward(self, req) -> DiffusionOutput:
        if not self._is_dit:
            return self._forward_role(req)
        extra_args = req.sampling_params.extra_args or {}
        if WARMUP_KEY not in extra_args:
            raise NotImplementedError(
                "The Neuron LingBot pipeline serves step execution (step_execution: true); "
                "request mode and typed ticks are not supported"
            )
        self._require_bound_ar_state()
        chunk = int(extra_args[WARMUP_KEY])
        try:
            self._warmup_chunk(chunk)
        except Exception as exc:
            # Upstream's _warmup_ar_rollout logs a warm-up failure and continues ("lazy
            # capture"). On a multi-rank Neuron world that leaves the failing ranks out of step
            # with the others -- their collectives then never meet (a silent, permanent hang).
            # Fail the load instead.
            raise LingBotWarmupError(f"LingBot warm-up chunk {chunk} failed: {exc!r}") from exc
        return DiffusionOutput(output={"payload": {}, "metadata": {}})

    def _warmup_chunk(self, chunk: int) -> None:
        """One synthetic chunk through the same graphs and runtime calls as serving."""
        rt = self.runtime
        frames = self._frames_per_chunk
        latent_h, latent_w = self._latent_hw()
        g = torch.Generator().manual_seed(1234 + chunk)
        steps = len(LINGBOT_DMD_TIMESTEPS)
        out_channels = int(self.transformer.config.out_channels)
        noise = torch.randn(steps, 1, out_channels, frames, latent_h, latent_w, generator=g)
        condition = torch.zeros(1, 20, frames, latent_h, latent_w)
        poses = torch.eye(4, dtype=torch.float64).repeat(frames, 1, 1)
        intrinsics = torch.tensor(
            [[0.6 * self._ar_width, 0.6 * self._ar_width, self._ar_width / 2, self._ar_height / 2]],
            dtype=torch.float64,
        ).repeat(frames, 1)
        hidden = int(self.transformer.text_embedding[0].in_features)
        embeds = torch.zeros(1, _MAX_SEQUENCE_LENGTH, hidden, dtype=self.transformer.dtype)
        text_kv = self._session_text_kv(embeds, ("__warmup__",))
        schedule = _build_shifted_flow_schedule(flow_shift=float(self.scheduler.config.shift))
        constants = rt.session_constants([t for t, _ in schedule])
        prep = rt.launch_prep(
            start_frame=chunk * frames,
            poses=poses,
            intrinsics=intrinsics,
            noise=noise,
            condition=condition,
        )
        passes: list = []

        def paged_for(commit: bool):
            ctxs, paged = self._history(commit=commit)
            passes.append((ctxs, paged))
            return paged

        t0 = time.perf_counter()
        _, done = rt.run_chunk(prep, paged_for, text_kv, constants)
        ctxs, paged = passes[-1]
        ctxs[0].forward_ctx.mark_written_in_kernel()
        rt.synchronize(done)
        self._ar_diffusion_kv_state.commit_paged_context(self._AR_BRANCH)
        if is_output_rank():
            logger.info(
                "LingBot warm-up chunk %d (steady=%s) in %.1f s; graphs so far: %d",
                chunk,
                paged.history_full,
                time.perf_counter() - t0,
                len(rt.graph_keys()),
            )
        if chunk == WARMUP_CHUNKS - 1:
            self._text_kv_cache.pop(("__warmup__",), None)
            self.await_aux_ready()

    def await_aux_ready(self, poll_seconds: float = 10.0) -> None:
        """Hold every DiT rank until rank 0's role workers have started (their compile and
        warm-up overlap the DiT's). The ranks meet in a short broadcast every ``poll_seconds``,
        so no collective waits long on rank 0."""
        t0 = time.perf_counter()
        while True:
            ready = True
            if is_output_rank() and self._aux is not None and hasattr(self._aux, "poll_ready"):
                with fatal_on_output_rank("the role workers' start"):
                    ready = bool(self._aux.poll_ready(poll_seconds))
            flag = broadcast_cpu_from_rank0(torch.tensor([int(ready)]), (1,), torch.int64)
            if int(flag[0]):
                break
        if is_output_rank():
            logger.info("LingBot role workers ready (waited %.1f s)", time.perf_counter() - t0)


__all__ = ["WARMUP_CHUNKS", "LingBotNeuronConfig", "NeuronLingBotWorldPipeline"]
