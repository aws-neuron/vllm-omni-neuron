# SPDX-License-Identifier: Apache-2.0
"""NeuronFlux3ActionPipeline: the FLUX.3 Action DROID robot policy on one TP group, one robot
observation in ``extra_args["robot_obs"]`` to a ``(32, 8)`` action chunk per request."""

import functools
import json
import math
import os
import time
from typing import NamedTuple

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from vllm.distributed.parallel_state import get_tp_group
from vllm_omni.diffusion.data import DiffusionOutput
from vllm_omni.diffusion.distributed.parallel_state import (
    get_cfg_group,
    get_classifier_free_guidance_rank,
    get_classifier_free_guidance_world_size,
    get_sp_group,
)
from vllm_omni.diffusion.request import OmniDiffusionRequest

from vllm_omni_neuron.diffusion.models.flux.flux_transformer import (
    TRANSFORMER_COMPILER_ARGS,
    compile_unit,
)
from vllm_omni_neuron.diffusion.models.flux3_action import processing
from vllm_omni_neuron.diffusion.models.flux3_action.flux3_transformer import (
    STREAMS,
    Flux3DiTConfig,
    JointLayout,
    NeuronFlux3ActionTransformer,
)
from vllm_omni_neuron.diffusion.models.flux3_action.sampler import (
    cosmos_unipc_order2,
    cosmos_unipc_schedule,
    sampler_settings,
    unipc_coefficients,
    unipc_step,
)
from vllm_omni_neuron.diffusion.models.flux3_action.text_encoder import (
    TEXT_PAD_MAX_LENGTH,
    TEXT_PAD_MULTIPLE,
    NeuronFlux3TextEncoder,
)
from vllm_omni_neuron.diffusion.models.flux3_action.video_vae import (
    NeuronFlux3VideoVAEEncoder,
    VideoVAEConfig,
)
from vllm_omni_neuron.lite_compat import register_process_group_replica_groups

CORES_PER_CHIP = 4
DEFAULT_TEXT_ENCODER = "Qwen/Qwen3-VL-4B-Instruct"
DEFAULT_VIDEO_VAE = "black-forest-labs/flux-3-action-base"
POLICY_FILES = ["config.json", "config.native.json", "model.safetensors"]
TEXT_CACHE_SIZE = 32
#: Dynamo graphs of one compiled function: one per text length, and ``_mode_chain``'s other streams.
TEXT_GRAPH_VARIANTS = math.ceil(TEXT_PAD_MAX_LENGTH / TEXT_PAD_MULTIPLE) + len(STREAMS) - 1


def _cfg_local_combine(neg_video, neg_action, pos_video, pos_action, video_scale, action_scale):
    """Both guidance passes on this replica: ``uncond + scale * (cond - uncond)`` per stream."""
    return (
        neg_video + video_scale * (pos_video - neg_video),
        neg_action + action_scale * (pos_action - neg_action),
    )


def _cfg_combine(video, action, video_scale: float, action_scale: float):
    """All-gather both CFG branches over the CFG group (rank 0 cond, rank 1 uncond) and combine them
    with :func:`_cfg_local_combine` in the prediction dtype, identically on every CFG rank."""
    group = get_cfg_group()
    v_cond, v_uncond = group.all_gather(video, separate_tensors=True)
    a_cond, a_uncond = group.all_gather(action, separate_tensors=True)
    return _cfg_local_combine(v_uncond, a_uncond, v_cond, a_cond, video_scale, action_scale)


def _chip_tp_group():
    """This rank's TP ranks on its own chip as a device group, registered for compilation; the TP group
    itself when it fits on one chip. Collective: every rank creates every chip's group."""
    tp = get_tp_group()
    if tp.world_size <= CORES_PER_CHIP:
        return tp.device_group
    rank, world = dist.get_rank(), dist.get_world_size()
    chips = [list(range(c, c + CORES_PER_CHIP)) for c in range(0, world, CORES_PER_CHIP)]
    mine = None
    for ranks in chips:
        group = dist.new_group(ranks=ranks)
        if rank in ranks:
            if not set(ranks) <= set(tp.ranks):
                raise ValueError(f"chip ranks {ranks} are not inside the TP group {tp.ranks}")
            register_process_group_replica_groups(group.group_name, chips)
            mine = group
    return mine


def _chip_pair_group():
    """This rank and the rank at the same position on the other chip as a device group, registered for
    compilation, when the world is exactly two chips; else None. Collective: every rank creates every pair."""
    if dist.get_world_size() != 2 * CORES_PER_CHIP:
        return None
    pairs = [[r, r + CORES_PER_CHIP] for r in range(CORES_PER_CHIP)]
    mine = None
    for ranks in pairs:
        group = dist.new_group(ranks=ranks)
        if dist.get_rank() in ranks:
            register_process_group_replica_groups(group.group_name, pairs)
            mine = group
    return mine


def first_step_split(use_cfg: bool, world: int, tp_size: int, sp_size: int, cfg_size: int) -> bool:
    """Whether the first step splits over the two chips: no guidance and exactly TP4 x CP2 on 8 ranks,
    so each chip holds one CP rank and its TP group."""
    return (
        not use_cfg
        and cfg_size == 1
        and world == 2 * CORES_PER_CHIP
        and tp_size == CORES_PER_CHIP
        and sp_size == 2
    )


def _cfg_world() -> tuple[int, int]:
    """``(cfg_size, cfg_rank)``; 1 and 0 when no CFG group exists."""
    try:
        return get_classifier_free_guidance_world_size(), get_classifier_free_guidance_rank()
    except AssertionError:
        return 1, 0


def _to_device(value, device):
    """``value`` (a tensor, or a dict / list of them, ``None`` kept) with every tensor on ``device``."""
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {k: _to_device(v, device) for k, v in value.items()}
    if isinstance(value, list):
        return [_to_device(v, device) for v in value]
    return value


def _local_path(path: str, subdir: str = "", files: list[str] | None = None) -> str:
    """``path/subdir`` for a local ``path``, else that subdirectory of the Hugging Face snapshot of
    repository ``path``, downloading only ``files`` of it when given."""
    if not os.path.exists(path):
        from huggingface_hub import snapshot_download

        patterns = None if files is None else [os.path.join(subdir, name) for name in files]
        path = snapshot_download(path, allow_patterns=patterns)
    return os.path.join(path, subdir) if subdir else path


class TextPass(NamedTuple):
    """One instruction's DiT text stream with the joint layout and step modulations of its length."""

    txt: torch.Tensor  # [1, L, 3072] text stream after the text mode blocks, on device
    layout: JointLayout
    steps: list[dict]  # per-step device modulations from NeuronFlux3ActionTransformer.schedule


class NeuronFlux3ActionPipeline(nn.Module):
    """FLUX.3 Action on one TP group: VAE tensor-parallel within each chip, TP text encoder and DiT;
    ``model_config.variant`` picks ``variants/<variant>``, whose config sets the sampler. On two chips
    under CP without guidance, chip 0 runs the VAE and video_cond while chip 1 runs the first step's
    video, action and action_cond mode chains, and one CP all-gather hands each chip its streams."""

    dummy_run_num_frames = 1

    def __init__(self, *, od_config, prefix: str = ""):
        super().__init__()
        self.od_config = od_config
        model_config = dict(od_config.model_config or {})
        dtype = getattr(od_config, "dtype", torch.bfloat16)
        variant = model_config.get("variant", "base")
        self.policy_dir = _local_path(
            od_config.model, "" if variant == "base" else f"variants/{variant}", POLICY_FILES
        )
        self.settings = sampler_settings(self.policy_dir, model_config)
        self.num_steps = int(self.settings["num_inference_steps"])
        self.shift = float(self.settings["sampler_shift"])
        _, ticks = cosmos_unipc_schedule(self.num_steps, self.shift)
        self.timesteps = (ticks.to(torch.float32) / 1000.0).tolist()
        self.guidance = {
            "video": float(self.settings["guidance_scale"]),
            "action": float(self.settings["guidance_scale_action"]),
        }
        self.use_cfg = any(scale != 1.0 for scale in self.guidance.values())

        self.vae_path = _local_path(
            model_config.get("video_vae_path", DEFAULT_VIDEO_VAE), files=["video_vae.safetensors"]
        )
        self.text_encoder = NeuronFlux3TextEncoder(
            _local_path(model_config.get("text_encoder_path", DEFAULT_TEXT_ENCODER)),
            dtype,
            tp_group=get_tp_group().device_group,
        )
        self.cfg_size, self.cfg_rank = _cfg_world()
        sp = get_sp_group()
        self.first_step_split = first_step_split(
            self.use_cfg,
            dist.get_world_size(),
            get_tp_group().world_size,
            sp.world_size,
            self.cfg_size,
        )
        self.chip = sp.rank_in_group if self.first_step_split else 0
        self.vae = NeuronFlux3VideoVAEEncoder(
            dtype,
            tp_group=_chip_tp_group(),
            split_group=None if self.first_step_split else _chip_pair_group(),
            config=VideoVAEConfig.from_file(self.vae_path),
        )
        self.transformer = NeuronFlux3ActionTransformer(
            Flux3DiTConfig.from_checkpoint(self.policy_dir),
            action_world_tp=bool(model_config.get("action_world_tp", False)),
        )
        if self.cfg_size > 2:
            raise ValueError(
                f"cfg_parallel_size {self.cfg_size} > 2: there are two guidance passes"
            )
        self._combine_graph = _cfg_combine
        self._local_combine_graph = _cfg_local_combine
        self._step_graph = unipc_step
        self._coefficients = None
        self.is_output_rank = dist.get_rank() == 0
        self._collect_perf = bool(os.environ.get("WORKLOAD_OUTPUT_RW"))
        self.text_pass = functools.lru_cache(maxsize=TEXT_CACHE_SIZE)(self._prepare_text_pass)

    def load_weights(self, weights=None):
        """Load the DiT from the policy directory and the VAE and text encoder from their paths."""
        self.transformer.load_weights(self.policy_dir)
        self.vae.load_weights(self.vae_path)
        self.text_encoder.load_weights()

    def compile(self, *args, **kwargs):
        """Wrap the text encoder, VAE and DiT units in lazy ``torch.compile``; NEFFs build on first use.
        Raises Dynamo's ``recompile_limit`` so that every text length can compile its own graphs."""
        dynamo = torch._dynamo.config
        dynamo.recompile_limit = max(dynamo.recompile_limit, TEXT_GRAPH_VARIANTS)
        self.text_encoder.compile(*args, **kwargs)
        self.vae.compile(*args, **kwargs)
        self.transformer.compile(*args, **kwargs)
        units = {
            "_combine_graph": (_cfg_combine, "flux3_cfg_combine"),
            "_local_combine_graph": (_cfg_local_combine, "flux3_cfg_local_combine"),
            "_step_graph": (unipc_step, "flux3_unipc_step"),
        }
        for attr, (fn, name) in units.items():
            setattr(self, attr, compile_unit(fn, name, TRANSFORMER_COMPILER_ARGS, *args, **kwargs))
        return self

    def _prepare_text_pass(self, caption: str) -> TextPass:
        """Encode ``caption`` and run its text mode blocks, uploading its layout and modulations first."""
        dit = self.transformer
        dit.drain()
        tokens = self.text_encoder.tokenize(caption)[0].shape[0]
        dit.static_modulations()
        layout = dit.layout(tokens)
        steps = dit.schedule(self.timesteps, tokens)
        return TextPass(dit.prepare_text(self.text_encoder.encode(caption)), layout, steps)

    def predict(self, views, state: np.ndarray, prompt: str, seed: int):
        """The three DROID views, state and instruction -> ``(32, 8)`` float32 actions and
        stage seconds; the sampler state stays on the device, so a step needs no host round trip."""
        dit, dtype = self.transformer, self.transformer.dtype
        t_start = time.perf_counter()
        if self._coefficients is None:
            self._coefficients = [
                _to_device(c, dit.device) for c in unipc_coefficients(self.num_steps, self.shift)
            ]
        chip = self.chip
        if not self.first_step_split or chip == 0:
            views = [torch.from_numpy(view) for view in views]
            video_cond = dit._track(self.vae.encode_views(*views))
        noise = {k: v.to(dit.device) for k, v in processing.initial_noise(seed).items()}
        action_cond = processing.state_tokens(state).to(dtype).to(dit.device)
        prep_seconds = time.perf_counter() - t_start
        tokens = self.text_encoder.tokenize
        split = (
            self.use_cfg
            and self.cfg_size == 2
            and tokens("")[0].shape[0] == tokens(prompt)[0].shape[0]
        )
        if split:
            passes = [self.text_pass(prompt if self.cfg_rank == 0 else "")]
        else:
            passes = [self.text_pass("")] if self.use_cfg else []
            passes.append(self.text_pass(prompt))
        first = None
        if self.first_step_split:
            cond = passes[-1]
            if chip == 0:
                payload, mine = dit.first_video_cond(video_cond, cond.layout)
            else:
                payload, mine = dit.first_streams(
                    noise["video"], noise["action"], action_cond, cond.steps[0], cond.layout
                )
            video, video_cond, action, action_cond = dit.exchange(payload, mine, chip, cond.layout)
            first = (video, action)
        else:
            video_cond, action_cond = dit.prepare_observation(
                video_cond, action_cond, passes[-1].layout
            )
        scales = (self.guidance["video"], self.guidance["action"])

        def velocity(samples, step):
            cond = passes[-1]
            if step == 0 and first is not None:
                video, action = first
            else:
                video, action = dit.predict_streams(
                    samples["video"], samples["action"], cond.steps[step], cond.layout
                )
            outs = [
                dit.predict_joint(
                    p.txt, video, video_cond, action, action_cond, p.steps[step], p.layout
                )
                for p in passes
            ]
            if split:
                video, action = dit._track(self._combine_graph(*outs[0], *scales))
            elif len(outs) == 1:
                video, action = outs[0]
            else:
                video, action = dit._track(self._local_combine_graph(*outs[0], *outs[1], *scales))
            return {"video": video, "action": action}

        def step(*args):
            out = self._step_graph(*args)
            dit._track(out[0]["video"])
            return out

        t_denoise = time.perf_counter()
        final = cosmos_unipc_order2(
            noise,
            velocity,
            n_steps=self.num_steps,
            shift=self.shift,
            coefficients=self._coefficients,
            step_fn=step,
        )
        actions = processing.actions_from_tokens(final["action"].cpu())
        timing = {
            "obs_prep_seconds": prep_seconds,
            "denoise_seconds": time.perf_counter() - t_denoise,
            "e2e_forward_seconds": time.perf_counter() - t_start,
        }
        return actions, timing

    @torch.inference_mode()
    def forward(self, req) -> DiffusionOutput:
        """``extra_args["robot_obs"]`` (cameras, state, ``prompt``) -> ``{"actions": (32, 8)}`` on rank 0; the engine's
        startup dummy request runs :func:`processing.warmup_observation`."""
        forward_start = time.time()
        params = req.sampling_params
        obs = (params.extra_args or {}).get("robot_obs")
        if obs is None and OmniDiffusionRequest.is_dummy_run_request_id(
            getattr(req, "request_id", None)
        ):
            obs = processing.warmup_observation()
        if not isinstance(obs, dict):
            return DiffusionOutput(
                error="NeuronFlux3ActionPipeline expects a dict in sampling_params.extra_args['robot_obs']"
            )
        views = processing.observation_views(obs)
        state = processing.observation_state(obs)
        seed = self.settings["inference_seed"] if params.seed is None else params.seed
        actions, timing = self.predict(views, state, str(obs.get("prompt", "")), int(seed))
        if not self.is_output_rank:
            return DiffusionOutput(output=None)
        if self._collect_perf:
            metrics_dir = os.path.join(os.environ["WORKLOAD_OUTPUT_RW"], "metrics")
            os.makedirs(metrics_dir, exist_ok=True)
            stamps = {"forward_start_unix": forward_start, "forward_end_unix": time.time()}
            with open(os.path.join(metrics_dir, "pipeline_perf_metrics.json"), "w") as f:
                json.dump(
                    {**timing, **stamps, "num_steps": self.num_steps, "cfg": self.use_cfg},
                    f,
                    indent=2,
                )
        return DiffusionOutput(output={"actions": actions})
