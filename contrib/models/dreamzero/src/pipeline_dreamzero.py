# SPDX-License-Identifier: Apache-2.0
"""NeuronDreamZeroPipeline: the DreamZero world action model on one TP group, one robot observation
in ``extra_args["robot_obs"]`` to one ``(24, 8)`` action chunk and the latents of the predicted
video chunk per request.

The observation transform (camera stitching, prompt template), the tokenizer, the state and action
normalisation and the sampler are vLLM-Omni's, on the host. The model is
:class:`dreamzero_neuron.model.NeuronDreamZeroModel`.
"""

import collections
import dataclasses
import json
import os
from collections.abc import Mapping

import numpy as np
import torch
from torch import nn
from transformers import AutoTokenizer
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm_omni.diffusion.data import DiffusionOutput
from vllm_omni.diffusion.models.dreamzero.pipeline_dreamzero import DreamZeroPipeline
from vllm_omni.diffusion.models.dreamzero.transform import (
    DEFAULT_EMBODIMENT,
    ensure_transforms_loaded,
)
from vllm_omni.diffusion.models.dreamzero.utils import (
    DEFAULT_CFG_SCALE,
    DEFAULT_NEGATIVE_PROMPT,
    DEFAULT_NUM_INFERENCE_STEPS,
    DEFAULT_SEED,
    DEFAULT_SIGMA_SHIFT,
)
from vllm_omni.diffusion.request import OmniDiffusionRequest

from .model import NeuronDreamZeroModel, Window, worker_tp_layout
from .text_encoder import PromptCache
from .vae import ObservationStream

CHECKPOINT_FILES = ["*.json", "*.safetensors", "experiment_cfg/*"]
DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}
MAX_PROMPT_TOKENS = 512
WARMUP_SESSION = "__warmup__"


def _local_path(model: str) -> str:
    """``model`` when it is a directory, else the Hugging Face snapshot of that repository."""
    if os.path.isdir(model):
        return model
    from huggingface_hub import snapshot_download

    return snapshot_download(model, allow_patterns=CHECKPOINT_FILES)


def _dtype(value, name: str) -> torch.dtype:
    """``value`` (a ``torch.dtype`` or its name) as one of the supported dtypes."""
    key = str(value).split(".")[-1]
    if key not in DTYPES:
        raise ValueError(f"unsupported DreamZero {name} {value!r}; supported: {', '.join(DTYPES)}")
    return DTYPES[key]


def _load_json(model_dir: str, name: str) -> dict:
    with open(os.path.join(model_dir, name)) as file:
        return json.load(file)


@dataclasses.dataclass
class Session:
    """What the pipeline keeps of a session between its requests."""

    prompt_ids: torch.Tensor  # [1, 512]
    prompt_embeds: torch.Tensor  # [1, 512, 4096] float32, host
    stream: ObservationStream
    window: Window | None = None


class NeuronDreamZeroPipeline(nn.Module):
    """DreamZero on one TP group: the text encoder and the diffusion transformer tensor-parallel,
    the image encoder and the VAE encoder replicated.

    ``model_config`` takes vLLM-Omni's DreamZero keys (``num_inference_steps``, ``cfg_scale``,
    ``sigma_shift``, ``seed``, ``negative_prompt``, ``default_robot_embodiment``,
    ``relative_action``, ``relative_action_dim``). The pipeline keeps the state of
    ``model_config.max_sessions`` sessions (default 1) on the device; a session beyond that
    replaces the one used least recently, which then starts anew at its next request.
    ``model_config.image_encoder_tp`` (default false) splits the image encoder over the TP group
    as well. ``model_config.text_encoder_offload`` (default false) has the text encoder on the
    device only while it encodes a prompt, and keeps the embeddings of the prompts used last on
    the host, so that a session that starts anew with one of them encodes nothing.
    ``model_config.position_graphs`` (default false) compiles a commit and a denoise graph per
    chunk of an attention window, over the committed frames alone, in place of one graph of each
    kind over a window's maximum number of frames. ``model_config.device_sampler`` (default
    false) runs the guidance combination and the sampler as a graph, so that the latents stay on
    the device between the steps of a request.
    """

    dummy_run_num_frames = 1

    # vLLM-Omni's host-side processing of DreamZeroPipeline.
    _transform_robot_obs = DreamZeroPipeline._transform_robot_obs
    _normalize_state = DreamZeroPipeline._normalize_state
    _denormalize_action = DreamZeroPipeline._denormalize_action

    def __init__(self, *, od_config, prefix: str = ""):
        super().__init__()
        self.od_config = od_config
        model_config = dict(od_config.model_config or {})
        self.model_path = _local_path(od_config.model)
        config = _load_json(self.model_path, "config.json")["action_head_cfg"]["config"]
        metadata = _load_json(self.model_path, "experiment_cfg/metadata.json")
        self.action_norm_stats = DreamZeroPipeline._parse_action_norm_stats(metadata)
        self.state_norm_stats = DreamZeroPipeline._parse_state_norm_stats(metadata)
        ensure_transforms_loaded()
        self.default_robot_embodiment = model_config.get(
            "default_robot_embodiment", DEFAULT_EMBODIMENT
        )
        self.seed = int(model_config.get("seed", DEFAULT_SEED))
        self.negative_prompt = model_config.get("negative_prompt", DEFAULT_NEGATIVE_PROMPT)
        self.relative_action = bool(model_config.get("relative_action", True))
        self.relative_action_dim = int(model_config.get("relative_action_dim", 7))
        self.max_sessions = int(model_config.get("max_sessions", 1))
        self.tokenizer = AutoTokenizer.from_pretrained(
            od_config.model_paths.get("tokenizer", "google/umt5-xxl")
        )
        text_encoder_offload = bool(model_config.get("text_encoder_offload", False))
        tp, tp_rank, all_reduce = worker_tp_layout()
        # The loader builds the pipeline under the weight dtype; the host tensors are float32.
        with set_default_torch_dtype(torch.float32):
            # An observation without cameras is a black frame of the transform's size.
            transform, blank = self._transform_robot_obs({})
            self.model = NeuronDreamZeroModel(
                config,
                self.model_path,
                tuple(blank["images"].shape[1:3]),
                int(model_config.get("num_inference_steps", DEFAULT_NUM_INFERENCE_STEPS)),
                float(model_config.get("cfg_scale", DEFAULT_CFG_SCALE)),
                float(model_config.get("sigma_shift", DEFAULT_SIGMA_SHIFT)),
                _dtype(getattr(od_config, "dtype", torch.bfloat16), "dtype"),
                tp=tp,
                tp_rank=tp_rank,
                all_reduce=all_reduce,
                image_encoder_tp=bool(model_config.get("image_encoder_tp", False)),
                text_encoder_offload=text_encoder_offload,
                position_graphs=bool(model_config.get("position_graphs", False)),
                device_sampler=bool(model_config.get("device_sampler", False)),
            )
        # Token ids and attention mask -> the prompt embeddings of a session.
        self._encode_prompt = self.model.encode_prompt
        if text_encoder_offload:
            self._encode_prompt = PromptCache(self._encode_prompt)
        self.action_width = transform.ACTION_DIM
        self.is_output_rank = tp_rank == 0
        self._sessions: collections.OrderedDict[str, Session] = collections.OrderedDict()
        self._negative_embeds: torch.Tensor | None = None

    def load_weights(self, weights=None):
        """Load this rank's weight shards from the checkpoint directory."""
        self.model.load_weights()

    def compile(self, *args, **kwargs):
        """Wrap the model units in lazy ``torch.compile``; NEFFs build on first use."""
        self.model.compile(*args, **kwargs)
        return self

    def _tokenize(self, prompt: str) -> tuple[torch.Tensor, torch.Tensor]:
        """A prompt -> its token ids and attention mask ``[1, 512]``."""
        tokens = self.tokenizer(
            prompt,
            max_length=MAX_PROMPT_TOKENS,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
            add_special_tokens=True,
        )
        return tokens["input_ids"], tokens["attention_mask"]

    def _close(self, session_id: str) -> None:
        session = self._sessions.pop(session_id, None)
        if session is not None:
            session.stream.reset()

    def _session(self, session_id: str, prompt: str) -> Session:
        """The session of a request; a new one when the id is new or its prompt has changed."""
        ids, mask = self._tokenize(prompt)
        session = self._sessions.get(session_id)
        if session is not None and torch.equal(session.prompt_ids, ids):
            self._sessions.move_to_end(session_id)
            return session
        self._close(session_id)
        while len(self._sessions) >= self.max_sessions:
            self._close(next(iter(self._sessions)))
        embeds = self._encode_prompt(ids, mask)
        session = Session(ids, embeds, self.model.vae.new_stream(session_id))
        self._sessions[session_id] = session
        return session

    def _prompts(self, session: Session) -> tuple[torch.Tensor, ...]:
        """The prompt embeddings of the guidance branches of ``session``."""
        if self.model.cfg_scale <= 1.0:
            return (session.prompt_embeds,)
        if self._negative_embeds is None:
            self._negative_embeds = self.model.encode_prompt(*self._tokenize(self.negative_prompt))
        return session.prompt_embeds, self._negative_embeds

    def _step(self, session_id: str, robot_obs: Mapping) -> tuple[np.ndarray, torch.Tensor]:
        """One request of a session: the action chunk ``(24, 8)`` and the latents ``[1, 16, T, h,
        w]`` of the predicted video chunk, after the first frame at a window start."""
        model = self.model
        transform, obs = self._transform_robot_obs(robot_obs)
        embodiment = obs["embodiment_name"]
        raw_state = torch.zeros(1, 1, model.state_dim, dtype=torch.float32)
        values = torch.as_tensor(np.asarray(obs["state"], dtype=np.float64).flatten())
        count = min(values.shape[0], model.state_dim)
        raw_state[0, 0, :count] = values[:count].to(torch.float32)
        state = self._normalize_state(raw_state, embodiment)

        # Of the request's frames the model takes the newest, [1, 3, 1, H, W] in [-1, 1].
        newest = torch.from_numpy(np.asarray(obs["images"])[-1])
        frame = (newest.permute(2, 0, 1).float() / 255.0 * 2.0 - 1.0)[None, :, None]
        session = self._session(session_id, obs["prompt"])
        window = session.window
        if window is None or window.chunks == model.chunks:
            window = session.window = model.start_window(
                session.stream, frame, self._prompts(session)
            )
            video = [window.image[:, -16:, :1]]
        else:
            model.commit(window, model.vae.observe(session.stream, frame))
            video = []

        # vLLM-Omni draws both noises in bfloat16 from the same seed, at every request.
        shape = (1, 16, model.frames, *model.latent_size)
        generator = torch.Generator().manual_seed(self.seed)
        noise = torch.randn(shape, dtype=torch.bfloat16, generator=generator)
        generator = torch.Generator().manual_seed(self.seed)
        action_noise = torch.randn(
            1, model.horizon, model.action_dim, dtype=torch.bfloat16, generator=generator
        )
        latents, actions = model.denoise(window, state, noise, action_noise)

        actions = self._denormalize_action(actions, embodiment)
        if self.relative_action:
            count = self.relative_action_dim
            actions[..., :count] += raw_state[:, 0, :count].unsqueeze(1)
        actions = transform.transform_action_output(actions.squeeze(0).numpy())
        return actions, torch.cat([*video, latents], dim=2)

    @torch.inference_mode()
    def forward(self, req, **kwargs) -> DiffusionOutput:
        """``extra_args["robot_obs"]`` (camera images, joint and gripper positions, ``prompt``) of
        session ``extra_args["session_id"]`` -> ``{"actions": (24, 8), "video": latents}`` on rank
        0; the engine's startup dummy request runs a window start and a later request of a blank
        observation (with ``position_graphs`` a whole window), so that startup compiles every
        graph."""
        params = req.sampling_params
        extra_args = params.extra_args or {}
        robot_obs = extra_args.get("robot_obs")
        warmup = robot_obs is None and OmniDiffusionRequest.is_dummy_run_request_id(
            getattr(req, "request_id", None)
        )
        if not warmup and not isinstance(robot_obs, Mapping):
            return DiffusionOutput(
                error="NeuronDreamZeroPipeline expects a dict in sampling_params.extra_args['robot_obs']"
            )

        if warmup:
            requests = self.model.chunks if self.model.position_graphs else 2
            for _ in range(requests):
                self._step(WARMUP_SESSION, {})
            self._close(WARMUP_SESSION)
            output = {
                "actions": np.zeros((self.model.horizon, self.action_width), dtype=np.float32)
            }
        else:
            session_id = str(extra_args.get("session_id") or "default")
            if extra_args.get("reset"):
                self._close(session_id)
            actions, video = self._step(session_id, robot_obs)
            output = {"actions": actions, "video": video}
        if not self.is_output_rank:
            return DiffusionOutput(output=None)
        return DiffusionOutput(output=output)
