# SPDX-License-Identifier: Apache-2.0
"""NeuronGr00tN1d7Pipeline: the GR00T N1.7 robot policy on one TP group, one robot observation in
``extra_args["robot_obs"]`` to one ``(1, 40, D)`` action chunk per action key per request.

The observation checks and processing (image transform, Qwen3-VL processor, state normalisation,
action decoding) are vLLM-Omni's ``Gr00tPolicy`` and ``Gr00tN1d7Processor``, on the host. The model
is :class:`gr00t_neuron.model.NeuronGr00tModel`.
"""

import os
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch
from torch import nn
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm_omni.diffusion.data import DiffusionOutput
from vllm_omni.diffusion.models.gr00t.configs.gr00t_n1d7 import Gr00tN1d7Config
from vllm_omni.diffusion.models.gr00t.dataio.embodiment_tags import EmbodimentTag
from vllm_omni.diffusion.models.gr00t.dataio.types import MessageType
from vllm_omni.diffusion.models.gr00t.modeling.processing_gr00t_n1d7 import Gr00tN1d7Processor
from vllm_omni.diffusion.models.gr00t.pipeline_gr00t import (
    Gr00tN1d7Pipeline,
    _noise_generator,
    _normalize_observation,
    _to_float32_action_dict,
)
from vllm_omni.diffusion.models.gr00t.policy import Gr00tPolicy
from vllm_omni.diffusion.request import OmniDiffusionRequest

from .model import NeuronGr00tModel, worker_tp_layout
from .vision import PIXEL_MEAN, PIXEL_STD

CHECKPOINT_FILES = ["*.json", "*.safetensors"]
DEFAULT_EMBODIMENT_TAG = "OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT"
DEFAULT_MAX_PROMPT_TOKENS = 51
DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}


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
        raise ValueError(f"unsupported GR00T N1.7 {name} {value!r}; supported: {', '.join(DTYPES)}")
    return DTYPES[key]


def _token_counts(value, name: str) -> tuple[int, ...]:
    """``value`` (a list of token counts, or None for an empty one) as a tuple of ints."""
    counts = [] if value is None else value
    if not isinstance(counts, (list, tuple)) or not all(type(count) is int for count in counts):
        raise ValueError(
            f"unsupported GR00T N1.7 {name} {value!r}; expected a list of token counts"
        )
    return tuple(counts)


class NeuronGr00tPolicy(Gr00tPolicy):
    """vLLM-Omni's ``Gr00tPolicy`` around the Neuron model: its observation checks, processor and
    action decoding, for one observation per request. The pipeline sets ``model`` once the
    processor has fixed the model's token layout. With ``uint8_pixels`` the model inputs hold the
    images as the resized uint8 pixels, for a model with ``compact_uploads``."""

    def __init__(
        self,
        embodiment_tag: str,
        model_dir: str,
        *,
        strict: bool = True,
        uint8_pixels: bool = False,
    ):
        self.strict = strict
        self.embodiment_tag = EmbodimentTag.resolve(embodiment_tag)
        root = Path(model_dir)
        nested = (root / "processor").is_dir() and not (root / "processor_config.json").exists()
        self.processor = Gr00tN1d7Processor.from_pretrained(root / "processor" if nested else root)
        configs = self.processor.modality_configs
        if self.embodiment_tag.value not in configs:
            raise ValueError(
                f"embodiment tag {self.embodiment_tag.name!r} is not in this checkpoint; it has "
                f"{sorted(configs)}"
            )
        self.modality_configs = {
            k: v for k, v in configs[self.embodiment_tag.value].items() if k != "rl_info"
        }
        self.collate_fn = self.processor.collator
        if uint8_pixels:
            self._keep_uint8_pixels()
        self.language_key = self.modality_configs["language"].modality_keys[0]
        self.model: NeuronGr00tModel | None = None

    def _keep_uint8_pixels(self) -> None:
        """Turn off the image processor's rescaling and normalisation, which the vision graph then
        applies; they must be the graph's ``(u - PIXEL_MEAN) / PIXEL_STD``."""
        image_processor = self.collate_fn.processor.image_processor
        # The processor's own fusion of its rescaling into the mean and the standard deviation.
        scale = 1.0 / image_processor.rescale_factor
        mean = torch.tensor(image_processor.image_mean, dtype=torch.float32) * scale
        std = torch.tensor(image_processor.image_std, dtype=torch.float32) * scale
        fused = image_processor.do_rescale and image_processor.do_normalize
        if not fused or not bool((mean == PIXEL_MEAN).all() and (std == PIXEL_STD).all()):
            raise ValueError(
                "compact_uploads needs an image processor that normalises a pixel u as "
                f"(u - {PIXEL_MEAN}) / {PIXEL_STD}; this checkpoint's has mean {mean.tolist()} "
                f"and standard deviation {std.tolist()}"
            )
        image_processor.do_rescale = image_processor.do_normalize = False

    def blank_observation(self, height: int, width: int) -> dict:
        """An observation of this embodiment with black ``height x width`` images, a zero state and
        an empty instruction."""
        video, state = self.modality_configs["video"], self.modality_configs["state"]
        params = self.processor.state_action_processor.norm_params[self.embodiment_tag.value]
        frames, history = len(video.delta_indices), len(state.delta_indices)
        return {
            "video": {
                key: np.zeros((1, frames, height, width, 3), dtype=np.uint8)
                for key in video.modality_keys
            },
            "state": {
                key: np.zeros((1, history, int(params["state"][key]["dim"])), dtype=np.float32)
                for key in state.modality_keys
            },
            "language": {self.language_key: [[""]]},
        }

    def model_inputs(self, observation: dict) -> tuple[dict, dict]:
        """The collated model inputs of ``observation``, and its raw states."""
        observations = self._unbatch_observation(observation)
        if len(observations) != 1:
            raise ValueError(f"expected one observation per request, got {len(observations)}")
        step = self._to_vla_step_data(observations[0])
        item = self.processor([{"type": MessageType.EPISODE_STEP.value, "content": step}])
        return self.collate_fn([item])["inputs"], step.states

    def _get_action(self, observation: dict, options: dict | None = None):
        inputs, states = self.model_inputs(observation)
        model = self.model
        if model.denoiser is None:
            # This rank's shards of the vision and prefix graphs; the output rank has the actions.
            model.get_action(inputs, None)
            return {}, {}
        noise = torch.randn(
            1,
            model.horizon,
            model.action_dim,
            dtype=torch.float32,
            generator=(options or {}).get("generator"),
        )
        prediction = model.get_action(inputs, noise)
        actions = self.processor.decode_action(
            prediction.numpy(), self.embodiment_tag, {k: v[None] for k, v in states.items()}
        )
        return {key: value.astype(np.float32) for key, value in actions.items()}, {}

    def check_action(self, action: dict) -> None:
        """Upstream's check of the actions, on a rank that has them."""
        if self.model.denoiser is not None:
            super().check_action(action)


class NeuronGr00tN1d7Pipeline(Gr00tN1d7Pipeline):
    """GR00T N1.7 on one TP group: the vision tower, the language model and the action head's
    feature encoder tensor-parallel, the denoiser replicated.

    A deployment serves ``model_config.embodiment_tag`` with cameras of
    ``model_config.policy_server_config.image_resolution`` and instructions of at most
    ``model_config.max_prompt_tokens`` tokens (default 51). ``model_config.vision_dtype`` sets the
    vision tower's weight dtype (default float32). ``model_config.prompt_token_buckets`` lists
    shorter instruction lengths that get a prefix graph of their own (default none), and
    ``model_config.cross_attention_kv_cache`` computes the denoiser's cross-attention keys and
    values once per request (default false). ``model_config.output_rank_denoiser`` builds, loads
    and runs the denoiser on rank 0 only, ``model_config.compact_uploads`` uploads the images as
    uint8 pixels of one frame and the text embeddings without the rows at the image positions, and
    ``model_config.sharded_patch_mergers`` makes the vision tower's patch mergers TP shards (all
    default false).
    """

    dummy_run_num_frames = 1

    def __init__(self, *, od_config, prefix: str = ""):
        nn.Module.__init__(self)
        self.od_config = od_config
        model_config = dict(od_config.model_config or {})
        self.model_path = _local_path(od_config.model)
        self.embodiment_tag = str(model_config.get("embodiment_tag") or DEFAULT_EMBODIMENT_TAG)
        self.strict = bool(model_config.get("strict", True))
        compact_uploads = bool(model_config.get("compact_uploads", False))
        self.policy = NeuronGr00tPolicy(
            self.embodiment_tag, self.model_path, strict=self.strict, uint8_pixels=compact_uploads
        )
        server_config = model_config.get("policy_server_config")
        self._validate_policy_server_config(server_config)
        resolution = (server_config or {}).get("image_resolution")
        if resolution is None:
            raise ValueError(
                "GR00T N1.7 on Neuron needs model_config.policy_server_config.image_resolution "
                "([height, width] of the camera images)"
            )
        # A blank observation fixes the token layout, and is the engine's startup request. The
        # loader builds the pipeline under the weight dtype; the processor works in float32.
        blank = self.policy.blank_observation(int(resolution[0]), int(resolution[1]))
        with set_default_torch_dtype(torch.float32):
            self._blank_inputs, _ = self.policy.model_inputs(blank)
        tp, tp_rank, all_reduce = worker_tp_layout()
        self.model = self.policy.model = NeuronGr00tModel(
            Gr00tN1d7Config.from_pretrained(self.model_path),
            self.model_path,
            int(self._blank_inputs["embodiment_id"][0]),
            self._blank_inputs["input_ids"][0],
            tuple(self._blank_inputs["image_grid_thw"][0, 1:].tolist()),
            int(model_config.get("max_prompt_tokens", DEFAULT_MAX_PROMPT_TOKENS)),
            _dtype(getattr(od_config, "dtype", torch.bfloat16), "dtype"),
            _dtype(model_config.get("vision_dtype", "float32"), "vision_dtype"),
            tp=tp,
            tp_rank=tp_rank,
            all_reduce=all_reduce,
            prompt_token_buckets=_token_counts(
                model_config.get("prompt_token_buckets"), "prompt_token_buckets"
            ),
            cross_attention_kv_cache=bool(model_config.get("cross_attention_kv_cache", False)),
            output_rank_denoiser=bool(model_config.get("output_rank_denoiser", False)),
            compact_uploads=compact_uploads,
            sharded_patch_mergers=bool(model_config.get("sharded_patch_mergers", False)),
        )
        self.is_output_rank = tp_rank == 0

    def load_weights(self, weights=None):
        """Load this rank's weight shards from the checkpoint directory."""
        self.model.load_weights()

    def compile(self, *args, **kwargs):
        """Wrap the model units in lazy ``torch.compile``; NEFFs build on first use."""
        self.model.compile(*args, **kwargs)
        return self

    @torch.inference_mode()
    def forward(self, req, **kwargs) -> DiffusionOutput:
        """``extra_args["robot_obs"]`` (``video``, ``state``, ``language``) -> ``{"actions": {key: (1, 40, D)}}``
        on rank 0; the engine's startup dummy request runs the blank observation, so that startup
        compiles every graph."""
        params = req.sampling_params
        extra_args = params.extra_args or {}
        robot_obs = extra_args.get("robot_obs")
        warmup = robot_obs is None and OmniDiffusionRequest.is_dummy_run_request_id(
            getattr(req, "request_id", None)
        )
        if not warmup and not isinstance(robot_obs, Mapping):
            return DiffusionOutput(
                error="NeuronGr00tN1d7Pipeline expects a dict in sampling_params.extra_args['robot_obs']"
            )
        if extra_args.get("reset"):
            self.reset()

        if warmup:
            self.model.warm_up(self._blank_inputs)
            actions = self._dummy_actions()
        else:
            obs = _normalize_observation(robot_obs, language_key=self.policy.language_key)
            # The engine seeds a host generator from the request's seed, the same on every rank.
            generator = _noise_generator(params, "cpu")
            actions, _ = self.policy.get_action(obs, {"generator": generator})
        if not self.is_output_rank:
            return DiffusionOutput(output=None)
        return DiffusionOutput(output={"actions": _to_float32_action_dict(actions)})
