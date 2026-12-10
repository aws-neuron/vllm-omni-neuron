# SPDX-License-Identifier: Apache-2.0
"""NeuronPi05Pipeline: the pi0.5 robot policy on one TP group, one robot observation in
``extra_args["robot_obs"]`` to a ``(50, action_dim)`` action chunk per request.

The observation processing (image resize, state normalisation and discretisation, prompt,
tokenizer, action unnormalisation) is vLLM-Omni's ``Pi05Processor``, on the host. The model is
:class:`pi05_neuron.model.NeuronPi05Model`.
"""

import os

import numpy as np
import torch
from torch import nn
from vllm_omni.diffusion.data import DiffusionOutput
from vllm_omni.diffusion.models.pi05 import Pi05Config, Pi05Processor

# vLLM-Omni looks the post-process function up in this module, by name.
from vllm_omni.diffusion.models.pi05.pipeline_pi05 import (  # noqa: F401
    DEFAULT_PI05_TOKENIZER,
    get_pi05_post_process_func,
)
from vllm_omni.diffusion.request import OmniDiffusionRequest

from .model import NeuronPi05Model, worker_tp_layout

CHECKPOINT_FILES = ["*.json", "*.safetensors", "*.model", "tokenizer*"]
DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}


def _local_path(model: str) -> str:
    """``model`` when it is a directory, else the Hugging Face snapshot of that repository."""
    if os.path.isdir(model):
        return model
    from huggingface_hub import snapshot_download

    return snapshot_download(model, allow_patterns=CHECKPOINT_FILES)


def _resolve_config(model_dir: str, model_config: dict) -> Pi05Config:
    """The checkpoint's configuration with the deploy config's ``model_config`` on top."""
    checkpoint = Pi05Config.from_pretrained(model_dir)
    if not model_config:
        return checkpoint
    fields = Pi05Config.__dataclass_fields__.values()
    resolved = {f.name: getattr(checkpoint, f.name) for f in fields if f.init}
    resolved.update(model_config)
    return Pi05Config.from_model_config(resolved)


def _dtype(value, name: str) -> torch.dtype:
    """``value`` (a ``torch.dtype`` or its name) as one of the supported dtypes."""
    key = str(value).split(".")[-1]
    if key not in DTYPES:
        raise ValueError(f"unsupported pi0.5 {name} {value!r}; supported: {', '.join(DTYPES)}")
    return DTYPES[key]


class NeuronPi05Pipeline(nn.Module):
    """pi0.5 on one TP group: the vision tower and the prefix model tensor-parallel, the action
    expert replicated. ``model_config.vision_dtype`` sets the vision tower's weight dtype
    (default ``float32``); the top-level ``dtype`` sets that of the two Gemma models.
    ``model_config.camera_buckets`` and ``model_config.text_buckets`` (default: none) list
    camera-slot counts and text lengths that get graphs of their own, besides ``max_cameras``
    and ``tokenizer_max_length``; a request runs the smallest that hold its present cameras and
    its real text, and startup compiles them all. ``model_config.output_rank_denoiser``
    (default false) builds, loads and runs the action expert on rank 0 only; the other ranks run
    the vision tower and the prefix model."""

    dummy_run_num_frames = 1

    def __init__(self, *, od_config, prefix: str = ""):
        super().__init__()
        self.od_config = od_config
        model_config = dict(od_config.model_config or {})
        vision_dtype = _dtype(model_config.pop("vision_dtype", "float32"), "vision_dtype")
        buckets = {key: model_config.pop(key, None) for key in ("camera_buckets", "text_buckets")}
        output_rank_denoiser = bool(model_config.pop("output_rank_denoiser", False))
        self.model_dir = _local_path(od_config.model)
        self.config = _resolve_config(self.model_dir, model_config)
        tp, tp_rank, all_reduce = worker_tp_layout()
        self.model = NeuronPi05Model(
            self.config,
            self.model_dir,
            _dtype(getattr(od_config, "dtype", torch.bfloat16), "dtype"),
            vision_dtype,
            tp=tp,
            tp_rank=tp_rank,
            all_reduce=all_reduce,
            **buckets,
            output_rank_denoiser=output_rank_denoiser,
        )
        self.processor = Pi05Processor(self.config, self._load_tokenizer(), torch.device("cpu"))
        self.is_output_rank = tp_rank == 0

    def _load_tokenizer(self):
        """The PaliGemma tokenizer: ``custom_pipeline_args["tokenizer"]``, else the checkpoint's own
        tokenizer files, else ``google/paligemma-3b-pt-224`` (gated on Hugging Face)."""
        from transformers import AutoTokenizer

        source = (self.od_config.custom_pipeline_args or {}).get("tokenizer")
        if source is None:
            shipped = os.path.exists(os.path.join(self.model_dir, "tokenizer_config.json"))
            source = self.model_dir if shipped else DEFAULT_PI05_TOKENIZER
        # The text is a fixed block of tokens whose real tokens start at index 0.
        return AutoTokenizer.from_pretrained(str(source), padding_side="right")

    def load_weights(self, weights=None):
        """Load this rank's weight shards from the checkpoint directory."""
        self.model.load_weights()

    def compile(self, *args, **kwargs):
        """Wrap the three model units in lazy ``torch.compile``; NEFFs build on first use."""
        self.model.compile(*args, **kwargs)
        return self

    def warmup_inputs(self):
        """Model inputs for the engine's startup request, one tuple per shape of the model: grey
        images in the shape's camera slots and the shortest text of its text bucket (all padding
        in the first), so that startup compiles every graph and needs no tokenizer call."""
        model = self.model
        images = [torch.zeros(1, 3, 224, 224) for _ in range(model.cameras)]
        lang_tokens = torch.zeros(1, model.text_len, dtype=torch.long)
        inputs = []
        for cameras, text in model.shapes:
            image_masks = [torch.tensor([slot < cameras]) for slot in range(model.cameras)]
            lang_masks = torch.zeros(1, model.text_len, dtype=torch.bool)
            shorter = [bucket for bucket in model.text_buckets if bucket < text]
            lang_masks[0, : shorter[-1] + 1 if shorter else 0] = True
            inputs.append((images, image_masks, lang_tokens, lang_masks))
        return inputs

    @torch.inference_mode()
    def forward(self, req) -> DiffusionOutput:
        """``extra_args["robot_obs"]`` (``images``, ``state``, ``prompt``) -> ``{"actions": (50, action_dim)}``
        on rank 0; the engine's startup dummy request runs :meth:`warmup_inputs`."""
        params = req.sampling_params
        obs = (params.extra_args or {}).get("robot_obs")
        warmup = obs is None and OmniDiffusionRequest.is_dummy_run_request_id(
            getattr(req, "request_id", None)
        )
        if not warmup and not isinstance(obs, dict):
            return DiffusionOutput(
                error="NeuronPi05Pipeline expects a dict in sampling_params.extra_args['robot_obs']"
            )
        num_steps = getattr(params, "num_inference_steps", None)
        if num_steps is not None:
            if isinstance(num_steps, bool) or not isinstance(num_steps, (int, np.integer)):
                raise ValueError(
                    f"num_inference_steps must be a positive integer, got {num_steps!r}"
                )
            num_steps = int(num_steps)
            if num_steps < 1:
                raise ValueError(
                    f"num_inference_steps must be a positive integer, got {num_steps!r}"
                )

        requests = self.warmup_inputs() if warmup else [self.processor.build_model_inputs(obs)]
        model = self.model
        generator = getattr(params, "generator", None)
        if isinstance(generator, list):
            generator = generator[0]
        # The engine seeds a host generator from the request's seed, the same on every rank.
        noise = torch.randn(
            1, model.horizon, model.action_dim, dtype=torch.float32, generator=generator
        )
        for inputs in requests:
            actions = model.sample_actions(*inputs, noise, num_steps)
        if not self.is_output_rank:
            return DiffusionOutput(output=None)
        if warmup:
            chunk = actions[0, :, : self.config.action_dim].numpy()
        else:
            chunk = self.processor.build_model_outputs(actions, obs)
        return DiffusionOutput(output={"actions": chunk})
