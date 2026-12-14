# SPDX-License-Identifier: Apache-2.0
"""Neuron HunyuanVideo-1.5 text-to-video pipeline."""

from __future__ import annotations

import json
import logging
import os
import time
from collections import namedtuple

import torch
import torch.distributed as dist
from diffusers.schedulers.scheduling_flow_match_euler_discrete import (
    FlowMatchEulerDiscreteScheduler,
    FlowMatchEulerDiscreteSchedulerOutput,
)
from torch import nn
from vllm_omni.diffusion.distributed.cfg_parallel import (
    _get_cfg_world_size_or_one as _cfg_parallel_size,  # upstream's "no CFG group -> 1" rule
)
from vllm_omni.diffusion.distributed.parallel_state import get_cfg_group
from vllm_omni.diffusion.distributed.utils import get_local_device
from vllm_omni.diffusion.models.hunyuan_video.pipeline_hunyuan_video_1_5 import (
    HunyuanVideo15Pipeline,
    extract_glyph_texts,
    format_text_input,
    # Re-exported through the package __init__, where PIPELINE_REGISTRY's post_process_func_name resolves.
    get_hunyuan_video_15_post_process_func,  # noqa: F401
)
from vllm_omni.diffusion.request import DUMMY_DIFFUSION_REQUEST_ID

from vllm_omni_neuron import envs
from vllm_omni_neuron.diffusion.distributed.cfg_parallel import NeuronCFGParallelMixin
from vllm_omni_neuron.diffusion.models.hunyuan_video_1_5.compile_utils import (
    await_on_host,
    compile_graph,
)
from vllm_omni_neuron.diffusion.models.hunyuan_video_1_5.hunyuan_video_1_5_transformer import (
    HunyuanVideo15Transformer3DModel as NeuronHunyuanTransformer,
)
from vllm_omni_neuron.lite_compat import is_lite_runtime

logger = logging.getLogger(__name__)

PIPELINE_REGISTRY = [
    {
        "model_arch": "HunyuanVideo15Pipeline",
        "class_name": "NeuronHunyuanVideoPipeline",
        "post_process_func_name": "get_hunyuan_video_15_post_process_func",
    },
]

# Identifiers of the engine's startup probe, matched on both request id and prompt in
# _is_engine_warmup_request. Upstream exports the id but not the prompt.
_ENGINE_WARMUP_REQUEST_ID = DUMMY_DIFFUSION_REQUEST_ID
_ENGINE_WARMUP_PROMPT = "dummy run"


def _is_engine_warmup_request(request) -> bool:
    """Whether ``request`` is the engine's startup probe (both its request id and its prompt match).

    An id match with a different prompt is logged and treated as a real request.
    """
    if getattr(request, "request_ids", None) != [_ENGINE_WARMUP_REQUEST_ID]:
        return False
    prompts = getattr(request, "prompts", None) or []
    prompt = prompts[0] if prompts else None
    if not isinstance(prompt, str):
        prompt = prompt.get("prompt") if isinstance(prompt, dict) else None
    if prompt == _ENGINE_WARMUP_PROMPT:
        return True
    logger.warning(
        "request id %r matched the engine's warmup probe but its prompt is %r, not %r. Treating it as a "
        "REAL request (it will run a full render); check whether upstream changed the probe's prompt text.",
        _ENGINE_WARMUP_REQUEST_ID,
        prompt,
        _ENGINE_WARMUP_PROMPT,
    )
    return False


# One CFG branch's encoder inputs, built once per request (see _build_encoder_state): the gather
# permutation and validity mask, and the MLLM stream and mask on device (cropped by build_mllm_crop_index).
_EncoderState = namedtuple("_EncoderState", ["gather_perm", "out_mask", "mllm", "mllm_mask"])


# ---------------------------------------------------------------------------------------------------------
# Lite runtime: an eager device op either runs silently through Lite's per-op CPU fallback (fills,
# elementwise, index ops) or is not supported (dtype-changing copies, strided sources), and device
# collectives exist only inside compiled graphs. So the device ops of the inherited encode / denoise /
# decode path that fall between the encoders, the DiT and the VAE run in these small compiled graphs or
# on the host. Each mirrors the eager op it replaces.
# ---------------------------------------------------------------------------------------------------------
_LITE_NEEDS_COMPILE = (
    "the Lite runtime requires pipeline.compile() (enforce_eager is not supported: the DiT and every "
    "glue op must run as compiled graphs)"
)


def _lite_on_device(where) -> bool:
    """Whether the Lite path applies to ``where`` (a tensor or device): the Lite runtime and a non-CPU
    target. Host (CPU) calls always take the upstream path."""
    if not is_lite_runtime():
        return False
    device = where.device if isinstance(where, torch.Tensor) else torch.device(where)
    return device.type != "cpu"


def _is_rank0() -> bool:
    """Whether this is rank 0 of torch.distributed, or a single-process run."""
    # From torch: the diffusion workers have no vLLM world group (vLLM's get_world_group raises there).
    return not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0


def _compile_hunyuan_graph(
    fn, name: str, *, fullgraph: bool = True, compile_kwargs: dict | None = None
):
    """Compile ``fn`` as graph ``hunyuan_<name>`` (:func:`~vllm_omni_neuron.diffusion.models.hunyuan_video_1_5.compile_utils.compile_graph`).
    ``compile_kwargs`` (the runner's ``pipeline.compile`` arguments) override the defaults."""
    return compile_graph(fn, f"hunyuan_{name}", fullgraph=fullgraph, compile_kwargs=compile_kwargs)


def _lite_model_input(latents: torch.Tensor) -> torch.Tensor:
    """Upstream's ``torch.cat([latents, cond_latents, mask], dim=1)`` with T2V's all-zero condition
    latents and mask."""
    b, _, t, h, w = latents.shape
    return torch.cat([latents, torch.zeros_like(latents), latents.new_zeros(b, 1, t, h, w)], dim=1)


def _lite_euler_step(latents: torch.Tensor, noise_pred: torch.Tensor, dt: torch.Tensor):
    """Deterministic ``FlowMatchEulerDiscreteScheduler.step``: fp32 update, cast to the noise dtype.

    Args:
        latents: the current sample.
        noise_pred: the model output.
        dt: 0-d ``sigma_next - sigma``, already rounded to ``noise_pred``'s dtype on the host.
    """
    return (latents.to(torch.float32) + dt * noise_pred).to(noise_pred.dtype)


def _scaled_delta(pos: torch.Tensor, neg: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Upstream's ``true_cfg_scale * (pos - neg)``, with ``scale`` a ``[1]`` fp32 tensor."""
    # Product in fp32, rounded back once, as eager bf16 * a Python float does.
    # The casts are explicit so the compiled graph also multiplies in fp32; a Python-float scale would be
    # baked into the graph as a bf16 constant.
    diff = pos - neg
    return (diff.to(torch.float32) * scale[0]).to(diff.dtype)


def _lite_cfg_combine(pos: torch.Tensor, neg: torch.Tensor, scale: torch.Tensor):
    """``CFGParallelMixin.combine_cfg_noise`` for one tensor.

    ``scale`` is a ``[1]`` fp32 device tensor, not a Python float: a float is a graph constant, so every
    guidance value would recompile, and past Dynamo's recompile limit fullgraph raises.
    """
    return neg + _scaled_delta(pos, neg, scale)


def _lite_cfg_combine_normalized(pos: torch.Tensor, neg: torch.Tensor, scale: torch.Tensor):
    """:func:`_lite_cfg_combine` plus upstream's ``cfg_normalize_function``."""
    # A graph of its own, so cfg_normalize is not a per-value guard either.
    combined = _lite_cfg_combine(pos, neg, scale)
    # Norms in fp32, rounded once to the input dtype, as eager bf16 torch.norm computes them; a compiled
    # bf16 norm reduces in bf16.
    pos_norm = torch.norm(pos.float(), dim=-1, keepdim=True).to(pos.dtype)
    combined_norm = torch.norm(combined.float(), dim=-1, keepdim=True).to(combined.dtype)
    return combined * (pos_norm / combined_norm)


# Kept out of NeuronCFGParallelMixin's file, which other pipelines trace, so their compiled graphs do not
# change.
def _cfg_gather_combine(local_pred: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """``NeuronCFGParallelMixin``'s cfg-parallel all-gather + combine, with ``scale`` a ``[1]`` device
    tensor (see :func:`_lite_cfg_combine`)."""
    gathered = get_cfg_group().all_gather(local_pred, separate_tensors=True)
    return _lite_cfg_combine(gathered[0], gathered[1], scale)


def _lite_vae_input(latents: torch.Tensor, dtype: torch.dtype, scaling_factor: float):
    """Upstream's ``latents.to(vae.dtype) / vae.config.scaling_factor`` before decode."""
    # Divided in fp32, as upstream's eager tensor / Python float is: in a graph the float is a bf16 constant.
    return (latents.to(dtype).to(torch.float32) / scaling_factor).to(dtype)


def _crop_mllm_tokens(mllm: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """``mllm.index_select(1, index)``: the MLLM-stream cut (compiled under Lite). ``mllm`` is already in
    the DiT dtype."""
    return mllm.index_select(1, index)


def _same_device(a: torch.device, b: torch.device) -> bool:
    """Same device type and, when both carry one, the same index (``neuron`` matches ``neuron:3``)."""
    return a.type == b.type and (a.index is None or b.index is None or a.index == b.index)


class _LiteZeroCond(torch.Tensor):
    """Storage-less ``meta`` stand-in for T2V's all-zero ``cond_latents`` / ``mask`` under Lite.

    Upstream only uses them in the per-step eager ``torch.cat([latents, cond_latents, mask], dim=1)``;
    exactly that cat (shapes, dtypes and device checked) is rerouted to ``builder(latents)``, the
    compiled ``_lite_model_input`` graph. Any other use has plain meta-tensor semantics, so mixing it
    with a device tensor fails loudly.
    """

    _builder = None
    _target_device = None

    @staticmethod
    def make(shape, dtype: torch.dtype, device, builder) -> _LiteZeroCond:
        """Return a ``meta`` placeholder of ``shape``/``dtype`` standing in for a tensor on ``device``,
        whose recognised cat calls ``builder``."""
        t = torch.empty(shape, dtype=dtype, device="meta").as_subclass(_LiteZeroCond)
        t._builder = builder
        t._target_device = torch.device(device)
        return t

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.cat:
            tensors = kwargs.get("tensors", args[0] if args else None)
            dim = kwargs.get("dim", args[1] if len(args) > 1 else 0)
            if cls._is_model_input_cat(tensors, dim):
                return tensors[1]._builder(tensors[0])
        return super().__torch_function__(func, types, args, kwargs)

    @classmethod
    def _is_model_input_cat(cls, tensors, dim) -> bool:
        """Whether ``torch.cat(tensors, dim)`` is upstream's ``cat([latents, cond_latents, mask], 1)``."""
        if not isinstance(tensors, (list, tuple)) or len(tensors) != 3:
            return False
        latents, cond, mask = tensors
        if isinstance(latents, cls) or not isinstance(latents, torch.Tensor) or latents.dim() != 5:
            return False
        if not (isinstance(cond, cls) and isinstance(mask, cls)) or dim not in (1, -4):
            return False
        b, _, t, h, w = latents.shape
        # Read the placeholders' shapes and dtypes without re-entering __torch_function__ for each.
        with torch._C.DisableTorchFunctionSubclass():
            cond_shape, mask_shape = tuple(cond.shape), tuple(mask.shape)
            dtypes = {cond.dtype, mask.dtype, latents.dtype}
        # Not rerouted where upstream's cat would promote or fail (another dtype or device): it then raises
        # on the meta placeholders.
        return (
            cond_shape == tuple(latents.shape)
            and mask_shape == (b, 1, t, h, w)
            and len(dtypes) == 1
            and _same_device(cond._target_device, latents.device)
            and _same_device(mask._target_device, latents.device)
        )


class NeuronFlowMatchEulerDiscreteScheduler(FlowMatchEulerDiscreteScheduler):
    """``FlowMatchEulerDiscreteScheduler`` with a host schedule and a compiled Euler step under Lite.

    Off Lite every method is inherited. Under Lite ``set_timesteps`` keeps the schedule on the host
    (so upstream's per-step timestep cast is a host op) and calls ``on_schedule`` (the DiT's AdaLN
    bank); ``step`` runs :func:`_lite_euler_step` with a host-rounded ``dt``, bitwise diffusers'.
    """

    # Called with the host timesteps after each Lite ``set_timesteps``; set by the pipeline.
    on_schedule = None
    _compiled_euler_step = None

    def compile(self, **compile_kwargs) -> NeuronFlowMatchEulerDiscreteScheduler:
        """Build the compiled Euler step (Lite only; a no-op elsewhere). ``compile_kwargs`` are the
        runner's ``pipeline.compile`` arguments. Returns ``self``."""
        if is_lite_runtime():
            self._compiled_euler_step = _compile_hunyuan_graph(
                _lite_euler_step, "euler_step", compile_kwargs=compile_kwargs
            )
        return self

    def set_timesteps(self, *args, device=None, **kwargs):
        if device is None and is_lite_runtime():
            # Without a device the inherited schedule would be built without the Lite hook (on_schedule),
            # so the AdaLN bank would not be prepared before the loop.
            raise ValueError(
                "set_timesteps under the Lite runtime needs device= (the target of the denoise)"
            )
        if not (device is not None and _lite_on_device(device)):
            return super().set_timesteps(*args, device=device, **kwargs)
        super().set_timesteps(*args, device="cpu", **kwargs)
        if self.on_schedule is not None:
            self.on_schedule(self.timesteps)

    def step(
        self,
        model_output,
        timestep,
        sample,
        *args,
        per_token_timesteps=None,
        return_dict: bool = True,
        **kwargs,
    ):
        if not _lite_on_device(sample):
            return super().step(
                model_output,
                timestep,
                sample,
                *args,
                per_token_timesteps=per_token_timesteps,
                return_dict=return_dict,
                **kwargs,
            )
        if self.config.stochastic_sampling or per_token_timesteps is not None:
            raise NotImplementedError(
                "the Lite Euler step supports deterministic, per-sample-timestep sampling"
            )
        if self._compiled_euler_step is None:
            raise NotImplementedError(_LITE_NEEDS_COMPILE)
        if self.step_index is None:
            self._init_step_index(timestep)  # host: the schedule and ``timestep`` are host tensors
        i = self.step_index
        # dt rounded to the noise dtype on the host: diffusers' eager fp32 0-d dt times bf16 noise casts
        # dt to bf16 before the multiply, while a compiled graph given an fp32 dt keeps it in fp32. The
        # rounded dt matches diffusers bitwise.
        dt = (self.sigmas[i + 1] - self.sigmas[i]).to(model_output.dtype).to(sample.device)
        prev_sample = self._compiled_euler_step(sample, model_output, dt)
        self._step_index += 1
        if not return_dict:
            return (prev_sample,)
        return FlowMatchEulerDiscreteSchedulerOutput(prev_sample=prev_sample)


# Lengths the encoder token sequence is cropped to (see truncate_encoder_sequence), so the DiT sees a
# small fixed set of sequence shapes instead of one per prompt length.
_ENCODER_LENGTH_BUCKETS = (128, 256, 512, 1024)

# Qwen2.5-VL text-encoder dtype; upstream's _get_mllm_prompt_embeds (under Lite, the compiled embed graph)
# casts the embeds to the pipeline dtype.
QWEN_TEXT_ENCODER_DTYPE = torch.float16

# Upstream's default: the Qwen embeds are the hidden states this many layers before the last.
_QWEN_HIDDEN_LAYERS_TO_SKIP = 2

# System prompt prepended to the user prompt before Qwen encoding (upstream's text).
SYSTEM_MESSAGE = (
    "You are a helpful assistant. Describe the video by detailing the following aspects: \
        1. The main content and theme of the video. \
        2. The color, shape, size, texture, quantity, text, and spatial relationships of the objects. \
        3. Actions, events, behaviors temporal relationships, physical movement changes of the objects. \
        4. background environment, light, style and atmosphere. \
        5. camera angles, movements, and transitions used in the video."
)
# Token length of the chat-template prefix (the system turn holding SYSTEM_MESSAGE, then the user-turn
# header): the inherited encode_prompt's crop index; keep in sync with SYSTEM_MESSAGE.
PROMPT_TEMPLATE_ENCODE_START_IDX = 108
# Upstream's user-prompt token budget for the Qwen tokenizer. Above the largest _ENCODER_LENGTH_BUCKETS
# entry the text stream keeps its full width (1000 + 256 ByT5); when the CP degree does not divide that
# width it stays replicated and the ring de-duplicates it.
TOKENIZER_MAX_LENGTH = 1000


def build_encoder_gather_index(
    byt5_mask: torch.Tensor,
    mllm_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build a permutation and validity mask that reorder the concatenated ``[byt5, mllm]`` encoder
    tokens so valid tokens come first and padding last.

    Args:
        byt5_mask: validity mask for the ByT5 tokens.
        mllm_mask: validity mask for the Qwen/MLLM tokens.

    Returns:
        ``(perm, out_mask)`` — the gather permutation and the reordered validity mask, both on CPU.
    """
    concat_mask = torch.cat([byt5_mask.bool().cpu(), mllm_mask.bool().cpu()], dim=1)
    # Stable ascending sort of the inverted mask: valid tokens (key 0) sort before padding (key 1), and
    # stability preserves each token's original order within its group.
    perm = torch.argsort((~concat_mask).to(torch.int64), dim=1, stable=True)
    out_mask = torch.gather(concat_mask, 1, perm)
    return perm, out_mask


def truncate_encoder_sequence(
    gather_perm: torch.Tensor, out_mask: torch.Tensor, full_len: int | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Crop the encoder gather to the smallest bucket in ``_ENCODER_LENGTH_BUCKETS`` that covers the
    valid-token count, capped at the full length.

    Args:
        gather_perm, out_mask: the gather over the concatenated encoder streams.
        full_len: length of the concatenation before the MLLM stream was cut to its valid tokens; the
            bucket is chosen against it, so a cut stream yields the same encoder length as an uncut one.
            Defaults to the gather's own length.

    Returns:
        The cropped ``(gather_perm, out_mask)``, extended with masked slots when the bucket is
        longer than the gather.
    """
    total = full_len if full_len is not None else out_mask.shape[1]
    valid = int(out_mask.sum().item())
    bucket_len = min(next((b for b in _ENCODER_LENGTH_BUCKETS if b >= valid), total), total)
    shortfall = bucket_len - out_mask.shape[1]
    if shortfall > 0:
        # Index 0 is arbitrary: the slot is masked, so the assembler zeroes whatever it gathers.
        gather_perm = torch.cat(
            [gather_perm, gather_perm.new_zeros(gather_perm.shape[0], shortfall)], 1
        )
        out_mask = torch.cat([out_mask, out_mask.new_zeros(out_mask.shape[0], shortfall)], 1)
    return gather_perm[:, :bucket_len], out_mask[:, :bucket_len]


def build_mllm_crop_index(mllm_mask: torch.Tensor) -> torch.Tensor | None:
    """Return indices that cut the MLLM stream to its valid tokens, padded with pad tokens to a bucket.

    Exact for every token the DiT reads: the token refiner masks pad tokens out of its attention and
    its pooled projection and is otherwise per-token, and only valid tokens survive the encoder gather.

    Args:
        mllm_mask: validity mask of the MLLM tokens, ``[1, L]``.

    Returns:
        ``[bucket_len]`` int64 indices on CPU -- valid tokens first in their original order, then
        pad tokens -- with ``bucket_len`` the smallest of ``_ENCODER_LENGTH_BUCKETS`` holding every
        valid token; None when that bucket is not shorter than ``L``.
    """
    mask = mllm_mask.bool().cpu()
    assert mask.shape[0] == 1, f"MLLM crop supports batch 1; got {tuple(mask.shape)}"
    mask = mask[0]
    valid = mask.nonzero().flatten()
    pad = (~mask).nonzero().flatten()
    total = mask.numel()
    bucket_len = next(b for b in (*_ENCODER_LENGTH_BUCKETS, total) if b >= valid.numel())
    if bucket_len >= total:
        return None
    return torch.cat([valid, pad[: bucket_len - valid.numel()]])


class NeuronHunyuanVideoPipeline(NeuronCFGParallelMixin, HunyuanVideo15Pipeline):
    """HunyuanVideo-1.5 text-to-video pipeline for Neuron.

    Subclasses the upstream ``HunyuanVideo15Pipeline`` (and ``NeuronCFGParallelMixin``), overriding the
    build, encode, denoise-step, and compile hooks for Neuron while delegating the rest via ``super()``.
    """

    def __init__(self, *, od_config, prefix: str = ""):
        """Build the pipeline: text encoders, VAE, scheduler, transformer, and per-request state.

        Raises:
            NotImplementedError: the checkpoint is image-to-video or sets ``use_meanflow``.
        """
        nn.Module.__init__(self)

        # This pipeline is text-to-video only: it has no image-conditioning stream.
        tf_model_config = od_config.tf_model_config
        if tf_model_config.get("task_type", "t2v") == "i2v":
            raise NotImplementedError(
                "image-to-video checkpoints (task_type: i2v) are not supported"
            )
        # The DiT takes no timestep_r, so a meanflow checkpoint would run but produce wrong output.
        self.use_meanflow = bool(tf_model_config.get("use_meanflow", False))
        if self.use_meanflow:
            raise NotImplementedError("meanflow checkpoints (use_meanflow: true) are not supported")

        self.od_config = od_config
        self.dtype = getattr(od_config, "dtype", None) or torch.bfloat16
        # The component builders and load_weights read checkpoint files by path, so a hub repo id is
        # resolved to its local snapshot once, up front.
        self._model_dir = od_config.model
        if not os.path.isdir(self._model_dir):
            from huggingface_hub import snapshot_download

            # The engine has already downloaded the repo in the parent process; resolve it from the cache.
            self._model_dir = snapshot_download(self._model_dir, local_files_only=True)

        model_config = getattr(od_config, "model_config", None) or {}
        self._resolve_component_devices(model_config)
        self._build_text_encoders(self._model_dir)
        self._build_vae(self._model_dir)
        self._build_scheduler(self._model_dir, getattr(od_config, "flow_shift", None))
        self._build_transformer(od_config, model_config)
        # Upstream defaults guidance_scale to 6.0, which runs a second (CFG) pass on the distilled
        # checkpoint; the checkpoint's guider config holds the value it was trained for.
        self._default_guidance_scale = None
        guider_path = os.path.join(self._model_dir, "guider", "guider_config.json")
        if os.path.isfile(guider_path):
            with open(guider_path) as f:
                guidance_scale = json.load(f).get("guidance_scale")
            if guidance_scale is not None:
                self._default_guidance_scale = float(guidance_scale)
        self._setup_teacache_collection()
        self._init_diffusers_constants()
        self._init_request_state()

    def _resolve_component_devices(self, model_config) -> None:
        """Resolve and store this rank's device (shared by the DiT, text encoders, and VAE) and the TE
        compile switch."""
        # Keep the name ``self.device``: inherited pipeline methods read it.
        self.device = get_local_device()
        # torch.compile the text encoders when set; default (unset) keeps them eager. Unused under Lite,
        # where the encoders always run as compiled embed graphs (see _compile_lite_graphs).
        self._compile_text_encoders = bool(model_config.get("compile_text_encoders"))

    def _build_text_encoders(self, model) -> None:
        """Build the tokenizers and the two text encoders (Qwen2.5-VL and ByT5/T5).

        Encoding itself is the inherited ``HunyuanVideo15Pipeline.encode_prompt``.
        """
        self._build_tokenizers(model)
        self._build_qwen_encoder(model)
        self._build_byt5_encoder(model)

    def _build_tokenizers(self, model) -> None:
        """Load the Qwen and ByT5 tokenizers from the checkpoint's ``tokenizer``/``tokenizer_2``
        subfolders."""
        from transformers import ByT5Tokenizer, Qwen2Tokenizer

        self.tokenizer = Qwen2Tokenizer.from_pretrained(
            model, subfolder="tokenizer", local_files_only=True
        )
        self.tokenizer_2 = ByT5Tokenizer.from_pretrained(
            model, subfolder="tokenizer_2", local_files_only=True
        )

    def _build_qwen_encoder(self, model) -> None:
        """Build the Qwen2.5-VL text encoder on the meta device and its TP-sharded loader, which loads
        this rank's fp16 shard for each encode and offloads it afterwards."""
        from transformers import AutoConfig
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLTextModel

        from vllm_omni_neuron.diffusion.models.hunyuan_video_1_5.text_encoder.qwen_text_encoder_loader import (
            QwenTextEncoderLoader,
        )
        from vllm_omni_neuron.diffusion.models.hunyuan_video_1_5.text_encoder.qwen_tp import (
            check_text_encoder_tp_size,
        )

        world_size = dist.get_world_size() if (dist.is_available() and dist.is_initialized()) else 1
        # TP = world: the Neuron runtime does not support a text-encoder group spanning several chips but
        # not the world (TP 16 or 32 of 64) followed by the CP16 DiT ring; TP 4 and 64 are supported.
        tp_size = world_size
        check_text_encoder_tp_size(tp_size)
        text_config = AutoConfig.from_pretrained(
            model, subfolder="text_encoder", local_files_only=True
        )
        text_config = getattr(text_config, "text_config", text_config)
        with torch.device("meta"):
            self.text_encoder = Qwen2_5_VLTextModel(text_config).eval()
        self._text_encoder_loader = QwenTextEncoderLoader(
            self.text_encoder,
            os.path.join(model, "text_encoder"),
            self.device,
            tp_size=tp_size,
            group=None,  # None = the world group
            dtype=QWEN_TEXT_ENCODER_DTYPE,
        )

    def _build_byt5_encoder(self, model) -> None:
        """Build the ByT5/T5 text encoder at the pipeline dtype on the text-encoder device."""
        from transformers import T5EncoderModel

        self.text_encoder_2 = (
            T5EncoderModel.from_pretrained(
                model,
                subfolder="text_encoder_2",
                torch_dtype=self.dtype,
                local_files_only=True,
            )
            .eval()
            .to(self.device)
        )

    def _build_vae(self, model) -> None:
        """Build the tiled Neuron Hunyuan VAE with the pipeline's decode hooks, and record the latent scale
        factors and channel count the inherited ``prepare_latents`` reads."""
        # Imported here: the VAE module imports this package's compile_utils, so a module-level import
        # would be circular when the VAE is imported first.
        from vllm_omni_neuron.diffusion.distributed.autoencoders.autoencoder_kl_hunyuan_video_1_5 import (
            NeuronAutoencoderKLHunyuan,
        )

        self.vae = (
            NeuronAutoencoderKLHunyuan.from_pretrained(
                model,
                subfolder="vae",
                torch_dtype=torch.bfloat16,
                local_files_only=True,
            )
            .eval()
            .to(self.device)
        )
        self.vae.configure_tiling()
        if dist.is_available() and dist.is_initialized():
            # Bind the tile-parallel executor here; vllm_omni's initialize_model then calls
            # vae.set_parallel_size.
            self.vae.init_distributed()
        # NeuronAutoencoderKLHunyuan.decode calls these to report decode time and dump the latents.
        self.vae._record_seconds_hook = self._record_vae_decode_seconds
        self.vae._dump_hook = self._dump_final_latents
        self.vae_scale_factor_temporal = self.vae.temporal_compression_ratio
        self.vae_scale_factor_spatial = self.vae.spatial_compression_ratio
        self.num_channels_latents = self.vae.config.latent_channels

    def _record_vae_decode_seconds(self, seconds: float) -> None:
        """VAE decode hook: record the decode wall-time in the perf metrics."""
        self._stage_seconds["vae_decode"] = seconds

    def _dump_final_latents(self, latents) -> None:
        """VAE decode hook: dump the final latents for the accuracy harness (env-gated)."""
        self._maybe_dump(latents, "final")

    def _build_scheduler(self, model, flow_shift: float | None = None) -> None:
        """Build the :class:`NeuronFlowMatchEulerDiscreteScheduler` from the checkpoint's ``scheduler``
        subfolder.

        Args:
            model: local checkpoint directory.
            flow_shift: replace the checkpoint's flow shift when given; the checkpoint's value is used
                when None.
        """
        self.scheduler = NeuronFlowMatchEulerDiscreteScheduler.from_pretrained(
            model, subfolder="scheduler", local_files_only=True
        )
        # Under Lite the scheduler reports each new (host) schedule so the DiT's AdaLN bank is
        # prepared before the loop starts.
        self.scheduler.on_schedule = self._on_lite_schedule
        # The public ``shift`` property has no setter; upstream sets the private attribute too.
        if flow_shift is not None:
            self.scheduler._shift = flow_shift

    def _build_transformer(self, od_config, model_config) -> None:
        """Build the Neuron DiT from the engine-parsed ``tf_model_config`` kwargs.

        Applies the ``num_layers`` and ``enable_ring_attention`` overrides from the stage config.
        """
        from vllm_omni.diffusion.utils.tf_utils import get_transformer_config_kwargs

        transformer_kwargs = dict(
            get_transformer_config_kwargs(od_config.tf_model_config, NeuronHunyuanTransformer)
        )
        num_layers = model_config.get("num_layers")
        if num_layers is not None:
            transformer_kwargs["num_layers"] = int(num_layers)
        # Ring attention whenever CP is active; ``false`` selects K/V all-gather. A bool only: bool("false")
        # would silently keep ring.
        ring = model_config.get("enable_ring_attention", True)
        if not isinstance(ring, bool):
            raise TypeError(f"model_config.enable_ring_attention must be a bool, got {ring!r}")
        transformer_kwargs["enable_ring_attention"] = ring
        # Built on meta: load_weights installs every parameter, so real tensors here would be a full host
        # copy per rank that is immediately discarded.
        with torch.device("meta"):
            self.transformer = NeuronHunyuanTransformer(**transformer_kwargs).to(self.dtype)

    def _setup_teacache_collection(self) -> None:
        """Install the TeaCache calibration collector on the DiT when
        ``VLLM_OMNI_NEURON_HY_TEACACHE_COLLECT`` is set."""
        # Installed here, before pipeline.compile.
        out_dir = envs.VLLM_OMNI_NEURON_HY_TEACACHE_COLLECT
        if not out_dir:
            return
        from vllm_omni_neuron.diffusion.models.hunyuan_video_1_5.teacache_collect import (
            install_teacache_collector,
        )

        install_teacache_collector(
            self.transformer, out_dir, tag=envs.VLLM_OMNI_NEURON_HY_TEACACHE_COLLECT_TAG
        )

    def _init_diffusers_constants(self) -> None:
        """Set the constants the inherited ``encode_prompt``/``forward`` read off ``self``.

        Needed because ``__init__`` skips the upstream ``__init__``, which would load the full
        components this pipeline builds sharded.
        """
        # The Qwen prompt template, its crop index and the token budget (see the module constants).
        self.system_message = SYSTEM_MESSAGE
        self.prompt_template_encode_start_idx = PROMPT_TEMPLATE_ENCODE_START_IDX
        self.tokenizer_max_length = TOKENIZER_MAX_LENGTH
        # ByT5 tokenizer max length.
        self.tokenizer_2_max_length = 256
        # The inherited forward sizes its image-conditioning tensor from these (AttributeError if unset).
        # The DiT never reads it (predict_noise drops it), so under Lite it has zero tokens and its
        # eager torch.zeros(..., device=device) does no device work.
        self.vision_num_semantic_tokens = 0 if _lite_on_device(self.device) else 729
        self.vision_states_dim = self.transformer.config.image_embed_dim

    def _init_request_state(self) -> None:
        """Initialise the request state: the encoder-state, RoPE and CFG-scale caches, Lite loop
        counts, and the perf and latent-dump settings."""
        # Per-request cache of the encoder gather, keyed by id(encoder_hidden_states) so CFG's positive
        # and negative branches get separate entries; cleared each request in forward().
        self._encoder_state: dict[int, _EncoderState] = {}
        # RoPE tables keyed by latent geometry; kept across requests (geometry-, not prompt-, dependent).
        self._rotary_cache: dict[tuple, tuple] = {}
        # CFG-scale device tensors by (value, device) (see _cfg_scale_tensor); kept across requests.
        self._cfg_scale_tensors: dict[tuple, torch.Tensor] = {}
        # Lite: per-request counts of the Lite schedules, rerouted model-input cats and compiled Euler
        # steps (checked by forward: the loop must have run on the Lite overrides).
        self._lite_loop_counts = {"schedule": 0, "model_input": 0, "euler_step": 0}
        self._collect_perf = bool(os.environ.get("WORKLOAD_OUTPUT_RW"))
        self._stage_seconds: dict[str, float] = {}
        self._last_perf_metrics: dict | None = None
        # Latent-dump target paths by kind, read from env once so the dump sites do no env lookups.
        self._dump_paths = {
            "init": envs.VLLM_OMNI_NEURON_HY_DUMP_INIT_LATENTS,
            "final": envs.VLLM_OMNI_NEURON_HY_DUMP_FINAL_LATENTS,
        }

    # ------------------------------------------------------------------
    def to(self, *args, **kwargs):
        """Move only the DiT to the given device/dtype and return ``self``.

        Overrides the base ``to``, which would move every component. The VAE and text encoders manage
        their own placement (the Qwen encoder materialises per encode), so only the transformer is moved
        here.
        """
        self.transformer.to(*args, **kwargs)
        return self

    def load_weights(self, weights=None):
        """Load this rank's DiT shard from the checkpoint's ``transformer`` directory.

        Only the DiT is loaded here; ``__init__`` loads the VAE and ByT5 encoder, and the Qwen encoder
        loads per encode.

        Args:
            weights: unused; accepted for signature compatibility with the base method.
        """
        self.transformer.load_weights(os.path.join(self._model_dir, "transformer"))

    # ------------------------------------------------------------------
    def _get_rotary_emb(self, latent_geometry: tuple, device) -> tuple:
        """Return the ``(cos, sin)`` RoPE tables for ``latent_geometry``, cached across requests."""
        cached = self._rotary_cache.get(latent_geometry)
        if cached is None:
            # Built on the host, then moved: under Lite each eager device op would run through the
            # per-op CPU fallback.
            cached = tuple(
                t.to(device) for t in self.transformer.compute_rotary_emb(*latent_geometry)
            )
            self._rotary_cache[latent_geometry] = cached
        return cached

    def _build_encoder_state(self, device, mllm, mllm_mask, byt5_mask) -> _EncoderState:
        """Build one CFG branch's ``_EncoderState`` on ``device``: the MLLM stream cut to its valid
        tokens (see :func:`build_mllm_crop_index`) and the bucketed gather over the ``[byt5, mllm]``
        streams."""
        # The masks arrive on device (under Lite, on the host); move them to host before the gather's
        # eager mask ops.
        mllm_mask_host = mllm_mask.cpu()
        crop = build_mllm_crop_index(mllm_mask_host)
        mllm = mllm.to(device=device, dtype=self.dtype)
        if crop is None:
            # Kept on the state rather than re-moved by predict_noise each step: under Lite the mask is a
            # host tensor, so it is copied to the device once per request.
            mllm_mask_cut = mllm_mask.to(device)
        else:
            mllm_mask_host = mllm_mask_host[:, crop]
            mllm = self._crop_mllm(mllm, crop.to(device))
            mllm_mask_cut = mllm_mask_host.to(device)
        gather_perm, out_mask = build_encoder_gather_index(byt5_mask.cpu(), mllm_mask_host)
        gather_perm, out_mask = truncate_encoder_sequence(
            gather_perm, out_mask, full_len=byt5_mask.shape[1] + mllm_mask.shape[1]
        )
        return _EncoderState(
            gather_perm=gather_perm.to(device),
            out_mask=out_mask.to(device),
            mllm=mllm,
            mllm_mask=mllm_mask_cut,
        )

    def _crop_mllm(self, mllm: torch.Tensor, crop: torch.Tensor) -> torch.Tensor:
        """``mllm.index_select(1, crop)`` (:func:`_crop_mllm_tokens`); a compiled graph under Lite."""
        if not _lite_on_device(mllm):
            return _crop_mllm_tokens(mllm, crop)
        return self._lite_graph("_compiled_mllm_crop")(mllm, crop)

    # ------------------------------------------------------------------
    def prepare_latents(self, *args, generator=None, **kwargs):
        """Draw the initial latents via ``super().prepare_latents`` and dump them if enabled.

        A ``neuron`` generator is replaced by a CPU generator of the same seed.
        """
        if isinstance(generator, torch.Generator) and generator.device.type == "neuron":
            generator = torch.Generator(device="cpu").manual_seed(generator.initial_seed())
        given = kwargs.get("latents")
        if isinstance(given, torch.Tensor) and given.device.type == "cpu" and "dtype" in kwargs:
            # Cast caller-supplied latents on the host: upstream's .to(device, dtype) would otherwise be a
            # dtype-changing host->device copy, which Lite cannot run.
            kwargs["latents"] = given.to(kwargs["dtype"])
        latents = super().prepare_latents(*args, generator=generator, **kwargs)
        self._maybe_dump(latents, "init")
        return latents

    # ------------------------------------------------------------------
    def encode_prompt(self, **kwargs):
        """Encode the prompt with the sharded text encoder (upstream ``encode_prompt``), recording the
        text-encode time when perf collection is on."""
        kwargs["device"] = self.device
        encode_start = time.perf_counter() if self._collect_perf else None
        # Load this rank's encoder shard for the inherited encode_prompt, then offload it.
        with self._text_encoder_loader.device_session():
            # No wait before the offload: a queued launch keeps its input slices until it completes, and
            # an NRT slice holds a reference on its parent storage, so freeing the weights cannot pull
            # memory from under a queued encoder graph.
            embeds = super().encode_prompt(**kwargs)
        if encode_start is not None:
            self._stage_seconds["text_encode"] = time.perf_counter() - encode_start
        return embeds

    def _check_request_geometry(self, request) -> None:
        """Refuse a size or frame count the VAE and DiT cannot take, before any encode or compile.

        Raises:
            ValueError: height or width is not a multiple of the VAE's spatial factor, or ``num_frames``
                is not ``temporal factor * k + 1`` (the DiT's patch size is 1).
        """
        params = request.sampling_params
        # Upstream forward's defaults for an unset value.
        height, width = params.height or 480, params.width or 832
        num_frames = params.num_frames or 121
        spatial, temporal = self.vae_scale_factor_spatial, self.vae_scale_factor_temporal
        if height % spatial or width % spatial:
            raise ValueError(
                f"height and width must be multiples of {spatial}, got {height}x{width} (HxW)"
            )
        if (num_frames - 1) % temporal:
            raise ValueError(f"num_frames must be {temporal} * k + 1, got {num_frames}")

    # ------------------------------------------------------------------
    # Lite runtime path: ``forward`` runs upstream's own ``HunyuanVideo15Pipeline.forward`` loop
    # (written against vllm-omni 0.32.0, diffusers 0.40.0), and this class's overrides make each of
    # its device ops a compiled graph or a host op -- the two prompt-embed methods, prepare_latents,
    # prepare_cond_latents_and_mask, the scheduler, predict_noise(_maybe_with_cfg), combine_cfg_noise,
    # scheduler_step_maybe_with_cfg; forward has it return latents and decodes them (_decode_latents).
    # Off Lite their Lite branches are skipped; _check_lite_loop_ran fails loudly if an upgrade
    # bypasses the schedule, model-input or Euler hook.
    def _lite_graph(self, name: str):
        """Return the compiled glue graph ``name`` (a ``_compiled_*`` attribute).

        Raises:
            NotImplementedError: ``compile()`` never ran (enforce_eager), which Lite cannot serve.
        """
        graph = getattr(self, name, None)
        if graph is None:
            raise NotImplementedError(f"{_LITE_NEEDS_COMPILE}; missing {name}")
        return graph

    def _compile_lite_graphs(self, **compile_kwargs) -> None:
        """Compile the Lite glue and embed graphs (one ``_compiled_*`` attribute each) and the
        scheduler's Euler step, with the runner's compile arguments."""
        from vllm_omni_neuron.diffusion.models.hunyuan_video_1_5.text_encoder.embed_graphs import (
            ByT5EmbedGraph,
            QwenPromptEmbedGraph,
        )

        runner_kwargs = dict(compile_kwargs)
        # Each glue op runs as a graph: its eager form would take Lite's CPU fallback.
        self._compiled_model_input = _compile_hunyuan_graph(
            _lite_model_input, "model_input", compile_kwargs=runner_kwargs
        )
        self.scheduler.compile(**runner_kwargs)
        self._compiled_cfg_combine = _compile_hunyuan_graph(
            _lite_cfg_combine, "cfg_combine", compile_kwargs=runner_kwargs
        )
        self._compiled_cfg_combine_normalized = _compile_hunyuan_graph(
            _lite_cfg_combine_normalized, "cfg_combine_normalized", compile_kwargs=runner_kwargs
        )
        self._compiled_vae_input = _compile_hunyuan_graph(
            _lite_vae_input, "vae_input", compile_kwargs=runner_kwargs
        )
        self._compiled_mllm_crop = _compile_hunyuan_graph(
            _crop_mllm_tokens, "mllm_crop", compile_kwargs=runner_kwargs
        )
        # fullgraph=True: the Qwen encoder's output-capturing hooks are installed when it is built, outside
        # the trace, so the encoders trace as one graph; any graph break fails at trace time instead of silently
        # running ops eagerly (Lite's CPU fallback).
        self._compiled_qwen_prompt = _compile_hunyuan_graph(
            QwenPromptEmbedGraph(
                self.text_encoder,
                self.dtype,
                self.prompt_template_encode_start_idx,
                _QWEN_HIDDEN_LAYERS_TO_SKIP,
            ),
            "qwen_prompt",
            compile_kwargs=runner_kwargs,
        )
        self._compiled_byt5_prompt = _compile_hunyuan_graph(
            ByT5EmbedGraph(self.text_encoder_2, self.dtype),
            "byt5_prompt",
            compile_kwargs=runner_kwargs,
        )

    def _get_mllm_prompt_embeds(
        self, prompt, device, dtype, num_hidden_layers_to_skip: int = _QWEN_HIDDEN_LAYERS_TO_SKIP
    ):
        """Return the Qwen prompt embeds and mask, as upstream; under Lite the embeds come from one
        compiled graph and the mask stays on the host."""
        if not _lite_on_device(device):
            return super()._get_mllm_prompt_embeds(prompt, device, dtype, num_hidden_layers_to_skip)
        if (dtype, num_hidden_layers_to_skip) != (self.dtype, _QWEN_HIDDEN_LAYERS_TO_SKIP):
            raise NotImplementedError(
                "the Lite path compiles the Qwen embed graph for the pipeline dtype and "
                f"{_QWEN_HIDDEN_LAYERS_TO_SKIP} skipped layers"
            )
        crop_start = self.prompt_template_encode_start_idx
        text_inputs = self.tokenizer.apply_chat_template(
            format_text_input(prompt, self.system_message),
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            padding="max_length",
            max_length=self.tokenizer_max_length + crop_start,
            truncation=True,
            return_tensors="pt",
        )
        mask = text_inputs.attention_mask
        embed = self._lite_graph("_compiled_qwen_prompt")
        embeds = embed(text_inputs.input_ids.to(device), mask.to(device))
        # The mask is consumed host-side (build_encoder_gather_index); keep it there.
        return embeds, mask[:, crop_start:]

    def _get_byte5_prompt_embeds(self, prompt, device, dtype):
        """Return the ByT5 glyph embeds and mask, as upstream; under Lite the encoder runs compiled and
        the masks stay on the host."""
        if not _lite_on_device(device):
            return super()._get_byte5_prompt_embeds(prompt, device, dtype)
        if len(prompt) != 1:
            # Upstream loops over a prompt list; the Lite path (one prompt per request) does not.
            raise NotImplementedError("the Lite path encodes one prompt per call")
        if dtype != self.dtype:
            raise NotImplementedError(
                "the Lite path compiles the ByT5 embed graph for the pipeline dtype"
            )
        glyph_text = extract_glyph_texts(prompt[0])
        length = self.tokenizer_2_max_length
        if glyph_text is None:
            # A constant input, like a tokenizer output: build it on the host and copy it over.
            embeds = torch.zeros((1, length, self.text_encoder_2.config.d_model), dtype=dtype)
            return embeds.to(device), torch.zeros((1, length), dtype=torch.int64)
        tokens = self.tokenizer_2(
            glyph_text,
            padding="max_length",
            max_length=length,
            truncation=True,
            add_special_tokens=True,
            return_tensors="pt",
        )
        embeds = self._lite_graph("_compiled_byt5_prompt")(
            tokens.input_ids.to(device), tokens.attention_mask.float().to(device)
        )
        return embeds, tokens.attention_mask

    def combine_cfg_noise(
        self,
        positive_noise_pred,
        negative_noise_pred,
        true_cfg_scale: float,
        cfg_normalize: bool = False,
        kwargs: dict | None = None,
    ):
        """Sequential-CFG combine, as upstream; compiled under Lite (see :func:`_lite_cfg_combine`).
        ``kwargs`` is upstream's extra context for custom combines; this combine does not read it."""
        positive_tuple = positive_noise_pred if isinstance(positive_noise_pred, tuple) else None
        first_positive = positive_tuple[0] if positive_tuple else positive_noise_pred
        if not _lite_on_device(first_positive):
            return super().combine_cfg_noise(
                positive_noise_pred,
                negative_noise_pred,
                true_cfg_scale,
                cfg_normalize,
                **({} if kwargs is None else {"kwargs": kwargs}),
            )
        combine = self._lite_graph(
            "_compiled_cfg_combine_normalized" if cfg_normalize else "_compiled_cfg_combine"
        )
        scale = self._cfg_scale_tensor(true_cfg_scale, first_positive.device)
        if positive_tuple is not None:
            # The mixin passes 1-tuples and expects a lone result unwrapped, as upstream's _unwrap does.
            combined = tuple(
                combine(p, n, scale) for p, n in zip(positive_tuple, negative_noise_pred)
            )
            return combined[0] if len(combined) == 1 else combined
        return combine(positive_noise_pred, negative_noise_pred, scale)

    def _cfg_scale_tensor(self, scale: float, device) -> torch.Tensor:
        """Return ``scale`` as the ``[1]`` fp32 device tensor the combine graphs take, cached per
        (value, device)."""
        cache, key = self._cfg_scale_tensors, (float(scale), str(device))
        if key not in cache:
            cache[key] = torch.tensor([float(scale)], dtype=torch.float32).to(device)
        return cache[key]

    def _on_lite_schedule(self, timesteps: torch.Tensor) -> None:
        """Scheduler callback after a Lite ``set_timesteps``: fill the DiT's AdaLN bank for the schedule."""
        self._lite_loop_counts["schedule"] += 1
        self.transformer.prepare_adaln_bank([float(x) for x in timesteps])

    def prepare_cond_latents_and_mask(self, latents, dtype, device):
        """Return T2V's all-zero condition latents and mask, as upstream; under Lite,
        :class:`_LiteZeroCond` placeholders whose model-input cat runs as a compiled graph."""
        if not _lite_on_device(device):
            return super().prepare_cond_latents_and_mask(latents, dtype, device)
        b, c, t, h, w = latents.shape
        build = self._reroute_model_input
        return (
            _LiteZeroCond.make((b, c, t, h, w), dtype, device, build),
            _LiteZeroCond.make((b, 1, t, h, w), dtype, device, build),
        )

    def _reroute_model_input(self, latents: torch.Tensor) -> torch.Tensor:
        """Run the rerouted model-input cat (the compiled ``_lite_model_input`` graph), counted per
        request."""
        self._lite_loop_counts["model_input"] += 1
        return self._lite_graph("_compiled_model_input")(latents)

    def predict_noise_maybe_with_cfg(
        self,
        do_true_cfg: bool,
        true_cfg_scale: float,
        positive_kwargs: dict,
        negative_kwargs: dict | None,
        cfg_normalize: bool = True,
        output_slice: int | None = None,
        kwargs: dict | None = None,
    ):
        """``NeuronCFGParallelMixin``'s CFG dispatch, recording ``do_true_cfg`` on the DiT for TeaCache (one
        cache state per CFG branch). ``kwargs`` is upstream's extra context for custom combines; this
        pipeline's combine does not read it.

        Raises:
            NotImplementedError: under Lite, ``cfg_normalize`` with cfg-parallel.
        """
        self.transformer.do_true_cfg = do_true_cfg
        if (
            do_true_cfg
            and cfg_normalize
            and _cfg_parallel_size() > 1
            and _lite_on_device(self.device)
        ):
            # The mixin leaves a normalized combine to upstream's eager all-gather, and Lite runs
            # collectives only inside compiled graphs.
            raise NotImplementedError("cfg_normalize is not supported with cfg-parallel on Lite")
        # kwargs is not forwarded: NeuronCFGParallelMixin's override takes no such parameter.
        return super().predict_noise_maybe_with_cfg(
            do_true_cfg=do_true_cfg,
            true_cfg_scale=true_cfg_scale,
            positive_kwargs=positive_kwargs,
            negative_kwargs=negative_kwargs,
            cfg_normalize=cfg_normalize,
            output_slice=output_slice,
        )

    def _get_compiled_gather_combine(self):
        """Return the cfg-parallel gather + combine the mixin calls as ``fn(local_pred, scale)``:
        :func:`_cfg_gather_combine` once ``compile()`` has run."""
        compiled = getattr(self, "_compiled_cfg_gather_combine", None) is not None
        if not compiled and not _lite_on_device(self.device):
            return super()._get_compiled_gather_combine()
        # Hunyuan's graph, not the mixin's: it takes the scale as a device tensor (see
        # _lite_cfg_combine) and carries Hunyuan's compiler flags.
        graph = self._lite_graph("_compiled_cfg_gather_combine")
        return lambda local_pred, scale: graph(
            local_pred, self._cfg_scale_tensor(scale, local_pred.device)
        )

    def scheduler_step_maybe_with_cfg(self, noise_pred, t, latents, do_true_cfg, **kwargs):
        """The inherited scheduler step (the compiled Euler step under Lite, see
        :class:`NeuronFlowMatchEulerDiscreteScheduler`), with one wait per step under Lite."""
        latents = super().scheduler_step_maybe_with_cfg(
            noise_pred, t, latents, do_true_cfg, **kwargs
        )
        if _lite_on_device(latents):
            self._lite_loop_counts["euler_step"] += 1
            # Bounds the launch queue across the step boundary, where the graphs between the last block and
            # the next block's wait (epilogue, CFG combine, Euler, glue, TeaCache signal) exceed Lite's 8 slots
            # under TeaCache with CFG parallel, and Lite raises on a full launch queue.
            await_on_host(latents)
        return latents

    def _decode_latents(self, latents: torch.Tensor) -> torch.Tensor:
        """Upstream's decode tail under Lite: ``latents.to(vae.dtype) / scaling_factor`` as the
        compiled ``_lite_vae_input`` graph (Lite has no eager dtype-changing copy), then ``vae.decode``."""
        z = self._lite_graph("_compiled_vae_input")(
            latents, self.vae.dtype, float(self.vae.config.scaling_factor)
        )
        return self.vae.decode(z, return_dict=False)[0]

    # ------------------------------------------------------------------
    def _maybe_dump(self, latents, kind: str) -> None:
        """Dump ``latents`` to the path configured for ``kind`` (``"init"`` or ``"final"``); no-op when
        that path is unset or ``latents`` is not a tensor."""
        path = self._dump_paths.get(kind)
        if path and isinstance(latents, torch.Tensor):
            self._rank0_save(latents, path)

    @staticmethod
    def _rank0_save(tensor: torch.Tensor, path: str) -> None:
        """Save ``{"latents": tensor}`` (fp32, CPU) to ``path`` from rank 0 (or a single process).

        Other ranks copy the tensor to the host and return without saving.
        """
        # Copied, then widened on the host: Lite has no dtype-changing device copy.
        host = tensor.detach().cpu().float()
        if not _is_rank0():
            return
        try:
            torch.save({"latents": host}, path)
        except Exception:
            # Raising on rank 0 alone would leave every other rank waiting in the next collective.
            # The dump is diagnostic; the accuracy test fails when the final-latents file is missing.
            logger.exception("failed to dump latents to %s", path)
            return
        logger.info("dumped latents -> %s (shape=%s)", path, tuple(tensor.shape))

    def _handle_warmup_request(self, request):
        """Return an empty ``DiffusionOutput`` for the engine's warmup probe, or ``None`` for a real
        request."""
        from vllm_omni.diffusion.data import DiffusionOutput

        if not _is_engine_warmup_request(request):
            return None
        logger.debug("Skipping warmup request on the Neuron Hunyuan pipeline")
        return DiffusionOutput(output=None)

    def forward(self, request, *args, output_type: str | None = "np", **kwargs):
        """Run one request through ``super().forward``.

        Skips the engine's warmup probe, defaults ``guidance_scale`` to the checkpoint's guider
        value, and writes perf metrics when collection is enabled. Under Lite ``super().forward``
        runs with ``output_type="latent"`` and the decode is :meth:`_decode_latents` (unless latents
        were asked for), so that its device ops run as compiled graphs.

        Returns:
            ``super().forward``'s output, or an empty ``DiffusionOutput`` for the warmup probe.
        """
        warmup = self._handle_warmup_request(request)
        if warmup is not None:
            return warmup
        self._check_request_geometry(request)

        # Clear the encoder-state cache so a new request's tensor ids cannot alias a previous request's
        # (see _encoder_state_for). The RoPE cache is geometry-keyed and kept across requests.
        self._encoder_state = {}

        collect_perf = self._collect_perf
        if collect_perf:
            self._stage_seconds = {}

        # A positional guidance_scale (upstream's second argument after the request) wins; setting the
        # keyword as well would raise TypeError.
        if self._default_guidance_scale is not None and len(args) < 2:
            kwargs.setdefault("guidance_scale", self._default_guidance_scale)

        lite = _lite_on_device(self.device)
        if lite:
            self._lite_graph("_compiled_model_input")  # compile() ran (no enforce_eager under Lite)
            self._lite_loop_counts = {"schedule": 0, "model_input": 0, "euler_step": 0}

        t0 = time.perf_counter()
        out = super().forward(
            request, *args, output_type="latent" if lite else output_type, **kwargs
        )
        if lite:
            self._check_lite_loop_ran()
            if output_type != "latent":
                # Inside the timed region; the VAE's decode hook records vae_decode for
                # _build_perf_metrics.
                out.output = self._decode_latents(out.output)

        if collect_perf:
            self._last_perf_metrics = self._build_perf_metrics(request, time.perf_counter() - t0)
            self._write_perf_metrics_file()
        return out

    def _check_lite_loop_ran(self) -> None:
        """Raise unless upstream's loop ran entirely on the Lite overrides: one Lite schedule, and one
        rerouted model-input cat and one compiled Euler step per denoise step.

        A mismatch means an upstream change bypassed a hook, so part of the loop ran as eager device ops
        (Lite's silent CPU fallback) or without the AdaLN bank.
        """
        counts, steps = self._lite_loop_counts, self._num_timesteps
        # Logged before the decode, which callers needing only the latents (the pipeline-accuracy test)
        # do not wait for.
        if _is_rank0():
            logger.info(
                "Lite: upstream HunyuanVideo15Pipeline.forward ran %d steps (%d model-input reroutes, "
                "%d compiled Euler steps)",
                steps,
                counts["model_input"],
                counts["euler_step"],
            )
        if counts["schedule"] != 1 or not (counts["model_input"] == counts["euler_step"] == steps):
            raise RuntimeError(
                f"the Lite denoise did not run on the Lite hooks: {counts['schedule']} Lite schedule(s) "
                f"(expected 1), {counts['model_input']} model-input reroutes and "
                f"{counts['euler_step']} compiled Euler steps for {steps} steps; check upstream's "
                "HunyuanVideo15Pipeline.forward for changes the hooks do not cover"
            )

    # ------------------------------------------------------------------
    def _build_perf_metrics(self, request, e2e_seconds: float) -> dict:
        """Build the per-request perf-metrics dict (serialised by :meth:`_write_perf_metrics_file`).

        ``denoise_seconds`` is e2e minus text-encode and vae-decode (``None`` without a text-encode
        time); vae-decode is 0.0 when its hook did not fire.

        Args:
            request: the request, read for ``num_frames`` and ``num_inference_steps``.
            e2e_seconds: end-to-end forward time for the request.

        Returns:
            The metrics dict.
        """
        params = request.sampling_params
        num_frames = getattr(params, "num_frames", None)
        num_steps = getattr(params, "num_inference_steps", None)

        text_encode = self._stage_seconds.get("text_encode")
        vae_decode = self._stage_seconds.get("vae_decode", 0.0)
        # The residual is meaningful only because NeuronAutoencoderKLHunyuan.decode syncs on the
        # latent before starting its timer; otherwise the queued denoise steps count as decode.
        denoise = (e2e_seconds - text_encode - vae_decode) if text_encode is not None else None

        metrics = {
            "text_encode_seconds": text_encode,
            "denoise_seconds": denoise,
            "vae_decode_seconds": vae_decode,
            "e2e_forward_seconds": e2e_seconds,
            "frames_per_second": (num_frames / e2e_seconds)
            if (num_frames and e2e_seconds > 0)
            else 0.0,
            "num_frames": num_frames or 0,
            "num_steps": num_steps or 0,
        }
        return metrics

    # ------------------------------------------------------------------
    def _write_perf_metrics_file(self) -> None:
        """Write the last request's perf metrics to
        ``$WORKLOAD_OUTPUT_RW/metrics/pipeline_perf_metrics.json`` (falling back to ``/tmp``).

        No-op when no metrics were built or on a non-zero rank. I/O errors are logged and swallowed.
        """
        if not self._last_perf_metrics or not _is_rank0():
            return
        base_dir = os.environ.get("WORKLOAD_OUTPUT_RW", "/tmp")
        metrics_dir = os.path.join(base_dir, "metrics")
        try:
            os.makedirs(metrics_dir, exist_ok=True)
            with open(os.path.join(metrics_dir, "pipeline_perf_metrics.json"), "w") as f:
                json.dump(self._last_perf_metrics, f, indent=2)
        except Exception as e:  # a metrics failure must never fail a render
            logger.warning("Failed to write perf metrics: %s", e)

    def predict_noise(self, **kwargs):
        """Run one denoise step: adapt the inputs to the Neuron DiT, then ``super().predict_noise``.

        Returns the predicted noise in the pipeline dtype.
        """
        latents = kwargs["hidden_states"]
        device = latents.device
        _, _, latent_t, latent_h, latent_w = latents.shape

        encoder_hidden_states_2 = kwargs["encoder_hidden_states_2"]
        state = self._encoder_state_for(kwargs)

        rotary_emb = self._get_rotary_emb((latent_t, latent_h, latent_w), device)
        noise_pred = super().predict_noise(
            # None off Lite, where the DiT embeds the timestep itself (the AdaLN bank is Lite-only).
            timestep_key=self._timestep_key(),
            hidden_states=latents.to(self.dtype),
            timestep=kwargs["timestep"].to(device),
            encoder_hidden_states=state.mllm,
            encoder_attention_mask=state.mllm_mask,
            encoder_hidden_states_2=encoder_hidden_states_2.to(device=device, dtype=self.dtype),
            encoder_perm=state.gather_perm,
            encoder_out_mask=state.out_mask,
            rotary_emb=rotary_emb,
            return_dict=False,
        )
        return noise_pred

    def _encoder_state_for(self, kwargs: dict) -> _EncoderState:
        """Return the cached encoder state of the CFG branch with these ``predict_noise`` kwargs."""
        # Keyed by tensor id so each CFG branch gets its own entry; building syncs device to host,
        # so it is done once per request (forward() clears the cache).
        key = id(kwargs["encoder_hidden_states"])
        state = self._encoder_state.get(key)
        if state is None:
            state = self._build_encoder_state(
                kwargs["hidden_states"].device,
                kwargs["encoder_hidden_states"],
                kwargs["encoder_attention_mask"],
                kwargs["encoder_attention_mask_2"],
            )
            self._encoder_state[key] = state
        return state

    def _timestep_key(self) -> float | None:
        """Return the DiT's AdaLN-bank key: the host fp32 ``_current_timestep`` under Lite, else None."""
        # The fp32 value is what the bank was filled with (the bf16 timestep would miss it).
        t = self._current_timestep
        if _lite_on_device(self.device) and isinstance(t, torch.Tensor) and t.device.type == "cpu":
            return float(t)
        return None

    def compile_transformer(self, module, **kwargs):
        """Compile the DiT via ``module.apply_compiler`` (per block). ``kwargs``, the runner's
        compile arguments, are unused: the DiT graphs carry their own options."""
        module.apply_compiler()

    def compile_text_encoder(self) -> None:
        """Off Lite, compile the text encoders (``fullgraph=False``) when ``compile_text_encoders``
        is set on Neuron. A no-op under Lite, where ``_compile_lite_graphs`` wraps them in the embed
        graphs instead."""
        if is_lite_runtime():
            logger.info(
                "compile_text_encoder: under Lite, compile() builds the Qwen/ByT5 embed graphs instead"
            )
            return
        if not (self._compile_text_encoders and self.device.type == "neuron"):
            logger.info(
                "compile_text_encoder: text encoders run eager (compile_text_encoders off or not on Neuron)"
            )
            return
        # Graphs hunyuan_text_encoder / hunyuan_text_encoder_2, with compile_graph's default flags.
        self.text_encoder = _compile_hunyuan_graph(
            self.text_encoder, "text_encoder", fullgraph=False
        )
        self.text_encoder_2 = _compile_hunyuan_graph(
            self.text_encoder_2, "text_encoder_2", fullgraph=False
        )
        logger.info(
            "compile_text_encoder: COMPILED text_encoder(qwen) + text_encoder_2(byt5) "
            "(compile_text_encoders, fullgraph=False)"
        )

    def compile(self, *args, **kwargs):
        """Compile the DiT, the text encoders (off Lite, opt-in), the cfg-parallel gather + combine
        and, under Lite, every glue and encode graph with the runner's ``kwargs``; return ``self``.
        Under Lite the VAE compiles its decoder on first decode."""
        self.compile_transformer(self.transformer, **kwargs)
        self.compile_text_encoder()
        self._compiled_cfg_gather_combine = _compile_hunyuan_graph(
            _cfg_gather_combine, "cfg_gather_combine", compile_kwargs=kwargs
        )
        if is_lite_runtime():
            self._compile_lite_graphs(**kwargs)
        return self
