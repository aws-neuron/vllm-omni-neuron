# SPDX-License-Identifier: Apache-2.0
"""LTX-2 audio-video diffusion on Neuron via the Omni entrypoint.

Usage:
    python examples/ltx2/run.py --model-path MODEL_DIR --gemma-root GEMMA_DIR        # full config
    python examples/ltx2/run.py --model-path MODEL_DIR --gemma-root GEMMA_DIR --dev  # small config

MODEL_DIR is the LTX-2 model directory (see --model-path). GEMMA_DIR is the directory of
the Gemma-3-12B text encoder and its tokenizer. The checkpoint does not hold them, and the
pipeline stops without them. LTX2_GEMMA_ROOT can give the directory instead. LTX2_SEED
sets another seed (default 171198).

LTX-2 writes both video and audio. Its parallel mesh is TP x SP x guidance. The stage
YAML sets these as tensor_parallel_size, ulysses_degree, and cfg_parallel_size.

The script needs the Neuron DLC or a Trainium instance with the plugin installed (see
docs/getting-started/setup-guide.md).
"""

import argparse
import os
import time
from dataclasses import fields, replace

import numpy as np
import torch

# vLLM-Omni stops a request after 600 s. The first request includes the DiT compile, which
# takes longer. Use the same budget as the engine init timeout.
os.environ.setdefault("VLLM_OMNI_DLO_DP_WAVE_TIMEOUT", "7200")
os.environ.setdefault("VLLM_OMNI_ASYNC_OUTPUT_TIMEOUT", "7200")

import vllm_omni_neuron.bootstrap  # noqa: F401  isort: skip  must precede vllm imports
from vllm_omni.entrypoints.omni import Omni  # noqa: E402
from vllm_omni.inputs.data import OmniDiffusionSamplingParams  # noqa: E402

from vllm_omni_neuron import env_profiles, envs  # noqa: E402
from vllm_omni_neuron.diffusion.models.ltx2.ltx2_precision import (  # noqa: E402
    ring_fp8,
    set_pipeline_kind,
)

# torch_neuronx wraps F.gelu, and Dynamo cannot trace the wrapper in fullgraph mode.
# Use the aten op.
torch.nn.functional.gelu = torch.ops.aten.gelu.default

parser = argparse.ArgumentParser(description="LTX-2 audio-video on Neuron")
parser.add_argument("--dev", action="store_true", help="Dev mode: fewer frames, lower resolution")
parser.add_argument(
    "--num-layers", type=int, default=None, help="Override DiT layer count (profiling)"
)
parser.add_argument(
    "--height",
    type=int,
    default=None,
    help="Output height (default 512, or 128 with --dev). Use a multiple of 32, "
    "or of 64 for the two-stage pipeline.",
)
parser.add_argument(
    "--width",
    type=int,
    default=None,
    help="Output width (default 768, or 192 with --dev). Use a multiple of 32, "
    "or of 64 for the two-stage pipeline.",
)
parser.add_argument(
    "--num-frames",
    type=int,
    default=None,
    help="Frame count (default 121, or 17 with --dev). Use k * 8 + 1.",
)
parser.add_argument("--num-steps", type=int, default=None, help="Override denoise steps")
parser.add_argument(
    "--guidance-scale",
    type=float,
    default=None,
    help="CFG scale (the reference one-stage video uses 3.0)",
)
parser.add_argument(
    "--model-path",
    type=str,
    required=True,
    help="The LTX-2 model directory. It holds the .safetensors checkpoint and a "
    'model_index.json with {"_class_name": "LTX2Pipeline"}. The two-stage pipeline also '
    "needs the refine checkpoint and the spatial upsampler in it.",
)
parser.add_argument("--output", type=str, default="ltx2_output.mp4", help="Output video file path")
parser.add_argument(
    "--audio-output", type=str, default="ltx2_output.wav", help="Output audio file path"
)
parser.add_argument(
    # Used only when the result has no sample rate. The plugin post-process sets the rate:
    # 48000, after the band-width extension of the audio decoder.
    "--audio-sampling-rate",
    type=int,
    default=48000,
    help="Fallback wav sample rate",
)
parser.add_argument(
    "--gemma-root",
    type=str,
    default=None,
    help="The directory of the Gemma-3-12B text encoder and its tokenizer "
    "(env: LTX2_GEMMA_ROOT). The checkpoint file does not hold them.",
)
parser.add_argument(
    "--platform-target",
    choices=("trn2", "trn3"),
    default=None,
    help="trn2 or trn3. Unset: the runtime detects the host. A trn2 NEFF gives NaN on trn3.",
)
parser.add_argument(
    "--stage-config",
    type=str,
    default=None,
    help="Stage YAML (default: ltx2_stage.yaml next to this script)",
)
parser.add_argument("--repeat", type=int, default=1, help="Run the request this many times")
parser.add_argument(
    "--text-encoder",
    choices=("neuron", "host"),
    default=None,
    help="Gemma text encoder: 'neuron' (all ranks) or 'host' (rank 0). Default: 'neuron' on a "
    "Neuron device, else 'host'",
)
parser.add_argument(
    "--video-decoder",
    choices=("neuron", "host"),
    default=None,
    help="Video VAE decode: 'neuron' (tiles on the decode ranks) or 'host' (ltx_core on "
    "rank 0). Default: 'neuron' on a Neuron device, else 'host'",
)
parser.add_argument(
    "--video-decode-tile",
    type=int,
    default=None,
    help="Neuron video decode: the tile size in latent pixels. With this flag, the tile "
    "keeps its size, and the ranks decode the tiles in rounds. Default: 8, and the decode "
    "makes the tile larger until the tiles fit on the ranks",
)
parser.add_argument(
    "--audio-decoder",
    choices=("neuron", "host"),
    default=None,
    help="Audio VAE decode, vocoder and band-width extension: 'neuron' (the last rank) or "
    "'host' (ltx_core on rank 0). Default: 'neuron' on a Neuron device, else 'host'",
)
parser.add_argument(
    "--image",
    type=str,
    default=None,
    help="Image-to-video: the path of the first-frame image (default: text-to-video)",
)
parser.add_argument(
    "--image-conditioner",
    choices=("neuron", "host"),
    default=None,
    help="Image VAE encode: 'neuron' (windows on all ranks) or 'host' (rank 0). Default: 'neuron' "
    "on a Neuron device, else 'host'",
)
parser.add_argument(
    "--prompt",
    type=str,
    default="A golden retriever running through a sunlit meadow",
    help="Text prompt",
)
args = parser.parse_args()

# Set the Neuron env from the plugin profile, which must agree with NEURON_CC_FLAGS.
# This runs again in each spawned worker. Do not set NEURON_RT_VISIBLE_CORES here:
# init_device() sets it per rank. A preset value makes each worker claim the same cores.
_tp = 4
env_profiles.apply(
    replace(env_profiles.LTX2, NEURON_PLATFORM_TARGET_OVERRIDE=args.platform_target),
    env_profiles.thread_limits(_tp),
)


def _stage_entry(stage_cfg: str) -> dict:
    """Return the first ``stage_args`` entry of the stage file."""
    import yaml

    with open(stage_cfg) as f:
        return yaml.safe_load(f)["stage_args"][0]


def _flat_stage_kwargs(stage_cfg: str) -> dict:
    """Return the engine arguments of the stage file as flat keywords.

    The generic diffusion path of vLLM-Omni reads no deploy file. It takes flat keywords
    such as ``tensor_parallel_size`` and ``ulysses_degree``. vLLM-Omni 0.30 also takes
    ``devices``. vLLM-Omni 0.29 ignores ``devices`` and uses the devices 0 to N - 1, where
    N is the world size.
    """
    stage = _stage_entry(stage_cfg)
    engine = dict(stage.get("engine_args") or {})
    flat = {k: v for k, v in engine.items() if k not in ("parallel_config", "model_stage")}
    flat.update(engine.get("parallel_config") or {})
    # Keep the fields that the diffusion and parallel configs define. vLLM-Omni 0.30 rejects
    # other fields. vLLM-Omni 0.29 ignores them.
    from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig

    known = {f.name for f in fields(OmniDiffusionConfig)}
    known |= set(getattr(DiffusionParallelConfig, "__dataclass_fields__", {}))
    dropped = sorted(k for k in flat if k not in known)
    if dropped:
        print(
            f"[run.py] vLLM-Omni does not take these stage keys. The script drops them: {dropped}"
        )
    flat = {k: v for k, v in flat.items() if k in known}
    devices = (stage.get("runtime") or {}).get("devices")
    if devices:
        # "0-63" -> "0,1,...,63", the form the generic path builds itself.
        parts = []
        for part in str(devices).split(","):
            lo, _, hi = part.partition("-")
            parts.extend(str(i) for i in range(int(lo), int(hi or lo) + 1))
        flat["devices"] = ",".join(parts)
    return flat


def _stage_parallel(stage_cfg: str, key: str) -> int:
    """Return one parallel size of the stage file (1 when the file does not set it)."""
    engine = _stage_entry(stage_cfg).get("engine_args") or {}
    return int((engine.get("parallel_config") or {}).get(key) or engine.get(key) or 1)


def _stage_model_class(stage_cfg: str) -> str:
    """Return the model class name of the stage file (empty when the file does not set it)."""
    engine = _stage_entry(stage_cfg).get("engine_args") or {}
    return str(engine.get("model_class_name") or "")


def main():
    stage_cfg = args.stage_config or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "ltx2_stage.yaml"
    )
    two_stage = "TwoStage" in _stage_model_class(stage_cfg)
    # The "auto" DiT precision depends on the pipeline kind. The workers set it from
    # their pipeline. Set it here too, for the ring chunk size below.
    set_pipeline_kind("two_stage" if two_stage else "one_stage")

    model_config = {}
    if args.num_layers is not None:
        model_config["num_layers"] = args.num_layers
    # The Gemma directory is not part of the single-file checkpoint. The pipeline
    # fails without it.
    gemma_root = args.gemma_root or os.environ.get("LTX2_GEMMA_ROOT")
    if gemma_root:
        model_config["gemma_root"] = gemma_root
    if args.video_decoder is not None:
        model_config["video_decoder"] = args.video_decoder
    if args.video_decode_tile is not None:
        model_config["video_decode_tile"] = args.video_decode_tile
    if args.audio_decoder is not None:
        model_config["audio_decoder"] = args.audio_decoder
    if args.image_conditioner is not None:
        model_config["image_conditioner"] = args.image_conditioner
    if args.text_encoder is not None:
        model_config["text_encoder_device"] = "neuron" if args.text_encoder == "neuron" else "cpu"

    # The video VAE compresses 8x in time and 32x in space. Only k * 8 + 1 frames
    # survive the round trip. Upstream rounds other counts down with no warning.
    _TEMPORAL_RATIO = 8

    if args.dev:
        # height/width must be divisible by 32. 17 == 2*8 + 1.
        height, width, num_frames, num_steps = 128, 192, 17, 10
    else:
        height, width, num_frames, num_steps = 512, 768, 121, 30  # 121 == 15*8 + 1

    height = args.height or height
    width = args.width or width
    num_frames = args.num_frames or num_frames
    num_steps = args.num_steps or num_steps

    for name, value in (("height", height), ("width", width)):
        if value % 32:
            parser.error(
                f"--{name} {value} is not divisible by 32. The VAE compresses 32x in space. "
                "Use a multiple of 32."
            )
    if (num_frames - 1) % _TEMPORAL_RATIO:
        effective = ((num_frames - 1) // _TEMPORAL_RATIO) * _TEMPORAL_RATIO + 1
        print(
            f"[warn] --num-frames {num_frames} is not k*{_TEMPORAL_RATIO}+1. The VAE gives "
            f"{effective} frames. Use {effective} or {effective + _TEMPORAL_RATIO}."
        )

    # attention_ltx2 takes a video query shard of 128 to 8192 tokens on each SP rank. Another
    # shard size runs the module path of attn1, which needs the module weights. Thus keep the
    # weights for such a shape. The --dev shape has 18 tokens on each SP rank.
    sp_size = _stage_parallel(stage_cfg, "ulysses_degree")
    latent_frames = (num_frames - 1) // _TEMPORAL_RATIO + 1
    sizes = [(height, width)] + ([(height // 2, width // 2)] if two_stage else [])
    shards = [-(-latent_frames * (h // 32) * (w // 32) // sp_size) for h, w in sizes]
    if any(not 128 <= shard <= 8192 for shard in shards):
        env_profiles.apply(
            env_profiles.EnvWrites(setdefault={"VLLM_OMNI_NEURON_LTX2_RELEASE_FUSED_WEIGHTS": "0"})
        )
        release = int(bool(envs.VLLM_OMNI_NEURON_LTX2_RELEASE_FUSED_WEIGHTS))
        print(
            f"[run.py] The video query shard ({shards} tokens on each SP rank) is outside the "
            "range of attention_ltx2 (128 to 8192). "
            f"VLLM_OMNI_NEURON_LTX2_RELEASE_FUSED_WEIGHTS={release}."
        )

    # Size the collective chunk for one SP-ring hop. Set it before Omni() starts the workers.
    env_profiles.apply(
        env_profiles.ring_cc_chunk_size(
            num_frames,
            height,
            width,
            sp_size=sp_size,
            tp_size=_stage_parallel(stage_cfg, "tensor_parallel_size"),
            elem_bytes=1 if ring_fp8() else 2,
        )
    )
    if "NEURON_RT_CC_CHUNK_SIZE" in os.environ:
        print(f"[run.py] NEURON_RT_CC_CHUNK_SIZE={os.environ['NEURON_RT_CC_CHUNK_SIZE']}")

    # vLLM-Omni rejects `stage_configs_path`. Its generic diffusion path takes the engine
    # arguments as flat keywords, so give it the stage file as flat keywords
    # (_flat_stage_kwargs).
    config_kwargs = _flat_stage_kwargs(stage_cfg)
    # Merge a model_config of the stage file with the model_config of this script.
    model_config = {**(config_kwargs.pop("model_config", None) or {}), **model_config}
    omni = Omni(
        model=args.model_path,
        **config_kwargs,
        stage_init_timeout=7200,
        init_timeout=7200,
        model_config=model_config,
    )

    _pkw = {}
    if args.guidance_scale is not None:
        # guidance_scale_provided must be True or the pipeline keeps its own default.
        _pkw["guidance_scale"] = args.guidance_scale
        _pkw["guidance_scale_provided"] = True
    params = OmniDiffusionSamplingParams(
        height=height,
        width=width,
        num_frames=num_frames,
        num_inference_steps=num_steps,
        frame_rate=24.0,
        # The default seed is 171198. Set LTX2_SEED to use another seed, for example to
        # measure the spread between samples.
        seed=int(os.environ.get("LTX2_SEED", "171198")),
        **_pkw,
    )

    request = {"prompt": args.prompt}
    if args.image:
        # Upstream opens a path string as an RGB image (LTXI2VConditioningMixin).
        request["multi_modal_data"] = {"image": os.path.abspath(args.image)}
    print(
        f"Generating: {num_frames} frames, {width}x{height}, {num_steps} steps"
        + (f", first frame from {args.image}" if args.image else "")
    )
    # --repeat N runs the same request N times, to measure a warm request. The output is
    # the last one.
    for attempt in range(max(args.repeat, 1)):
        start = time.perf_counter()
        result = omni.generate(request, params)
        print(f"Request {attempt + 1}: {time.perf_counter() - start:.2f} s end to end")

    # --- Audio (LTX-2-specific) -----------------------------------------------------
    # The engine puts the audio in multimodal_output ("audio", "audio_sample_rate").
    # Read it first, so the mp4 can carry it.
    request_output = result[0]
    audio, audio_rate = None, None
    try:
        mm = getattr(request_output, "multimodal_output", None) or {}
        audio = mm.get("audio")
        audio_rate = mm.get("audio_sample_rate") or getattr(audio, "sampling_rate", None)
        audio = getattr(audio, "waveform", audio)
    except AttributeError:
        pass
    audio_rate = audio_rate or args.audio_sampling_rate

    # --- Video ------------------------------------------------------------------------
    frames = request_output.images
    for out_idx, output in enumerate(frames):
        path = args.output if out_idx == 0 else f"{args.output}_{out_idx}.mp4"
        video_tensor = _to_thwc_unit_range(output)
        write_mp4(
            path,
            video_tensor,
            fps=24,
            waveform=audio if out_idx == 0 else None,
            sampling_rate=audio_rate,
        )
        print(
            f"Saved {video_tensor.shape[0]} frames to {path}"
            + (" with audio" if audio is not None and out_idx == 0 else "")
        )

    if audio is not None:
        write_wav(args.audio_output, audio, audio_rate)
    else:
        print("[warn] The result has no audio track (multimodal_output has no 'audio').")


def _to_thwc_unit_range(output) -> torch.Tensor:
    """Return the decoded video as a float ``(T, H, W, C)`` tensor in [0, 1].

    The input can be a torch tensor, a numpy array, or PIL frames.
    """
    if isinstance(output, np.ndarray):
        video = torch.from_numpy(output)
    elif isinstance(output, torch.Tensor):
        video = output.detach().cpu()
    else:  # PIL frames or a list of them
        video = torch.from_numpy(np.stack([np.asarray(f) for f in output])).float() / 255.0
    if video.dim() == 5 and video.shape[1] in (3, 4):
        video = video[0].permute(1, 2, 3, 0)  # (B,C,T,H,W) -> (T,H,W,C)
    elif video.dim() == 5 and video.shape[-1] in (3, 4):
        video = video[0]  # already (B,T,H,W,C), as output_type="np" gives
    elif video.dim() == 4 and video.shape[0] in (3, 4):
        video = video.permute(1, 2, 3, 0)  # (C,T,H,W) -> (T,H,W,C)
    if video.dtype == torch.uint8:
        # vLLM-Omni returns uint8 frames in [0, 255]. Without this scale, the clamp below sets
        # every pixel to 1 and the video is white.
        return video.float() / 255.0
    video = video.float()
    # A raw VAE tensor is in [-1, 1], but an "np" output is already in [0, 1].
    # Decide from the data, because a second rescale washes out the video.
    if float(video.min()) < -0.01:
        return video.clamp(-1, 1) * 0.5 + 0.5
    return video.clamp(0, 1)


def write_mp4(path: str, video: torch.Tensor, fps: int, waveform=None, sampling_rate=None):
    """Write the video, and the audio if given, with the video encoder of ltx_pipelines.

    The encoder is ``ltx_pipelines.utils.media_io.encode_video`` (PyAV libx264), so the
    output is comparable with the output of ltx_pipelines. When ltx_pipelines is not
    installed, the function writes the video with diffusers. That encoder gives lower
    quality, and the mp4 then has no audio track.
    """
    frames_u8 = (video * 255.0).round().clamp(0, 255).to(torch.uint8).contiguous()
    try:
        from ltx_core.types import Audio
        from ltx_pipelines.utils.media_io import encode_video
    except ImportError:
        from diffusers.utils import export_to_video

        export_to_video(list(video.numpy()), path, fps=fps)
        return
    audio = None
    if waveform is not None:
        wave = torch.as_tensor(
            waveform.detach().cpu() if hasattr(waveform, "detach") else np.asarray(waveform)
        ).float()
        if wave.dim() == 3 and wave.shape[0] == 1:
            wave = wave[0]  # [1, C, S] -> [C, S]
        if wave.dim() == 2 and wave.shape[0] == 1:
            wave = wave.repeat(2, 1)  # mono -> stereo, which the muxer requires
        audio = Audio(waveform=wave, sampling_rate=int(sampling_rate))
    encode_video(frames_u8, int(fps), audio, path, 1)


def write_wav(path: str, waveform, sampling_rate: int) -> None:
    """Write a 16-bit PCM wav with the stdlib, so the script needs no audio dependency.

    Accepts ``[samples]``, ``[channels, samples]``, or ``[samples, channels]``.
    A square shape is read as channels-first, as the decoder returns.
    """
    import wave

    data = (
        waveform.detach().cpu().float().numpy()
        if hasattr(waveform, "detach")
        else np.asarray(waveform)
    )
    # The vocoder returns [batch, channels, samples]. Drop a batch axis of 1.
    if data.ndim == 3 and data.shape[0] == 1:
        data = data[0]
    data = np.atleast_2d(data)
    if data.shape[0] > data.shape[1]:  # [samples, channels] -> [channels, samples]
        data = data.T
    channels, frames = data.shape

    # Clip to [-1, 1]. Normalizing would rescale the full track for one loud peak.
    clipped = np.clip(data, -1.0, 1.0)
    if np.any(np.abs(data) > 1.0):
        print(
            f"[warn] The audio peak {np.abs(data).max():.3f} is outside [-1, 1]. The wav clips it."
        )
    pcm = (clipped * 32767.0).astype("<i2")

    with wave.open(path, "wb") as f:
        f.setnchannels(channels)
        f.setsampwidth(2)
        f.setframerate(int(sampling_rate))
        f.writeframes(pcm.T.tobytes())  # interleave channels
    print(f"Saved {frames} samples x {channels}ch @ {sampling_rate} Hz to {path}")


if __name__ == "__main__":
    main()
