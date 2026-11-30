# SPDX-License-Identifier: Apache-2.0
"""Generate a HunyuanVideo-1.5 text-to-video clip on Neuron through the vLLM-Omni engine.

Examples::

    # quick check: one DiT block, short clip (not a valid render)
    python examples/hunyuan/run.py --num-layers 1 --frames 5 --steps 15

    # 720p CFG on the CFG-parallel stage config
    python examples/hunyuan/run.py --variant 720p_t2v --height 720 --width 1280 \
        --stage-config hunyuan_stage_tp4cp8cfg2_121f.yaml

    # latency: one untimed warm-up generation, then the mean of 3 timed ones
    python examples/hunyuan/run.py --profile --repeat 3
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
from PIL import Image

# torch, diffusers and vllm_omni are imported inside main(), after _set_runtime_env writes the env profile,
# so the engine workers they spawn inherit it. Importing env_profiles loads vllm_omni_neuron (and torch)
# first; the backend selection those imports read is baked into the image.


# ----------------------------------------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------------------------------------


_DEFAULT_STAGE_CONFIG = "hunyuan_stage_tp4cp16_121f.yaml"


def _positive_int(value: str) -> int:
    """Parse ``value`` as an int; raise ``argparse.ArgumentTypeError`` if it is < 1."""
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {n}")
    return n


class _HelpFormatter(argparse.ArgumentDefaultsHelpFormatter):
    """Show defaults, except ``None``: such a flag is optional or resolved later, and its help says what
    unset means."""

    def _get_help_string(self, action):
        return action.help if action.default is None else super()._get_help_string(action)


def parse_args(argv=None):
    """Parse command-line arguments and return the ``argparse.Namespace``."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=_HelpFormatter)
    parser.add_argument(
        "--stage-config",
        default=_DEFAULT_STAGE_CONFIG,
        help="stage YAML: a path, or a bare name resolved next to this script",
    )
    parser.add_argument(
        "--variant",
        default=None,
        help="checkpoint variant: 480p_t2v_distilled (default), 480p_t2v or 720p_t2v",
    )
    parser.add_argument(
        "--model-path",
        default=None,
        help="local checkpoint dir or cached HF repo id; overrides --variant",
    )
    parser.add_argument(
        "--num-layers",
        type=_positive_int,
        default=None,
        help="build the DiT with this many blocks (default: all) for profiling; output is NOT a valid "
        "render",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="after the first generation (which includes compilation and loading), time --repeat more "
        "generations and report their latency",
    )
    parser.add_argument(
        "--repeat",
        type=_positive_int,
        default=1,
        help="number of timed generations per prompt under --profile",
    )
    # None marks an unset flag; _resolve_run_params fills it from the stage YAML or _DEFAULTS. >= 1
    # because upstream reads 0 as unset and would silently substitute its own default.
    yaml_default_hint = "from the stage YAML, else"
    parser.add_argument(
        "--frames",
        "--num-frames",
        dest="frames",
        type=_positive_int,
        default=None,
        help=f"frames to generate ({yaml_default_hint} 121)",
    )
    parser.add_argument(
        "--height", type=_positive_int, default=None, help=f"({yaml_default_hint} 480)"
    )
    parser.add_argument(
        "--width", type=_positive_int, default=None, help=f"({yaml_default_hint} 848)"
    )
    parser.add_argument(
        "--steps",
        "--num-inference-steps",
        dest="steps",
        type=_positive_int,
        default=None,
        help=f"denoising steps ({yaml_default_hint} 50)",
    )
    parser.add_argument(
        "--fps",
        type=_positive_int,
        default=None,
        help=f"fps of the output mp4 ({yaml_default_hint} 24)",
    )
    parser.add_argument(
        "--negative-prompt",
        default=None,
        help="negative prompt for classifier-free guidance; ignored by the CFG-distilled variants "
        '(unset: upstream encodes "")',
    )
    parser.add_argument(
        "--guidance-scale",
        type=float,
        default=None,
        help="CFG scale; when unset the pipeline uses the checkpoint's (1.0 distilled, 6.0 CFG)",
    )
    parser.add_argument("--seed", type=int, default=42, help="RNG seed")
    parser.add_argument(
        "--prompt",
        # append, not nargs="+": one occurrence takes exactly one token, so an unquoted prompt fails
        # as an unrecognized argument instead of silently becoming several prompts. The default is
        # None because argparse appends onto a list default rather than replacing it.
        action="append",
        default=None,
        help="text prompt; repeat the flag to generate each prompt in turn within ONE engine. Each "
        "result is written alongside --output / --save-frames with a _pNN suffix (unsuffixed for a "
        "single prompt). Defaults to one built-in prompt.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="mp4 output path (from the stage YAML, else hunyuan_omni.mp4)",
    )
    parser.add_argument(
        "--platform-target",
        choices=["trn2", "trn3"],
        default=None,
        help="override Neuron platform detection (default: auto-detect); needed when the runtime "
        "cannot detect the target, since the trn2 CFG-parallel mesh depends on it",
    )
    parser.add_argument(
        "--save-frames",
        help="also torch.save frames to this path as (T, C, H, W) float in [0,1] for reference comparison",
    )
    args = parser.parse_args(argv)
    if args.repeat > 1 and not args.profile:
        parser.error("--repeat needs --profile")
    return args


# ----------------------------------------------------------------------------------------------------
# Parameter resolution
# ----------------------------------------------------------------------------------------------------


_DEFAULT_PROMPT = "A fluffy black tiger walking across a sunny garden path"

# Lowest-priority tier for geometry, steps, fps and output, below the CLI and the stage YAML.
_DEFAULTS = {
    "height": 480,
    "width": 848,
    "frames": 121,
    "steps": 50,
    "fps": 24,
    "output": "hunyuan_omni.mp4",
}

# CLI name -> the name the same quantity carries in a stage YAML's default_sampling_params.
_YAML_ALIASES = {"frames": "num_frames", "steps": "num_inference_steps"}


def _read_stage_yaml(path: str) -> dict:
    """Load the stage YAML at ``path`` and return it as a dict, or ``{}`` if it cannot be read."""
    try:
        import yaml

        with open(path) as fh:
            return yaml.safe_load(fh) or {}
    except Exception as exc:  # noqa: BLE001
        print(f"note: could not read {path} for defaults ({exc})", flush=True)
        return {}


def _stage_entry(stage_cfg: dict) -> dict:
    """Return the first entry of a loaded stage config's ``stages`` list, or ``{}``."""
    entries = stage_cfg.get("stages")
    if isinstance(entries, list) and entries:
        return entries[0] or {}
    return {}


def _stage_model_config(stage_cfg: dict) -> dict:
    """Return a copy of the first stage's ``engine_args.model_config``, or ``{}`` if absent."""
    engine_args = _stage_entry(stage_cfg).get("engine_args") or {}
    return dict(engine_args.get("model_config") or {})


def _resolve_run_params(args, stage_cfg: dict) -> None:
    """Fill unset geometry, steps, fps and output path on ``args`` in place.

    Order per key, highest first: an explicit CLI flag, the stage YAML's
    ``default_sampling_params``, then ``_DEFAULTS``. Prints each resolved value and its source.
    """
    yaml_defaults = _stage_entry(stage_cfg).get("default_sampling_params") or {}
    provenance = {}
    for name, default in _DEFAULTS.items():
        if getattr(args, name, None) is not None:
            provenance[name] = "cli"
            continue
        yaml_name = _YAML_ALIASES.get(name, name)
        if yaml_name in yaml_defaults:
            setattr(args, name, yaml_defaults[yaml_name])
            provenance[name] = "yaml"
        else:
            setattr(args, name, default)
            provenance[name] = "default"
    print(
        "resolved: " + " ".join(f"{n}={getattr(args, n)}({provenance[n]})" for n in _DEFAULTS),
        flush=True,
    )


# ----------------------------------------------------------------------------------------------------
# Output handling
# ----------------------------------------------------------------------------------------------------


def _video_frames(payload) -> list:
    """Return the engine's frames as a list of ``PIL.Image``.

    Raises:
        RuntimeError: the payload is not a list of ``PIL.Image``, the only form the pipeline returns.
    """
    for frame in payload:
        if not isinstance(frame, Image.Image):
            raise RuntimeError(
                f"expected a list of PIL images from the engine, got {type(frame).__name__}"
            )
    return list(payload)


# ----------------------------------------------------------------------------------------------------
# Runtime environment and engine setup
# ----------------------------------------------------------------------------------------------------


def _set_runtime_env(platform_target: str | None = None) -> None:
    """Apply the HunyuanVideo-1.5 env profile; it must precede the engine's worker spawn."""
    from vllm_omni_neuron import env_profiles

    if platform_target is not None:  # an explicit flag wins over an exported value
        os.environ["NEURON_PLATFORM_TARGET_OVERRIDE"] = platform_target
    # Every stage config runs on 64 cores, one rank each.
    env_profiles.apply(env_profiles.HUNYUAN15_T2V, env_profiles.thread_limits(64))


def _resolve_to_local_dir(model: str) -> str:
    """Return a local directory for ``model``, which may be a path or an HF repo id.

    A repo id is looked up in the local HF cache only; nothing is downloaded.

    Raises:
        RuntimeError: the repo id is not in the local HF cache.
    """
    if os.path.isdir(model):
        return model
    from huggingface_hub import snapshot_download

    try:
        return snapshot_download(model, local_files_only=True)
    except Exception as exc:
        raise RuntimeError(
            f"checkpoint {model!r} is not in the local HF cache, and nothing is downloaded here. "
            f"Download it first (for example `hf download {model}`), or pass --model-path "
            f"pointing at a local checkpoint directory."
        ) from exc


# ----------------------------------------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------------------------------------


def main(argv=None) -> None:
    args = parse_args(argv)
    _set_runtime_env(args.platform_target)

    import vllm_omni_neuron.bootstrap  # noqa: F401  isort: skip  must precede vllm imports
    import torch
    from vllm_omni.entrypoints.omni import Omni
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    # Accept a bare config name (resolved next to this script) as well as a path.
    if not os.path.exists(args.stage_config):
        args.stage_config = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), os.path.basename(args.stage_config)
        )
    print(f"stage config: {args.stage_config}", flush=True)

    stage_cfg = _read_stage_yaml(args.stage_config)
    _resolve_run_params(args, stage_cfg)

    # Checkpoint: --model-path wins; otherwise map --variant to a diffusers repo id.
    if args.model_path:
        model = args.model_path
    else:
        from vllm_omni_neuron.diffusion.models.hunyuan_video_1_5.checkpoints import (
            repo_id_for_variant,
        )

        model = repo_id_for_variant(variant=args.variant)
    model = _resolve_to_local_dir(model)
    print(f"checkpoint: {model}", flush=True)
    if (
        args.variant is not None
        and args.model_path is None
        and not args.variant.endswith("_distilled")
        and os.path.basename(args.stage_config) == _DEFAULT_STAGE_CONFIG
    ):
        print(
            f"warning: {args.variant} uses classifier-free guidance but {_DEFAULT_STAGE_CONFIG} has no "
            "CFG parallelism, so both guidance branches run one after the other on every step. "
            "Pass --stage-config hunyuan_stage_tp4cp8cfg2_121f.yaml"
            + (
                ", and --height 720 --width 1280 for 720p."
                if args.variant.startswith("720p") and args.height != 720
                else "."
            ),
            flush=True,
        )

    # A model_config kwarg replaces the stage YAML's, so an override starts from a copy of the YAML's,
    # keeping any switches it sets (e.g. enable_ring_attention).
    overrides = {}
    if args.num_layers is not None:
        overrides["model_config"] = {
            **_stage_model_config(stage_cfg),
            "num_layers": args.num_layers,
        }
    omni = Omni(
        model=model,
        deploy_config=args.stage_config,
        stage_init_timeout=7200,
        init_timeout=7200,
        **overrides,
    )

    # Left unset, guidance_scale comes from the checkpoint's guider config in the pipeline.
    guidance = {} if args.guidance_scale is None else {"guidance_scale": args.guidance_scale}
    params = OmniDiffusionSamplingParams(
        height=args.height,
        width=args.width,
        num_frames=args.frames,
        num_inference_steps=args.steps,
        seed=args.seed,
        **guidance,
    )

    from diffusers.utils import export_to_video

    prompts = args.prompt or [_DEFAULT_PROMPT]

    def _output_path_for_prompt(path: str, index: int) -> str:
        """Return ``a/b_pNN.mp4`` for prompt ``index``, or ``path`` unchanged for a single prompt."""
        if len(prompts) == 1:
            return path
        root, ext = os.path.splitext(path)
        return f"{root}_p{index:02d}{ext}"

    def _write_result(result, index: int) -> None:
        """Write one engine result as mp4, plus its frame tensor when ``--save-frames`` is set.

        Under ``--profile`` every pass writes the same paths, so only the last pass's files remain.
        """
        frames = result[0].images
        if not frames:
            raise RuntimeError("engine returned no frames")
        video = _video_frames(frames)
        print(f"engine returned {len(video)} frames", flush=True)

        if args.save_frames:
            # Raw frames, so a reference comparison does not measure H.264 error.
            # compute_ssim_per_frame wants (N,C,H,W) in [0,1]; PIL frames stack as (T,H,W,C) uint8.
            frames_tensor = torch.as_tensor(np.stack(video)).permute(0, 3, 1, 2).float() / 255.0
            path = _output_path_for_prompt(args.save_frames, index)
            torch.save({"frames": frames_tensor, "source": "vllm-omni-neuron engine"}, path)
            print(
                f"FRAMES_SAVED {path} shape={tuple(frames_tensor.shape)} "
                f"range=[{float(frames_tensor.min()):.3f},{float(frames_tensor.max()):.3f}]",
                flush=True,
            )

        out = _output_path_for_prompt(args.output, index)
        export_to_video(video, out, fps=args.fps)
        print(
            f"VIDEO_OK saved {out} frames={len(video)} bytes={os.path.getsize(out)}",
            flush=True,
        )

    def _generate(prompt: str):
        request: dict = {"prompt": prompt}
        # Only when given: upstream encodes [""] itself for CFG models, and the CFG-distilled
        # variants have no second pass to apply it to.
        if args.negative_prompt is not None:
            request["negative_prompt"] = args.negative_prompt
        return omni.generate(request, params)

    # The first pass compiles and loads, so it is never timed. Each result is written as it finishes,
    # so a multi-prompt run keeps every result.
    for prompt_idx, prompt in enumerate(prompts, start=1):
        _write_result(_generate(prompt), prompt_idx)
    if not args.profile:
        return

    config = (
        f"{args.frames}f_{args.height}x{args.width} stage={os.path.basename(args.stage_config)}"
    )
    for prompt_idx, prompt in enumerate(prompts, start=1):
        times = []
        for run_idx in range(args.repeat):
            t0 = time.perf_counter()
            result = _generate(prompt)
            times.append(time.perf_counter() - t0)
            print(
                f"LATENCY_RUN n={run_idx + 1}/{args.repeat} p={prompt_idx}/{len(prompts)} "
                f"total={times[-1]:.1f}s",
                flush=True,
            )
            _write_result(result, prompt_idx)
        mean = sum(times) / len(times)
        print(
            f"LATENCY p={prompt_idx}/{len(prompts)} runs={len(times)} mean={mean:.1f}s "
            f"min={min(times):.1f}s max={max(times):.1f}s per_step={mean / args.steps:.2f}s "
            f"steps={args.steps} config={config}",
            flush=True,
        )


if __name__ == "__main__":
    main()
