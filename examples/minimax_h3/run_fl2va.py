# SPDX-License-Identifier: Apache-2.0
"""MiniMax-H3 keyframe-to-audio-video (fl2va) on Neuron via the Omni entrypoint.

Mirrors ``run.py`` (t2va), with the keyframes passed through ``multi_modal_data``: a first one
(``image``) and, optionally, a last one (``last_image``). The defaults are the end-to-end test's
fl2va request: ``fl2va_input.png`` and ``fl2va_prompt.txt`` next to this script, at seed 0.

The checkpoint is guidance-distilled, so there is no guidance scale or negative prompt.

Usage:
    python examples/minimax_h3/run_fl2va.py                     # 768x1344, 124 frames, 50 steps
    python examples/minimax_h3/run_fl2va.py --image first.png --prompt "..."
    python examples/minimax_h3/run_fl2va.py --last-image last.png
    python examples/minimax_h3/run_fl2va.py --num-frames 22 --num-inference-steps 6
"""

import argparse
import os
from pathlib import Path

import torch

import vllm_omni_neuron.bootstrap  # noqa: F401  isort: skip  must precede vllm imports
from diffusers.utils import encode_video
from PIL import Image
from vllm_omni.entrypoints.omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

from vllm_omni_neuron import env_profiles

EXAMPLE_DIR = os.path.dirname(os.path.abspath(__file__))

parser = argparse.ArgumentParser(description="MiniMax-H3 keyframe-to-audio-video on Neuron")
parser.add_argument("--model-path", type=str, default="MiniMaxAI/MiniMax-H3")
parser.add_argument(
    "--stage-config",
    type=str,
    default=os.path.join(EXAMPLE_DIR, "minimax_h3_stage.yaml"),
)
parser.add_argument(
    "--image",
    type=str,
    default=os.path.join(EXAMPLE_DIR, "fl2va_input.png"),
    help="first keyframe",
)
parser.add_argument("--last-image", type=str, default=None, help="optional last keyframe")
parser.add_argument(
    "--prompt",
    type=str,
    default=Path(EXAMPLE_DIR, "fl2va_prompt.txt").read_text().strip(),
)
parser.add_argument("--height", type=int, default=768)
parser.add_argument("--width", type=int, default=1344)
parser.add_argument(
    "--num-frames",
    type=int,
    default=124,
    help="at 24 fps; rounded up to the next 17 * n + 5 the video VAE decodes",
)
parser.add_argument("--num-inference-steps", type=int, default=50)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--output", type=str, default="minimax_h3_fl2va_output.mp4")
args = parser.parse_args()

env_profiles.apply(env_profiles.WAN22_T2V, env_profiles.thread_limits(8))


def main():
    """Generate the video and its soundtrack from the keyframes and save them as an MP4."""
    # Before the engine starts, so a bad keyframe path fails fast.
    multi_modal_data = {"image": Image.open(args.image).convert("RGB")}
    if args.last_image:
        multi_modal_data["last_image"] = Image.open(args.last_image).convert("RGB")
    omni = Omni(
        model=args.model_path,
        deploy_config=args.stage_config,
        stage_init_timeout=3600,
        init_timeout=3600,
    )
    params = OmniDiffusionSamplingParams(
        height=args.height,
        width=args.width,
        num_frames=args.num_frames,
        num_inference_steps=args.num_inference_steps,
        seed=args.seed,
    )
    try:
        result = omni.generate(
            {"prompt": args.prompt, "multi_modal_data": multi_modal_data}, params
        )[0]
        # (1, T, H, W, C) uint8.
        video = result.images[0]
        # uint8 (T, H, W, C) frames: as PIL images, encode_video writes them unchanged.
        encode_video(
            [Image.fromarray(frame) for frame in video[0]],
            fps=24,
            output_path=args.output,
            audio=torch.from_numpy(result.multimodal_output["audio"][0]),
            audio_sample_rate=result.multimodal_output["audio_sample_rate"],
        )
        print(
            f"Saved {video.shape[1]} frames of {video.shape[3]}x{video.shape[2]} to {args.output}"
        )
    finally:
        omni.shutdown()


if __name__ == "__main__":
    main()
