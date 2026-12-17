# SPDX-License-Identifier: Apache-2.0
"""MiniMax-H3 text-to-audio-video on Neuron via the Omni entrypoint.

The checkpoint is guidance-distilled, so there is no guidance scale or negative prompt.

Usage:
    python examples/minimax_h3/run.py                      # 768x1344, 124 frames, 50 steps
    python examples/minimax_h3/run.py --num-frames 22 --num-inference-steps 6
    python examples/minimax_h3/run.py \
        --stage-config examples/minimax_h3/minimax_h3_stage_single_device.yaml  # one trn2 device
"""

import argparse
import os
import time

import torch
import yaml

import vllm_omni_neuron.bootstrap  # noqa: F401  isort: skip  must precede vllm imports
from diffusers.utils import encode_video
from PIL import Image
from vllm_omni.entrypoints.omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

from vllm_omni_neuron import env_profiles

parser = argparse.ArgumentParser(description="MiniMax-H3 text-to-audio-video on Neuron")
parser.add_argument("--model-path", type=str, default="MiniMaxAI/MiniMax-H3")
parser.add_argument(
    "--stage-config",
    type=str,
    default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "minimax_h3_stage.yaml"),
)
parser.add_argument(
    "--prompt",
    type=str,
    default="A sun conure parrot springs off a pale perch, opens its orange and green wings and "
    "flies toward a glass office tower, sunlight flashing off the windows",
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
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--output", type=str, default="minimax_h3_output.mp4")
parser.add_argument(
    "--repeat", type=int, default=1, help="generate the video this many times in one process"
)
args = parser.parse_args()

with open(args.stage_config) as handle:
    _stage = yaml.safe_load(handle)["stages"][0]
env_profiles.apply(
    env_profiles.WAN22_T2V,
    env_profiles.thread_limits(_stage["engine_args"]["parallel_config"]["tensor_parallel_size"]),
)


def main():
    """Generate the video and its soundtrack and save them as an MP4."""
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
        for request in range(args.repeat):
            start = time.perf_counter()
            result = omni.generate({"prompt": args.prompt}, params)[0]
            # (1, T, H, W, C) uint8.
            video = result.images[0]
            print(f"request {request + 1}/{args.repeat}: {time.perf_counter() - start:.2f} s")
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
