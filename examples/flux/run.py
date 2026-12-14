# SPDX-License-Identifier: Apache-2.0
"""FLUX.1-dev text-to-image on Neuron via the Omni entrypoint.

Usage:
    python examples/flux/run.py                                  # 1024x1024, 28 steps
    python examples/flux/run.py --height 2048 --width 2048 --num-images-per-prompt 2
"""

import argparse
import os
from pathlib import Path

import vllm_omni_neuron.bootstrap  # noqa: F401  isort: skip  must precede vllm imports
from vllm_omni.entrypoints.omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

from vllm_omni_neuron import env_profiles

parser = argparse.ArgumentParser(description="FLUX.1-dev text-to-image on Neuron")
parser.add_argument("--model-path", type=str, default="black-forest-labs/FLUX.1-dev")
parser.add_argument(
    "--stage-config",
    type=str,
    default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "flux_stage.yaml"),
)
parser.add_argument(
    "--prompt",
    type=str,
    default="A red fox sitting on a mossy log in a misty forest at sunrise, photorealistic, "
    "detailed fur",
)
parser.add_argument("--height", type=int, default=1024)
parser.add_argument("--width", type=int, default=1024)
parser.add_argument("--num-inference-steps", type=int, default=28)
parser.add_argument("--guidance-scale", type=float, default=3.5)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument(
    "--num-images-per-prompt",
    type=int,
    default=1,
    help="images to generate for the prompt; image i uses the (i+1)-th noise draw of the "
    "generator seeded with --seed, so the images differ",
)
parser.add_argument("--output", type=str, default="flux_output.png")
args = parser.parse_args()

env_profiles.apply(env_profiles.FLUX1_DEV, env_profiles.thread_limits(8))


def main():
    """Generate the requested images and save them as PNGs."""
    omni = Omni(
        model=args.model_path,
        deploy_config=args.stage_config,
        stage_init_timeout=3600,
        init_timeout=3600,
    )
    params = OmniDiffusionSamplingParams(
        height=args.height,
        width=args.width,
        num_inference_steps=args.num_inference_steps,
        guidance_scale=args.guidance_scale,
        seed=args.seed,
        num_outputs_per_prompt=args.num_images_per_prompt,
    )
    try:
        images = omni.generate({"prompt": args.prompt}, params)[0].images
        output = Path(args.output)
        for i, image in enumerate(images):
            path = output if len(images) == 1 else output.with_stem(f"{output.stem}_{i}")
            image.save(path)
            print(f"Saved {image.size[0]}x{image.size[1]} image to {path}")
    finally:
        omni.shutdown()


if __name__ == "__main__":
    main()
