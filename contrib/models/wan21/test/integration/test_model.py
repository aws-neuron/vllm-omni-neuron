# SPDX-License-Identifier: Apache-2.0
"""Accuracy test: Wan2.1 T2V and I2V served through vLLM-Omni on Neuron.

Generates a video through the Omni entrypoint with this folder's stage configs and
checks it: every case rejects a degenerate (blank or constant) video, and the 81-frame
cases compare per-frame SSIM against a cached golden video (the plugin's shared
golden-video check, threshold 0.85). The first run for a case records its golden.

Run from the repository root, with this package installed::

    pytest contrib/models/wan21/test/integration/test_model.py -v -s -k "tiny"
    pytest contrib/models/wan21/test/integration/test_model.py -v -s -k "480p and i2v"

``WAN21_T2V_MODEL_PATH`` / ``WAN21_I2V_MODEL_PATH`` point at local checkpoints; without
them the test downloads the checkpoints from the model bucket.
"""

import os
import time

import pytest
import yaml

from test.neuron.conftest import assert_neuron_cores, init_omni
from vllm_omni_neuron import env_profiles
from vllm_omni_neuron.lite_compat import get_platform_target

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIGS_DIR = os.path.join(HERE, "..", "..", "configs")
I2V_INPUT_IMAGE = os.path.join(HERE, *([".."] * 5), "examples", "wan22", "i2v_input.JPG")

# (Hugging Face id, model-bucket subpath, local-path override env var) per task.
MODELS = {
    "t2v": (
        "Wan-AI/Wan2.1-T2V-14B-Diffusers",
        "wan-2.1/Wan2.1-T2V-14B-Diffusers",
        "WAN21_T2V_MODEL_PATH",
    ),
    "i2v": (
        "Wan-AI/Wan2.1-I2V-14B-480P-Diffusers",
        "wan-2.1/Wan2.1-I2V-14B-480P-Diffusers",
        "WAN21_I2V_MODEL_PATH",
    ),
}
PROMPTS = {
    "t2v": "A fluffy orange cat walking gracefully across a sunny garden path, high quality, detailed",
    "i2v": "Summer beach vacation style, a white cat wearing sunglasses sits on a surfboard.",
}
NEGATIVE_PROMPT = "orange, cat, animal"
SEED = 42
GUIDANCE_SCALE = 5.0
SSIM_THRESHOLD = 0.85
# The first generate compiles; the second pays the first-execution runtime cost.
NUM_WARMUPS = 2


def _resolve_model_path(task: str) -> str:
    from pathlib import Path

    from test.utils.fsx_utils.model_path import resolve_model_dir
    from test.utils.s3_utils.download import download_model

    model_id, s3_subpath, env_var = MODELS[task]
    if os.environ.get(env_var):
        return os.environ[env_var]
    path, _ = resolve_model_dir(model_id)
    if os.path.isdir(path):
        return path
    cache_root = Path(os.environ.get("NEURON_TEST_WEIGHTS_DIR", "/tmp"))
    local = cache_root / "wan21_weights" / model_id.replace("/", "_")
    download_model(s3_subpath, local)
    return str(local)


def _parallel_dims(stage_cfg_path: str) -> tuple[int, int, int]:
    with open(stage_cfg_path) as f:
        parallel = yaml.safe_load(f)["stages"][0]["engine_args"]["parallel_config"]
    return (
        parallel["tensor_parallel_size"],
        parallel.get("ring_degree", 1),
        parallel.get("cfg_parallel_size", 1),
    )


CASES = [
    # task, height, width, num_frames, num_steps, stage config.
    pytest.param("t2v", 128, 208, 5, 3, "wan21_t2v_stage_tp4cp8cfg2.yaml", id="tiny_t2v"),
    # 96x96 as in the plugin's Wan2.2 I2V tiny case: at 128x208 the last tile of the
    # tiled VAE image encode is narrower than the blend width.
    pytest.param("i2v", 96, 96, 5, 3, "wan21_i2v_stage_tp4cp8cfg2.yaml", id="tiny_i2v"),
    pytest.param("t2v", 480, 832, 81, 40, "wan21_t2v_stage_tp4cp8cfg2.yaml", id="480p_81frame_t2v"),
    pytest.param("i2v", 480, 832, 81, 40, "wan21_i2v_stage_tp4cp8cfg2.yaml", id="480p_81frame_i2v"),
]


@pytest.mark.neuron
@pytest.mark.parametrize("task,height,width,num_frames,num_steps,stage_config", CASES)
def test_wan21(task, height, width, num_frames, num_steps, stage_config):
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    from test.utils.accuracy.video_golden import (
        assert_matches_golden,
        assert_not_degenerate,
        save_video_artifact,
        video_to_frames,
    )

    stage_config_path = os.path.join(CONFIGS_DIR, stage_config)
    tp, cp, cfg_parallel_size = _parallel_dims(stage_config_path)
    assert_neuron_cores(tp * cp * cfg_parallel_size)
    env_profiles.apply(
        env_profiles.WAN22_I2V if task == "i2v" else env_profiles.WAN22_T2V,
        env_profiles.thread_limits(tp),
    )

    inputs = {"prompt": PROMPTS[task], "negative_prompt": NEGATIVE_PROMPT}
    if task == "i2v":
        import PIL.Image

        inputs["multi_modal_data"] = {"image": PIL.Image.open(I2V_INPUT_IMAGE).convert("RGB")}
    params = OmniDiffusionSamplingParams(
        height=height,
        width=width,
        num_frames=num_frames,
        num_inference_steps=num_steps,
        guidance_scale=GUIDANCE_SCALE,
        seed=SEED,
    )

    with init_omni(
        model=_resolve_model_path(task),
        deploy_config=stage_config_path,
        stage_init_timeout=1200,
        init_timeout=1200,
    ) as omni:
        for _ in range(NUM_WARMUPS):
            omni.generate(inputs, params)
        t_start = time.perf_counter()
        result = omni.generate(inputs, params)
        print(
            f"[Perf] Wan2.1 {task} {height}x{width}x{num_frames}, {num_steps} steps: "
            f"{time.perf_counter() - t_start:.2f}s"
        )

    frames = video_to_frames(result[0].images[0])
    assert frames.shape[0] == num_frames, f"expected {num_frames} frames, got {frames.shape}"
    label = f"wan21_{task}_{height}x{width}x{num_frames}_{num_steps}step_tp{tp}cp{cp}cfgp{cfg_parallel_size}"
    save_video_artifact(frames, label)
    assert_not_degenerate(frames, label=label)
    if num_frames > 5:
        key = {
            "model": MODELS[task][0],
            "test": "contrib_wan21",
            "task": task,
            "height": height,
            "width": width,
            "num_frames": num_frames,
            "num_steps": num_steps,
            "guidance_scale": GUIDANCE_SCALE,
            "negative_prompt": NEGATIVE_PROMPT,
            "seed": SEED,
            "platform": get_platform_target(),
            # Sharding changes the pixels, so each tp/cp/cfgp layout gets its own golden.
            "tensor_parallel_size": tp,
            "context_parallel_size": cp,
            "cfg_parallel_size": cfg_parallel_size,
        }
        assert_matches_golden(frames, key=key, threshold=SSIM_THRESHOLD, label=label)
