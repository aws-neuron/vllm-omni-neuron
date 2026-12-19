# SPDX-License-Identifier: Apache-2.0
"""Accuracy test: Omni-Reason-1 served through vLLM-Omni on Neuron vs the authors' reference implementation.

Serves the release's two examples through the ``Omni`` entrypoint with this folder's stage configs and
compares each decoded video with the answer the authors' own Trainium runner produces for the same
inputs, seed and settings (``model/Dockerfile.neuron`` + ``model/neuron.sh`` in
https://github.com/hokindeng/omni-reason; see the README for how to record it). The check is PSNR on
the decoded frames; repeated requests must be bit-identical.

Inputs (environment):
  OMNI_REASON_MODEL_PATH      the release (``hf download Omni-Reason/Omni-Reason-1 --revision ad7ecff...``)
  OMNI_REASON_REFERENCE_DIR   ``<name>.mp4`` answers of the reference runner (colorization_25, robot_49,
                              robot_97); cases without one are skipped
  OMNI_REASON_STAGE_CONFIG    optional: one stage config name in ``configs/`` (default: all that fit)

    python -m pytest contrib/models/omni_reason/test/integration/test_model.py -v -s
"""

import json
import os
import subprocess
import time

import numpy as np
import pytest
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIGS_DIR = os.path.join(HERE, "..", "..", "configs")
PSNR_THRESHOLD_DB = 33.0      # measured 35.7-37.7 dB vs the reference runner; bf16 kernel rounding only

# name, example, frames (all at 256 x 448, 50 steps, CFG 1.5, seed 42 -- the release's settings)
CASES = [("colorization_25", "colorization", 25), ("robot_49", "robot", 49), ("robot_97", "robot", 97)]


def _model_path():
    path = os.environ.get("OMNI_REASON_MODEL_PATH")
    if not path or not os.path.isfile(os.path.join(path, "model_index.json")):
        pytest.skip("set OMNI_REASON_MODEL_PATH to the Omni-Reason-1 release")
    return path


def _frames(path):
    out = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(out, np.uint8).reshape(-1, 256, 448, 3).astype(np.float32)


def _psnr(a, b):
    n = min(len(a), len(b))
    mse = float(((a[:n] - b[:n]) ** 2).mean())
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def _write_mp4(video, path):
    import av

    v = (np.clip(video[0], 0, 1) * 255).astype(np.uint8)            # (F, H, W, 3)
    with av.open(path, "w") as c:
        st = c.add_stream("libx264", rate=24)
        st.height, st.width, st.pix_fmt = v.shape[1], v.shape[2], "yuv420p"
        for fr in v:
            for pk in st.encode(av.VideoFrame.from_ndarray(fr, format="rgb24")):
                c.mux(pk)
        for pk in st.encode():
            c.mux(pk)


def _request(model_path, example, frames):
    from PIL import Image
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    from omni_reason.assets import resource

    ex = resource("examples.json")[example]
    root = os.path.join(model_path, "examples", "colorization-bbb" if example == "colorization" else "robot")
    mm = {"video": [os.path.join(root, "input.mp4")]}
    if example == "colorization":
        mm["image"] = [Image.open(os.path.join(root, "reference.png")).convert("RGB")]
    params = OmniDiffusionSamplingParams(height=256, width=448, num_frames=frames, num_inference_steps=50,
                                         guidance_scale=1.5, guidance_scale_provided=True, seed=42)
    return {"prompt": ex["prompt"], "multi_modal_data": mm}, params


def _configs():
    only = os.environ.get("OMNI_REASON_STAGE_CONFIG")
    names = [only] if only else ["omni_reason_stage_tp4.yaml", "omni_reason_stage_tp4cfg2.yaml"]
    return [pytest.param(n, id=n.removesuffix(".yaml")) for n in names]


@pytest.mark.neuron
@pytest.mark.parametrize("stage_config", _configs())
def test_omni_reason_matches_reference(stage_config, tmp_path):
    from vllm_omni.entrypoints.omni import Omni

    model_path = _model_path()
    ref_dir = os.environ.get("OMNI_REASON_REFERENCE_DIR", "")
    cfg_path = os.path.join(CONFIGS_DIR, stage_config)
    with open(cfg_path) as f:
        stage = yaml.safe_load(f)["stages"][0]
    par = stage["engine_args"]["parallel_config"]
    cores = par["tensor_parallel_size"] * par.get("cfg_parallel_size", 1)
    import glob
    if len(glob.glob("/dev/neuron[0-9]*")) * 4 < cores:
        pytest.skip(f"{stage_config} needs {cores} NeuronCores")
    omni = Omni(model=model_path, deploy_config=cfg_path, stage_init_timeout=7200, init_timeout=7200)
    results = {}
    try:
        for name, example, frames in CASES:
            ref = os.path.join(ref_dir, f"{name}.mp4")
            if not os.path.isfile(ref):
                continue
            inputs, params = _request(model_path, example, frames)
            videos, times = [], []
            for _ in range(2):
                t0 = time.perf_counter()
                out = omni.generate(inputs, params)
                times.append(time.perf_counter() - t0)
                videos.append(np.asarray(out[0].images[0]))
            assert videos[0].shape[1] == frames, videos[0].shape
            assert np.array_equal(videos[0], videos[1]), "repeated requests differ"
            path = str(tmp_path / f"{name}.mp4")
            _write_mp4(videos[0], path)
            psnr = _psnr(_frames(path), _frames(ref))
            results[name] = {"psnr_db": round(psnr, 2), "seconds": [round(t, 2) for t in times]}
            print(f"[OmniReason] {stage_config} {name}: PSNR {psnr:.2f} dB vs reference, "
                  f"requests {times[0]:.1f} s (first) / {times[1]:.1f} s", flush=True)
            assert psnr >= PSNR_THRESHOLD_DB, (name, psnr)
    finally:
        omni.close() if hasattr(omni, "close") else None
    if not results:
        pytest.skip("no reference videos in OMNI_REASON_REFERENCE_DIR")
    print("[OmniReason] results", json.dumps(results), flush=True)
