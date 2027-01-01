# SPDX-License-Identifier: Apache-2.0
"""CPU check of examples/flux/benchmark_magcache.py, with its subprocesses, on a fake engine."""

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "examples" / "flux" / "benchmark_magcache.py"

# Stands in for vllm_omni.entrypoints.omni: a caching engine is faster and slightly off.
FAKE_ENGINE = """
import json, os, pathlib, time
from PIL import Image

class Omni:
    def __init__(self, model, deploy_config, cache_backend, cache_config=None, **timeouts):
        assert cache_backend == ("mag_cache" if cache_config else "none")
        self.threshold = (cache_config or {}).get("mag_threshold")
        if os.environ.get("FAKE_HANG"):
            print("hanging", flush=True)
            time.sleep(600)
        if self.threshold == 0.5 and os.environ.get("FAKE_FAILURE"):
            raise RuntimeError("engine failure")

    def generate(self, request, params):
        reused = 0 if self.threshold is None else 19
        metrics = {
            "denoise_seconds": 1.0 if reused else 3.0,
            "vae_decode_seconds": 0.5,
            "num_full_steps": params.num_inference_steps - reused,
            "num_reuse_steps": reused,
            "device_hbm_used_bytes": 2**30,
        }
        path = pathlib.Path(os.environ["WORKLOAD_OUTPUT_RW"], "metrics")
        path.mkdir(exist_ok=True)
        (path / "pipeline_perf_metrics.json").write_text(json.dumps(metrics))
        shade = 100 + params.seed + round(20 * (self.threshold or 0))
        image = Image.new("RGB", (params.width, params.height), (shade, 90, 90))
        return [type("Output", (), {"images": [image]})]

    def shutdown(self):
        pass
"""
MODULES = {
    # Without the optional metrics: LPIPS would download its network.
    "torchmetrics/__init__.py": "raise ImportError('not in this test')",
    "vllm_omni/__init__.py": "",
    "vllm_omni/entrypoints/__init__.py": "",
    "vllm_omni/entrypoints/omni.py": FAKE_ENGINE,
    "vllm_omni/inputs/__init__.py": "",
    "vllm_omni/inputs/data.py": "from types import SimpleNamespace as OmniDiffusionSamplingParams",
    "vllm_omni_neuron/__init__.py": "",
    "vllm_omni_neuron/bootstrap.py": "",
    "vllm_omni_neuron/env_profiles.py": (
        "FLUX1_DEV = None\nthread_limits = lambda n: None\napply = lambda *sources: None"
    ),
    "vllm_omni_neuron/diffusion/__init__.py": "",
    "vllm_omni_neuron/diffusion/worker/__init__.py": "",
    "vllm_omni_neuron/diffusion/worker/compile_cache.py": "_neff_cache_dir = lambda: ''",
}


@pytest.fixture
def benchmark(tmp_path):
    for name, source in MODULES.items():
        path = tmp_path / "modules" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source)
    out = tmp_path / "out"

    def run(*args, **env):
        command = [sys.executable, str(SCRIPT), "--output-dir", str(out), *args]
        env = {**os.environ, "PYTHONPATH": str(tmp_path / "modules"), **env}
        env.pop("TORCH_NEURONX_NEFF_CACHE_DIR", None)
        return out, subprocess.run(command, env=env, capture_output=True, text=True)

    run.modules = tmp_path / "modules"
    return run


def test_smoke_mode(benchmark):
    out, process = benchmark("--smoke-test", "--sizes", "64", "128")
    assert process.returncode == 0 and "SMOKE_TEST_OK" in process.stdout, process.stdout
    results = json.loads((out / "results.json").read_text())
    names = [(row["size"], row["config"], row["timed_runs"]) for row in results["summary"]]
    assert names == [(64, "baseline", 1), (64, "magcache_0.24", 1)]


def test_sweep_reports_and_resumes(benchmark):
    args = ("--sizes", "64", "128", "--seeds", "1", "2", "--repeats", "2")
    out, process = benchmark(*args)
    assert process.returncode == 0, process.stdout
    with open(out / "summary.csv") as f:
        rows = list(csv.DictReader(f))
    configs = ["baseline", *(f"magcache_{t}" for t in ("0.06", "0.12", "0.24", "0.5"))]
    assert [(row["size"], row["config"]) for row in rows] == [
        (size, config) for size in ("64", "128") for config in configs
    ]
    base, cached = rows[0], rows[4]
    assert (base["full_steps"], base["reuse_steps"], base["denoise_speedup"]) == ("28", "0", "1.0")
    assert (cached["full_steps"], cached["reuse_steps"]) == ("9", "19")
    assert cached["denoise_speedup"] == "3.0" and cached["timed_runs"] == "16"
    assert base["ssim_mean"] == cached["ssim_mean"] == cached["lpips_mean"] == ""
    assert base["psnr_mean"] == "" and 20 < float(cached["psnr_mean"]) < 60
    # Every configuration got the same prompts, seeds, steps and guidance.
    requests = [run["request"] for run in json.loads((out / "results.json").read_text())["runs"]]
    for key in ("prompts", "seeds", "num_steps", "guidance_scale", "repeats"):
        assert all(request[key] == requests[0][key] for request in requests)
    assert len(list((out / "images").rglob("*.png"))) == 2 * 5 * 4 * 2
    assert len(list((out / "comparisons").glob("*.png"))) == 2 * 4 * 2

    _, process = benchmark(*args, "--resume")
    assert process.returncode == 0 and process.stdout.count(": kept") == 10
    # Another NEFF cache or a changed plugin invalidates the finished runs.
    cache = ("--resume", "--neff-cache-dir", str(out / "neffs"))
    _, process = benchmark(*args, *cache)
    assert process.returncode == 0 and ": kept" not in process.stdout
    _, process = benchmark(*args, *cache)
    assert process.returncode == 0 and process.stdout.count(": kept") == 10
    (benchmark.modules / "vllm_omni_neuron" / "bootstrap.py").write_text("changed = True")
    _, process = benchmark(*args, *cache)
    assert process.returncode == 0 and ": kept" not in process.stdout
    _, process = benchmark("--evaluate-only")
    assert process.returncode == 0, process.stderr


def test_a_failed_run_keeps_the_others(benchmark):
    out, process = benchmark("--sizes", "64", "--repeats", "1", FAKE_FAILURE="1")
    assert process.returncode != 0 and "1 of 5 runs failed or did not start" in process.stderr
    assert "engine failure" in (out / "runs" / "64_magcache_0.5" / "worker.log").read_text()
    assert len(json.loads((out / "results.json").read_text())["summary"]) == 4


def test_a_hung_run_is_killed_and_stops_the_sweep(benchmark):
    args = ("--sizes", "64", "--run-timeout", str(3 / 3600))
    out, process = benchmark(*args, FAKE_HANG="1")
    assert process.returncode != 0 and "5 of 5 runs failed or did not start" in process.stderr
    assert process.stdout.count(": running") == 1 and "STOPPED" in process.stdout
    assert "hanging" in (out / "runs" / "64_baseline" / "worker.log").read_text()
