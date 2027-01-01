# SPDX-License-Identifier: Apache-2.0
"""Benchmark FLUX.1-dev MagCache against the uncached pipeline on Neuron.

Every (resolution, configuration) pair runs in its own process with a fresh engine: one compiling
request, untimed warm-up requests, then timed ones. Images are compared with the uncached image of
the same prompt and seed.

Usage:
    python examples/flux/benchmark_magcache.py --smoke-test --output-dir magcache-smoke
    python examples/flux/benchmark_magcache.py --output-dir magcache-bench
    python examples/flux/benchmark_magcache.py --evaluate-only --output-dir magcache-bench
"""

import argparse
import csv
import hashlib
import json
import math
import os
import signal
import statistics
import subprocess
import sys
import threading
import time
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASELINE = "baseline"
PROMPTS = [
    "A red fox sitting on a mossy log in a misty forest at sunrise, photorealistic, detailed fur",
    "A lighthouse on a rocky cliff during a thunderstorm, oil painting",
    'A cozy bookshop window at night with a neon sign that reads "OPEN LATE", rain on the glass',
    "Portrait of an elderly fisherman with a weathered face, studio lighting, 85mm photograph",
]
PACKAGES = ("vllm-omni-neuron", "vllm-omni", "vllm-neuron", "torch", "neuronx-cc")
QUALITY = ("psnr", "ssim", "lpips")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model-path", type=str, default="black-forest-labs/FLUX.1-dev")
    parser.add_argument("--stage-config", type=str, default=str(HERE / "flux_stage.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("magcache-bench"))
    parser.add_argument(
        "--sizes", type=int, nargs="+", default=[1024, 2048], help="square image sizes"
    )
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0.06, 0.12, 0.24, 0.5])
    parser.add_argument("--num-inference-steps", type=int, default=28)
    parser.add_argument("--guidance-scale", type=float, default=3.5)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--prompts-file", type=Path, help="one prompt per line; default: built in")
    parser.add_argument(
        "--warmup-runs", type=int, default=1, help="untimed requests after the compiling one"
    )
    parser.add_argument("--repeats", type=int, default=3, help="timed requests per prompt and seed")
    parser.add_argument(
        "--neff-cache-dir",
        type=Path,
        help="set TORCH_NEURONX_NEFF_CACHE_DIR; an empty directory measures cold compilation",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="first size, one prompt, seed and repeat, baseline and threshold 0.24 only",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="keep finished runs with the same settings, NEFF cache, stage config, plugin and versions",
    )
    parser.add_argument(
        "--run-timeout",
        type=float,
        default=6.0,
        help="hours before an engine process is killed and the sweep stops; 0: no limit",
    )
    parser.add_argument(
        "--evaluate-only",
        action="store_true",
        help="recompute quality and reports from --output-dir; needs no Neuron device",
    )
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.repeats < 1 or args.warmup_runs < 0:
        parser.error("--repeats must be >= 1 and --warmup-runs >= 0")
    if args.smoke_test:
        args.sizes, args.seeds = args.sizes[:1], args.seeds[:1]
        args.thresholds, args.repeats = [0.24], 1
    return args


# --- One engine process -------------------------------------------------------------------------


def _check_stage_config(path):
    import yaml

    with open(path) as f:
        stage = yaml.safe_load(f)["stages"][0]
    if (stage.get("engine_args") or {}).get("cache_backend") not in (None, "none"):
        raise ValueError(f"{path} sets cache_backend; the benchmark sets it per configuration")


def _count_neffs():
    """NEFFs in the active cache directory, or None where the backend does not name one."""
    from vllm_omni_neuron.diffusion.worker.compile_cache import _neff_cache_dir

    directory = os.environ.get("TORCH_NEURONX_NEFF_CACHE_DIR") or _neff_cache_dir()
    return sum(1 for _ in Path(directory).rglob("*.neff")) if directory else None


def run_worker(request_path):
    """Generate every image of one (size, configuration) and write ``result.json``."""
    import vllm_omni_neuron.bootstrap  # noqa: F401  isort: skip  must precede vllm imports
    from vllm_omni.entrypoints.omni import Omni
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    from vllm_omni_neuron import env_profiles

    request = json.loads(request_path.read_text())
    env_profiles.apply(env_profiles.FLUX1_DEV, env_profiles.thread_limits(8))
    metrics_path = Path(os.environ["WORKLOAD_OUTPUT_RW"], "metrics", "pipeline_perf_metrics.json")
    image_dir = Path(request["image_dir"])
    image_dir.mkdir(parents=True, exist_ok=True)

    _check_stage_config(request["stage_config"])
    cache = {"cache_backend": "none"}
    if request["threshold"] is not None:
        config = {"mag_threshold": request["threshold"]}
        cache = {"cache_backend": "mag_cache", "cache_config": config}

    neffs_before = _count_neffs()
    start = time.perf_counter()
    omni = Omni(
        model=request["model"],
        deploy_config=request["stage_config"],
        stage_init_timeout=3600,
        init_timeout=3600,
        **cache,
    )
    engine_init_seconds = time.perf_counter() - start

    def generate(prompt, seed):
        """One blocking request: the image and its wall-clock and pipeline times."""
        params = OmniDiffusionSamplingParams(
            height=request["size"],
            width=request["size"],
            num_inference_steps=request["num_steps"],
            guidance_scale=request["guidance_scale"],
            seed=seed,
            num_outputs_per_prompt=1,
        )
        metrics_path.unlink(missing_ok=True)
        start = time.perf_counter()
        (image,) = omni.generate({"prompt": prompt}, params)[0].images
        seconds = time.perf_counter() - start
        metrics = json.loads(metrics_path.read_text())
        if "num_reuse_steps" not in metrics:
            raise RuntimeError("the installed vllm-omni-neuron has no MagCache; reinstall it")
        full, reused = metrics["num_full_steps"], metrics["num_reuse_steps"]
        if full + reused != request["num_steps"] or (reused > 0) != (
            request["threshold"] is not None
        ):
            raise RuntimeError(f"unexpected steps: {full} full and {reused} reused")
        return image, {"end_to_end_seconds": seconds, "pipeline": metrics}

    prompts, seeds = request["prompts"], request["seeds"]
    samples = []
    try:
        _, first = generate(prompts[0], seeds[0])
        neffs_after = _count_neffs()
        for _ in range(request["warmup_runs"]):
            generate(prompts[0], seeds[0])
        for p, prompt in enumerate(prompts):
            for seed in seeds:
                for repeat in range(request["repeats"]):
                    image, sample = generate(prompt, seed)
                    samples.append({"prompt": p, "seed": seed, "repeat": repeat, **sample})
                    print(
                        f"LATENCY_RUN {request['name']} {request['size']}px p={p} seed={seed} "
                        f"n={repeat + 1}/{request['repeats']} "
                        f"total={sample['end_to_end_seconds']:.3f}s "
                        f"denoise={sample['pipeline']['denoise_seconds']:.3f}s",
                        flush=True,
                    )
                    if repeat == 0:
                        image.save(image_dir / f"p{p:02d}_s{seed}.png")
    finally:
        omni.shutdown()

    result = {
        "request": request,
        "engine_init_seconds": engine_init_seconds,
        "first_request": first,
        "new_neffs": None if neffs_before is None else neffs_after - neffs_before,
        "samples": samples,
    }
    request_path.with_name("result.json").write_text(json.dumps(result, indent=2))


def _versions():
    versions = {}
    for package in PACKAGES:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return versions


def _code_digest(stage_config):
    """Digest of the stage config and the installed plugin's sources, for ``--resume``."""
    files = [Path(stage_config)]
    plugin = find_spec("vllm_omni_neuron")  # found, not imported
    if plugin is not None:
        files += sorted(Path(plugin.origin).parent.rglob("*.py"))
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


# --- The sweep ----------------------------------------------------------------------------------


def plan_runs(args):
    """The requests of the sweep; the baseline comes first at each size."""
    if args.prompts_file:
        prompts = [line.strip() for line in args.prompts_file.read_text().splitlines()]
        prompts = [prompt for prompt in prompts if prompt]
    else:
        prompts = PROMPTS
    if not prompts:
        raise ValueError(f"{args.prompts_file} has no prompts")
    software = {"versions": _versions(), "code": _code_digest(args.stage_config)}
    # Part of the request, as the compilation times depend on it.
    neff_cache_dir = os.environ.get("TORCH_NEURONX_NEFF_CACHE_DIR")
    if args.neff_cache_dir:
        neff_cache_dir = str(args.neff_cache_dir.resolve())
    configs = [(BASELINE, None), *((f"magcache_{t:g}", t) for t in args.thresholds)]
    return [
        {
            "name": name,
            "threshold": threshold,
            "size": size,
            "model": args.model_path,
            "stage_config": str(Path(args.stage_config).resolve()),
            "prompts": prompts[:1] if args.smoke_test else prompts,
            "seeds": args.seeds,
            "num_steps": args.num_inference_steps,
            "guidance_scale": args.guidance_scale,
            "warmup_runs": args.warmup_runs,
            "repeats": args.repeats,
            "image_dir": str(args.output_dir.resolve() / "images" / str(size) / name),
            "neff_cache_dir": neff_cache_dir,
            **software,
        }
        for size in args.sizes
        for name, threshold in configs
    ]


def _kill_group(process):
    """Stop the engine process and the workers in its process group."""
    for sig, seconds in ((signal.SIGTERM, 30), (signal.SIGKILL, None)):
        try:
            os.killpg(process.pid, sig)
            process.wait(seconds)
        except ProcessLookupError:
            return
        except subprocess.TimeoutExpired:
            continue


def execute(request, args):
    """Run one request in a new process, copying its output to ``worker.log``; None if it fails.

    Raises:
        TimeoutError: the process ran longer than ``--run-timeout`` and was killed.
    """
    run_dir = args.output_dir.resolve() / "runs" / f"{request['size']}_{request['name']}"
    result_path = run_dir / "result.json"
    if args.resume and result_path.exists():
        result = json.loads(result_path.read_text())
        if result["request"] == request:
            print(f"=== {run_dir.name}: kept", flush=True)
            return result
    run_dir.mkdir(parents=True, exist_ok=True)
    result_path.unlink(missing_ok=True)
    request_path = run_dir / "request.json"
    request_path.write_text(json.dumps(request, indent=2))
    env = {**os.environ, "WORKLOAD_OUTPUT_RW": str(run_dir)}  # turns on the pipeline metrics
    if request["neff_cache_dir"]:
        Path(request["neff_cache_dir"]).mkdir(parents=True, exist_ok=True)
        env["TORCH_NEURONX_NEFF_CACHE_DIR"] = request["neff_cache_dir"]
    print(f"=== {run_dir.name}: running", flush=True)
    command = [sys.executable, str(Path(__file__).resolve()), "--worker", str(request_path)]
    timed_out = threading.Event()
    with (
        open(run_dir / "worker.log", "w") as log,
        subprocess.Popen(
            command,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,  # a process group of its own, to stop its workers with it
        ) as process,
    ):

        def expire():
            timed_out.set()
            _kill_group(process)

        timer = threading.Timer(args.run_timeout * 3600, expire)
        timer.daemon = True
        if args.run_timeout:
            timer.start()
        try:
            for line in process.stdout:
                sys.stdout.write(line)
                log.write(line)
        except BaseException:  # Ctrl-C does not reach the new session by itself
            _kill_group(process)
            raise
        finally:
            timer.cancel()
    if timed_out.is_set():
        raise TimeoutError(f"{run_dir.name} ran longer than {args.run_timeout:g} hours")
    if process.returncode or not result_path.exists():
        print(f"=== {run_dir.name}: FAILED, see {run_dir / 'worker.log'}", flush=True)
        return None
    return json.loads(result_path.read_text())


# --- Quality and reports ------------------------------------------------------------------------


def load_metrics():
    """``{name: fn(image, reference)}`` on ``[1, 3, H, W]`` in [0, 1]; missing ones are skipped."""

    def psnr(image, reference):
        error = (image - reference).square().mean().item()
        return -10 * math.log10(error) if error else math.inf

    metrics = {"psnr": psnr}
    try:
        from torchmetrics.functional.image import structural_similarity_index_measure

        metrics["ssim"] = lambda a, b: structural_similarity_index_measure(
            a, b, data_range=1.0
        ).item()
    except ImportError as error:
        print(f"SSIM skipped: {error}")
    try:
        from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

        network = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).eval()
        metrics["lpips"] = lambda a, b: network(a, b).item()
    except Exception as error:  # noqa: BLE001 - no torchvision, or no AlexNet weights offline
        print(f"LPIPS skipped: {error}")
    return metrics


def evaluate(results, output_dir):
    """Per-image quality against the baseline image of the same size, prompt and seed."""
    import numpy as np
    import torch
    from PIL import Image

    def read(path):
        pixels = np.array(Image.open(path).convert("RGB"), dtype=np.float32) / 255
        return torch.from_numpy(pixels).permute(2, 0, 1)[None]

    metrics, rows = load_metrics(), []
    images = output_dir / "images"
    for result in results:
        request = result["request"]
        if request["threshold"] is None:
            continue
        size = str(request["size"])
        for path in sorted(_image_names(request)):
            reference = images / size / BASELINE / path
            if not reference.exists():
                print(f"No baseline image {reference}")
                continue
            image, base = read(images / size / request["name"] / path), read(reference)
            row = {"size": request["size"], "config": request["name"], "image": path}
            with torch.no_grad():
                row |= {name: metric(image, base) for name, metric in metrics.items()}
            # JSON has no infinity: identical images have no PSNR.
            row["identical"] = row["psnr"] == math.inf
            row["psnr"] = None if row["identical"] else row["psnr"]
            rows.append(row)
    return rows


def _image_names(request):
    return [
        f"p{p:02d}_s{seed}.png" for p in range(len(request["prompts"])) for seed in request["seeds"]
    ]


def save_comparisons(results, output_dir, cell=512):
    """One labelled row of all configurations per size, prompt and seed."""
    from PIL import Image, ImageDraw

    out = output_dir / "comparisons"
    out.mkdir(exist_ok=True)
    for size in sorted({result["request"]["size"] for result in results}):
        requests = [r["request"] for r in results if r["request"]["size"] == size]
        for name in _image_names(requests[0]):
            sheet = Image.new("RGB", (cell * len(requests), cell + 20), "white")
            for column, request in enumerate(requests):
                path = output_dir / "images" / str(size) / request["name"] / name
                sheet.paste(Image.open(path).resize((cell, cell)), (column * cell, 20))
                ImageDraw.Draw(sheet).text((column * cell + 4, 4), request["name"], fill="black")
            sheet.save(out / f"{size}_{name}")


def _mean(values):
    values = [value for value in values if value is not None]
    return statistics.mean(values) if values else None


def summarize(results, quality):
    """One row per (size, configuration); speedups are against the baseline of the same size."""
    rows, baselines = [], {}
    for result in results:
        request, samples = result["request"], result["samples"]
        e2e = [sample["end_to_end_seconds"] for sample in samples]
        pipeline = [sample["pipeline"] for sample in samples]
        denoise = [metrics["denoise_seconds"] for metrics in pipeline]
        hbm = pipeline[-1]["device_hbm_used_bytes"]
        first = result["first_request"]["end_to_end_seconds"]
        row = {
            "size": request["size"],
            "config": request["name"],
            "threshold": request["threshold"],
            "full_steps": pipeline[0]["num_full_steps"],
            "reuse_steps": pipeline[0]["num_reuse_steps"],
            "timed_runs": len(samples),
            "denoise_mean_s": statistics.mean(denoise),
            "denoise_min_s": min(denoise),
            "denoise_max_s": max(denoise),
            "e2e_mean_s": statistics.mean(e2e),
            "e2e_min_s": min(e2e),
            "e2e_max_s": max(e2e),
            "vae_decode_mean_s": statistics.mean(m["vae_decode_seconds"] for m in pipeline),
        }
        if request["threshold"] is None:
            baselines[request["size"]] = row
        base = baselines.get(request["size"])
        row["denoise_speedup"] = base and base["denoise_mean_s"] / row["denoise_mean_s"]
        row["e2e_speedup"] = base and base["e2e_mean_s"] / row["e2e_mean_s"]
        row |= {
            "engine_init_s": result["engine_init_seconds"],
            "first_request_s": first,
            "compile_and_load_s": first - row["e2e_mean_s"],
            "new_neffs": result["new_neffs"],
            "rank0_hbm_gib": hbm and hbm / 2**30,
        }
        scores = [
            q for q in quality if (q["size"], q["config"]) == (request["size"], request["name"])
        ]
        row |= {f"{name}_mean": _mean(q.get(name) for q in scores) for name in QUALITY}
        rows.append(row)
    return rows


def report(results, output_dir):
    """Evaluate the images and write ``results.json``, ``summary.csv`` and the comparison sheets."""
    quality = evaluate(results, output_dir)
    summary = summarize(results, quality)
    save_comparisons(results, output_dir)
    (output_dir / "results.json").write_text(
        json.dumps({"summary": summary, "quality": quality, "runs": results}, indent=2)
    )
    with open(output_dir / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    columns = [
        ("size", ""),
        ("config", ""),
        ("full_steps", ""),
        ("reuse_steps", ""),
        ("denoise_mean_s", ".3f"),
        ("denoise_speedup", ".2f"),
        ("e2e_mean_s", ".3f"),
        ("e2e_speedup", ".2f"),
        ("psnr_mean", ".2f"),
        ("ssim_mean", ".4f"),
        ("lpips_mean", ".4f"),
    ]
    print("".join(f"{name:>16}" for name, _ in columns))
    for row in summary:
        cells = ("-" if row[name] is None else format(row[name], spec) for name, spec in columns)
        print("".join(f"{cell:>16}" for cell in cells))
    print(f"Wrote {output_dir / 'results.json'} and {output_dir / 'summary.csv'}")


def main():
    args = parse_args()
    if args.worker:
        run_worker(args.worker)
        return
    if args.evaluate_only:
        runs = json.loads((args.output_dir / "results.json").read_text())["runs"]
        report(runs, args.output_dir)
        return
    requests = plan_runs(args)
    results = []
    for request in requests:
        try:
            result = execute(request, args)
        except TimeoutError as error:
            # Workers that survived would hold the NeuronCores, so later runs could not start.
            print(f"=== STOPPED: {error}. Check for leftover processes, then use --resume.")
            break
        if result:
            results.append(result)
    if results:
        report(results, args.output_dir)
    if len(results) < len(requests):
        sys.exit(f"{len(requests) - len(results)} of {len(requests)} runs failed or did not start")
    if args.smoke_test:
        print("SMOKE_TEST_OK")


if __name__ == "__main__":
    main()
