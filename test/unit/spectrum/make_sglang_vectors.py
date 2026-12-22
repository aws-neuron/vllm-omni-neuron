# SPDX-License-Identifier: Apache-2.0
"""Record the SGLang parity vectors that ``test_spectrum_core.py`` and
``test_spectrum_three_way.py`` replay.

It loads SGLang's ``python/sglang/multimodal_gen/runtime/cache/spectrum.py`` by path, so SGLang
need not be installed, and runs its ``SpectrumForecaster`` step by step on fixed random features:

- ``data/spectrum_sglang_vectors.json``: for each case of ``CASES``, the features of the steps that
  run the blocks and SGLang's forecast on every other step. ``test_spectrum_core.py`` replays the
  features through ``SpectrumStepper`` and compares each forecast. ``SpectrumForecaster`` wraps
  ``ChebyshevForecaster``: with ``w`` of 1 it is the Chebyshev forecast alone, below 1 it blends
  that with a local Taylor predictor. The steps that run the blocks come from this package's own
  schedule, which has hand-written tests of its own; the vectors check the forecast arithmetic.
- ``data/spectrum_sglang_three_way.npz``: for ``test_spectrum_three_way.py``, the same forecaster
  on the same features in FP32 and in BF16. The FP32 forecast is the baseline and the BF16 one the
  reference at model precision; the test checks this package's forecast as the third leg with
  ``vllm_neuron``'s ``assert_close_three_way``. The features are larger than above, so that the
  error statistics have enough samples, and every third forecast is stored to keep the file small.

It needs torch (CPU is enough) and NumPy. Run it from the repository root when SGLang's
implementation changes or a case is added::

    python test/unit/spectrum/make_sglang_vectors.py --sglang /path/to/sglang
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
REFERENCE_FILE = "python/sglang/multimodal_gen/runtime/cache/spectrum.py"

CASES = [
    {"name": "defaults", "num_steps": 50, "params": {}},
    {
        "name": "wide_windows_m3",
        "num_steps": 50,
        "params": {"flex_window": 3.0, "m": 3, "lam": 0.5},
    },
    {"name": "thirty_steps", "num_steps": 30, "params": {"window_size": 3.0, "warmup_steps": 3}},
    {"name": "short_history", "num_steps": 50, "params": {"history_size": 6}},
    # w below 1: the Chebyshev forecast blended with the local Taylor predictor, one case per order.
    {"name": "blend_half", "num_steps": 50, "params": {"w": 0.5}},
    {
        "name": "blend_order_2_wide_windows",
        "num_steps": 50,
        "params": {"w": 0.7, "taylor_order": 2, "flex_window": 3.0},
    },
    {
        "name": "blend_order_3_short_history",
        "num_steps": 50,
        "params": {"w": 0.25, "taylor_order": 3, "history_size": 6},
    },
    # w of 0: the Taylor predictor alone. With a warm-up of 2 steps the first forecasts have fewer
    # than four stored steps, so the higher-order differences are not used yet.
    {
        "name": "taylor_only_order_3",
        "num_steps": 30,
        "params": {"w": 0.0, "taylor_order": 3, "warmup_steps": 2},
    },
]
FEATURE_SHAPE = (1, 3, 4)

THREE_WAY_CASES = [
    {"name": "defaults", "num_steps": 50, "params": {}},
    {"name": "blend_half", "num_steps": 50, "params": {"w": 0.5}},
    # MiniMax-H3's settings: SGLang's H3 schedule, at most 8 stored steps, 49 calls.
    {
        "name": "h3_recipe",
        "num_steps": 49,
        "params": {
            "warmup_steps": 11,
            "window_size": 5.0,
            "flex_window": 1.0,
            "history_size": 8,
        },
    },
]
THREE_WAY_SHAPE = (1, 16, 32)
THREE_WAY_EVERY = 3  # store every third forecast


def load_by_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def sglang_forecaster(reference, params, shape: tuple[int, ...]):
    """SGLang's ``SpectrumForecaster`` with the values of ``params`` (a ``SpectrumParams``)."""
    return reference.SpectrumForecaster(
        reference.ChebyshevForecaster(
            M=params.m,
            K=params.history_size,
            lam=params.lam,
            num_steps=params.tau_num_steps,
            device=torch.device("cpu"),
            feature_shape=torch.Size(shape),
        ),
        taylor_order=params.taylor_order,
        w=params.w,
    )


def three_way_arrays(reference, core) -> tuple[dict, list[dict]]:
    """For each case: the features (FP32), the stored forecast steps, and SGLang's forecasts on
    them in FP32 and in BF16."""
    arrays, described = {}, []
    for index, case in enumerate(THREE_WAY_CASES):
        params = core.SpectrumParams(**case["params"])
        real_steps = core.planned_real_steps(params, case["num_steps"])
        generator = torch.Generator().manual_seed(2000 + index)
        legs = {
            dtype: sglang_forecaster(reference, params, THREE_WAY_SHAPE)
            for dtype in (torch.float32, torch.bfloat16)
        }
        features, steps = [], []
        predictions = {dtype: [] for dtype in legs}
        forecasts = 0
        for step in range(case["num_steps"]):
            if step in real_steps:
                feature = torch.randn(THREE_WAY_SHAPE, generator=generator, dtype=torch.float32)
                for dtype, forecaster in legs.items():
                    forecaster.update(float(step), feature.to(dtype))
                features.append(feature)
                continue
            forecasts += 1
            if forecasts % THREE_WAY_EVERY != 1:
                continue
            steps.append(step)
            for dtype, forecaster in legs.items():
                predicted = forecaster.predict(float(step))
                assert predicted.dtype == dtype, (predicted.dtype, dtype)
                predictions[dtype].append(predicted.float().flatten())
        name = case["name"]
        arrays[f"{name}.features"] = torch.stack([f.flatten() for f in features]).numpy()
        arrays[f"{name}.steps"] = np.asarray(steps, dtype=np.int64)
        arrays[f"{name}.fp32"] = torch.stack(predictions[torch.float32]).numpy()
        arrays[f"{name}.bf16"] = torch.stack(predictions[torch.bfloat16]).numpy()
        fp32, bf16 = arrays[f"{name}.fp32"], arrays[f"{name}.bf16"]
        relative = float(np.linalg.norm(bf16 - fp32) / np.linalg.norm(fp32))
        described.append(
            {
                "name": name,
                "num_steps": case["num_steps"],
                "params": case["params"],
                "real_steps": real_steps,
            }
        )
        print(
            f"[three-way] {name}: {len(real_steps)} steps run the blocks, {len(steps)} forecasts "
            f"stored; L2 error of SGLang's BF16 forecast relative to FP32 {relative:.3%}"
        )
    return arrays, described


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--sglang", required=True, help="root of an SGLang checkout")
    p.add_argument(
        "--sglang-commit", help="the commit of that checkout, recorded in the output (default: git)"
    )
    p.add_argument(
        "--core",
        default=str(REPO / "vllm_omni_neuron" / "diffusion" / "cache" / "spectrum" / "core.py"),
        help="this package's cache/spectrum/core.py, loaded by path",
    )
    p.add_argument("--out", default=str(HERE / "data" / "spectrum_sglang_vectors.json"))
    p.add_argument("--three-way-out", default=str(HERE / "data" / "spectrum_sglang_three_way.npz"))
    args = p.parse_args()

    commit = (
        args.sglang_commit
        or subprocess.run(
            ["git", "-C", args.sglang, "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    )
    reference = load_by_path("sglang_spectrum_reference", Path(args.sglang) / REFERENCE_FILE)
    core = load_by_path("spectrum_core", Path(args.core))

    cases = []
    worst = 0.0
    for index, case in enumerate(CASES):
        params = core.SpectrumParams(**case["params"])
        real_steps = core.planned_real_steps(params, case["num_steps"])
        generator = torch.Generator().manual_seed(1000 + index)
        case_worst = 0.0
        forecaster = sglang_forecaster(reference, params, FEATURE_SHAPE)
        stepper = core.SpectrumStepper(params)
        features, predictions = [], {}
        for step in range(case["num_steps"]):
            if step in real_steps:
                feature = torch.randn(FEATURE_SHAPE, generator=generator, dtype=torch.float32)
                forecaster.update(float(step), feature)
                features.append(feature)
                ours = stepper.step(lambda feature=feature: feature)
            else:
                theirs = forecaster.predict(float(step))
                predictions[str(step)] = [float(v) for v in theirs.flatten()]
                ours = stepper.step(lambda: None)
                case_worst = max(case_worst, float((ours - theirs).abs().max()))
        cases.append(
            {
                "name": case["name"],
                "num_steps": case["num_steps"],
                "params": case["params"],
                "real_steps": real_steps,
                "features": [[float(v) for v in f.flatten()] for f in features],
                "predictions": predictions,
            }
        )
        worst = max(worst, case_worst)
        print(
            f"[vectors] {case['name']}: {len(real_steps)} steps run the blocks, "
            f"{len(predictions)} forecasts; largest difference to the core {case_worst:.3e}"
        )

    out = {
        "source": {
            "repository": "sgl-project/sglang",
            "commit": commit,
            "file": REFERENCE_FILE,
            "class": "SpectrumForecaster",
            "torch": torch.__version__,
            "generated": time.strftime("%Y-%m-%d"),
            "feature_shape": list(FEATURE_SHAPE),
            "feature_dtype": "float32",
            "max_abs_diff_to_core_when_generated": worst,
        },
        "cases": cases,
    }
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(f"[vectors] wrote {args.out}; largest difference to the core {worst:.3e}")

    arrays, described = three_way_arrays(reference, core)
    source = {
        **{key: out["source"][key] for key in ("repository", "commit", "file", "class", "torch")},
        "generated": out["source"]["generated"],
        "feature_shape": list(THREE_WAY_SHAPE),
        "stored_forecasts": f"every {THREE_WAY_EVERY}rd forecast step, from the first",
        "cases": described,
    }
    np.savez_compressed(args.three_way_out, source=np.array(json.dumps(source)), **arrays)
    size = Path(args.three_way_out).stat().st_size
    print(f"[three-way] wrote {args.three_way_out}, {size} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
