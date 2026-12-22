# SPDX-License-Identifier: Apache-2.0
"""The forecast against upstream's implementation, compared three ways.

Spectrum changes a model's output by design, so "the output equals the reference's" is not a test
of it. What can be tested the usual way is the forecast itself, the one computation Spectrum adds:

- baseline: SGLang's forecaster (``runtime/cache/spectrum.py``) on FP32 features;
- expected: the same forecaster on the same features in BF16, which is what the reference does at
  the model's precision;
- actual: this plugin's forecast of the BF16 features, through an adapter's compiled graph.

``assert_close_three_way`` then requires the plugin's error against the baseline to stay within
the reference's own BF16 error. The two reference legs are stored
(``data/spectrum_sglang_three_way.npz``, written from SGLang's code by ``make_sglang_vectors.py`` in
this directory);
the third runs here, on the platform's device. In CPU mode that is the CPU, where the compiled
graph runs as traced: this covers the arithmetic and not neuronx-cc. Run without CPU mode on an
instance, the features go to the Neuron device, neuronx-cc compiles the graph and the device runs
it, so the same file is the device's test.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("vllm_neuron")  # absent where only upstream vLLM-Omni is installed

from vllm_neuron.accuracy.testing import assert_close_three_way  # noqa: E402

from vllm_omni_neuron.diffusion.cache.spectrum import core  # noqa: E402
from vllm_omni_neuron.diffusion.models.hunyuan_video_1_5 import spectrum as hy  # noqa: E402
from vllm_omni_neuron.platform import NeuronOmniPlatform  # noqa: E402

VECTORS = Path(__file__).resolve().parent / "data" / "spectrum_sglang_three_way.npz"
DEVICE = NeuronOmniPlatform.get_torch_device()  # the CPU in CPU mode, a Neuron device otherwise


def _cases() -> list:
    with np.load(VECTORS) as data:
        source = json.loads(str(data["source"]))
        arrays = {name: data[name] for name in data.files if name != "source"}
    shape = tuple(source["feature_shape"])
    return [
        pytest.param(
            {
                **case,
                "shape": shape,
                "features": torch.from_numpy(arrays[f"{case['name']}.features"]),
                "steps": arrays[f"{case['name']}.steps"].tolist(),
                "fp32": torch.from_numpy(arrays[f"{case['name']}.fp32"]),
                "bf16": torch.from_numpy(arrays[f"{case['name']}.bf16"]),
            },
            id=case["name"],
        )
        for case in source["cases"]
    ]


def _history(case: dict, step: int, params) -> tuple[list[int], list[torch.Tensor]]:
    """The real steps before ``step`` that the fit sees, and their features in BF16."""
    seen = [index for index, real in enumerate(case["real_steps"]) if real < step]
    seen = seen[-params.history_size :]
    features = [case["features"][i].reshape(case["shape"]).to(torch.bfloat16) for i in seen]
    return [case["real_steps"][i] for i in seen], features


@pytest.mark.parametrize("case", _cases())
def test_the_forecast_stays_within_the_bf16_error_of_sglangs_forecaster(case):
    params = core.SpectrumParams(**case["params"])
    baseline, expected, actual = [], [], []
    for row, step in enumerate(case["steps"]):
        real_steps, features = _history(case, step, params)
        weights = core.forecast_weights(real_steps, step, params)
        on_device = [feature.to(DEVICE) for feature in features]
        ours = hy.forecast(on_device, hy.upload_weights(weights, DEVICE))
        assert ours.dtype == torch.bfloat16
        baseline.append(case["fp32"][row].reshape(case["shape"]))
        expected.append(case["bf16"][row].reshape(case["shape"]))
        actual.append(ours.float().cpu())
    result = assert_close_three_way(
        baseline, expected, actual, name=f"spectrum_forecast_{case['name']}"
    )
    assert result.passed


def test_the_stored_reference_is_what_the_test_takes_it_for():
    """Three cases from SGLang's forecaster, and the BF16 leg really in BF16. That the MiniMax-H3
    case keeps the history of that adapter is checked with the adapter, in
    ``test_spectrum_minimax_h3.py``."""
    cases = {param.id: param.values[0] for param in _cases()}
    assert sorted(cases) == ["blend_half", "defaults", "h3_recipe"]
    for case in cases.values():
        params = core.SpectrumParams(**case["params"])
        assert case["real_steps"] == core.planned_real_steps(params, case["num_steps"])
        assert case["fp32"].shape == case["bf16"].shape == (len(case["steps"]), 16 * 32)
        assert torch.equal(case["bf16"], case["bf16"].to(torch.bfloat16).float())
        assert not torch.equal(case["bf16"], case["fp32"])
