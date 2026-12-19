# SPDX-License-Identifier: Apache-2.0
"""Accuracy test: pi0.5 served through vLLM-Omni on Neuron.

Sends robot observations through the Omni entrypoint with this folder's deploy config and
checks each action chunk against vLLM-Omni's processor and ``Pi05ForActionPrediction`` for the
same observation and seed. Three-way comparison:

  baseline = vLLM-Omni CPU FP32
  expected = vLLM-Omni CPU BF16
  actual   = Neuron BF16

Run from the repository root, with this package installed::

    pytest contrib/models/pi05/test/integration/test_model.py -v -s

``PI05_MODEL_PATH`` points at a local checkpoint; without it the test downloads
``lerobot/pi05_base``. ``PI05_TOKENIZER`` points at a local PaliGemma tokenizer; without it the
pipeline loads ``google/paligemma-3b-pt-224``.

The three runs use ``NUM_THREADS`` CPU threads. BF16 arithmetic on the CPU rounds differently with a
different thread count, so the comparison would otherwise change from machine to machine.
"""

import os

import vllm_omni_neuron.bootstrap  # noqa: F401  isort: skip
import numpy as np
import pytest
import torch
import yaml
from safetensors.torch import load_file
from vllm_neuron.accuracy.testing import assert_close_three_way

HERE = os.path.dirname(os.path.abspath(__file__))
DEPLOY_CONFIG = os.path.join(HERE, "..", "..", "configs", "pi05_tp4.yaml")
DEFAULT_MODEL_ID = "lerobot/pi05_base"
DEFAULT_TOKENIZER = "google/paligemma-3b-pt-224"
CAMERAS = (
    "observation.images.base_0_rgb",
    "observation.images.left_wrist_0_rgb",
    "observation.images.right_wrist_0_rgb",
)
# (cameras present, instruction) per observation.
OBSERVATIONS = (
    (3, "pick up the red block and place it in the bin"),
    (3, "open the top drawer"),
    (3, "wipe the table with the sponge"),
    (2, "put the cup on the plate"),
    (2, "close the microwave door"),
    (2, "stack the green cube on the blue cube"),
    (1, "push the button"),
    (1, "pour the water into the bowl"),
)
SEED = 42
NUM_THREADS = 6
INIT_TIMEOUT_S = 3600


def _resolve_model_path() -> str:
    override = os.environ.get("PI05_MODEL_PATH")
    if override:
        return override
    from huggingface_hub import snapshot_download

    return snapshot_download(DEFAULT_MODEL_ID, allow_patterns=["*.json", "*.safetensors"])


def _observations() -> list[dict]:
    rng = np.random.default_rng(SEED)
    observations = []
    for cameras, prompt in OBSERVATIONS:
        images = {
            name: rng.integers(0, 256, (224, 224, 3), dtype=np.uint8) for name in CAMERAS[:cameras]
        }
        state = rng.uniform(-1.0, 1.0, 32).astype(np.float32)
        observations.append({"images": images, "state": state, "prompt": prompt})
    return observations


def _deploy_config(tmp_path) -> str:
    """Return the deploy config, with the tokenizer of ``PI05_TOKENIZER`` if it is set."""
    tokenizer = os.environ.get("PI05_TOKENIZER")
    if not tokenizer:
        return DEPLOY_CONFIG
    with open(DEPLOY_CONFIG) as f:
        config = yaml.safe_load(f)
    config["stages"][0]["engine_args"]["custom_pipeline_args"] = {"tokenizer": tokenizer}
    path = str(tmp_path / "pi05.yaml")
    with open(path, "w") as f:
        yaml.safe_dump(config, f)
    return path


def _run_reference(model_path, observations, dtype) -> list[torch.Tensor]:
    from transformers import AutoTokenizer
    from vllm_omni.diffusion.models.pi05 import Pi05Config, Pi05ForActionPrediction, Pi05Processor
    from vllm_omni.diffusion.models.pi05.pipeline_pi05 import _set_inference_dtype

    config = Pi05Config.from_pretrained(model_path)
    model = Pi05ForActionPrediction(config)
    _set_inference_dtype(model, dtype)
    model.load_weights(load_file(os.path.join(model_path, "model.safetensors")).items())
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(
        os.environ.get("PI05_TOKENIZER", DEFAULT_TOKENIZER), padding_side="right"
    )
    processor = Pi05Processor(config, tokenizer, torch.device("cpu"))
    outputs = []
    with torch.no_grad():
        for obs in observations:
            # The engine seeds a host generator, and the pipeline draws the noise from it.
            noise = torch.randn(
                1,
                config.chunk_size,
                config.max_action_dim,
                generator=torch.Generator().manual_seed(SEED),
            )
            actions = model.sample_actions(*processor.build_model_inputs(obs), noise=noise)
            outputs.append(torch.as_tensor(processor.build_model_outputs(actions, obs)).float())
    return outputs


def _run_neuron(model_path, observations, deploy_config) -> list[torch.Tensor]:
    from vllm_omni.entrypoints.omni import Omni
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    omni = Omni(
        model=model_path,
        deploy_config=deploy_config,
        stage_init_timeout=INIT_TIMEOUT_S,
        init_timeout=INIT_TIMEOUT_S,
    )
    outputs = []
    try:
        for obs in observations:
            params = OmniDiffusionSamplingParams(seed=SEED, extra_args={"robot_obs": obs})
            result = omni.generate({"prompt": obs["prompt"]}, params)[0]
            outputs.append(torch.as_tensor(result.multimodal_output["actions"]).float())
    finally:
        omni.shutdown()
    return outputs


@pytest.mark.neuron
def test_pi05(tmp_path, monkeypatch):
    """Served BF16 action chunks vs vLLM-Omni, three-way."""
    # The references run in this process; the Neuron workers inherit the environment.
    torch.set_num_threads(NUM_THREADS)
    monkeypatch.setenv("OMP_NUM_THREADS", str(NUM_THREADS))
    model_path = _resolve_model_path()
    observations = _observations()

    baseline = _run_reference(model_path, observations, torch.float32)
    expected = _run_reference(model_path, observations, torch.bfloat16)
    actual = _run_neuron(model_path, observations, _deploy_config(tmp_path))

    assert [a.shape for a in actual] == [b.shape for b in baseline]
    assert_close_three_way(
        baseline=baseline,
        expected=expected,
        actual=actual,
        name="pi05_tp4",
        # The reference's own BF16 error varies 18x across these inputs; floor it at its median.
        base_linf_floor=5e-3,
        base_l2_floor=5e-3,
    )
