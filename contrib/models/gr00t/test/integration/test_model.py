# SPDX-License-Identifier: Apache-2.0
"""Accuracy test: GR00T N1.7 served through vLLM-Omni on Neuron.

Sends robot observations through the Omni entrypoint with this folder's deploy config and
checks each action chunk against vLLM-Omni's ``Gr00tPolicy`` for the same observation and seed.
Three-way comparison:

  baseline = vLLM-Omni CPU FP32
  expected = vLLM-Omni CPU BF16
  actual   = Neuron BF16

Run from the repository root, with this package installed::

    pytest contrib/models/gr00t/test/integration/test_model.py -v -s

``GR00T_MODEL_PATH`` points at a local checkpoint; without it the test downloads
``nvidia/GR00T-N1.7-3B``.
"""

import os

import vllm_omni_neuron.bootstrap  # noqa: F401  isort: skip
import numpy as np
import pytest
import torch
import yaml
from vllm_neuron.accuracy.testing import assert_close_three_way

HERE = os.path.dirname(os.path.abspath(__file__))
DEPLOY_CONFIG = os.path.join(HERE, "..", "..", "configs", "gr00t_n1d7_tp4.yaml")
DEFAULT_MODEL_ID = "nvidia/GR00T-N1.7-3B"
CAMERAS = ("exterior_image_1_left", "wrist_image_left")
# Instruction per observation.
INSTRUCTIONS = (
    "pick up the red block and place it in the bin",
    "open the top drawer",
    "wipe the table with the sponge",
    "put the cup on the plate",
    "close the microwave door",
    "stack the green cube on the blue cube",
    "push the button",
    "pour the water into the bowl",
)
SEED = 42
INIT_TIMEOUT_S = 3600


def _resolve_model_path() -> str:
    override = os.environ.get("GR00T_MODEL_PATH")
    if override:
        return override
    from huggingface_hub import snapshot_download

    return snapshot_download(DEFAULT_MODEL_ID, allow_patterns=["*.json", "*.safetensors"])


def _model_config() -> dict:
    with open(DEPLOY_CONFIG) as f:
        return yaml.safe_load(f)["stages"][0]["engine_args"]["model_config"]


def _observations(image_resolution) -> list[dict]:
    height, width = image_resolution
    rng = np.random.default_rng(SEED)
    observations = []
    for prompt in INSTRUCTIONS:
        video = {
            name: rng.integers(0, 256, (1, 2, height, width, 3), dtype=np.uint8) for name in CAMERAS
        }
        eef = np.concatenate([rng.uniform(-0.5, 0.5, 3), [1, 0, 0, 0, 1, 0]]).astype(np.float32)
        state = {
            "eef_9d": eef.reshape(1, 1, 9),
            "gripper_position": rng.uniform(0.0, 1.0, (1, 1, 1)).astype(np.float32),
            "joint_position": rng.uniform(-1.0, 1.0, (1, 1, 7)).astype(np.float32),
        }
        observations.append({"video": video, "state": state, "prompt": prompt})
    return observations


def _chunk(actions, action_keys) -> torch.Tensor:
    """The action arrays of one request as one ``[1, horizon, D]`` tensor."""
    return torch.cat([torch.as_tensor(actions[key]).float() for key in action_keys], dim=-1)


def _run_reference(model_path, observations, model_config, dtype) -> list[torch.Tensor]:
    from vllm_omni.diffusion.models.gr00t.pipeline_gr00t import _normalize_observation
    from vllm_omni.diffusion.models.gr00t.policy import Gr00tPolicy

    policy = Gr00tPolicy(model_config["embodiment_tag"], model_path, device="cpu", strict=True)
    if dtype == torch.float32:
        policy.model.float()
    action_keys = model_config["policy_server_config"]["action_keys"]
    outputs = []
    for obs in observations:
        # The engine seeds a host generator, and the action head draws the noise from it.
        options = {"generator": torch.Generator().manual_seed(SEED)}
        obs = _normalize_observation(obs, language_key=policy.language_key)
        actions, _ = policy.get_action(obs, options)
        outputs.append(_chunk(actions, action_keys))
    return outputs


def _run_neuron(model_path, observations, model_config) -> list[torch.Tensor]:
    from vllm_omni.entrypoints.omni import Omni
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    omni = Omni(
        model=model_path,
        deploy_config=DEPLOY_CONFIG,
        stage_init_timeout=INIT_TIMEOUT_S,
        init_timeout=INIT_TIMEOUT_S,
    )
    action_keys = model_config["policy_server_config"]["action_keys"]
    outputs = []
    try:
        for obs in observations:
            params = OmniDiffusionSamplingParams(seed=SEED, extra_args={"robot_obs": obs})
            result = omni.generate({"prompt": obs["prompt"]}, params)[0]
            outputs.append(_chunk(result.multimodal_output["actions"], action_keys))
    finally:
        omni.shutdown()
    return outputs


@pytest.mark.neuron
def test_gr00t():
    """Served BF16 action chunks vs vLLM-Omni, three-way."""
    model_path = _resolve_model_path()
    model_config = _model_config()
    observations = _observations(model_config["policy_server_config"]["image_resolution"])

    baseline = _run_reference(model_path, observations, model_config, torch.float32)
    expected = _run_reference(model_path, observations, model_config, torch.bfloat16)
    actual = _run_neuron(model_path, observations, model_config)

    assert [a.shape for a in actual] == [b.shape for b in baseline]
    assert_close_three_way(
        baseline=baseline,
        expected=expected,
        actual=actual,
        name="gr00t_tp4",
    )
