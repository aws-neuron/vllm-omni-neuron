# SPDX-License-Identifier: Apache-2.0
"""Accuracy test: DreamZero served through vLLM-Omni on Neuron.

Sends the robot observations of one session through the Omni entrypoint with this folder's
deploy config and checks each action chunk against vLLM-Omni's ``DreamZeroPipeline`` for the same
session. Three-way comparison:

  baseline = vLLM-Omni CPU FP32
  expected = vLLM-Omni CPU BF16
  actual   = Neuron BF16

All three take ``NUM_INFERENCE_STEPS`` sampler step per request instead of the deploy config's 16.
Over several steps the guidance combination, which extrapolates the difference of the two branches
by the guidance scale, amplifies the rounding of each BF16 run and the sampler carries it on, so
the comparison would measure that amplification and not the two implementations. One step also
keeps the CPU runs short.

Run from the repository root, with this package installed::

    pytest contrib/models/dreamzero/test/integration/test_model.py -v -s

``DREAMZERO_MODEL_PATH`` points at a local checkpoint; without it the test downloads
``GEAR-Dreams/DreamZero-DROID``.
"""

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor

import vllm_omni_neuron.bootstrap  # noqa: F401  isort: skip
import numpy as np
import pytest
import torch
import yaml
from vllm_neuron.accuracy.testing import assert_close_three_way

HERE = os.path.dirname(os.path.abspath(__file__))
DEPLOY_CONFIG = os.path.join(HERE, "..", "..", "configs", "dreamzero_tp4.yaml")
DEFAULT_MODEL_ID = "GEAR-Dreams/DreamZero-DROID"
CAMERAS = (
    "observation/exterior_image_0_left",
    "observation/exterior_image_1_left",
    "observation/wrist_image_left",
)
PROMPT = "pick up the red block and place it in the bin"
SESSION = "episode-0"
# The session's first request starts an attention window; the later ones extend it.
REQUESTS = 3
NUM_INFERENCE_STEPS = 1
SEED = 42
INIT_TIMEOUT_S = 7200
AR_DIFFUSION_ENGINE = "vllm_omni.experimental.ar_diffusion.engine.ARDiffusionEngine"


def _resolve_model_path() -> str:
    override = os.environ.get("DREAMZERO_MODEL_PATH")
    if override:
        return override
    from huggingface_hub import snapshot_download

    return snapshot_download(
        DEFAULT_MODEL_ID, allow_patterns=["*.json", "*.safetensors", "experiment_cfg/*"]
    )


def _deploy_config(tmp_path) -> tuple[str, dict]:
    """This folder's deploy config with the test's step count, and its ``model_config``."""
    with open(DEPLOY_CONFIG) as f:
        config = yaml.safe_load(f)
    model_config = config["stages"][0]["engine_args"]["model_config"]
    model_config["num_inference_steps"] = NUM_INFERENCE_STEPS
    path = tmp_path / "dreamzero.yaml"
    path.write_text(yaml.safe_dump(config))
    return str(path), model_config


def _observations(image_resolution) -> list[dict]:
    """One frame per camera on the first request and four on the later ones, as vLLM-Omni's
    example client sends them."""
    height, width = image_resolution
    rng = np.random.default_rng(SEED)
    observations = []
    for index in range(REQUESTS):
        shape = (height, width, 3) if index == 0 else (4, height, width, 3)
        obs = {name: rng.integers(0, 256, shape, dtype=np.uint8) for name in CAMERAS}
        obs["observation/joint_position"] = rng.uniform(-1.0, 1.0, 7).astype(np.float32)
        obs["observation/cartesian_position"] = np.zeros(6, dtype=np.float32)
        obs["observation/gripper_position"] = rng.uniform(0.0, 1.0, 1).astype(np.float32)
        obs["prompt"] = PROMPT
        observations.append(obs)
    return observations


def _extra_args(index: int, obs: dict) -> dict:
    return {"reset": index == 0, "session_id": SESSION, "robot_obs": obs}


class _Float32Torch:
    """``torch`` for vLLM-Omni's pipeline module in the FP32 run: the module names bfloat16 for
    its inputs, latents and noise. The noise is still drawn in bfloat16, then widened."""

    bfloat16 = torch.float32

    def __getattr__(self, name):
        return getattr(torch, name)

    @staticmethod
    def randn(*size, dtype, **kwargs):
        return torch.randn(*size, dtype=torch.bfloat16, **kwargs).float()


def _reference(model_path, observations, model_config, fp32, rendezvous) -> list[torch.Tensor]:
    """vLLM-Omni's ``DreamZeroPipeline`` on CPU, loaded and run by its AR-Diffusion runner in this
    process on one rank."""
    import vllm_omni.diffusion.models.dreamzero.pipeline_dreamzero as pipeline_module
    from vllm.config import set_current_vllm_config
    from vllm.platforms import current_platform
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.distributed.parallel_state import (
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm_omni.diffusion.forward_context import set_forward_context
    from vllm_omni.diffusion.request import OmniDiffusionRequest
    from vllm_omni.diffusion.vllm_config import create_diffusion_vllm_config
    from vllm_omni.experimental.ar_diffusion.runner import ARDiffusionModelRunner
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    if fp32:
        pipeline_module.torch = _Float32Torch()
    od_config = OmniDiffusionConfig(
        model=model_path,
        model_class_name="DreamZeroPipeline",
        dtype=torch.float32 if fp32 else torch.bfloat16,
        engine_backend=AR_DIFFUSION_ENGINE,
        enforce_eager=True,
        num_gpus=1,
        model_config=model_config,
    )
    device = torch.device("cpu")
    vllm_config = create_diffusion_vllm_config(device, od_config)
    init_method = f"file://{rendezvous}"
    outputs = []
    with (
        set_forward_context(vllm_config=vllm_config, omni_diffusion_config=od_config),
        set_current_vllm_config(vllm_config),
    ):
        torch.distributed.init_process_group("gloo", init_method=init_method, world_size=1, rank=0)
        init_distributed_environment(1, 0, init_method, 0, "gloo")
        initialize_model_parallel()
        # The runner sizes its key/value pool from device memory, which a CPU does not report.
        type(current_platform).get_current_memory_usage = classmethod(lambda cls, device=None: 0)
        runner = ARDiffusionModelRunner(vllm_config, od_config, device)
        runner._available_memory_bytes = lambda: 64 << 30
        runner.load_model()
        for index, obs in enumerate(observations):
            request = OmniDiffusionRequest(
                prompt=obs["prompt"],
                sampling_params=OmniDiffusionSamplingParams(extra_args=_extra_args(index, obs)),
                request_id=f"reference-{index}",
            )
            output = runner.execute_model(request)
            if output.error:
                raise RuntimeError(output.error)
            outputs.append(torch.as_tensor(output.output["actions"]).float())
    return outputs


def _run_reference(model_path, observations, model_config, dtype, tmp_path) -> list[torch.Tensor]:
    # A process per run: vLLM-Omni's parallel state is process-wide.
    rendezvous = str(tmp_path / f"reference_{str(dtype).split('.')[-1]}")
    spawn = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=1, mp_context=spawn) as pool:
        return pool.submit(
            _reference, model_path, observations, model_config, dtype == torch.float32, rendezvous
        ).result()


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
        for index, obs in enumerate(observations):
            params = OmniDiffusionSamplingParams(extra_args=_extra_args(index, obs))
            result = omni.generate({"prompt": obs["prompt"]}, params)[0]
            outputs.append(torch.as_tensor(result.multimodal_output["actions"]).float())
    finally:
        omni.shutdown()
    return outputs


@pytest.mark.neuron
def test_dreamzero(tmp_path):
    """Served BF16 action chunks vs vLLM-Omni, three-way."""
    model_path = _resolve_model_path()
    deploy_config, model_config = _deploy_config(tmp_path)
    observations = _observations(model_config["policy_server_config"]["image_resolution"])

    baseline = _run_reference(model_path, observations, model_config, torch.float32, tmp_path)
    expected = _run_reference(model_path, observations, model_config, torch.bfloat16, tmp_path)
    actual = _run_neuron(model_path, observations, deploy_config)

    assert [a.shape for a in actual] == [b.shape for b in baseline]
    assert_close_three_way(
        baseline=baseline,
        expected=expected,
        actual=actual,
        name="dreamzero_tp4",
    )
