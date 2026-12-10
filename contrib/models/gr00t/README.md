# Contrib Model: GR00T N1.7 (Vision-Language-Action Policy)

GR00T N1.7 (`nvidia/GR00T-N1.7-3B`) on AWS Trainium with vLLM-Omni and the `vllm-omni-neuron`
plugin, served over vLLM-Omni's OpenPI WebSocket endpoint.

The package registers `NeuronGr00tN1d7Pipeline` (`src/pipeline_gr00t.py`) under vLLM-Omni's
`Gr00tN1d7Pipeline` architecture, so vLLM-Omni's `pipeline: Gr00tN1d7` stage topology,
observation processor and OpenPI endpoint apply unchanged. The model runs as three compiled
graphs: the TP-sharded Qwen3-VL vision tower (`src/vision.py`), the TP-sharded prefix, which is
the first 16 layers of the Qwen3 language model (`src/qwen.py`) and the action head's feature
encoder, and one denoising step of the action head's DiT (`src/action_head.py`).

## Usage

Install the package from the repository root. Its `vllm_omni.general_plugins` entry point
registers the pipeline with vLLM-Omni in every process:

```bash
pip install contrib/models/gr00t
```

Download the checkpoint and serve it with this folder's deploy config (TP 4 on one Trainium2
chip):

```bash
export MODEL_DIR="$HOME/GR00T-N1.7-3B"
hf download nvidia/GR00T-N1.7-3B --local-dir "$MODEL_DIR"
export NEURON_SCRATCHPAD_PAGE_SIZE=2048
vllm serve "$MODEL_DIR" --omni \
  --deploy-config contrib/models/gr00t/configs/gr00t_n1d7_tp4.yaml \
  --stage-init-timeout 3600 --init-timeout 3600
```

Connect an OpenPI client to the WebSocket endpoint. Each observation returns one `(1, 40, D)`
float32 action chunk per action key (`eef_9d`, `gripper_position`, `joint_position`):

```python
import numpy as np
from openpi_client.websocket_client_policy import WebsocketClientPolicy

policy = WebsocketClientPolicy(host="ws://localhost:8000/v1/realtime/robot/openpi")
view = np.zeros((1, 2, 180, 320, 3), dtype=np.uint8)
obs = {
    "session_id": "episode-0",
    "video": {"exterior_image_1_left": view, "wrist_image_left": view},
    "state": {
        "eef_9d": np.array([[[0, 0, 0, 1, 0, 0, 0, 1, 0]]], dtype=np.float32),
        "gripper_position": np.zeros((1, 1, 1), dtype=np.float32),
        "joint_position": np.zeros((1, 1, 7), dtype=np.float32),
    },
    "prompt": "pick up the red block and place it in the bin",
}
actions = policy.infer(obs)
```

- The checkpoint has no backbone configuration or tokenizer. vLLM-Omni loads the configuration
  of the gated [`nvidia/Cosmos-Reason2-2B`](https://huggingface.co/nvidia/Cosmos-Reason2-2B) and
  the processor of [`Qwen/Qwen3-VL-2B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct).
- A deployment serves one embodiment (`embodiment_tag`) and one camera resolution
  (`policy_server_config.image_resolution`), with instructions of at most `max_prompt_tokens`
  tokens.
- The server takes one request at a time (`max_num_seqs: 1`).
- The TP size must be 1, 2, 4 or 8.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM 0.32, vLLM-Omni 0.32) | 2.33 and earlier |
| ---------------------- | -------------------------------- | ---------------- |
| Trn3                   | Not tested                       | Not tested       |
| Trn2                   | Not tested                       | Not tested       |
| CPU mode               | Working                          | Not tested       |

Tested with plugin 0.32.0.0.3.0 in CPU mode (`VLLM_NEURON_CPU_MODE=1`) at TP 1 and TP 4.

## Example Checkpoints

- <https://huggingface.co/nvidia/GR00T-N1.7-3B>

## Testing

Run the tests from the repository root with the package installed. Set `GR00T_MODEL_PATH` to a
local checkpoint, or let the tests download `nvidia/GR00T-N1.7-3B`.

The integration test serves the model through vLLM-Omni on Neuron with this folder's deploy
config. It is a three-way comparison of the action chunks against vLLM-Omni's `Gr00tPolicy` in
FP32 and BF16 on CPU:

```bash
python -m pytest contrib/models/gr00t/test/integration/test_model.py -v -s
```

### Module test

Three-way accuracy of the Neuron model (TP1 and TP4, 4 requests) against vLLM-Omni's
`Gr00tN1d7` in FP32 and BF16 on CPU:

```bash
python -m pytest contrib/models/gr00t/test/module/test_gr00t_model.py -v -s
```

### Unit test

```bash
VLLM_NEURON_CPU_MODE=1 python -m pytest contrib/models/gr00t/test/unit/ -v
```
