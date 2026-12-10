# Contrib Model: π0.5 (Vision-Language-Action Policy)

π0.5 (`lerobot/pi05_base`) on AWS Trainium with vLLM-Omni and the `vllm-omni-neuron` plugin,
served over vLLM-Omni's OpenPI WebSocket endpoint.

The package registers `NeuronPi05Pipeline` (`src/pipeline_pi05.py`) under vLLM-Omni's
`Pi05Pipeline` architecture, so vLLM-Omni's `pipeline: pi05` stage topology, observation
processor and OpenPI endpoint apply unchanged. The model runs as three compiled graphs: the
TP-sharded SigLIP vision tower (`src/vision.py`), the TP-sharded Gemma-2B prefix, which caches
its keys and values, and one denoising step of the Gemma-300M action expert (`src/gemma.py`).

## Usage

Install the package from the repository root. Its `vllm_omni.general_plugins` entry point
registers the pipeline with vLLM-Omni in every process:

```bash
pip install contrib/models/pi05
```

Download the checkpoint and serve it with this folder's deploy config (TP 4 on one Trainium2
chip):

```bash
export MODEL_DIR="$HOME/pi05_base"
hf download lerobot/pi05_base --local-dir "$MODEL_DIR"
export NEURON_SCRATCHPAD_PAGE_SIZE=2048
vllm serve "$MODEL_DIR" --omni \
  --deploy-config contrib/models/pi05/configs/pi05_tp4.yaml \
  --stage-init-timeout 3600 --init-timeout 3600
```

Connect an OpenPI client to the WebSocket endpoint. Each observation returns one `(50, 32)`
float32 action chunk:

```python
import numpy as np
from openpi_client.websocket_client_policy import WebsocketClientPolicy

policy = WebsocketClientPolicy(host="ws://localhost:8000/v1/realtime/robot/openpi")
view = np.zeros((224, 224, 3), dtype=np.uint8)
obs = {
    "observation.images.base_0_rgb": view,
    "observation.images.left_wrist_0_rgb": view,
    "observation.images.right_wrist_0_rgb": view,
    "state": np.zeros(32, dtype=np.float32),
    "prompt": "pick up the red block and place it in the bin",
}
actions = np.asarray(policy.infer(obs))
```

- The checkpoint has no tokenizer. The pipeline loads the gated
  [`google/paligemma-3b-pt-224`](https://huggingface.co/google/paligemma-3b-pt-224) tokenizer,
  or the one that `custom_pipeline_args: {tokenizer: <path>}` under `engine_args` names.
- Images are 224 × 224, from at most 3 cameras.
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

- <https://huggingface.co/lerobot/pi05_base>

## Testing

Run the tests from the repository root with the package installed. Set `PI05_MODEL_PATH` to a
local checkpoint, or let the tests download `lerobot/pi05_base`. Set `PI05_TOKENIZER` to a local
PaliGemma tokenizer, or let the pipeline download it.

The integration test serves the model through vLLM-Omni on Neuron with this folder's deploy
config. It is a three-way comparison of the action chunks against vLLM-Omni's
`Pi05ForActionPrediction` in FP32 and BF16 on CPU:

```bash
python -m pytest contrib/models/pi05/test/integration/test_model.py -v -s
```

### Module test

Three-way accuracy of the Neuron model (TP1 and TP4, 3 requests) against vLLM-Omni's
`Pi05ForActionPrediction` in FP32 and BF16 on CPU:

```bash
python -m pytest contrib/models/pi05/test/module/test_pi05_model.py -v -s
```

### Unit test

```bash
VLLM_NEURON_CPU_MODE=1 python -m pytest contrib/models/pi05/test/unit/ -v
```
