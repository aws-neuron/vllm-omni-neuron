# Contrib Model: DreamZero (World Action Model)

DreamZero (`GEAR-Dreams/DreamZero-DROID`) on AWS Trainium with vLLM-Omni and the
`vllm-omni-neuron` plugin, served over vLLM-Omni's OpenPI WebSocket endpoint.

The package registers `NeuronDreamZeroPipeline` (`src/pipeline_dreamzero.py`) under vLLM-Omni's
`DreamZeroPipeline` architecture, so vLLM-Omni's `pipeline: dreamzero` stage topology,
observation transform and OpenPI endpoint apply unchanged. The model runs as compiled graphs
driven from the host (`src/model.py`): the TP-sharded UMT5 text encoder (`src/text_encoder.py`),
the CLIP image encoder (`src/image_encoder.py`), the Wan VAE encoder (`src/vae.py`), and the
TP-sharded causal Wan diffusion transformer (`src/transformer.py`) as a commit pass, which
returns the self-attention keys and values of clean frames, and a denoise pass, which takes them
and predicts the video and action velocities of the next chunk.

## Usage

Install the package from the repository root. Its `vllm_omni.general_plugins` entry point
registers the pipeline with vLLM-Omni in every process:

```bash
pip install contrib/models/dreamzero
```

Download the checkpoint and serve it with this folder's deploy config (TP 4 on one Trainium2
chip):

```bash
export MODEL_DIR="$HOME/DreamZero-DROID"
hf download GEAR-Dreams/DreamZero-DROID --local-dir "$MODEL_DIR"
export NEURON_SCRATCHPAD_PAGE_SIZE=2048
vllm serve "$MODEL_DIR" --omni \
  --deploy-config contrib/models/dreamzero/configs/dreamzero_tp4.yaml \
  --stage-init-timeout 3600 --init-timeout 3600
```

Connect an OpenPI client to the WebSocket endpoint. Each observation returns one `(24, 8)`
float32 action chunk (7 joint positions and the gripper position):

```python
import numpy as np
from openpi_client.websocket_client_policy import WebsocketClientPolicy

policy = WebsocketClientPolicy(host="ws://localhost:8000/v1/realtime/robot/openpi")
view = np.zeros((180, 320, 3), dtype=np.uint8)
obs = {
    "session_id": "episode-0",
    "observation/exterior_image_0_left": view,
    "observation/exterior_image_1_left": view,
    "observation/wrist_image_left": view,
    "observation/joint_position": np.zeros(7, dtype=np.float32),
    "observation/cartesian_position": np.zeros(6, dtype=np.float32),
    "observation/gripper_position": np.zeros(1, dtype=np.float32),
    "prompt": "pick up the red block and place it in the bin",
}
actions = policy.infer(obs)
```

- The checkpoint has no tokenizer. vLLM-Omni loads the tokenizer of
  [`google/umt5-xxl`](https://huggingface.co/google/umt5-xxl).
- A session (`session_id`) is a sequence of requests with one prompt. The pipeline keeps the
  state of `max_sessions` sessions on the device.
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

- <https://huggingface.co/GEAR-Dreams/DreamZero-DROID>

## Testing

Run the tests from the repository root with the package installed. Set `DREAMZERO_MODEL_PATH`
to a local checkpoint, or let the tests download `GEAR-Dreams/DreamZero-DROID`.

The integration test serves the model through vLLM-Omni on Neuron with this folder's deploy
config. It is a three-way comparison of the action chunks of one session against vLLM-Omni's
`DreamZeroPipeline` in FP32 and BF16 on CPU, at one sampler step per request:

```bash
python -m pytest contrib/models/dreamzero/test/integration/test_model.py -v -s
```

### Module test

Three-way accuracy of the Neuron diffusion transformer (TP1 and TP4) against vLLM-Omni's
`CausalWanModel` in FP32 and BF16 on CPU:

```bash
python -m pytest contrib/models/dreamzero/test/module/test_dreamzero_transformer.py -v -s
```

### Unit test

```bash
VLLM_NEURON_CPU_MODE=1 python -m pytest contrib/models/dreamzero/test/unit/ -v
```
