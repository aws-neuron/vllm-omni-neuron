# Contrib Model: Wan2.1 (Text-to-Video and Image-to-Video)

Wan2.1-T2V-14B and Wan2.1-I2V-14B (480P, 720P) on AWS Trainium with vLLM-Omni and the
`vllm-omni-neuron` plugin.

> **Note:** This is a community contribution and may have limited testing or
> performance optimization compared to the officially supported models. The
> compatibility matrix below records what was tested.

Wan2.1's DiT has the same architecture as one Wan2.2 A14B expert, so the model runs on
the plugin's Neuron Wan pipelines, with their DiT kernels, ring attention, parallel
layouts, text encoder and VAE:

- **T2V** runs on `NeuronWanPipeline` unchanged (single expert: the stage config sets
  `boundary_ratio: 0.0`, and only `transformer` is loaded).
- **I2V** runs on `NeuronWan21I2VPipeline` (`src/pipeline_wan21_i2v.py`), a subclass of
  `NeuronWanI2VPipeline`. It adds Wan2.1's CLIP image conditioning, with the CLIP
  ViT-H/14 vision tower compiled for Neuron and TP-sharded (`src/clip_vision_encoder.py`).

## Usage

Install the package from the repository root. Its `vllm_omni.general_plugins` entry
point registers the Wan2.1 pipeline classes (`WanPipeline`, `WanImageToVideoPipeline`)
with vLLM-Omni in every process:

```bash
pip install contrib/models/wan21
```

Then run the plugin's Wan example scripts with a Wan2.1 checkpoint and one of this
folder's stage configs. Text-to-video at 480p (81 frames, 40 steps):

```bash
python examples/wan22/run.py \
  --model-path Wan-AI/Wan2.1-T2V-14B-Diffusers \
  --stage-config contrib/models/wan21/configs/wan21_t2v_stage_tp4cp8cfg2.yaml \
  --num-frames 81 --height 480 --width 832 --guidance-scale 5.0 \
  --prompt "A fluffy orange cat walking gracefully across a sunny garden path, high quality, detailed" \
  --output wan21_t2v_480p.mp4
```

Image-to-video at 480p:

```bash
python examples/wan22/run_i2v.py \
  --model-path Wan-AI/Wan2.1-I2V-14B-480P-Diffusers \
  --stage-config contrib/models/wan21/configs/wan21_i2v_stage_tp4cp8cfg2.yaml \
  --image examples/wan22/i2v_input.JPG \
  --num-frames 81 --height 480 --width 832 --guidance-scale 5.0 \
  --prompt "Summer beach vacation style, a white cat wearing sunglasses sits on a surfboard." \
  --output wan21_i2v_480p.mp4
```

Stage configs, all on the 64 NeuronCores of one `trn2.48xlarge`:

| Resolution (W × H) | T2V config | I2V config (checkpoint) |
|---|---|---|
| 832 × 480 | `wan21_t2v_stage_tp4cp8cfg2.yaml` | `wan21_i2v_stage_tp4cp8cfg2.yaml` (480P) |
| 1280 × 720 | `wan21_t2v_stage_tp8cp4cfg2_720p.yaml` | `wan21_i2v_stage_tp8cp4cfg2_720p.yaml` (720P) |
| 1920 × 1088 | `wan21_t2v_stage_tp4cp8cfg2_1080p.yaml` | `wan21_i2v_stage_tp4cp8cfg2_1080p.yaml` (720P) |

- The video height must be a multiple of 16. Use 1088 for 1080p.
- At 1080p only TP4 layouts run: TP8 gives 5 heads per rank, which the ring attention
  kernel cannot split over LNC2.
- The first compilation takes about 10 minutes at 480p and 20 minutes at 720p; later
  runs hit the compile cache.
- I2V does not support the `--dev` shape (128 × 208): the last tile of the tiled VAE
  image encode is narrower than the blend width. Run I2V at its real resolutions.

## Compatibility Matrix

| Instance / SDK version | 2.33 (vLLM 0.29, vLLM-Omni 0.29) | 2.32 and earlier |
| ---------------------- | -------------------------------- | ---------------- |
| Trn3                   | Not tested                       | Not tested       |
| Trn2                   | Working                          | Not tested       |

Measured on `trn2.48xlarge` at 480p (832 × 480), 81 frames, 40 steps, guidance scale
5.0, BF16, CFG on: T2V 38.9 s end to end (DiT 36.0 s), I2V 37.3 s. Latency varies by
about ±10 % across instances.

## Example Checkpoints

- <https://huggingface.co/Wan-AI/Wan2.1-T2V-14B-Diffusers>
- <https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P-Diffusers>
- <https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-720P-Diffusers>

## Testing

Run the tests from the repository root with the package installed. Set
`WAN21_T2V_MODEL_PATH` / `WAN21_I2V_MODEL_PATH` to local checkpoints, or let the tests
download them from the model bucket.

The module and integration tests use the plugin's test tree (`test/`), so run them from a
repository checkout:

- `test/neuron/conftest.py`: `init_omni`, `assert_neuron_cores`, and the hardware-test
  fixtures, which the `conftest.py` files in `test/module/` and `test/integration/`
  import by name, including private ones (`_worker_pool_cleanup`,
  `_release_cores_at_session_end`, `_allocate_neuron_cores_for_xdist`,
  `_isolate_compile_caches`, `_set_neuron_test_defaults`).
- `test/utils/accuracy/video_golden.py`: the golden-video SSIM check.
- `test/utils/fsx_utils/model_path.py` and `test/utils/s3_utils/download.py`: checkpoint
  resolution and download.

These tests are not in the CI manifest, so a rename in those files breaks them without a
CI failure. Re-run them after changing these files.

The integration test serves the model through vLLM-Omni on Neuron. Every case rejects a
degenerate video, and the 81-frame cases compare per-frame SSIM against a cached golden
video (threshold 0.85; the first run records the golden):

```bash
python -m pytest contrib/models/wan21/test/integration/test_model.py -v -s -k "tiny"
python -m pytest contrib/models/wan21/test/integration/test_model.py -v -s -k "480p"
```

### Module test

Three-way accuracy of the Neuron CLIP vision encoder (TP4 and TP8, 8 images) against the
diffusers CLIP model in FP32 and BF16 on CPU:

```bash
python -m pytest contrib/models/wan21/test/module/test_clip_vision_encoder.py -v -s
```

### Unit test

```bash
VLLM_NEURON_CPU_MODE=1 python -m pytest contrib/models/wan21/test/unit/ -v
```
