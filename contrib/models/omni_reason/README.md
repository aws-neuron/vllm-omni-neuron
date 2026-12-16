# Contrib Model: Omni-Reason-1 (Video-to-Video)

[Omni-Reason-1](https://github.com/hokindeng/omni-reason) on AWS Trainium with vLLM-Omni and the
`vllm-omni-neuron` plugin. Omni-Reason-1 is a 13B video-to-video diffusion transformer derived from
LTX-2.3: it takes a source video and an instruction, with optional reference images or videos, and
returns a video answer.

> **Note:** This is a community contribution and may have limited testing or performance
> optimization compared to the officially supported models. The compatibility matrix below records
> what was tested.

The DiT is built from vLLM-Omni's LTX-2 layers (`LTX2Attention`, `LTX2FeedForward`, split RoPE, the
global Q/K norm and the per-head gate). Omni-Reason-1's differences from the LTX-2 pipeline are
implemented in this folder:

| Omni-Reason-1 feature | Implementation (`src/`) |
|---|---|
| Packed conditioning `[reference \| source \| target]`, per-token timesteps (0 on conditions) | the reference packer and sampler (`omni_reason` package), `pipeline_omni_reason.py` |
| Structural embedding (role, role position, alignment, modality); 128 tiled text-padding registers; video only, no audio | `omni_reason_transformer.py` |
| Boolean self-attention mask that isolates the conditions from the target | `omni_reason_attention.py`: nkilib `attention_cte` with per-query key bounds |
| Gemma-3 text encoder, video VAE | on Neuron, reusing the plugin's LTX-2 Gemma (`ltx2_gemma_te`) and piecewise VAE (`ltx2_neuron_vae`): `omni_reason_text.py`, `omni_reason_vae.py` |

**Masked self-attention.** Each row of Omni-Reason's mask is one contiguous key interval (condition
rows attend the condition keys, target rows attend every key), which is what `attention_cte` takes as
`bound_min` / `bound_max`. The pipeline derives the intervals from the packed mask on the host once
per request and passes them in `AttentionMetadata.extra["kv_bounds"]`; the dense mask stays on
`AttentionMetadata.attn_mask` for every non-kernel path (CPU, fp32).

## Usage

This package needs the plugin's stage topology for `OmniReasonPipeline` (added to
`vllm_omni_neuron/diffusion/pipeline_topologies.py` in its own PR). Install the plugin from a checkout
that has it, the Omni-Reason reference package (packer, scheduler, VAE and text-connector modules),
and this package:

```bash
pip install -e .                                   # vllm-omni-neuron, from the repository root
git clone https://github.com/hokindeng/omni-reason.git
pip install --no-deps -e omni-reason               # the omni_reason package (model/)
pip install contrib/models/omni_reason
hf download Omni-Reason/Omni-Reason-1 --revision ad7ecffded453e2d09ede20fa0dc013bcf39ffd4 \
  --local-dir Omni-Reason-1
```

Serve with one of this folder's stage configs:

```bash
export NEURON_LOGICAL_NC_CONFIG=2 VLLM_NEURON_BACKEND=neuron_native VLLM_NEURON_LIBTORCH_NEURONX_LITE=1 \
       VLLM_NEURON_DISABLE_GRAPH_CAPTURE_BACKEND=1
vllm serve Omni-Reason-1 --omni --host 127.0.0.1 --port 8091 \
  --deploy-config contrib/models/omni_reason/configs/omni_reason_stage_tp4.yaml \
  --stage-init-timeout 3600 --init-timeout 3600
```

The release's examples (`Omni-Reason-1/examples/`; instructions in
`omni-reason/model/omni_reason/resources/examples.json`):

```bash
# Instruction + source video, 49 frames
curl --fail-with-body -X POST http://localhost:8091/v1/videos/sync \
  -F "prompt=<robot instruction>" -F "input_references=@Omni-Reason-1/examples/robot/input.mp4" \
  -F "width=448" -F "height=256" -F "num_frames=49" -F "num_inference_steps=50" \
  -F "guidance_scale=1.5" -F "seed=42" -F "fps=24" -o answer.mp4

# Source video + reference image, 25 frames
curl --fail-with-body -X POST http://localhost:8091/v1/videos/sync \
  -F "prompt=<colorization instruction>" \
  -F "input_references=@Omni-Reason-1/examples/colorization-bbb/input.mp4" \
  -F "input_references=@Omni-Reason-1/examples/colorization-bbb/reference.png" \
  -F 'extra_params={"num_sources": 1}' \
  -F "width=448" -F "height=256" -F "num_frames=25" -F "num_inference_steps=50" -F "seed=42" -o answer.mp4
```

Request fields:

- Send videos with `input_references`: it keeps each upload as the original file, which the
  Omni-Reason media loader resamples to 24 fps as the reference does (`input_reference` decodes a video
  into frames at its native rate).
- `extra_params={"num_sources": N}` marks the first N uploaded videos as sources and the rest as
  reference videos; images are always references.
- `num_frames` is the answer length (8n+1); `width` / `height` the bucket (multiples of 32). The
  sequence packs to 1,008, 2,704 or 3,696 tokens; longer requests are rejected, as in the reference.
- `extra_params` also takes the reference's windows `source_frames`, `reference_frames`,
  `source_start`, `reference_start`.

Stage configs:

| Config | Chips | Layout |
|---|---|---|
| `omni_reason_stage_tp4.yaml` | 1 (4 NeuronCores) | TP4, sequential CFG |
| `omni_reason_stage_tp4cfg2.yaml` | 2 (8 NeuronCores) | TP4 per chip, CFG-parallel |

`model_config` keys: `video_vae` (`neuron` / `host`), `text_device` (`neuron` / `host`), `warmup`
(request shapes `[frames, reference videos, reference images]` compiled at startup; `""` skips it, and
the first request at each shape compiles instead, about 2 minutes), `optimization` (`reuse`, the
reference sampler; `fast`, opt-in prefix reuse of the clean condition K/V in the unconditioned pass,
one chip only) and `ffn` (`torch`; `nki` / `nki_fp8` use the plugin's `hf_ffn` kernel). `fast` and
`ffn: nki_fp8` change the numerics.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM 0.32, vLLM-Omni 0.32) | 2.33 and earlier |
|---|---|---|
| Trn3 | Not tested | Not tested |
| Trn2 | Working | Not tested |

Tested on the SDK 2.34 DLAMI (`Deep Learning AMI Neuron (Ubuntu 24.04) SDK 2.34.0 20261203`),
vllm-omni-neuron 0.32.0.0.3.0, release revision `ad7ecff`, `trn2.48xlarge` (one and two chips).
Warm requests, `/v1/videos/sync` / `Omni.generate`, 256 × 448, 50 steps, CFG 1.5, BF16:

| Request | Tokens | 1 chip (`tp4`) | 2 chips (`tp4cfg2`) |
|---|---|---|---|
| source video + reference image, 25 frames | 1,008 | 14.1 s (DiT 12.3 s) | 9.4 s (DiT 7.4 s) |
| source video, 49 frames | 2,704 | 29.5 s (DiT 27.8 s) | 18.0 s (DiT 16.3 s) |
| source video, 97 frames | 3,696 | 42.8 s (DiT 38.8 s) | 26.4 s (DiT 22.5 s) |

Server startup with the default warm-up is about 7 minutes (model load, then the three request
shapes compile); later starts reuse the compile cache.

## Example Checkpoints

- <https://huggingface.co/Omni-Reason/Omni-Reason-1> (revision `ad7ecffded453e2d09ede20fa0dc013bcf39ffd4`)

## Testing

Install the packages as in [Usage](#usage) and run the tests from the repository root.

### Integration test

Serves the release's examples through vLLM-Omni with both stage configs and compares each decoded
video with the answer of the authors' own Trainium runner (an independent implementation: PyTorch
Native, `model/Dockerfile.neuron` + `model/neuron.sh` in the Omni-Reason repository) for the same
inputs, seed and settings. It passes at PSNR >= 33 dB and requires repeated requests to be
bit-identical. Record the references once (`omni-reason` checkout, the release in
`work/model-assets`):

```bash
docker build -f model/Dockerfile.neuron -t omni-reason-neuron:1.0.0 .
for spec in "colorization_25 --example colorization --frames 25" "robot_49 --example robot --frames 49" \
            "robot_97 --example robot --frames 97"; do
  set -- $spec; n=$1; shift
  bash model/neuron.sh "$PWD/work" 0 "$@" --output /work/ref_$n --offline
  cp work/ref_$n/sample_000.mp4 work/refs/$n.mp4
done
```

Then:

```bash
OMNI_REASON_MODEL_PATH=/path/to/Omni-Reason-1 OMNI_REASON_REFERENCE_DIR=/path/to/work/refs \
  python -m pytest contrib/models/omni_reason/test/integration/test_model.py -v -s
```

Result on SDK 2.34 (`trn2.48xlarge`):

| Request | 1 chip | 2 chips |
|---|---|---|
| colorization, 25 frames | 37.28 dB | 37.28 dB |
| robot, 49 frames | 38.63 dB | 38.66 dB |
| robot, 97 frames | 38.48 dB | 38.52 dB |

The packed inputs to the DiT are bit-identical to the reference runner's; the remaining difference is
bf16 kernel rounding.

### Module tests

The bounded `attention_cte` against a dense-mask SDPA in fp32 at the three sequence lengths (on
Neuron; measured rel-L2 0.0028, bf16 SDPA floor 0.0022-0.0023), and this package's transformer
against the reference `VideoDiT` in fp32 on CPU (same weights; rel-L2 below 1e-5):

```bash
NEURON_RT_VISIBLE_CORES=0 python -m pytest contrib/models/omni_reason/test/module/test_bounded_attention.py -v -s
VLLM_NEURON_CPU_MODE=1 python -m pytest contrib/models/omni_reason/test/module/test_transformer_cpu.py -v
```

### Unit tests

```bash
VLLM_NEURON_CPU_MODE=1 python -m pytest contrib/models/omni_reason/test/unit/ -v
```

## Known limitations

- One request at a time per stage (`max_num_seqs: 1`). For more throughput, run one server per chip
  on disjoint `devices`.
- Layouts: TP4 per chip, sequential CFG on one chip or CFG-parallel on two. The reference's context
  parallelism (4-16 chips) is not ported.
- `NEURON_LOGICAL_NC_CONFIG=2` only (the attention launch supports LNC=2).
- Resolution: the release's 256 × 448 bucket was tested.
- Still-image references are encoded by the VAE on the host (about 0.1 s); video inputs on Neuron.
- `tools/` builds the release's inherited components (VAE, text connectors, Gemma-3 text encoder)
  and an LTX-2.3 base transformer in the release layout from the public LTX-2.3 and Gemma-3-12B
  checkpoints, for testing without the release weights.
