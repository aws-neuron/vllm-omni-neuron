# HunyuanVideo-1.5 (T2V) — Generation Example

`run.py` generates a video from a text prompt on AWS Trainium through the vLLM **Omni** engine
(offline), using the Neuron pipeline `NeuronHunyuanVideoPipeline`
(`vllm_omni_neuron/diffusion/models/hunyuan_video_1_5/pipeline_hunyuan_video_1_5.py`).

## Prerequisites

- A **Trn2** (`trn2.48xlarge`) or **Trn3** host with 64 logical NeuronCores (LNC=2), and the plugin
  installed as in the [setup guide](../../docs/getting-started/setup-guide.md), which covers the
  image, driver, container and the Cosmos stub the install needs.
- `/dev/shm` with room for the staged text encoder, about 17.8 GiB, on top of the setup guide's
  `--shm-size=2g` (for example `--shm-size=20g`). A too-small `/dev/shm` fails the first request, not
  startup, and a killed run leaves its copy behind; see the
  [model card](../../docs/models/hunyuanvideo-1-5.md#known-limitations).
- A HunyuanVideo-1.5 checkpoint in the **diffusers layout**, in the local HF cache or a local
  directory; see [Checkpoint](#checkpoint). Nothing is downloaded at run time.

## Quick start

```bash
# Quick check: 5 frames, 3 steps (default variant 480p_t2v_distilled)
python examples/hunyuan/run.py --frames 5 --steps 3 --output hy_short.mp4

# Full render: 848x480, 121 frames, 50 steps
python examples/hunyuan/run.py \
  --prompt "A red fox trotting through a snowy forest at sunrise" \
  --output hy_full.mp4

# 720p (CFG variant) on the CFG-parallel layout
python examples/hunyuan/run.py --variant 720p_t2v --height 720 --width 1280 \
  --stage-config hunyuan_stage_tp4cp8cfg2_121f.yaml --output hy_720p.mp4
```

The output is an `.mp4` at 24 fps.

## Checkpoint

The pipeline loads a diffusers-layout checkpoint: `model_index.json` plus the `transformer/`,
`text_encoder/`, `text_encoder_2/`, `tokenizer/`, `tokenizer_2/`, `vae/`, `scheduler/` and `guider/`
subfolders.

- **`--variant`** (default `480p_t2v_distilled`) maps to a repo id (table below), which must already
  be in the local HF cache, for example from `huggingface_hub.snapshot_download`. Otherwise the run
  fails with `checkpoint '<repo id>' is not in the local HF cache, and nothing is downloaded here.`
- **`--model-path`** takes a local checkpoint directory (or a repo id in the local HF cache) and
  overrides `--variant`.

| `--variant` | Repo id | Guidance |
|---|---|---|
| `480p_t2v_distilled` | `hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v_distilled` | CFG-distilled (1.0) |
| `480p_t2v` | `hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v` | CFG (6.0) |
| `720p_t2v` | `hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-720p_t2v` | CFG (6.0) |

There is no distilled 720p text-to-video variant.

## Flags

| Flag | Default | Meaning |
|---|---|---|
| `--stage-config` | `hunyuan_stage_tp4cp16_121f.yaml` | a path, or a bare file name resolved next to `run.py` |
| `--variant` | `480p_t2v_distilled` | `480p_t2v_distilled`, `480p_t2v` or `720p_t2v`; selects the checkpoint |
| `--model-path` | none | local checkpoint directory (or cached repo id); overrides `--variant` |
| `--prompt` | `"A fluffy black tiger walking across a sunny garden path"` | text prompt; repeat the flag to render several prompts in one engine, each written with a `_pNN` suffix |
| `--negative-prompt` | none | used only when guidance is on (the CFG variants); when unset, upstream encodes `""` |
| `--guidance-scale` | the checkpoint's | read from `guider/guider_config.json`: `1.0` distilled, `6.0` CFG |
| `--frames` / `--num-frames` | stage config, else 121 | frames to generate; `4k + 1` |
| `--height` / `--width` | stage config, else 480 / 848 | output size, multiples of 16; use `720` / `1280` with `720p_t2v` |
| `--steps` / `--num-inference-steps` | 50 | denoising steps (the stage config's `num_inference_steps`) |
| `--fps` | 24 | fps of the written mp4 |
| `--seed` | 42 | RNG seed |
| `--output` | `hunyuan_omni.mp4` | output path |
| `--platform-target` | auto-detect | `trn2` or `trn3`; sets `NEURON_PLATFORM_TARGET_OVERRIDE` (overriding an exported value), for when the runtime cannot detect the platform |
| `--num-layers` | 54 (all) | build the DiT with fewer blocks for profiling; the output is **not** a valid render |
| `--profile` | off | after the first generation (which includes compilation and loading), time `--repeat` more and print `LATENCY` (mean, min, max, per step) |
| `--repeat` | 1 | timed generations per prompt under `--profile` |
| `--save-frames` | none | also `torch.save` the frames as `(T, C, H, W)` float in `[0, 1]`, for reference comparison and TeaCache calibration |

Parallelism is set by the stage config, not a flag.

`run.py` applies the `HUNYUAN15_T2V` env profile (`vllm_omni_neuron/env_profiles.py`). It sets `NEURON_LOGICAL_NC_CONFIG=2`, `NEURON_SCRATCHPAD_PAGE_SIZE=2048`,
`VLLM_NEURON_COMPILATION_TIMEOUT=1800`, `TORCH_NEURONX_DISABLE_FALLBACK_EXECUTION=1` (a graph that fails to
compile or run raises instead of falling back to running uncompiled; Lite already defaults it to 1) and
`VLLM_SLEEP_WHEN_IDLE=1`. Unless they are already set,
it also sets `VLLM_NEURON_BACKEND=neuron_native`, `TORCH_NEURONX_NEFF_CACHE_LOCK_TIMEOUT=3600` and per-rank
OMP/MKL thread caps. It does not set `NEURON_CC_FLAGS`: every Hunyuan graph passes its own
neuronx-cc flags.

The CP degree is set with `ring_degree` in `parallel_config`; attention runs as ring attention
whenever it is above 1, and `engine_args.model_config.enable_ring_attention: false` selects K/V
all-gather instead. See the [model card](../../docs/models/hunyuanvideo-1-5.md#recommended-configuration).

## Stage config

Every config uses 64 cores (`devices: "0-63"`), `bfloat16` and 50 steps.

| File | TP | CP | CFG | Use with |
|---|---|---|---|---|
| `hunyuan_stage_tp4cp16_121f.yaml` (default) | 4 | 16 | 1 | `480p_t2v_distilled` |
| `hunyuan_stage_tp4cp8cfg2_121f.yaml` | 4 | 8 | 2 | `480p_t2v`, `720p_t2v` (not the distilled variant) |
| `hunyuan_stage_tp4cp16_121f_teacache.yaml` | 4 | 16 | 1 | TeaCache: `480p_t2v_distilled`, 848x480, 121 frames |
| `hunyuan_stage_tp4cp8cfg2_121f_teacache_480p.yaml` | 4 | 8 | 2 | TeaCache: `480p_t2v`, 848x480, 121 frames |
| `hunyuan_stage_tp4cp8cfg2_121f_teacache_720p.yaml` | 4 | 8 | 2 | TeaCache: `720p_t2v`, 1280x720, 121 frames |

- CP is `ring_degree` in `parallel_config` and CFG parallelism is `cfg_parallel_size`. With CP > 1,
  attention runs as ring attention.
- The CP16 configs set `runtime.env.NEURON_RT_CC_CHUNK_SIZE: "16777216"`; the CFG-parallel configs
  keep the runtime default.
- The DiT always compiles per block; under the Lite runtime the text encoders always run compiled.

### Diffusion caching (TeaCache)

TeaCache is a stage-config setting, not a CLI flag: `cache_backend: tea_cache` plus a `cache_config`
with `rel_l1_thresh` and five `coefficients`. While the accumulated change in the DiT's modulated input
stays below `rel_l1_thresh`, a step skips the transformer blocks and reuses the residual of the last
step that ran them, so the output differs from an uncached run.

The coefficients and threshold are calibrated for one variant and geometry and do not transfer; the
coefficients define the units of `rel_l1_thresh`.

Each shipped TeaCache config is tested end to end against an uncached render: mean SSIM ≥ 0.85 and
every frame ≥ 0.75.

## Notes

- The first run compiles the Neuron graphs; later runs reuse the compile cache.
