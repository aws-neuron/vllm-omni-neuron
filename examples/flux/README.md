# FLUX.1-dev text-to-image

`run.py` generates images with
[black-forest-labs/FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) through the
vLLM Omni `Omni` entrypoint on one `trn2.48xlarge` instance.

## Requirements

- One SSH-accessible `trn2.48xlarge` with the plugin installed as described in the
  [setup guide](../../docs/getting-started/setup-guide.md).
- Access to the gated FLUX.1-dev repository on Hugging Face (`huggingface-cli login` on the
  instance), or a local copy of the checkpoint passed with `--model-path`.
- About 60 GB of disk for the Hugging Face repository, plus compilation caches.

## Configuration

`flux_stage.yaml` runs every component on all 64 logical NeuronCores:

| Component | Placement |
|---|---|
| Transformer (19 double-stream + 38 single-stream blocks) | TP8 x CP8 (ring attention) |
| T5-XXL encoder | TP64 over all 64 ranks |
| CLIP-L encoder | replicated |
| VAE decoder | 512 px tiles distributed over 64 ranks |

Parameters and activations are BF16. The compiled batch is 1: a request with several outputs
loops over its images, so any number of prompts and outputs per prompt uses the same compiled
graphs. Height and width must be multiples of 64 and at least 512. 1024 and 2048 px are the
tested resolutions. The first request at a new resolution compiles that resolution's graphs;
later runs read the compilation cache.

## Run

On the instance (prefix with `docker exec <container>` when the plugin runs in a container):

```bash
python examples/flux/run.py --output fox.png
python examples/flux/run.py --height 2048 --width 2048 \
    --prompt "A lighthouse on a rocky cliff during a thunderstorm, oil painting" \
    --num-images-per-prompt 2 --output lighthouse.png
```

| Option | Default |
|---|---|
| `--model-path` | `black-forest-labs/FLUX.1-dev` |
| `--stage-config` | `flux_stage.yaml` beside the script |
| `--prompt` | a red fox on a mossy log |
| `--height`, `--width` | 1024 |
| `--num-inference-steps` | 28 |
| `--guidance-scale` | 3.5 (guidance embedding; FLUX.1-dev has no classifier-free guidance) |
| `--seed` | 42 |
| `--num-images-per-prompt` | 1; image `i` uses the `(i+1)`-th noise draw of the seeded generator, so the images differ |
| `--output` | `flux_output.png`; several images are saved as `<stem>_<i>.png` |

Negative prompts with `true_cfg_scale > 1` and latent output are not supported.

## MagCache

[MagCache](https://github.com/Zehong-Ma/MagCache) skips the transformer blocks on some denoising
steps and reuses the residual of the last full step. It is approximate, so it changes the image, and
it is off by default. Enable it in the stage config:

```yaml
    engine_args:
      cache_backend: mag_cache
      cache_config:  # optional; these are the defaults
        mag_threshold: 0.24
        mag_max_skip_steps: 5
        mag_retention_ratio: 0.1
```

A higher `mag_threshold` skips more steps. The defaults run 9 of 28 steps in full. Sizes that do not run
as three graphs per step (4096 px) run uncached, with a warning.

Start-up fails for unknown settings, values of a wrong type or out of range, `mag_ratios` and
`mag_calibrate`. Settings of other cache backends, and `num_inference_steps` (the request sets it), are
ignored with a warning.

### Short runs

The ratios were calibrated for 28 steps, and MagCache is not suited to much shorter runs. With the
defaults, a run of 5 steps computes only the first one and reuses its residual for the other four. Each
of these steps spans about seven calibrated ones, but the rule counts the ratio of only one of them: it
estimates an error of 0.19, below the threshold of 0.24, where all the ratios together give about 2.9.
Expect poor images; leave MagCache off, or lower the threshold (0.06 computes steps 1, 3 and 5 of 5).

| Steps, default settings | Original MagCache4FLUX | Here |
|---|---|---|
| 1 | fails, division by zero | computed; nothing to reuse |
| 2 to 4 | fails, skips the first step with no residual to reuse | first step computed, the others reused |
| 5 | first step computed, the others reused | the same |
| 6 and more | its schedule | the same |

Computing the first step in runs of 1 to 4 steps is an addition that avoids the failure, not a rule of
the original, and it does not make such runs accurate. A one-step run uses neither MagCache graph, so a
one-step CPU compile case does not build them.

### How it differs from vLLM-Omni's MagCache

The settings are those of vLLM-Omni's `mag_cache`, but its hooks do not run here. They replace the
`forward` of each transformer block, and on Neuron a compiled graph holds up to 19 blocks and calls them
without going through that `forward`: with vLLM-Omni's own backend the engine fails to start, or, given
explicit `mag_ratios`, runs uncached. So `vllm_omni_neuron/diffusion/cache/mag_cache.py` only checks the
settings and hands them to `NeuronFluxPipeline`, whose denoise loop picks the graphs of a full or a
reuse step.

The same settings also skip different steps, because this implementation follows the original
MagCache4FLUX: it uses the original's ratios and always recomputes calibrated step 11, while vLLM-Omni
0.32 has other FLUX.1 ratios and no such step. For 28 steps, with `F` a full step and `r` a reused one:

| `mag_threshold` | Neuron (original MagCache4FLUX) | Full | vLLM-Omni 0.32 | Full |
|---|---|---|---|---|
| 0.06 | `FFFFFrFrFrFFrrFrrrrFrrrFrFFF` | 15 | `FFFrFrFrFrFrrFrrFrrFrrrrFrrr` | 11 |
| 0.12 | `FFFrFrrFrrFFrrrrFrrrrrFrrFrF` | 11 | `FFFrFrFrrFrrFrrrFrrrFrrrrrFr` | 10 |
| 0.24 | `FFFrrFrrrFrFrrrrrFrrrrrFrrFr` | 9 | `FFFrrFrrrFrrrrFrrrrrFrrrrrFr` | 8 |
| 0.5 | `FFFrrrFrrrrFrrrrrFrrrrrFrrrr` | 7 | `FFFrrrFrrrrrFrrrrrFrrrrrFrrr` | 7 |

So compare images and speedups with a GPU run by schedule, not by threshold.

### Benchmark

`benchmark_magcache.py` compares uncached generation with MagCache at thresholds 0.06, 0.12, 0.24 and
0.5, at 1024 and 2048 px, with the same prompts, seed, guidance and steps. It needs all 64 logical
NeuronCores, so stop other Neuron jobs first. In the [setup guide](../../docs/getting-started/setup-guide.md)
environment, from the root of this checkout, reinstall the plugin after every source change:

```bash
python -m pip install --extra-index-url https://pip.repos.neuron.amazonaws.com .

# 1. One prompt at 1024 px, baseline and threshold 0.24; ends with SMOKE_TEST_OK
python examples/flux/benchmark_magcache.py --smoke-test --output-dir "$VLLM_OMNI_HOME/output/magcache-smoke"

# 2. The full sweep; rerun the same command after an interruption. --resume keeps the finished runs,
#    unless the settings, the NEFF cache, the stage config, the plugin or a package version changed
python examples/flux/benchmark_magcache.py --resume --output-dir "$VLLM_OMNI_HOME/output/magcache-bench"
```

SSIM and LPIPS need `torchmetrics[image]` and `torchvision`. Do not install them into the Neuron
environment, where pip can replace its `torch`. Copy the output directory to another machine and
add them to the results there; this needs no Neuron device. The LPIPS weights in torchmetrics 1.9 load
with torch 2.9 but not with 2.16:

```bash
python -m pip install "torch==2.9.*" torchvision "torchmetrics[image]" pillow numpy
python examples/flux/benchmark_magcache.py --evaluate-only --output-dir magcache-bench
```

A run that takes longer than `--run-timeout` (6 hours by default) is killed and ends the sweep.

| Output | Content |
|---|---|
| `summary.csv` | one row per size and configuration: latency, speedup, step counts, compilation, memory, quality |
| `results.json` | the same, plus every request, every image's quality and package versions |
| `images/<size>/<configuration>/` | the generated PNGs |
| `comparisons/` | all configurations side by side for each prompt and seed |
| `runs/<size>_<configuration>/worker.log` | the engine log |

How the values are measured:

- **Denoising** (`denoise_*`) starts when the text conditioning is ready and ends when the final
  latents are. **End to end** (`e2e_*`) is the wall time of the blocking `generate` call.
- **Compilation** (`compile_and_load_s`) is the first request minus the mean timed one. It includes
  loading, and depends on the NEFF cache. For cold numbers pass an empty `--neff-cache-dir`: the
  baseline then compiles every graph. The first MagCache run traces all graphs again, because traces are
  kept per `cache_backend`. It should then reuse the baseline's NEFFs and add only those of its two new
  graphs, which is not yet confirmed on a device: check `new_neffs`, the number of new cache entries.
- **Memory** (`rank0_hbm_gib`) is what rank 0 holds after a generation, not a peak. It is empty
  where the runtime does not report it.
- **Quality** is measured against the uncached image. A low score means a different image, not
  always a worse one: look at `comparisons/` too.
