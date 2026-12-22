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

## Diffusion caching (Spectrum)

`flux_stage_spectrum.yaml` is `flux_stage.yaml` plus `cache_backend: spectrum`. Spectrum runs the
transformer blocks on a fixed subset of the denoise steps and forecasts the output of the last
single-stream block on the others, so the output differs from an uncached run. With the defaults
and 28 steps the blocks run on 11 steps: 0-4, 6, 8, 11, 15, 20 and 25. The `spectrum_*` keys are
described in [`examples/hunyuan/README.md`](../hunyuan/README.md#diffusion-caching-spectrum).

```bash
python examples/flux/run.py --stage-config examples/flux/flux_stage_spectrum.yaml --output fox.png
```

A step that runs the blocks launches as many graphs as a step without Spectrum, and its tail graph
also returns the last single-stream block's output. A step that skips the blocks launches one graph:
the forecast, the output projection and the Euler update. The first request compiles these two
graphs too. A request with several images restarts the schedule for each image. Rank 0 prints one
`SPECTRUM_SUMMARY` line per image with the steps that ran the blocks.

Status: checked without a device, on a small DiT with random weights in CPU mode, where a step
that runs the blocks gives the output of `forward` exactly. A whole request with Spectrum also
passed CPU compile mode (`VLLM_NEURON_CPU_COMPILE=1`, see the features guide) in a small layout,
TP4 x CP2 with the DiT cut to 2 double and 4 single blocks at 512x512: the blocks ran on the 11
planned steps, nothing read a device value on the host, and the tail and skip graphs compiled to
NEFFs on all 8 ranks. TP8 x CP8 and the full depth were not compiled. The algorithm was also checked on GPUs, on
upstream vLLM-Omni's FLUX.1-dev with the reference adapter in `test/reference/spectrum_gpu`: with
every step set to run the blocks the image equals an uncached run exactly, the blocks ran on the 11
planned steps, and with the defaults the SSIM against the uncached image was 0.95 and 0.94 for two
seeds at 1024x1024. Those numbers describe the algorithm on this model; they are not Neuron results.
Not yet run on Neuron.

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

