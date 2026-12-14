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

