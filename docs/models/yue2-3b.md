---
myst:
  html_meta:
    description: "Model card for YuE2-3B text-to-music on AWS Trainium with the vLLM Omni Neuron plugin: the two-stage layout (AR stage on vLLM-Neuron, acoustic stage with NAR flow matching and VAE), configuration, measured timings and limitations."
    keywords: "YuE2, YuE2-3B, model card, text-to-music, audio, autoregressive, flow matching, NAR, VAE, vLLM Omni, Neuron, Trainium, trn2"
    content_type: "model-card"
    date-modified: "2026-12-13"
---

# YuE2-3B Model Card

## Introduction

[YuE2-3B](https://huggingface.co/m-a-p/YuE2-3B) is a text-to-music model from Multimodal
Art Projection. From a style description and lyrics it writes a chord-annotated ABC score,
then a song as 48 kHz stereo audio. The weights are **CC BY-NC 4.0** (non-commercial); this
plugin bundles none.

A song takes three steps over one Qwen3-class stack of 28 layers:

1. **AR**: the AR branch writes the ABC score, then one codec token per 40 ms frame.
2. **NAR**: the NAR branch turns those tokens into acoustic latents with a 32-step midpoint
   flow-matching ODE (64 evaluations), attending to the whole AR sequence.
3. **VAE**: a convolutional decoder turns the latents into audio.

vLLM-Omni runs all three inside one AR stage, with a model-owned sampler and CUDA graphs.
On Neuron the song is two stages, selected with `pipeline: yue2_neuron`:

| Stage | Type | What runs | Implementation |
|---|---|---|---|
| 0 | `llm_ar` | AR branch | vLLM-Neuron's `Qwen3ForCausalLM`. The AR branch is a plain Qwen3 decoder, so it serves the checkpoint unchanged and ignores the NAR tensors |
| 1 | `diffusion` | NAR + VAE | `NeuronYue2AcousticPipeline`, static graphs for one NeuronCore |

`vllm_omni_neuron.diffusion.models.yue2.stage_input.ar2acoustic` hands stage 0's tokens to
stage 1. Stage 0 is the first `llm_ar` stage in this plugin; see
[Limitations](#limitations) for what its worker does not provide.

**Compatible model checkpoints:**

| Model | Hugging Face | Hardware | Precision |
|-------|--------------|----------|-----------|
| YuE2-3B | [m-a-p/YuE2-3B](https://huggingface.co/m-a-p/YuE2-3B) with [m-a-p/YuE2-Vae](https://huggingface.co/m-a-p/YuE2-Vae) | Trn2 | BF16. The VAE decoder runs in FP32 |

This plugin runs YuE2-3B on the vLLM Omni version 0.32.0.

## Usage

```bash
python examples/yue2/run.py --model /models/YuE2-3B \
    --style "A melancholic lo-fi hip-hop track at 85 BPM in F minor" \
    --lyrics "[Verse]\nRain on the window" --output song.wav
```

The example sends two requests to one engine: the ABC phase (`modalities: ["text"]`, stage 0
only) and the semantic phase (`modalities: ["audio"]`, both stages). Pass `--abc-file` to
supply the score instead of generating it. Prompts are token ids built with vLLM-Omni's
`YuE2TextTokenizer` from the checkpoint's `qwen.tiktoken`.

## Configuration

`examples/yue2/yue2_stage.yaml` puts each stage on one NeuronCore.

| Key | Stage | Default | Meaning |
|---|---|---|---|
| `default_sampling_params.min_tokens`, `max_tokens` | 0 | 3750 | Codec frames stage 0 generates. Must equal `frames` |
| `max_model_len` | 0 | 8192 | AR context: text + ABC score + frames |
| `model_config.frames` | 1 | 3750 | Codec frames per clip, 25 per second (3750 = 2.5 minutes). Compiled into the graphs |
| `model_config.ar_bucket` | 1 | 8192 | Padded length of the AR sequence the NAR attends to |
| `model_config.vae_path` | 1 | `m-a-p/YuE2-Vae` | VAE checkpoint, a Hugging Face ID or a local directory |
| `model_config.layers_per_graph` | 1 | 7 | Transformer layers per compiled graph. One graph over all 28 layers of a 2.5-minute clip exceeds the compiler's instruction limit (`NCC_EBVF030`) |
| `model_config.attention` | 1 | `torch` | The NAR's velocity attention. `torch` is explicit matmul + mask + softmax; `flash` runs vLLM-Neuron's `flash_attention` (see below) |
| `model_config.query_tile` | 1 | 1024 | Attention rows per matmul, the `torch` attention only. Bounds the score tensor on a 12 GiB core (LNC 1) |
| `model_config.vae_window` | 1 | 160 | Latent frames per decoder call |

`NEURON_LOGICAL_NC_CONFIG` selects the core size for both stages: 1 (12 GiB) or 2 (two
physical cores as one, 24 GiB).

## How the acoustic stage is compiled

The NAR follows vLLM-Omni's `CachedNAR`: the AR sequence goes once through the AR branch and
each layer's K/V are kept (prefill), then every ODE evaluation runs the latent positions
through the NAR branch against `[cached AR K/V ; NAR K/V]` (velocity). For a NeuronCore:

- **Static shapes.** The clip length is fixed and the AR sequence is padded to `ar_bucket`.
- **Attention.** `attention: torch` writes it out: matmul, additive mask over the pad keys,
  softmax (FP32), matmul, tiled over the query rows, with the two query heads that share a
  K/V head stacked as rows of one matmul so K/V are not expanded. `attention: flash` hands
  the velocity attention to vLLM-Neuron's `flash_attention` instead, which covers the same
  three things natively: grouped-query attention without a copy, the AR cache as a prefix
  whose real length is a runtime tensor (`k_prior` / `prior_used_len`, so the pad keys are
  never read and need no mask), and an online softmax maximum. The prefill keeps the
  explicit causal attention.
- **Several graphs.** The stack is cut into groups of `layers_per_graph` layers, one
  prefill graph and one velocity graph per group.
- **Host side.** Embedding lookup, the timestep embedding, RoPE tables and the midpoint
  update.

The VAE decoder is vLLM-Omni's `YuE2VAE` decoder with weight norm folded into the weights,
compiled for a fixed window and applied window by window as `decode_tiled` does.

## Measurements

One trn2.48xlarge, one NeuronCore per stage, a 2.5-minute clip (3750 frames) with the model
card's `tonight-awake` example, `cot=full`, second request after compilation:

| | LNC 1 | LNC 2 |
|---|---|---|
| ABC phase | 36.1 s (2086 tokens) | 32.4 s (2380 tokens) |
| Semantic phase + NAR + VAE, `attention: torch` | 150.9 s | 99.3 s |

The ABC score is sampled, so its length differs between runs. Standalone, on one LNC 1
core, the NAR takes 82.1 s with `attention: torch` and 32.4 s with `attention: flash`, and
the VAE 3.4 s. The first request also compiles (about 8 minutes for the NAR graphs with
`torch`, 16 with `flash`, and 90 s for the VAE).

One velocity attention of this clip, measured on its own on one LNC 1 core: 49 ms with
`torch` and 11 ms with `flash`.

**Accuracy.** The `flash` attention against the `torch` one, same song and seed, over the
whole ODE: cosine 0.999968, relative L2 0.8%. On one velocity attention against an FP32
reference, `flash` is the closer of the two (cosine 0.999962 against 0.99983, relative L2
0.9% against 1.8%): the `torch` path normalizes each query tile separately.

The `torch` NAR against the same graphs with expanded K/V heads, same tokens and seed, on
Neuron: cosine 0.999967, relative L2 0.8%. That earlier version was compared with the
released FP32 CPU code on a 20 s clip: NAR cosine 0.99988 (relative L2 1.6%), VAE SNR
112.6 dB. No CPU reference was run at 2.5 minutes, and audio quality was not evaluated by
listening tests.

## Limitations

- **Fixed clip length.** Every request produces exactly `frames` frames; the model's own
  end-of-song token is not used. Another length needs another deployment (and compilation).
- **Sampler.** Stage 0 uses vLLM-Neuron's sampler, not YuE2's model-owned one: no phase
  mask over the vocabulary and no windowed repetition penalty, so the example validates each
  phase's tokens instead. There is no per-request seed for the AR tokens (`--seed` seeds the
  acoustic noise) and no paired CFG (`cot=off` is not offered).
- **AR worker.** `NeuronARWorker` serves token generation only. vLLM-Omni's GPU AR runner
  hooks (`model.sample`, `prepare_runner_inputs`, `make_omni_output`, hidden-state hand-off)
  are not available to `llm_ar` stages on Neuron.
- **Offline API only.** Verified with `Omni.generate`. The server starts, but
  `/v1/completions` does not take `modalities`, so the ABC phase cannot be requested on its
  own there, and `/v1/audio/speech` uses vLLM-Omni's YuE2 adapter for its one-stage pipeline.
- **One core per stage.** Replicas of either stage and TP for the NAR were not tested.
  With several acoustic workers on one instance, `attention: flash` needs a core pair per
  worker at LNC 1: two flash workers on the two cores of a pair do not both start
  (`TDRV:dma_ring_alloc Failed to allocate TX ring` for a `qSPSpillReload` queue), where
  `attention: torch` packs one worker per core. Measured with the standalone engine rather
  than through this plugin: one flash worker per pair starts reliably, and at LNC 2 the same
  pair runs the NAR in 17.3 s instead of 32.2 s.
- **One chunk.** Songs longer than the AR context (upstream's multi-chunk synthesis) are
  not supported.
