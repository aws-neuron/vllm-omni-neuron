# SPDX-License-Identifier: Apache-2.0
"""Environment variables of vLLM Omni Neuron.

The module reads each variable when code accesses it. New variables use the
VLLM_OMNI_NEURON_ prefix.
"""

import os
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    # Logical NeuronCore count. It sets both the compiler LNC and the NKI kernel launch degree.
    NEURON_LOGICAL_NC_CONFIG: int | None = None
    # Legacy name. Use the VLLM_OMNI_NEURON_ prefix for a new variable.
    VLLM_NEURON_LIBTORCH_NEURONX_LITE: bool = False
    # Resolutions the Diffusers adapter compiles at startup and accepts, as "HxW[,HxW...]".
    # The first entry is the default for requests that omit height or width.
    VLLM_OMNI_NEURON_DIFFUSERS_RESOLUTIONS: list[tuple[int, int]] = [(256, 256)]
    # If 1, a kernel gate that reports through kernels/kernel_choice.py raises
    # NkiKernelRequiredError when it takes its torch fallback. A fallback that the gate
    # marks by design does not raise.
    VLLM_OMNI_NEURON_REQUIRE_NKI_KERNELS: bool = False
    # HunyuanVideo-1.5 debug knobs (unset = off). TEACACHE_COLLECT names the directory the TeaCache
    # calibration collector writes to; _STEPS is the forwards per trajectory, _TAG the file-name tag;
    # DUMP_*_LATENTS are torch.save paths for the initial / final denoise latents (pipeline-accuracy test).
    VLLM_OMNI_NEURON_HY_TEACACHE_COLLECT: str | None = None
    VLLM_OMNI_NEURON_HY_TEACACHE_COLLECT_STEPS: str | None = None
    VLLM_OMNI_NEURON_HY_TEACACHE_COLLECT_TAG: str | None = None
    VLLM_OMNI_NEURON_HY_DUMP_INIT_LATENTS: str | None = None
    VLLM_OMNI_NEURON_HY_DUMP_FINAL_LATENTS: str | None = None
    # HunyuanVideo-1.5 VAE: gather the decoded tiles to rank 0 through /dev/shm. Set 0 to gather
    # them on the device instead; if any rank sets 0, every rank gathers on the device.
    VLLM_OMNI_NEURON_HY_VAE_HOST_GATHER: bool = True
    # --- LTX-2: operational settings ---
    # The ranks that decode no video tile, for example "0,32-47" ("" for none). Unset: see
    # ltx2_neuron_vae.default_skip_ranks.
    VLLM_OMNI_NEURON_LTX2_VAE_SKIP_RANKS: str | None = None
    # The video decoder pieces that run as frame bands, as key:bands pairs, for example
    # "256@40x40:2,tail@80x80:2" ("" for none). Unset: see ltx2_neuron_vae.DEFAULT_FRAME_BANDS.
    VLLM_OMNI_NEURON_LTX2_VAE_FRAME_BANDS: str | None = None
    # Free the module attention weights that the fused kernels replace. Unset: on for trn2
    # (24 GiB HBM for each core) and for the two-stage pipeline, off for the others.
    VLLM_OMNI_NEURON_LTX2_RELEASE_FUSED_WEIGHTS: bool | None = None
    # With the host text encoder, load Gemma and encode the prompt on each rank. Unset: one
    # rank encodes and broadcasts the result.
    VLLM_OMNI_NEURON_LTX2_ENCODE_ON_EVERY_RANK: bool = False
    # Compile the Neuron audio decode stages on all ranks in parallel on the first decode.
    # Set 0 to compile and decode the audio on rank 0 only.
    VLLM_OMNI_NEURON_LTX2_AUDIO_PARALLEL_COMPILE: bool = True
    # Decode the audio on the last rank while the other ranks decode the video tiles. It
    # needs the parallel compile. Set 0 to decode the audio on rank 0 after the video.
    VLLM_OMNI_NEURON_LTX2_AUDIO_OVERLAP: bool = True
    # The helper ranks that run resblock chains of the vocoder for the audio rank, for example
    # "62". It needs the audio overlap. "" or "0" turns the split off. Unset: "62" on trn2 at
    # 64 ranks, else no split. A rank in 32-47 is opt-in: no run measured its device
    # memory with the chain NEFFs. See ltx2_neuron_audio.audio_split_ranks.
    VLLM_OMNI_NEURON_LTX2_AUDIO_SPLIT_RANKS: str | None = None
    # A vocoder level with fewer samples than this keeps its chains on the audio rank. Give an
    # integer above 0. Unset: 20000. See ltx2_neuron_audio.split_min_len.
    VLLM_OMNI_NEURON_LTX2_AUDIO_SPLIT_MIN_LEN: str | None = None
    # The form of the anti-aliased vocoder activations. "1" (the default) uses the polyphase
    # form for each act-only stage. "split" uses the polyphase form for each activation, with
    # act-only and conv-only stages, and it adds about 250 stages to compile. "0" uses the
    # zero-insert form. On the CPU, the modes give the same waveform, bit for bit. For the
    # measurements on the device, see ltx2_neuron_audio.polyphase_mode.
    VLLM_OMNI_NEURON_LTX2_AUDIO_POLYPHASE: str = "1"
    # --- LTX-2: the prompt cache. On by default. ---
    # Use the prompt contexts of the previous request again when the prompts and the encode
    # settings are the same. The text encode then does not run. This applies to the Neuron
    # text encoder. Set 0 to encode the prompts of each request.
    # The pipeline reads the value at load. Set the same value on each rank.
    VLLM_OMNI_NEURON_LTX2_PROMPT_CACHE: bool = True
    # --- LTX-2: the video output transport after the Neuron tile decode. On by default. ---
    # The uint8 video goes from the worker to the engine in its shared-memory segment, with
    # no copy. Set 0 to copy the video as upstream does.
    VLLM_OMNI_NEURON_LTX2_ZERO_COPY_OUTPUT: bool = True
    # --- LTX-2: DiT precision (see ltx2_precision.py) ---
    # "auto" (the default), "bf16" or "fp8". "auto" is fp8 for one stage and bf16 for two-stage.
    VLLM_OMNI_NEURON_LTX2_DIT_PRECISION: str = "auto"
    # Set the precision of one path: 1 for fp8, 0 for bf16. Unset: follow the DiT precision.
    VLLM_OMNI_NEURON_LTX2_FFN_FP8: bool | None = None
    VLLM_OMNI_NEURON_LTX2_QKV_FP8: bool | None = None
    # --- LTX-2: experiments that change the numerics, for a measurement ---
    # Run the Gemma text encoder with fp32 weights (Neuron or host). The default is bf16 on
    # Neuron and the pipeline dtype on the host. On trn2, fp32 weights do not fit next to
    # the DiT.
    VLLM_OMNI_NEURON_LTX2_GEMMA_FP32: bool = False
    # --- LTX-2: diagnostics. These do not change the output. ---
    # Log the time of each step phase. Read at import. The waits make each step slower.
    VLLM_OMNI_NEURON_LTX2_TIME_DIT_STEPS: bool = False
    # Save each new video and audio latent in this directory, one for each denoise step.
    VLLM_OMNI_NEURON_LTX2_TRAJ_DUMP_DIR: str | None = None
    # Capture a runtime profile of PROFILE_NUM_CALLS DiT calls from call PROFILE_FROM_CALL
    # in this directory. PROFILE_RANKS is a comma-separated rank set. Unset: all ranks.
    VLLM_OMNI_NEURON_LTX2_PROFILE_DIR: str | None = None
    VLLM_OMNI_NEURON_LTX2_PROFILE_FROM_CALL: int = 6
    VLLM_OMNI_NEURON_LTX2_PROFILE_NUM_CALLS: int = 2
    VLLM_OMNI_NEURON_LTX2_PROFILE_RANKS: str | None = None
    # --- LTX-2: the initial noise of another run, to compare each step. It changes the output. ---
    # A directory with init_v_lat.pt and init_a_lat.pt (see Accuracy Evaluation in the model card).
    VLLM_OMNI_NEURON_LTX2_INIT_LATENTS_DIR: str | None = None


def maybe_convert_bool(value: str | None) -> bool | None:
    if value is None:
        return None
    return bool(int(value))


def maybe_convert_int(value: str | None) -> int | None:
    if value is None:
        return None
    return int(value)


def _get_bool(name: str, default: bool) -> bool:
    value = maybe_convert_bool(os.getenv(name))
    return default if value is None else value


def parse_resolutions(value: str) -> list[tuple[int, int]]:
    resolutions = []
    for item in value.split(","):
        try:
            height, width = (int(part) for part in item.strip().lower().split("x"))
        except ValueError:
            raise ValueError(
                f"Invalid VLLM_OMNI_NEURON_DIFFUSERS_RESOLUTIONS entry {item!r}; expected HxW, "
                "for example 256x256,512x512."
            ) from None
        if (height, width) not in resolutions:
            resolutions.append((height, width))
    return resolutions


environment_variables: dict[str, Callable[[], Any]] = {
    "NEURON_LOGICAL_NC_CONFIG": lambda: maybe_convert_int(os.getenv("NEURON_LOGICAL_NC_CONFIG")),
    "VLLM_NEURON_LIBTORCH_NEURONX_LITE": lambda: _get_bool(
        "VLLM_NEURON_LIBTORCH_NEURONX_LITE", False
    ),
    "VLLM_OMNI_NEURON_DIFFUSERS_RESOLUTIONS": lambda: parse_resolutions(
        os.getenv("VLLM_OMNI_NEURON_DIFFUSERS_RESOLUTIONS", "256x256")
    ),
    "VLLM_OMNI_NEURON_HY_DUMP_FINAL_LATENTS": lambda: os.getenv(
        "VLLM_OMNI_NEURON_HY_DUMP_FINAL_LATENTS"
    )
    or None,
    "VLLM_OMNI_NEURON_HY_DUMP_INIT_LATENTS": lambda: os.getenv(
        "VLLM_OMNI_NEURON_HY_DUMP_INIT_LATENTS"
    )
    or None,
    "VLLM_OMNI_NEURON_HY_TEACACHE_COLLECT": lambda: os.getenv(
        "VLLM_OMNI_NEURON_HY_TEACACHE_COLLECT"
    )
    or None,
    "VLLM_OMNI_NEURON_HY_TEACACHE_COLLECT_STEPS": lambda: os.getenv(
        "VLLM_OMNI_NEURON_HY_TEACACHE_COLLECT_STEPS"
    )
    or None,
    "VLLM_OMNI_NEURON_HY_TEACACHE_COLLECT_TAG": lambda: os.getenv(
        "VLLM_OMNI_NEURON_HY_TEACACHE_COLLECT_TAG"
    )
    or None,
    "VLLM_OMNI_NEURON_HY_VAE_HOST_GATHER": lambda: _get_bool(
        "VLLM_OMNI_NEURON_HY_VAE_HOST_GATHER", True
    ),
    "VLLM_OMNI_NEURON_LTX2_AUDIO_OVERLAP": lambda: _get_bool(
        "VLLM_OMNI_NEURON_LTX2_AUDIO_OVERLAP", True
    ),
    "VLLM_OMNI_NEURON_LTX2_AUDIO_PARALLEL_COMPILE": lambda: _get_bool(
        "VLLM_OMNI_NEURON_LTX2_AUDIO_PARALLEL_COMPILE", True
    ),
    "VLLM_OMNI_NEURON_LTX2_AUDIO_POLYPHASE": lambda: os.getenv(
        "VLLM_OMNI_NEURON_LTX2_AUDIO_POLYPHASE", "1"
    )
    .strip()
    .lower(),
    "VLLM_OMNI_NEURON_LTX2_AUDIO_SPLIT_MIN_LEN": lambda: os.getenv(
        "VLLM_OMNI_NEURON_LTX2_AUDIO_SPLIT_MIN_LEN"
    ),
    "VLLM_OMNI_NEURON_LTX2_AUDIO_SPLIT_RANKS": lambda: os.getenv(
        "VLLM_OMNI_NEURON_LTX2_AUDIO_SPLIT_RANKS"
    ),
    "VLLM_OMNI_NEURON_LTX2_DIT_PRECISION": lambda: os.getenv(
        "VLLM_OMNI_NEURON_LTX2_DIT_PRECISION", "auto"
    )
    .strip()
    .lower(),
    "VLLM_OMNI_NEURON_LTX2_ENCODE_ON_EVERY_RANK": lambda: _get_bool(
        "VLLM_OMNI_NEURON_LTX2_ENCODE_ON_EVERY_RANK", False
    ),
    "VLLM_OMNI_NEURON_LTX2_FFN_FP8": lambda: maybe_convert_bool(
        os.getenv("VLLM_OMNI_NEURON_LTX2_FFN_FP8")
    ),
    "VLLM_OMNI_NEURON_LTX2_GEMMA_FP32": lambda: _get_bool(
        "VLLM_OMNI_NEURON_LTX2_GEMMA_FP32", False
    ),
    "VLLM_OMNI_NEURON_LTX2_INIT_LATENTS_DIR": lambda: os.getenv(
        "VLLM_OMNI_NEURON_LTX2_INIT_LATENTS_DIR"
    ),
    "VLLM_OMNI_NEURON_LTX2_PROFILE_DIR": lambda: os.getenv("VLLM_OMNI_NEURON_LTX2_PROFILE_DIR"),
    "VLLM_OMNI_NEURON_LTX2_PROFILE_FROM_CALL": lambda: int(
        os.getenv("VLLM_OMNI_NEURON_LTX2_PROFILE_FROM_CALL") or 6
    ),
    "VLLM_OMNI_NEURON_LTX2_PROFILE_NUM_CALLS": lambda: int(
        os.getenv("VLLM_OMNI_NEURON_LTX2_PROFILE_NUM_CALLS") or 2
    ),
    "VLLM_OMNI_NEURON_LTX2_PROFILE_RANKS": lambda: os.getenv("VLLM_OMNI_NEURON_LTX2_PROFILE_RANKS"),
    "VLLM_OMNI_NEURON_LTX2_PROMPT_CACHE": lambda: _get_bool(
        "VLLM_OMNI_NEURON_LTX2_PROMPT_CACHE", True
    ),
    "VLLM_OMNI_NEURON_LTX2_QKV_FP8": lambda: maybe_convert_bool(
        os.getenv("VLLM_OMNI_NEURON_LTX2_QKV_FP8")
    ),
    "VLLM_OMNI_NEURON_LTX2_RELEASE_FUSED_WEIGHTS": lambda: maybe_convert_bool(
        os.getenv("VLLM_OMNI_NEURON_LTX2_RELEASE_FUSED_WEIGHTS")
    ),
    "VLLM_OMNI_NEURON_LTX2_TIME_DIT_STEPS": lambda: _get_bool(
        "VLLM_OMNI_NEURON_LTX2_TIME_DIT_STEPS", False
    ),
    "VLLM_OMNI_NEURON_LTX2_TRAJ_DUMP_DIR": lambda: os.getenv("VLLM_OMNI_NEURON_LTX2_TRAJ_DUMP_DIR"),
    "VLLM_OMNI_NEURON_LTX2_VAE_FRAME_BANDS": lambda: os.getenv(
        "VLLM_OMNI_NEURON_LTX2_VAE_FRAME_BANDS"
    ),
    "VLLM_OMNI_NEURON_LTX2_VAE_SKIP_RANKS": lambda: os.getenv(
        "VLLM_OMNI_NEURON_LTX2_VAE_SKIP_RANKS"
    ),
    "VLLM_OMNI_NEURON_LTX2_ZERO_COPY_OUTPUT": lambda: _get_bool(
        "VLLM_OMNI_NEURON_LTX2_ZERO_COPY_OUTPUT", True
    ),
    "VLLM_OMNI_NEURON_REQUIRE_NKI_KERNELS": lambda: _get_bool(
        "VLLM_OMNI_NEURON_REQUIRE_NKI_KERNELS", False
    ),
}


def __getattr__(name: str) -> Any:
    if name in environment_variables:
        return environment_variables[name]()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return list(environment_variables.keys())


def is_set(name: str) -> bool:
    if name in environment_variables:
        return name in os.environ
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
