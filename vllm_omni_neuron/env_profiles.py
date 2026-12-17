# SPDX-License-Identifier: Apache-2.0
"""
vLLM Omni Neuron Environment Profiles

Per-model environment written to os.environ. Each field name IS the environment variable
name, and each is either forced (always overwrite) or set_default (write only when
unset) per Wan22EnvProfile.SET_DEFAULT.
"""

import os
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from typing import ClassVar, Protocol, runtime_checkable


@dataclass(frozen=True)
class EnvWrites:
    # assign = forced overwrite, setdefault = no-op if we have set other value
    assign: Mapping[str, str] = field(default_factory=dict)
    setdefault: Mapping[str, str] = field(default_factory=dict)


@runtime_checkable
class EnvProfile(Protocol):
    def to_env(self) -> EnvWrites: ...


def merge(*sources: EnvWrites) -> EnvWrites:
    assign: dict[str, str] = {}
    setdefault: dict[str, str] = {}
    for source in sources:
        assign.update(source.assign)
        setdefault.update(source.setdefault)
    return EnvWrites(assign=assign, setdefault=setdefault)


def thread_limits(tp_size: int) -> EnvWrites:
    """Deferred OMP/MKL thread caps; torchrun's own value wins when it sets one."""
    if hasattr(os, "sched_getaffinity"):
        cpus = len(os.sched_getaffinity(0))
    else:
        cpus = os.cpu_count() or 1
    threads = str(max(1, cpus // tp_size))
    return EnvWrites(setdefault={"OMP_NUM_THREADS": threads, "MKL_NUM_THREADS": threads})


def ring_cc_chunk_size(
    num_frames: int,
    height: int,
    width: int,
    sp_size: int,
    tp_size: int,
    inner_dim: int = 4096,
    elem_bytes: int = 2,
) -> EnvWrites:
    """Size NEURON_RT_CC_CHUNK_SIZE so that one LTX-2 SP-ring K/V hop fits in one chunk.

    The runtime default splits a hop into many small chunks. One chunk for each hop makes
    the denoise step faster, and the output does not change. The token count uses the
    LTX-2 video latent (8x compression in time, 32x in space). The default ``inner_dim``
    (4096) is the hidden size of the LTX-2 video stream. Use this function for LTX-2 only.
    The value is a deferred write, so a value from the user wins. With SP 1 there is no
    ring, and the function writes nothing.

    Example::

        apply(ring_cc_chunk_size(121, 512, 768, sp_size=4, tp_size=4))
    """
    if sp_size <= 1:
        return EnvWrites()
    tokens = ((num_frames - 1) // 8 + 1) * -(-height // 32) * -(-width // 32)
    rows = -(-tokens // sp_size)
    hop_bytes = rows * 2 * (inner_dim // tp_size) * elem_bytes  # K and V
    chunk = 1024 * 1024
    while chunk < hop_bytes:
        # The same 1, 1.5, 2, 3, 4, ... MiB steps as the reference.
        chunk = chunk * 3 // 2 if chunk & (chunk - 1) == 0 else chunk * 4 // 3
    return EnvWrites(setdefault={"NEURON_RT_CC_CHUNK_SIZE": str(chunk)})


#: The SP-ring fp8 switch of the vendored ``attention_ltx2`` kernel. The kernel reads it once,
#: at import. A value other than "0" selects the fp8 ring. The kernel default is fp8.
LTX2_RING_FP8_ENV = "LTX2_SP_RING_FP8"

#: The ring schedule of the vendored ``attention_ltx2`` kernel. The kernel reads these
#: variables once, at import, and the kernel defaults turn the schedule off. The schedule runs
#: one exp over two K/V tiles (``LTX2_CM_WEXP=2``). Each one-channel ring hop starts after the
#: K/V loads of the last head chunk (``LTX2_SP_HOP_AFTER=4``, ``LTX2_SP_HOP_DEP=1``). On trn2 the
#: step is faster, and the mp4 bytes do not change. A two-channel hop (the trn3 default) goes out
#: as point-to-point permutes (``LTX2_SP_RING_P2P=1``). With libnrt 2.36.38 and later, the
#: implicit permute of a large hop hangs the trn3 1920x1088 fp8 DiT. The output does not change.
#: A point-to-point hop always starts at the top of the step, because it takes longer.
#: The writes are deferred, so a value from the user wins.
LTX2_KERNEL_RING_SCHEDULE = EnvWrites(
    setdefault={
        "LTX2_CM_WEXP": "2",
        "LTX2_SP_HOP_AFTER": "4",
        "LTX2_SP_HOP_DEP": "1",
        "LTX2_SP_RING_P2P": "1",
    }
)


def ltx2_kernel_ring_env(ring_fp8: bool) -> EnvWrites:
    """Return the env of the vendored LTX-2 attention kernel: the ring schedule and the ring fp8.

    The kernel reads these variables once, at import. Apply the result before the import.
    ``ring_fp8`` follows the DiT precision, and the "auto" precision depends on the pipeline
    kind. Thus the worker calls this function after it builds the pipeline. The ``LTX2``
    profile does not hold the ring fp8 switch, because the profile is applied before the
    pipeline kind is known. All writes are deferred, so a value from the user wins.

    Example::

        apply(ltx2_kernel_ring_env(ring_fp8=True))
        importlib.import_module(_KERNEL_MODULE)
    """
    return merge(
        LTX2_KERNEL_RING_SCHEDULE,
        EnvWrites(setdefault={LTX2_RING_FP8_ENV: "1" if ring_fp8 else "0"}),
    )


def apply(*sources: EnvProfile | EnvWrites) -> None:
    """Merge every source and write it to os.environ."""
    writes = merge(*(s.to_env() if isinstance(s, EnvProfile) else s for s in sources))

    os.environ.update(writes.assign)
    for name, value in writes.setdefault.items():
        os.environ.setdefault(name, value)


@dataclass(frozen=True)
class Wan22EnvProfile:
    TORCH_NEURONX_DISABLE_FALLBACK_EXECUTION: str | None = "1"
    VLLM_SLEEP_WHEN_IDLE: str | None = "1"
    VLLM_NEURON_COMPILATION_TIMEOUT: str | None = "1800"
    NEURON_RT_DBG_INTRA_RDH_CHANNEL_BUFFER_SIZE: str | None = "167772160"
    # Must match --hbm-scratchpad-page-size in NEURON_CC_FLAGS below; change both together.
    NEURON_SCRATCHPAD_PAGE_SIZE: str | None = "2048"
    NEURON_RT_DBG_CC_DMA_PACKET_SIZE: str | None = "2048"
    NEURON_LOGICAL_NC_CONFIG: str | None = "2"
    NEURON_PLATFORM_TARGET_OVERRIDE: str | None = None
    NEURON_CC_FLAGS: str | None = "-O1 --hbm-scratchpad-page-size=2048"
    VLLM_NEURON_BACKEND: str | None = "neuron_native"
    TORCH_NEURONX_PRESERVE_COMPILATION_ARTIFACTS: str | None = "True"
    # CWD-relative, so callers whose working dir is not the plugin root override it.
    TORCH_NEURONX_DEBUG_DIR: str | None = "./compile_dir"
    # The other ranks wait on this lock while one rank compiles the shared DiT NEFF. The
    # torch-neuronx default (1200 s) is shorter than a 1080p compile (about 30 min on
    # Trn2 and Trn3); 3600 s leaves about 2x margin.
    TORCH_NEURONX_NEFF_CACHE_LOCK_TIMEOUT: str | None = "3600"

    extra: EnvWrites = field(default_factory=EnvWrites)

    # Pre-defined set for setDefault field
    SET_DEFAULT: ClassVar[frozenset[str]] = frozenset(
        {
            "NEURON_PLATFORM_TARGET_OVERRIDE",
            "NEURON_CC_FLAGS",
            "VLLM_NEURON_BACKEND",
            "TORCH_NEURONX_NEFF_CACHE_LOCK_TIMEOUT",
        }
    )

    def to_env(self) -> EnvWrites:
        """Split the fields into forced and SET_DEFAULT writes; a None field is skipped."""
        assign: dict[str, str] = {}
        setdefault: dict[str, str] = {}
        for spec in fields(self):
            if spec.name == "extra":
                continue
            value = getattr(self, spec.name)
            if value is None:
                continue
            target = setdefault if spec.name in self.SET_DEFAULT else assign
            target[spec.name] = value
        return merge(EnvWrites(assign=assign, setdefault=setdefault), self.extra)


WAN22_T2V = Wan22EnvProfile()
WAN22_I2V = Wan22EnvProfile()
FLUX1_DEV = Wan22EnvProfile(
    VLLM_NEURON_COMPILATION_TIMEOUT="3600",
    extra=EnvWrites(setdefault={"TORCH_NEURONX_NEFF_CACHE_LOCK_TIMEOUT": "14400"}),
)

#: LTX-2 uses the same Neuron settings as Wan2.2: the same compiler flags and the same
#: scratchpad and DMA sizes. LTX2 is an instance of the same class, as the other profiles
#: here are, so a change to the class defaults applies to all of them. LTX2 adds the ring
#: schedule of the vendored attention_ltx2 kernel. It does not set LTX2_SP_RING_FP8, because
#: that value follows the DiT precision (see ltx2_kernel_ring_env).
LTX2 = Wan22EnvProfile(extra=LTX2_KERNEL_RING_SCHEDULE)

# Process-wide defaults, written at platform activation rather than per model: both must be
# in os.environ before any model is selected. An exported value still wins.
PLATFORM_DEFAULTS = EnvWrites(
    setdefault={
        # vllm-omni 0.32 bounds every execute_model RPC by this timeout (default 600 s) and
        # reads it once when its executor module is imported. The first Neuron request also
        # compiles every NEFF, and steady-state requests can exceed 600 s too (Wan 2.2 1080p
        # on Trn2 takes 600-720 s). 14400 s is FLUX1_DEV's NEFF cache lock budget, the
        # largest per-model compile budget above.
        "VLLM_OMNI_DLO_DP_WAVE_TIMEOUT": "14400",
        # Each worker creates hundreds of process groups at start-up (one per rank for every
        # size-1 parallel dimension), and Gloo connects every group's full mesh eagerly.
        # This is host-side and depends on world size, not on the Neuron target: on 64-rank
        # worlds (seen on trn2.48xlarge) ranks intermittently stalled mid-connect and their
        # peers failed with "Gloo connectFullMesh failed ... Connection closed by peer".
        # Lazy init connects a group on its first collective instead. ProcessGroupGloo reads
        # it at construction, after activation.
        "TORCH_GLOO_LAZY_INIT": "1",
    }
)

# Written at platform activation under VLLM_NEURON_CPU_COMPILE. Forced: CPU compile has no
# device, so without Lite's compile-only mode the first Neuron tensor would start the runtime.
CPU_COMPILE_DEFAULTS = EnvWrites(assign={"NEURON_LIBTORCH_COMPILE_ONLY": "1"})

# HunyuanVideo-1.5: the profile's default scratchpad, LNC, backend, cache-lock, compilation-timeout,
# no-graph-level-fallback and sleep-when-idle settings. The collective tunings (RDH channel buffer, CC DMA
# packet size) and compile-artifact settings are not applied. NEURON_CC_FLAGS is not written (None): every
# Hunyuan graph passes its own compiler_args (neuronx-cc's default -O2), so an env value reaches neuronx-cc
# only as Lite's compilation-service prefix, where an -O1 applies to every later graph (see
# vllm_omni_neuron.diffusion.models.hunyuan_video_1_5.compile_utils). The device tests' "-O1 ..." from
# test/neuron/conftest.py is inert for the same reason.
HUNYUAN15_T2V = Wan22EnvProfile(
    NEURON_RT_DBG_INTRA_RDH_CHANNEL_BUFFER_SIZE=None,
    NEURON_RT_DBG_CC_DMA_PACKET_SIZE=None,
    NEURON_CC_FLAGS=None,
    TORCH_NEURONX_PRESERVE_COMPILATION_ARTIFACTS=None,
    TORCH_NEURONX_DEBUG_DIR=None,
)


# LingBot-World-V2 serving (examples/lingbot_world/): every component at LNC 1 (DiT TP8 x CP8 on
# 64 physical cores; disaggregated serving's role workers on their own cores, or monolithic
# serving's ENCODE / DECODE on the DiT's). A cold
# load compiles the 2 x 8 VAE / encoder world for ~1 h, so the compile and NEFF-lock budgets are
# FLUX1_DEV's 14400 s. The Wan runtime debug buffers (intra-RDH channel buffer, CC DMA packet
# size) stay at the runtime defaults: the pipeline was validated that way.
# HBM at LNC 1: a logical core (one physical core) has 12 GiB, half of a 24 GiB HBM stack; a DiT
# rank holds 5.06 GiB of weights and one session's KV state (26 one-frame blocks and its state,
# 4.05 GiB), and 11.3 GiB after the warm-up. The LingBot executor applies the profile, without its
# compile-artifact diagnostics, as defaults only (lingbot_world_defaults): a served stage keeps
# the caller's values.
# The profile writes neither NEURON_SCRATCHPAD_PAGE_SIZE nor NEURON_CC_FLAGS: every LingBot graph
# passes its own compiler flags (DIT_COMPILER_ARGS and TEXT_COMPILER_ARGS at -O1, VAE_COMPILER_ARGS
# at the compiler's default level) without --hbm-scratchpad-page-size, so the compiler and the runtime use the
# default scratchpad page (512 MiB), which fits every LingBot graph's scratch.
LINGBOT_WORLD = Wan22EnvProfile(
    NEURON_SCRATCHPAD_PAGE_SIZE=None,
    NEURON_CC_FLAGS=None,
    NEURON_RT_DBG_INTRA_RDH_CHANNEL_BUFFER_SIZE=None,
    NEURON_RT_DBG_CC_DMA_PACKET_SIZE=None,
    NEURON_LOGICAL_NC_CONFIG="1",
    VLLM_NEURON_COMPILATION_TIMEOUT="14400",
    extra=EnvWrites(setdefault={"TORCH_NEURONX_NEFF_CACHE_LOCK_TIMEOUT": "14400"}),
)


#: Test diagnostics of the Wan profile the served stage does not keep (compile artifacts under
#: the working directory).
_LINGBOT_SERVING_SKIP = frozenset(
    {"TORCH_NEURONX_PRESERVE_COMPILATION_ARTIFACTS", "TORCH_NEURONX_DEBUG_DIR"}
)


def lingbot_world_defaults() -> EnvWrites:
    """The LingBot executor's serving env: ``LINGBOT_WORLD`` without its compile-artifact
    diagnostics, every write a default (a caller's value of any variable wins)."""
    writes = LINGBOT_WORLD.to_env()
    merged = {**writes.assign, **writes.setdefault}
    return EnvWrites(setdefault={k: v for k, v in merged.items() if k not in _LINGBOT_SERVING_SKIP})
