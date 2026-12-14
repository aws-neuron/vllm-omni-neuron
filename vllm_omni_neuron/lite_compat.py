# SPDX-License-Identifier: Apache-2.0
"""Compatibility boundary for libtorch-neuronx-lite runtime APIs.

The root package and ``compile.platform`` are public APIs. Device counting and
mesh-registry updates require private ``_compiler`` APIs; keep those imports here
so callers do not depend on the wheel's internal package layout.
"""

from importlib import import_module

from vllm_omni_neuron import envs

_LITE_PACKAGE_MODULE = "libtorch_neuronx_lite"
_LITE_COMPILER_MODULE = f"{_LITE_PACKAGE_MODULE}._compiler"
_LITE_PLATFORM_MODULE = f"{_LITE_PACKAGE_MODULE}.compile.platform"
_LITE_MESH_REGISTRY_MODULE = f"{_LITE_COMPILER_MODULE}.distributed.mesh_registry"


def coerce_lnc(lnc: int | None, *, supported_lnc: tuple[int, ...]) -> int:
    """Validate the configured LNC against the caller's supported launch degrees."""
    if lnc is None:
        lnc = 2
    if lnc not in supported_lnc:
        raise ValueError(
            f"NEURON_LOGICAL_NC_CONFIG={lnc!r} is not supported; valid: {supported_lnc}."
        )
    return lnc


def wrap_nki_kernel(kernel, *, supported_lnc: tuple[int, ...]):
    """Return a traceable Lite NKI HOP with the configured, caller-supported LNC.

    ``NEURON_LOGICAL_NC_CONFIG`` selects the launch degree to match the compiler
    and runtime. An unset value defaults to 2, which must also be supported by
    the caller; unsupported values raise rather than selecting another degree.
    """
    lnc = coerce_lnc(envs.NEURON_LOGICAL_NC_CONFIG, supported_lnc=supported_lnc)

    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    return wrap_nki(kernel)[lnc]


def initialize() -> None:
    """Import the public Lite package so its import-time hooks run."""
    import_module(_LITE_PACKAGE_MODULE)


def ensure_current_device_index() -> None:
    """Pin ``torch.accelerator.current_device_index()`` to ``0`` under Lite."""
    import torch

    torch.accelerator.current_device_index = lambda: 0


def ensure_accelerator_synchronize() -> None:
    """Route ``torch.accelerator.synchronize()`` to ``torch.neuron.synchronize()`` under Lite.

    Lite raises "Backend doesn't support synchronizing all streams on device" from the
    generic call. vLLM-Omni's inline executor calls it after any worker exception to check
    whether the device survived, so without this every failed request (an invalid shape, a
    compile error) marks the executor dead and the server stays unhealthy until restarted.
    """
    import torch

    original = torch.accelerator.synchronize
    if getattr(original, "_neuron_lite_synchronize", False) is True:
        return

    def synchronize(device=None):
        accelerator = torch.accelerator.current_accelerator()
        if accelerator is not None and accelerator.type == "neuron":
            torch.neuron.synchronize(device)
        else:
            original(device)

    synchronize._neuron_lite_synchronize = True
    torch.accelerator.synchronize = synchronize


def is_lite_runtime() -> bool:
    """Return whether the Lite runtime is explicitly enabled."""

    return envs.VLLM_NEURON_LIBTORCH_NEURONX_LITE


def ensure_neuron_amp_device_module() -> None:
    """Supply the Neuron AMP dtype hook needed by vllm-omni's disabled autocast."""
    import torch

    try:
        module = torch.get_device_module("neuron")
    except (RuntimeError, AssertionError):
        module = getattr(torch, "neuron", None)
    if module is None:
        return
    if not hasattr(module, "get_amp_supported_dtype"):
        module.get_amp_supported_dtype = lambda: [torch.bfloat16, torch.float16]


def device_count() -> int:
    """Return the visible NeuronCore count via the private compiler API."""
    compiler = import_module(_LITE_COMPILER_MODULE)
    return compiler.device_count()


def get_platform_target() -> str:
    """Return the normalized target via the public Lite platform API."""
    platform = import_module(_LITE_PLATFORM_MODULE)
    return platform.get_platform_target()


def get_platform_family() -> str:
    """Return the target's hardware family via the public Lite platform API."""
    platform = import_module(_LITE_PLATFORM_MODULE)
    return platform.normalize_target_family(platform.get_platform_target())


# Platform targets of the Trn3 generation. Pre-release Trn3 hardware reports "trn3pre" and
# must be compiled for that target; code that only needs "is this Trn3?" uses
# is_trn3_platform().
TRN3_PLATFORM_TARGETS = frozenset({"trn3", "trn3pre"})


def is_trn3_platform(target: str) -> bool:
    """True for any Trn3 silicon revision."""
    return target in TRN3_PLATFORM_TARGETS


def get_hbm_memory_gb(target: str, default: int) -> int:
    """Return per-core HBM capacity via the public Lite platform API."""
    platform = import_module(_LITE_PLATFORM_MODULE)
    return platform.HBM_MEMORY_GB.get(target, default)


def register_process_group_replica_groups(
    group_name: str,
    groups: list[list[int]],
) -> None:
    """Register replica groups via the private Lite mesh registry."""
    try:
        mesh_registry = import_module(_LITE_MESH_REGISTRY_MODULE)
        mesh_registry._MESH_REGISTRY[group_name] = groups
    except (ImportError, AttributeError) as exc:
        raise RuntimeError(
            "Incompatible libtorch-neuronx-lite installation: expected "
            f"{_LITE_MESH_REGISTRY_MODULE}._MESH_REGISTRY"
        ) from exc
