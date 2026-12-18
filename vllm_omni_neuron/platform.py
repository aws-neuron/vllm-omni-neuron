# SPDX-License-Identifier: Apache-2.0
"""NeuronOmniPlatform — vllm-omni platform for AWS Trainium/Inferentia."""

import os

import torch
from vllm_neuron import envs
from vllm_neuron.vllm.platform import NeuronPlatform
from vllm_omni.platforms.interface import OmniPlatform, OmniPlatformEnum

from vllm_omni_neuron.lite_compat import (
    device_count as lite_device_count,
)
from vllm_omni_neuron.lite_compat import (
    get_hbm_memory_gb,
    get_platform_target,
    is_lite_runtime,
    is_trn3_platform,
)

_CPU_COMPILE_PHYSICAL_CORES = 128


class NeuronOmniPlatform(OmniPlatform, NeuronPlatform):
    """vllm-omni platform for AWS Neuron (Trainium/Inferentia) hardware."""

    _omni_enum = OmniPlatformEnum.OOT
    device_type = "neuron"
    device_control_env_var = "NEURON_VISIBLE_DEVICES"

    @staticmethod
    def _expand_device_ranges(devices: str) -> str:
        """Expand ranges so stage configs can keep compact ``"N-M"`` notation.

        vllm-omni only comma-splits NEURON_VISIBLE_DEVICES; lists pass through.
        """
        ids: list[str] = []
        for token in (t.strip() for t in devices.split(",")):
            if not token:
                continue
            if "-" in token:
                start, end = (int(x.strip()) for x in token.split("-", 1))
                ids.extend(str(i) for i in range(start, end + 1))
            else:
                ids.append(token)
        return ",".join(ids)

    @classmethod
    def set_device_control_env_var(cls, devices: str | int | None) -> None:
        if isinstance(devices, str):
            devices = cls._expand_device_ranges(devices)
        os.environ[cls.device_control_env_var] = str(devices)

    @classmethod
    def get_default_stage_config_path(cls) -> str:
        return "vllm_omni/model_executor/stage_configs"

    @classmethod
    def get_omni_ar_worker_cls(cls) -> str:
        """Worker for ``llm_ar`` stages: vLLM-Neuron's LLM worker (see ``vllm_omni_neuron.ar``)."""
        return "vllm_omni_neuron.ar.worker.NeuronARWorker"

    @classmethod
    def get_diffusion_worker_cls(cls) -> str:
        return "vllm_omni_neuron.diffusion.worker.diffusion_worker.NeuronDiffusionWorker"

    @classmethod
    def get_diffusion_model_runner_cls(cls) -> str:
        return "vllm_omni_neuron.diffusion.worker.diffusion_model_runner.NeuronDiffusionModelRunner"

    @classmethod
    def get_ar_diffusion_model_runner_cls(cls) -> str:
        """Runner for ``ARDiffusionEngine`` stages (``NeuronDiffusionWorker.init_device``)."""
        return "vllm_omni_neuron.diffusion.ar_diffusion.runner.NeuronARDiffusionModelRunner"

    @classmethod
    def supports_torch_inductor(cls) -> bool:
        return False

    @classmethod
    def get_compile_backend(cls) -> str | None:
        if envs.VLLM_NEURON_CPU_MODE:
            return None
        return envs.get_compile_backend_name()

    @classmethod
    def get_diffusion_attn_backend_cls(
        cls,
        selected_backend: str | None,
        head_size: int,
        allow_trtllm_default: bool = False,
    ) -> str:
        return "vllm_omni_neuron.diffusion.attention.backends.sdpa.NeuronSDPABackend"

    @classmethod
    def get_torch_device(cls, local_rank: int | None = None) -> torch.device:
        if envs.VLLM_NEURON_CPU_MODE:
            return torch.device("cpu")
        # Mirrors CudaOmniPlatform.get_torch_device: accept an optional local_rank,
        # index the device with it when given; return the unindexed device otherwise.
        if local_rank is None:
            return torch.device("neuron")
        return torch.device("neuron", local_rank)

    @classmethod
    def get_device_count(cls) -> int:
        # Count the devices visible to this process, as CUDA does under
        # CUDA_VISIBLE_DEVICES. vllm-omni calls this at import time
        # (``vllm_omni.diffusion.envs.PACKAGES_CHECKER``) in every process: the
        # engine before it spawns workers, and each worker before
        # ``init_device()`` narrows NEURON_RT_VISIBLE_CORES. Answering from the
        # scoping env var keeps that import off the runtime, which refuses to
        # count when NEURON_VISIBLE_DEVICES is set without
        # NEURON_RT_VISIBLE_CORES and leases every core it can see once
        # initialized.
        for env_var in (cls.device_control_env_var, "NEURON_RT_VISIBLE_CORES"):
            scoped = os.environ.get(env_var)
            if scoped:
                return len(cls._expand_device_ranges(scoped).split(","))
        if envs.VLLM_NEURON_CPU_MODE:
            return 0
        if envs.VLLM_NEURON_CPU_COMPILE:
            # No cores to count: assume a 48xlarge host (128 physical cores) at this LNC.
            from vllm_neuron.utils.hardware_config import get_logical_nc_config

            return _CPU_COMPILE_PHYSICAL_CORES // get_logical_nc_config()
        if is_lite_runtime():
            return lite_device_count()
        # Nothing scoped this process, so the count has to come from the runtime.
        # Its init leases every visible core for as long as it stays open, which
        # would starve the workers this engine is about to spawn; drop the lease
        # again the way ``test/neuron/conftest.py`` does between tests.
        count = NeuronPlatform.device_count()
        try:
            torch.classes.neuron.Runtime().unsafe_close()
        except Exception:  # noqa: BLE001 - probe-only cleanup must not raise
            pass
        return count

    # get_device_name is inherited from NeuronPlatform and already returns
    # f"neuron:{device_id}".

    @classmethod
    def get_device_version(cls) -> str | None:
        return None

    @classmethod
    def synchronize(cls) -> None:
        pass

    @classmethod
    def empty_cache(cls) -> None:
        pass

    @classmethod
    def get_free_memory(cls, device: torch.device | None = None) -> int:
        return cls.get_device_total_memory(0)

    @classmethod
    def get_device_total_memory(cls, device_id: int = 0) -> int:
        """Per-core HBM in bytes, looked up by platform target.

        Uses the Lite platform API for target detection
        (NEURON_PLATFORM_TARGET_OVERRIDE env var, else NRT auto-detect)
        and the per-target GB table. Falls back to trn2's 24 GiB when
        neither source is available (CPU mode without the override env
        var set, for example).
        """
        try:
            target = get_platform_target()
            if is_trn3_platform(target):
                target = "trn3"
            gb = get_hbm_memory_gb(target, default=24)
        except (RuntimeError, ImportError):
            gb = 24
        return gb * 1024**3

    @classmethod
    def reset_peak_memory_stats(cls, device_id: int = 0) -> None:
        # No Neuron equivalent of torch.cuda.reset_peak_memory_stats; no-op.
        pass

    @classmethod
    def max_memory_allocated(cls, device_id: int = 0) -> int:
        # No Neuron peak-allocation counter; return 0 so diffusion accounting
        # treats us as having nothing live and moves on.
        return 0

    @classmethod
    def max_memory_reserved(cls, device_id: int = 0) -> int:
        # No Neuron reserved-memory counter; no-op equivalent.
        return 0

    @classmethod
    def set_device(cls, device: torch.device | int | None = None) -> None:
        pass  # Neuron device selection is handled via NEURON_RT_VISIBLE_CORES.

    @classmethod
    def is_initialized(cls) -> bool:
        """Whether the accelerator context is initialized.

        vllm-omni 0.24's ``get_local_device()`` calls this; the base
        ``OmniPlatform`` leaves it as ``None`` (proxied to the ``neuron`` torch
        device module, which does not implement it), so the call raises
        ``TypeError: 'NoneType' object is not callable``. Neuron device
        selection is env-driven (one core per process, no per-process current
        device), so report not-initialized and let ``get_local_device()`` fall
        back to ``LOCAL_RANK``.
        """
        return False

    @classmethod
    def current_device(cls) -> int:
        """Return the current device index.

        Only reached when ``is_initialized()`` is True; provided for API
        completeness. One core per process under Neuron, so index 0.
        """
        return 0

    # dist_backend is read as a plain attribute by init_distributed_environment
    dist_backend: str = envs.get_dist_backend()
