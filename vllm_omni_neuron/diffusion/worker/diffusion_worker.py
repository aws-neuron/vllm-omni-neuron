# SPDX-License-Identifier: Apache-2.0
"""NeuronDiffusionWorker — DiffusionWorker override for AWS Neuron hardware."""

from __future__ import annotations

import os

from vllm.config import CompilationConfig, VllmConfig
from vllm.utils.import_utils import resolve_obj_by_qualname
from vllm.v1.worker.workspace import init_workspace_manager
from vllm_neuron import envs
from vllm_neuron.vllm.worker.neuron_worker import NeuronWorker, rendezvous_ccom_bootstrap
from vllm_omni.diffusion.diffusion_engine import DiffusionEngine
from vllm_omni.diffusion.distributed.parallel_state import init_distributed_environment
from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker
from vllm_omni.experimental.ar_diffusion.engine import AR_DIFFUSION_MODEL_RUNNER_CLS
from vllm_omni.platforms import current_omni_platform

from vllm_omni_neuron.diffusion import ipc_compat
from vllm_omni_neuron.diffusion.attention.backends.sdpa import install_neuron_sdpa_fallback
from vllm_omni_neuron.diffusion.distributed.parallel_state import initialize_parallel_groups
from vllm_omni_neuron.lite_compat import initialize as initialize_lite
from vllm_omni_neuron.lite_compat import is_lite_runtime

_installed = False


def _pack_output_without_d2h_stream() -> None:
    """Make the async output thread copy each output tensor on the current stream.

    This patch applies to every model. It replaces ``pack_diffusion_output_shm`` of the
    upstream worker module with a wrapper that drops the ``d2h_stream`` argument.
    vLLM-Omni gives that side stream to the async output thread. Upstream copies each
    tensor into pinned host memory with ``non_blocking=True`` on the stream. Neuron has no
    pinned-memory allocator, so ``ipc_compat`` copies into pageable host memory and then
    synchronizes the stream. ``NeuronOmniPlatform`` records no device event, so that copy
    has no order against the compute stream. Without the stream, the thread copies with
    ``.cpu()`` on the current stream. The bytes and the dtypes do not change.

    The import of this module calls this function one time in each worker process. A
    second call does nothing.

    Example::

        _pack_output_without_d2h_stream()
    """
    global _installed
    if _installed:
        return
    _installed = True
    from vllm_omni.diffusion.worker import diffusion_worker as upstream_worker

    pack = getattr(upstream_worker, "pack_diffusion_output_shm", None)
    if pack is None:
        return

    def _pack(output: object, d2h_stream: object = None) -> object:
        del d2h_stream
        return pack(output)

    upstream_worker.pack_diffusion_output_shm = _pack


_pack_output_without_d2h_stream()


def _skip_cuda_memory_probe() -> None:
    """Make the upstream worker's NVML probe of this process's GPU memory report nothing.

    A Neuron worker holds no CUDA memory. On a host that also has an NVIDIA driver the probe
    fails after model load: vllm-neuron sets ``CUDA_VISIBLE_DEVICES`` to ``-1``, and the probe
    passes that to NVML as a device index. A host without the driver is not affected, because
    the probe returns ``None`` when NVML does not initialize.

    The import of this module calls this function one time in each worker process.
    """
    from vllm_omni.diffusion.worker import diffusion_worker as upstream_worker

    if hasattr(upstream_worker, "get_process_gpu_memory"):
        upstream_worker.get_process_gpu_memory = lambda local_rank: None


_skip_cuda_memory_probe()


# Build the SDPA fallback of the attention layers from the Neuron backend. The upstream
# fallback raises NotImplementedError on Neuron (see install_neuron_sdpa_fallback).
install_neuron_sdpa_fallback()


def _limit_lite_worker_threads() -> None:
    """Keep one Lite worker per NeuronCore from oversubscribing the host."""
    if not is_lite_runtime():
        return

    # Frontend thread settings are inherited by every worker. Match
    # vllm_neuron's MPExecutor worker setup before Lite initializes its pools.
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    import torch

    torch.set_num_threads(1)


def _select_ar_diffusion_runner(od_config, runner: str) -> None:
    """Upstream's AR runner becomes the Neuron one; another subclass of it must derive from
    the Neuron runner (upstream's GPU runner does not run on Neuron)."""
    from vllm_omni.experimental.ar_diffusion.runner import ARDiffusionModelRunner

    from vllm_omni_neuron.platform import NeuronOmniPlatform

    if runner == AR_DIFFUSION_MODEL_RUNNER_CLS:
        runner_cls = ARDiffusionModelRunner
    else:
        try:
            runner_cls = resolve_obj_by_qualname(runner)
        except Exception:  # noqa: BLE001 - upstream's own resolution reports a bad path
            return
    if not (isinstance(runner_cls, type) and issubclass(runner_cls, ARDiffusionModelRunner)):
        return
    neuron_runner = NeuronOmniPlatform.get_ar_diffusion_model_runner_cls()
    try:
        neuron_cls = resolve_obj_by_qualname(neuron_runner)
    except Exception as error:
        raise RuntimeError(
            f"Cannot import the Neuron AR-Diffusion runner {neuron_runner} for {runner}; "
            "upstream's GPU runner does not run on Neuron"
        ) from error
    if runner_cls is ARDiffusionModelRunner:
        od_config.diffusion_model_runner_cls = neuron_runner
    elif not issubclass(runner_cls, neuron_cls):
        raise ValueError(
            f"{runner} subclasses upstream's ARDiffusionModelRunner; on Neuron an AR-Diffusion "
            f"runner must derive from {neuron_runner}"
        )


class NeuronDiffusionWorker(DiffusionWorker, NeuronWorker):
    """DiffusionWorker subclass for AWS Neuron (Trainium/Inferentia).

    Inherits runtime init methods (_get_visible_devices, _set_efa_affinity,
    _set_cpu_affinity, _patch_in_same_node_as_function) from NeuronWorker,
    overriding where diffusion-specific behavior differs.

    TODO: Ideally, we should not have to do this.
    We should have a common set of APIs for hardware visibility
    and initialization in a separate hardware utils.py in the text plugin or a common package
    that can be reused by all packages' and frameworks' workers.
    """

    def init_device(self) -> None:
        # DiffusionWorker.__init__ picks the model runner after init_device(): the upstream AR
        # runner, explicit or declared by ARDiffusionEngine, becomes the Neuron AR runner here.
        # Only real config values are resolved, as the upstream worker does (a non-string runner
        # or engine_backend, e.g. a mocked config, keeps the platform runner).
        runner = getattr(self.od_config, "diffusion_model_runner_cls", None)
        if not (isinstance(runner, str) and runner):
            runner = None
            if isinstance(getattr(self.od_config, "engine_backend", None), (str, type)):
                engine_cls = DiffusionEngine.resolve_engine_class(self.od_config)
                runner = getattr(engine_cls, "default_diffusion_model_runner_cls", None)
        if isinstance(runner, str) and runner:
            _select_ar_diffusion_runner(self.od_config, runner)

        _limit_lite_worker_threads()

        # Output packing casts bfloat16 → float32 for NumPy; upstream does it
        # device-side on the async D2H path, which this runtime rejects. Install
        # the host-side cast before any output can be produced.
        ipc_compat.install()

        vllm_config = VllmConfig(compilation_config=CompilationConfig())
        vllm_config.parallel_config.world_size = self.od_config.parallel_config.world_size
        vllm_config.parallel_config.nnodes = getattr(self.od_config, "nnodes", 1)
        vllm_config.parallel_config.tensor_parallel_size = (
            self.od_config.parallel_config.tensor_parallel_size
        )
        vllm_config.parallel_config.data_parallel_size = (
            self.od_config.parallel_config.data_parallel_size
        )
        self.vllm_config = vllm_config

        native_compilation = envs.is_native_backend()
        lite_runtime = is_lite_runtime()

        if not envs.VLLM_NEURON_CPU_MODE:
            if not native_compilation:
                if not lite_runtime:
                    os.environ["NEURON_RT_ASYNC_EXEC_MAX_INFLIGHT_REQUESTS"] = "1"
                import torch
                import vllm_neuron  # noqa: F401

                visible_devices = self._get_visible_devices()
                if os.environ.get("NEURON_SKIP_EFA_AFFINITY", "0") == "0":
                    self._set_efa_affinity(visible_devices)
                self._set_cpu_affinity()
                os.environ["NEURON_RT_VISIBLE_CORES"] = str(visible_devices[self.local_rank])
                os.environ["NEURON_RT_MAP_HBM"] = "1"
            else:
                # Set per-worker device visibility
                visible_devices = self._get_visible_devices()
                from vllm_neuron.vllm.platform import NeuronPlatform

                NeuronPlatform.set_device_count(len(visible_devices))
                os.environ["NEURON_RT_VISIBLE_CORES"] = str(visible_devices[self.local_rank])
                # Clear XLA-specific env vars that interfere with the eager runtime
                os.environ.pop("NEURON_LIBRARY_PATH", None)
                initialize_lite()

        self.device = current_omni_platform.get_torch_device(self.local_rank)
        current_omni_platform.set_device(self.device)

        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(self.od_config.master_port)
        os.environ["LOCAL_RANK"] = str(self.local_rank)
        os.environ["RANK"] = str(self.rank)
        os.environ["WORLD_SIZE"] = str(self.od_config.parallel_config.world_size)

        self._patch_in_same_node_as_function()

        init_method = f"tcp://127.0.0.1:{self.od_config.master_port}"
        if envs.VLLM_NEURON_CPU_MODE:
            import torch

            # vLLM-Omni picks a device as ``rank % device_count`` when it creates the process
            # group, and CPU mode has no device. It skips that step when the group exists.
            if not torch.distributed.is_initialized():
                torch.distributed.init_process_group(
                    backend=envs.get_dist_backend(),
                    init_method=init_method,
                    world_size=self.od_config.parallel_config.world_size,
                    rank=self.rank,
                )

        # A loopback TCP rendezvous, so vLLM Neuron's port-hold patch applies: rank 0 binds the
        # store at once (on another free port if a process on the host took this one between
        # its choice and the bind) and the other ranks read the actual port from a rendezvous
        # file, instead of a rank failing with EADDRINUSE.
        init_distributed_environment(
            world_size=self.od_config.parallel_config.world_size,
            rank=self.rank,
            distributed_init_method=init_method,
            local_rank=self.local_rank,
            backend=envs.get_dist_backend(),
        )

        if not envs.VLLM_NEURON_CPU_MODE:
            # All backends need one shared CCOM address before runtime initialization.
            rendezvous_ccom_bootstrap()

        if not envs.VLLM_NEURON_CPU_MODE and not native_compilation:
            import torch

            runtime = torch.classes.neuron.Runtime()
            runtime.initialize()

        if not envs.VLLM_NEURON_CPU_MODE:
            # torch_neuronx and Lite both patch F.gelu with a wrapper around the C
            # builtin, which Dynamo cannot trace in fullgraph mode. Restore with the
            # aten op, which is dispatcher-aware and accepts the same kwargs. Runs
            # after whichever backend installed its wrapper (Lite patches on import,
            # via initialize_lite() above; torch_neuronx in runtime.initialize()).
            # Lite installs it from xla_impl/ops.py just by being importable, so the
            # backend in use does not decide whether the wrapper is there.
            import torch

            torch.nn.functional.gelu = torch.ops.aten.gelu.default

        parallel_config = self.od_config.parallel_config
        # Builds the groups, rebuilds them on the Trn2 physical mesh when that layout
        # applies (so Trn2 cfg-parallel collectives route to the right slots), then
        # stamps the live groups' rank tensors for shard_select.
        self._spmd_rank_tensors = initialize_parallel_groups(
            self.device,
            data_parallel_size=parallel_config.data_parallel_size,
            cfg_parallel_size=parallel_config.cfg_parallel_size,
            sequence_parallel_size=parallel_config.sequence_parallel_size,
            ulysses_degree=parallel_config.ulysses_degree,
            ring_degree=parallel_config.ring_degree,
            tensor_parallel_size=parallel_config.tensor_parallel_size,
            pipeline_parallel_size=parallel_config.pipeline_parallel_size,
        )
        init_workspace_manager(self.device)

    def _create_profiler(self):
        """Create the Neuron runtime profiler for diffusion workers."""
        profiler_config = self.od_config.profiler_config
        if getattr(profiler_config, "profiler", None) != "cuda":
            return super()._create_profiler()

        from vllm_neuron.vllm.worker.neuron_profiler import (
            NeuronProfiler,
            NeuronProfilerConfig,
        )

        neuron_config = NeuronProfilerConfig(
            self.od_config.additional_config.get("neuron_profiler")
        )
        if neuron_config.neuron_cores is None:
            if self.local_rank != 0:
                return None
        elif self.local_rank not in neuron_config.neuron_cores:
            return None
        return NeuronProfiler(profiler_config, neuron_config)

    def init_lora_manager(self) -> None:
        """No-op: LoRA not supported on Neuron."""
        pass

    def sleep(self, level: int = 1) -> bool:
        raise NotImplementedError("sleep() is not supported on Neuron hardware")

    def wake_up(self, tags: list[str] | None = None) -> bool:
        raise NotImplementedError("wake_up() is not supported on Neuron hardware")
