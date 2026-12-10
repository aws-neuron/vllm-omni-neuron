# SPDX-License-Identifier: Apache-2.0
"""The Neuron LTX-2 two-stage pipeline: generate at half resolution, upsample, refine.

This pipeline runs the upstream two-stage recipe (``LTX23_TWO_STAGE_RECIPE``):

1. ``generate_lowres``: the base DiT with the reference guidance, at ``height // 2`` and
   ``width // 2``.
2. ``refine``: the spatial upsampler doubles the latent, and the DiT with the distilled
   LoRA denoises it in 3 steps with no guidance. The video comes from this phase, and the
   audio from phase 1.

Upstream adds the LoRA at runtime in the linear modules. The Neuron kernels read packed
weights and do not call those modules. Thus this pipeline keeps a second DiT for the
refine phase. It loads a checkpoint with the LoRA merged in (see ``ltx2_lora_merge``), and
the refine phase switches ``self.transformer`` to it. The two DiTs need about two times the
DiT weight memory on each rank.

The spatial upsampler runs on the host. Its input is one small latent for each
request.

The refine phase has one guidance branch, so its DiT call is the same on every CFG rank.
With ``model_config['fold_cfg_replicas']``, and when the world allows it, the CFG replicas
join the SP ring for this phase: a rank takes the sequence shard of its merged index
``cfg_rank * sp_size + sp_rank``, and the K/V ring and the gathers span
``sp_size * cfg_size`` ranks (see ``fold_cfg_into_cp``). No weight moves, because only TP
shards the weights.

Example::

    python -m vllm_omni_neuron.diffusion.models.ltx2.ltx2_lora_merge --base dev.safetensors \\
        --lora lora.safetensors --out /ckpt/ltx-2.3-22b-distilled-merged.safetensors
    python examples/ltx2/run.py --model-path /ckpt \\
        --stage-config examples/ltx2/stage_configs/ltx2_two_stage.yaml ...
"""

from __future__ import annotations

import logging
import os
from typing import Any

import torch
import torch.nn as nn

from vllm_omni_neuron.diffusion.distributed.parallel_state import (
    fold_cfg_into_cp,
    get_folded_cp_replica_groups,
)
from vllm_omni_neuron.diffusion.models.ltx2.ltx2_transformer import _FUSED_ATTN1_TILE
from vllm_omni_neuron.diffusion.models.ltx2.pipeline_ltx2 import (
    CKPT_PREFIXES,
    NeuronLTX2Pipeline,
    _install_rank_free_sp_shard,
    _moves_device,
    _to_without_device,
    iter_prefixed_tensors,
)

logger = logging.getLogger(__name__)

#: The default file of the merged refine checkpoint, in the model directory.
REFINE_CHECKPOINT_FILENAME = "ltx-2.3-22b-distilled-merged.safetensors"


def _component_file(model_dir: str, model_config: dict, key: str, filename: str | None) -> str:
    """Return the path of a two-stage file.

    Use ``model_config[key]``. Without it, use ``filename`` in ``model_dir``.

    Example::

        _component_file("/ckpt", {}, "refine_checkpoint", REFINE_CHECKPOINT_FILENAME)
    """
    path = model_config.get(key) or (
        os.path.join(model_dir, filename) if filename and os.path.isdir(model_dir) else None
    )
    if not path or not os.path.isfile(path):
        raise FileNotFoundError(
            f"The two-stage pipeline needs {key} ({filename}), and {path!r} is not a file. "
            f"Put the file in the model directory, or set model_config[{key!r}]."
        )
    return path


def _host_rss_gib() -> float:
    """Return the resident host memory of this process in GiB, or 0 when it is not known.

    Example::

        _host_rss_gib()  # 12.3
    """
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / (1024 * 1024)
    except OSError:
        pass
    return 0.0


def _release_host_memory() -> None:
    """Collect the garbage, and return the free heap memory to the OS.

    Example::

        _release_host_memory()
    """
    import ctypes
    import gc

    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass


def _barrier_all_ranks() -> None:
    """Wait for all ranks on the host (CPU) process group. Without torch.distributed, do nothing.

    Example::

        _barrier_all_ranks()
    """
    if not torch.distributed.is_initialized():
        return
    from vllm_omni.diffusion.distributed.parallel_state import get_world_group

    # An all-reduce of a host tensor on the gloo group. torch.distributed.barrier selects
    # a device and fails for the Neuron backend.
    torch.distributed.all_reduce(torch.zeros(1), group=get_world_group().cpu_group)


class NeuronLTX2TwoStagePipeline(NeuronLTX2Pipeline):
    """Neuron LTX-2 two-stage pipeline. See the module docstring."""

    pipeline_kind = "two_stage"
    _SIGMAS_ARG = "stage_1_sigmas"

    def __init__(self, *, od_config: Any, prefix: str = "") -> None:
        super().__init__(od_config=od_config, prefix=prefix)
        model_config = od_config.model_config or {}
        model_dir = od_config.model
        profile = self.component_profile
        self._refine_checkpoint = _component_file(
            model_dir, model_config, "refine_checkpoint", REFINE_CHECKPOINT_FILENAME
        )
        self._upsampler_file = _component_file(
            model_dir, model_config, "latent_upsampler", profile.latent_upsampler_filename
        )
        # The base DiT. ``to`` makes the refine DiT.
        self.stage_1_transformer = self.transformer
        self.refine_transformer: nn.Module | None = None
        self._refine_loaded = False
        self._active_phase_name = None
        # A phase with one guidance branch runs with the CFG replicas in the SP ring (see
        # _folds_cfg_replicas). The default is off: each phase keeps the SP groups.
        self._fold_cfg_replicas = bool(model_config.get("fold_cfg_replicas", False))

        from vllm_omni.diffusion.models.ltx2.ltx2_components import (
            _load_ltx_latent_upsampler_single_file,
        )

        self.latent_upsampler = _load_ltx_latent_upsampler_single_file(
            self._upsampler_file, self.dtype
        )
        self.latent_upsampler.eval()

    # --- the refine DiT -------------------------------------------------------------

    def _build_refine_transformer(self) -> nn.Module:
        """Make the refine DiT on the host as ``__init__`` makes the base DiT, with no weights.

        vLLM-Omni applies the SP plan hooks to the base DiT after ``__init__``. Apply them
        to the refine DiT here, in the same way.

        Example::

            refine = self._build_refine_transformer()
        """
        from types import SimpleNamespace

        from vllm_omni.diffusion.registry import _apply_sequence_parallel_if_enabled

        default_dtype = torch.get_default_dtype()
        # Make the parameters in the pipeline dtype, as the loader does.
        torch.set_default_dtype(self.dtype)
        try:
            refine = self._build_transformer(self.od_config.model, self.od_config)
        finally:
            torch.set_default_dtype(default_dtype)
        _apply_sequence_parallel_if_enabled(
            SimpleNamespace(refine_transformer=refine, _dit_modules=["refine_transformer"]),
            self.od_config,
        )
        self._install_dit_patches(refine)
        return refine

    def _load_refine_weights(self) -> None:
        """Load the merged checkpoint into the refine DiT on the host.

        Example::

            self._load_refine_weights()
        """
        stream = iter_prefixed_tensors(self._refine_checkpoint, CKPT_PREFIXES["transformer"])
        loaded = self.refine_transformer.load_weights(stream)
        logger.info(
            "[NeuronLTX2] refine transformer: loaded %d tensors from %s",
            len(loaded or ()),
            os.path.basename(self._refine_checkpoint),
        )
        self._refine_loaded = True

    def to(self, *args: Any, **kwargs: Any):
        """Move the components as the base class does, then make and move the refine DiT.

        This method makes the refine DiT after the base DiT is on the device. Then the base
        host copy is free, so the host holds one DiT copy on each rank at a time. With both
        DiTs on the host, the 64 ranks of tp4 x sp4 x gp4 use more than the 2 TB of a trn3
        host.

        Example::

            pipe.to("neuron:0")
        """
        super().to(*args, **kwargs)
        move_device = _moves_device(args, kwargs)
        if move_device and self.refine_transformer is None:
            # Return the freed host copy of the base DiT to the OS. Then wait for all ranks.
            # Thus no rank keeps a base host copy while the other ranks make their refine DiT.
            before = _host_rss_gib()
            _release_host_memory()
            logger.debug(
                "[NeuronLTX2] The host RSS is %.1f GiB after the base DiT move and %.1f GiB "
                "after the release.",
                before,
                _host_rss_gib(),
            )
            _barrier_all_ranks()
            self.refine_transformer = self._build_refine_transformer()
            self._load_refine_weights()
        if self.refine_transformer is not None:
            self.refine_transformer.to(*args, **kwargs)
        # The upsampler stays on the host. Apply only a dtype move.
        _to_without_device(self.latent_upsampler, args, kwargs)
        return self

    def compile(self, *args: Any, **kwargs: Any):
        """Compile both DiTs. Return ``self``.

        Example::

            pipe = pipe.compile(backend="neuron_native_lite")
        """
        super().compile(*args, **kwargs)
        if self.refine_transformer is not None:
            self.compile_transformer(self.refine_transformer, *args, **kwargs)
        return self

    def _fused_install_targets(self) -> list[tuple[nn.Module, tuple[int, ...]]]:
        """Return the base DiT and the refine DiT (when it exists), each with its STG blocks.

        The refine phase has no guidance, so the refine DiT has no STG block.
        """
        targets = [(self.stage_1_transformer, tuple(self._stg_blocks or ()))]
        if self.refine_transformer is not None:
            targets.append((self.refine_transformer, ()))
        return targets

    # --- the phases -----------------------------------------------------------------

    def _enter_phase(self, phase: Any) -> None:
        """Set the guidance of ``phase``, and select its DiT.

        The refine phase declares the distilled adapter slot. Upstream activates the LoRA
        for it. Here the refine DiT has the LoRA merged in.

        Example::

            self._enter_phase(self.pipeline_recipe.phases[1])
        """
        from vllm_omni.diffusion.models.ltx2.ltx2_guidance import LTXGuidancePlan

        self._active_phase_name = phase.name
        self._guidance_plan = LTXGuidancePlan.build(phase.guidance)
        if phase.adapter_slot is not None:
            if not self._refine_loaded:
                raise RuntimeError(
                    f"LTX phase {phase.name!r} needs the refine weights. Move the pipeline "
                    "to the device first."
                )
            self._modules["transformer"] = self.refine_transformer
        else:
            self._modules["transformer"] = self.stage_1_transformer

    def _folds_cfg_replicas(self, video: torch.Tensor) -> bool:
        """Return True when the phase of ``video`` runs with the CFG replicas in the SP ring.

        ``model_config['fold_cfg_replicas']`` turns the fold on. The phase must have one
        guidance branch. Every rank then holds the same latent, and every CFG replica would
        run the same DiT call. The world must allow the merged ring (see
        ``get_folded_cp_replica_groups``), and the video sequence ``[B, S, C]`` must divide
        by its size. The fold must also keep a shard of the ``attention_ltx2`` kernel at one
        kernel tile or more. Else the phase keeps the SP groups.

        Example::

            fold_cfg_into_cp(self._folds_cfg_replicas(state.video))
        """
        from vllm.distributed import get_tensor_model_parallel_world_size
        from vllm_omni.diffusion.distributed.parallel_state import get_sp_group

        if not self._fold_cfg_replicas or self.do_classifier_free_guidance:
            return False
        sp_size = get_sp_group().world_size
        merged = get_folded_cp_replica_groups(get_tensor_model_parallel_world_size(), sp_size)
        seq_len = video.shape[1]
        if merged is None or seq_len % len(merged[0]):
            return False
        return (
            seq_len // len(merged[0]) >= _FUSED_ATTN1_TILE or seq_len // sp_size < _FUSED_ATTN1_TILE
        )

    def _denoise_step(
        self,
        index: int,
        timestep: torch.Tensor,
        state: Any,
        forward_ctx: Any,
        denoise_ctx: Any,
    ) -> Any:
        """Select the CP layout of the phase at its step 0, then run the step.

        The layout holds for all steps of the phase. The SP hooks, the RoPE cache and the
        attention kernels of the step read it (see ``fold_cfg_into_cp``).

        Example::

            state = self._denoise_step(i, t, state, forward_ctx, denoise_ctx)
        """
        if index == 0:
            fold = self._folds_cfg_replicas(state.video)
            if fold:
                _install_rank_free_sp_shard()
            fold_cfg_into_cp(fold)
        return super()._denoise_step(index, timestep, state, forward_ctx, denoise_ctx)

    def _spatial_upsample_phase(self, latents: torch.Tensor) -> torch.Tensor:
        """Run the spatial upsampler on the host. Return the result on the input device.

        Example::

            upsampled = self._spatial_upsample_phase(video_latents)  # [B, C, F, 2H, 2W]
        """
        device = latents.device
        dtype = next(self.latent_upsampler.parameters()).dtype
        with torch.no_grad():
            out = self.latent_upsampler(latents.cpu().to(dtype))
        return out.contiguous().to(device)


PIPELINE_REGISTRY = [
    {
        "model_arch": "LTX2TwoStagePipeline",
        "class_name": "NeuronLTX2TwoStagePipeline",
        "post_process_func_name": "get_ltx2_post_process_func",
    },
]
