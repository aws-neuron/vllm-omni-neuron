# SPDX-License-Identifier: Apache-2.0
"""TeaCache calibration collector for HunyuanVideo-1.5 (debug only).

``NeuronHunyuanVideoPipeline`` installs it on the DiT when ``VLLM_OMNI_NEURON_HY_TEACACHE_COLLECT`` names
an output directory. It records the per-step rel-L1 pairs TeaCache's coefficients are fitted to. Off the
Lite runtime only: under Lite the DiT compile refuses a hook that does not declare itself Lite-safe, and
this one does not.
"""

from __future__ import annotations

import atexit
import os

import numpy as np

from vllm_omni_neuron import envs

_EPS = 1e-8


def install_teacache_collector(transformer, out_dir: str, tag: str | None = None) -> None:
    """Install the per-step rel-L1 collector on ``transformer``.

    Call on every rank, before ``pipeline.compile``. Only rank 0 records; its file is written at process exit.

    Args:
        transformer: The DiT to instrument.
        out_dir: Directory for ``rel_<tag>.npz``; created if absent.
        tag: Filename tag; defaults to the pid.
    """
    # Every rank installs the hook because the extractor issues collectives (the CP all-gather of
    # the decision signal), and every rank must issue the same collective sequence.
    import torch.distributed as dist
    from vllm_omni.diffusion.cache.teacache.extractors import get_extractor
    from vllm_omni.diffusion.hooks import HookRegistry, ModelHook

    record = dist.get_rank() == 0 if dist.is_initialized() else True
    # Under CFG-parallel each replica runs one guidance branch, so forwards do not alternate
    # positive/negative.
    try:
        from vllm_omni.diffusion.distributed.parallel_state import (
            get_classifier_free_guidance_world_size,
        )

        cfg_parallel = get_classifier_free_guidance_world_size() > 1
    except (AssertionError, ImportError):  # no CFG group: sequential CFG or distilled
        cfg_parallel = False
    transformer_type = transformer.__class__.__name__
    # Forwards per branch per prompt, so one process can collect several trajectories. Unset -> the
    # whole process is one trajectory.
    steps_per_trajectory = int(envs.VLLM_OMNI_NEURON_HY_TEACACHE_COLLECT_STEPS or 0)

    class _RelativeL1Collector(ModelHook):
        """DiT forward replacement: extract, run blocks, record per-step rel-L1 scalars, finalize.

        Records the decision signal's change ``x_rel_l1`` and two targets: ``y_rel_l1`` (block-stack
        output, the paper's Eq. 4) and ``y_residual_rel_l1`` (output minus pre-block input, the
        residual the runtime hook replays on a skip).
        """

        _HOOK_NAME = "teacache_scalar_collector"

        def __init__(self):
            super().__init__()
            self.extractor_fn = None
            self._forward_count = 0
            self._previous_modulated: dict[int, object] = {}
            self._previous_output: dict[int, object] = {}
            self._previous_residual: dict[int, object] = {}
            # Per-branch forward count and trajectory id. With caching off each generate runs
            # exactly ``steps`` forwards per branch, so trajectory boundaries are deterministic.
            self._branch_forwards: dict[int, int] = {}
            self._branch_trajectory: dict[int, int] = {}
            self.x_rel_l1: list[float] = []
            self.y_rel_l1: list[float] = []
            self.y_residual_rel_l1: list[float] = []
            self.step: list[int] = []
            self.trajectory: list[int] = []
            self.branch: list[int] = []

        def initialize_hook(self, module):
            self.extractor_fn = get_extractor(transformer_type)
            return module

        def new_forward(self, module, *args, **kwargs):
            ctx = self.extractor_fn(module, *args, **kwargs)

            # Sequential CFG alternates positive/negative forwards; a step-to-step difference is
            # only meaningful within one branch.
            is_cfg = bool(getattr(module, "do_true_cfg", False))
            branch = (self._forward_count % 2) if (is_cfg and not cfg_parallel) else 0

            # New trajectory: drop history so no pair spans a prompt boundary.
            seen = self._branch_forwards.get(branch, 0)
            if steps_per_trajectory and seen and seen % steps_per_trajectory == 0:
                self._previous_modulated.pop(branch, None)
                self._previous_output.pop(branch, None)
                self._previous_residual.pop(branch, None)
                self._branch_trajectory[branch] = self._branch_trajectory.get(branch, 0) + 1
            self._branch_forwards[branch] = seen + 1

            modulated = ctx.modulated_input.detach()
            # Clone the pre-block input, as upstream's TeaCacheHook does.
            block_input = ctx.hidden_states.detach().clone()
            # Video stream only: the Hunyuan context carries no encoder stream.
            hidden = ctx.run_transformer_blocks()[0]
            output = hidden.detach()
            residual = output - block_input

            def _relative_l1(current, previous):
                """Return ``mean|current - previous| / mean|previous|``, reduced on device so only one
                scalar syncs."""
                return float(
                    ((current - previous).abs().mean() / (previous.abs().mean() + _EPS)).item()
                )

            previous_modulated = self._previous_modulated.get(branch)
            previous_output = self._previous_output.get(branch)
            previous_residual = self._previous_residual.get(branch)
            if (
                record
                and previous_modulated is not None
                and previous_output is not None
                and previous_residual is not None
            ):
                self.x_rel_l1.append(_relative_l1(modulated, previous_modulated))
                self.y_rel_l1.append(_relative_l1(output, previous_output))
                self.y_residual_rel_l1.append(_relative_l1(residual, previous_residual))
                # Step index within the trajectory, so aggregation aligns steps across prompts.
                self.step.append(seen % steps_per_trajectory if steps_per_trajectory else seen)
                self.trajectory.append(self._branch_trajectory.get(branch, 0))
                self.branch.append(int(branch))
            self._previous_modulated[branch] = modulated
            self._previous_output[branch] = output
            self._previous_residual[branch] = residual
            self._forward_count += 1
            return ctx.postprocess(hidden)

    hook = _RelativeL1Collector()
    HookRegistry.get_or_create(transformer).register_hook(hook._HOOK_NAME, hook)

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"rel_{tag or os.getpid()}.npz")

    def _write() -> None:
        if not hook.x_rel_l1:
            print("TEACACHE_REL_EMPTY", flush=True)
            return
        x = np.asarray(hook.x_rel_l1, dtype=np.float64)
        np.savez(
            path,
            x_rel_l1=x,
            y_rel_l1=np.asarray(hook.y_rel_l1, dtype=np.float64),
            y_residual_rel_l1=np.asarray(hook.y_residual_rel_l1, dtype=np.float64),
            step=np.asarray(hook.step, dtype=np.int64),
            trajectory=np.asarray(hook.trajectory, dtype=np.int64),
            branch=np.asarray(hook.branch, dtype=np.int64),
        )
        # The x range is printed because a fit is only valid over the range it was calibrated on.
        print(
            f"TEACACHE_REL_WRITTEN {path} pairs={x.size} x=[{x.min():.5f}, {x.max():.5f}]",
            flush=True,
        )

    if record:
        atexit.register(_write)
    print(
        f"TEACACHE_COLLECT_INSTALLED type={transformer_type} record={record} dir={out_dir}",
        flush=True,
    )
