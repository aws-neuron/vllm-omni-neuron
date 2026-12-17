# SPDX-License-Identifier: Apache-2.0
"""Pipeline parallelism for Neuron diffusion pipelines, with stage handoffs staged through host memory.

Neuron process groups are Gloo, so upstream's device-tensor ``isend``/``irecv`` cannot run here.
"""

from __future__ import annotations

import pickle
from typing import Any

import torch
import torch.distributed as dist
from vllm.sequence import IntermediateTensors
from vllm_omni.diffusion.distributed.cfg_parallel import CFGParallelMixin
from vllm_omni.diffusion.distributed.parallel_state import (
    get_classifier_free_guidance_rank,
    get_classifier_free_guidance_world_size,
    get_pp_group,
)
from vllm_omni.diffusion.distributed.pipeline_parallel import PipelineParallelMixin

from vllm_omni_neuron.diffusion.distributed.parallel_state import pipeline_parallel_world_size


def send_via_host(
    pp_group, tensors: dict[str, torch.Tensor], dst: int, pending: list[dist.Work]
) -> None:
    """Copy ``tensors`` to host memory and post non-blocking sends to group rank ``dst``.

    Two stages can send to each other at once, so a blocking send could deadlock. The posted
    sends go into ``pending``; each holds its host buffer until it completes.
    """
    host = [(key, value.to("cpu").contiguous()) for key, value in tensors.items()]
    header = torch.frombuffer(
        bytearray(pickle.dumps([(key, value.dtype, tuple(value.shape)) for key, value in host])),
        dtype=torch.uint8,
    )
    size = torch.tensor([header.numel()], dtype=torch.long)
    pending[:] = [work for work in pending if not work.is_completed()]
    for tensor in (size, header, *(value for _, value in host)):
        pending.append(dist.isend(tensor, dst=pp_group.ranks[dst], group=pp_group.cpu_group))


def recv_via_host(pp_group, src: int, device: torch.device) -> dict[str, torch.Tensor]:
    """Receive a tensor dict sent by :func:`send_via_host` from group rank ``src`` onto ``device``."""
    peer = pp_group.ranks[src]
    size = torch.empty(1, dtype=torch.long)
    dist.recv(size, src=peer, group=pp_group.cpu_group)
    header = torch.empty(int(size.item()), dtype=torch.uint8)
    dist.recv(header, src=peer, group=pp_group.cpu_group)
    tensors = {}
    for key, dtype, shape in pickle.loads(header.numpy().tobytes()):
        tensor = torch.empty(shape, dtype=dtype)
        dist.recv(tensor, src=peer, group=pp_group.cpu_group)
        tensors[key] = tensor.to(device)
    return tensors


class NeuronPipelineParallelMixin:
    """Run the denoise step across PP stages; mix in ahead of the CFG mixins.

    Each stage enqueues its microbatches (CFG branches) before it sends the earlier output, so a
    stage computes the next branch while the previous one is copied out. One stage defers to
    ``super()``.
    """

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Require upstream PipelineParallelMixin, which holds ``_pp_send_work`` and waits on it."""
        super().__init_subclass__(**kwargs)
        if not issubclass(cls, PipelineParallelMixin):
            raise TypeError(
                f"{cls.__name__} inherits NeuronPipelineParallelMixin but not PipelineParallelMixin. "
                "Add vLLM-Omni's PipelineParallelMixin to its bases; it holds the pending PP sends "
                "and waits on them when diffuse() returns."
            )

    def predict_noise_maybe_with_cfg(
        self,
        do_true_cfg: bool,
        true_cfg_scale: float,
        positive_kwargs: dict[str, Any],
        negative_kwargs: dict[str, Any] | None,
        cfg_normalize: bool = True,
        output_slice: int | None = None,
    ) -> torch.Tensor | None:
        """Return the noise prediction on the last PP stage and ``None`` on the others."""
        if pipeline_parallel_world_size() == 1:
            return super().predict_noise_maybe_with_cfg(
                do_true_cfg=do_true_cfg,
                true_cfg_scale=true_cfg_scale,
                positive_kwargs=positive_kwargs,
                negative_kwargs=negative_kwargs,
                cfg_normalize=cfg_normalize,
                output_slice=output_slice,
            )

        CFGParallelMixin._set_transformer_do_true_cfg(self, do_true_cfg)
        pp_group = get_pp_group()
        cfg_parallel = do_true_cfg and get_classifier_free_guidance_world_size() > 1
        if cfg_parallel:
            all_kwargs = [
                positive_kwargs if get_classifier_free_guidance_rank() == 0 else negative_kwargs
            ]
        else:
            all_kwargs = [positive_kwargs] + ([negative_kwargs] if do_true_cfg else [])

        outputs = []
        for kwargs in all_kwargs:
            intermediate_tensors = None
            if not pp_group.is_first_rank:
                intermediate_tensors = IntermediateTensors(
                    recv_via_host(pp_group, pp_group.group_prev_rank, self.device)
                )
            outputs.append(self.predict_noise(**kwargs, intermediate_tensors=intermediate_tensors))
            if not pp_group.is_last_rank and len(outputs) > 1:
                send_via_host(
                    pp_group, outputs[-2].tensors, pp_group.group_next_rank, self._pp_send_work
                )

        if not pp_group.is_last_rank:
            send_via_host(
                pp_group, outputs[-1].tensors, pp_group.group_next_rank, self._pp_send_work
            )
            return None

        if output_slice is not None:
            outputs = [output[:, :output_slice] for output in outputs]
        if cfg_parallel:
            return self._get_compiled_gather_combine()(outputs[0], true_cfg_scale)
        if do_true_cfg:
            return self.combine_cfg_noise(outputs[0], outputs[1], true_cfg_scale, cfg_normalize)
        return outputs[0]

    def scheduler_step_maybe_with_cfg(
        self,
        noise_pred: torch.Tensor | None,
        t: torch.Tensor,
        latents: torch.Tensor,
        do_true_cfg: bool,
        per_request_scheduler: Any | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Step the scheduler on the last PP stage and return the new latents to the first."""
        if pipeline_parallel_world_size() == 1:
            return super().scheduler_step_maybe_with_cfg(
                noise_pred,
                t,
                latents,
                do_true_cfg,
                per_request_scheduler=per_request_scheduler,
                generator=generator,
            )

        pp_group = get_pp_group()
        if pp_group.is_last_rank:
            latents = CFGParallelMixin.scheduler_step_maybe_with_cfg(
                self,
                noise_pred,
                t,
                latents,
                do_true_cfg,
                per_request_scheduler=per_request_scheduler,
                generator=generator,
            )
            send_via_host(pp_group, {"latents": latents}, 0, self._pp_send_work)
        elif pp_group.is_first_rank:
            latents = recv_via_host(pp_group, pp_group.world_size - 1, self.device)["latents"]
        return latents

    def _wrapped_vae_decode(self) -> None:
        """Keep ``vae.decode`` unwrapped: the VAE group lies inside PP stage 0, which holds the latents."""
