# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Black Forest Labs. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""FLUX.3 Action DiT for Neuron, ported from BFL flux-action ``transformer_inf_bf16.py``: TP mode
and joint blocks with sequence-parallel residuals, run as fixed-shape compiled units."""

import collections
import copy
import json
import math
import os
from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import vllm_neuron.functional as NF
from nkilib.core.utils.common_types import NormType
from safetensors import safe_open
from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
from vllm.distributed.parallel_state import get_tp_group
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    get_weight_loader,
    set_weight_loader,
    with_rank_override,
)
from vllm_omni.diffusion.distributed.parallel_state import get_sp_group as get_cp_group

from vllm_omni_neuron.diffusion.attention.cp_attention import (
    cp_self_attention,
    nki_attend,
    o_proj,
    ring_attend_dmajor,
    ring_attend_kv_ring,
)
from vllm_omni_neuron.diffusion.device import await_device_tensor
from vllm_omni_neuron.diffusion.distributed.parallel_state import (
    get_cp_replica_groups,
    register_replica_groups,
    register_world_group,
)
from vllm_omni_neuron.diffusion.distributed.sequence_parallel import (
    sp_all_gather_seq,
    sp_reduce_scatter_seq,
)
from vllm_omni_neuron.diffusion.models.flux.flux_transformer import (
    _MAX_INFLIGHT_GRAPHS,
    TRANSFORMER_COMPILER_ARGS,
    compile_unit,
)
from vllm_omni_neuron.diffusion.models.flux3_action.processing import CHUNK, LATENT_HW, VIDEO_FRAMES
from vllm_omni_neuron.diffusion.quantization.adaln_kernels import adaln_modulate
from vllm_omni_neuron.diffusion.quantization.fp8_rowwise import (
    SCALE_SUFFIX,
    RowScaledSlice,
    dequantize_rows,
    scaled_weight_keys,
    to_trn2_e4m3,
)
from vllm_omni_neuron.kernels.flux3_action import qkv_shim as _qkv_shim
from vllm_omni_neuron.kernels.flux3_action.nkilib.core.qkv.qkv_cte import QK_DMAJOR_OUT_MAX_HEADS
from vllm_omni_neuron.kernels.kernel_choice import record_kernel_choice
from vllm_omni_neuron.lite_compat import wrap_nki_kernel

_bf16_qkv_dmajor_launch = wrap_nki_kernel(
    _qkv_shim.torch_compatible_bf16_qkv_dmajor, supported_lnc=(1, 2)
)
_bf16_qkv_kv_ring_launch = wrap_nki_kernel(
    _qkv_shim.torch_compatible_bf16_qkv_kv_ring, supported_lnc=(1, 2)
)
_bf16_qkv_kv_ring_kmax_launch = wrap_nki_kernel(
    _qkv_shim.torch_compatible_bf16_qkv_kv_ring_kmax, supported_lnc=(1, 2)
)
_bf16_qkv_kv_ring_dense_launch = wrap_nki_kernel(
    _qkv_shim.torch_compatible_bf16_qkv_kv_ring_dense, supported_lnc=(1, 2)
)


def _load_adaln_kernel():
    """FLUX.3 Action's vendored ``adaln_quant`` module, for ``adaln_modulate``.

    The bridge calls this on its kernel path only, so the import stays lazy.
    """
    from vllm_omni_neuron.kernels.flux3_action.nkilib.experimental.norm import adaln_quant

    return adaln_quant


def _load_ring_kernel():
    """FLUX.3 Action's vendored ``ring_attention_const_max_fwd`` module, for ``cp_self_attention``.

    The bridge calls this on its ring path only, so the import stays lazy.
    """
    from vllm_omni_neuron.kernels.flux3_action.nkilib.experimental.attention import (
        ring_attention_const_max_fwd,
    )

    return ring_attention_const_max_fwd


HIDDEN = 3072
NUM_HEADS = 24
HEAD_DIM = 128
MLP = 9216
EARLY_DEPTH = 5
JOINT_DEPTH = 28
CONTEXT_DIM = 20480
VECTOR_DIM = 768
TIME_DIM = 256
AXES_DIM = (32, 32, 32, 32)
THETA = 10000
NORM_EPS = 1e-6
QK_EPS = 1e-6

TXT = "txt"
VIDEO = "video"
VIDEO_COND = "video_cond"
ACTION = "action"
ACTION_COND = "action_cond"
STREAMS = (TXT, VIDEO, VIDEO_COND, ACTION, ACTION_COND)
CHECKPOINT_STREAM = {
    VIDEO: "video",
    VIDEO_COND: "video_cond",
    ACTION: "action_prediction_droid",
    ACTION_COND: "action_prediction_droid_cond",
}
CHANNELS = {VIDEO: 96, VIDEO_COND: 96, ACTION: 8, ACTION_COND: 8}
STATIC_STREAMS = (TXT, VIDEO_COND, ACTION_COND)
CP_STREAMS = (VIDEO,)
FP8_MLP_STREAMS = (VIDEO,)
MODE_PAIRS = ((VIDEO, ACTION), (VIDEO_COND, ACTION_COND))

FPS = 15.0
TEMPORAL_DOWNSAMPLE = 4
STREAM_TOKENS = {
    VIDEO: VIDEO_FRAMES * LATENT_HW[0] * LATENT_HW[1],
    VIDEO_COND: LATENT_HW[0] * LATENT_HW[1],
    ACTION: CHUNK,
    ACTION_COND: 1,
}

JOINT_BLOCKS_PER_GRAPH = 14
KV_RING_MAX_CP = 3  # longest ring whose first K|V buffer no prefetch permute overwrites
KV_RING_DENSE_MAX_ROWS = 4096  # most rows of the pad-free K|V buffer, held in SBUF by the ring
DMAJOR_MAX_ROWS = 128 * 128  # most rows per rank of the ring kernel's qk_dmajor path


@dataclass(frozen=True)
class Flux3DiTConfig:
    """DiT widths and depths; the defaults are those of the released DROID policies."""

    hidden: int = HIDDEN  # residual width, a multiple of HEAD_DIM
    mlp: int = MLP  # SwiGLU inner width
    early_depth: int = EARLY_DEPTH  # mode blocks per stream
    joint_depth: int = JOINT_DEPTH  # joint blocks
    context_dim: int = CONTEXT_DIM  # text context width
    vector_dim: int = VECTOR_DIM  # vector embedder input width

    @classmethod
    def from_checkpoint(cls, policy_dir: str, prefix: str = "dit.") -> "Flux3DiTConfig":
        """The sizes of ``policy_dir/model.safetensors``, read from its tensor shapes (an FP8r weight's
        ``<key>_scale`` holds one value per row); raises ValueError when a config file sets ``dit_config`` or
        the shapes disagree with each other."""
        for name in ("config.native.json", "config.json"):
            path = os.path.join(policy_dir, name)
            if os.path.exists(path):
                with open(path) as f:
                    if json.load(f).get("dit_config"):
                        raise ValueError(f"{path} sets dit_config, which this DiT does not read")
        with safe_open(os.path.join(policy_dir, "model.safetensors"), framework="pt") as f:
            shapes = {
                k: tuple(f.get_slice(k).get_shape()) for k in f.keys() if k.startswith(prefix)
            }

        def depth(blocks: str) -> int:
            start = f"{prefix}{blocks}."
            return len({k[len(start) :].split(".")[0] for k in shapes if k.startswith(start)})

        hidden, context_dim = shapes[f"{prefix}txt_in.weight"]
        if hidden % HEAD_DIM:
            raise ValueError(f"DiT width {hidden} of {policy_dir} is not a multiple of {HEAD_DIM}")
        config = cls(
            hidden=hidden,
            mlp=shapes[f"{prefix}single_blocks.0.mlp_out.weight"][1],
            early_depth=depth("txt_mode_blocks"),
            joint_depth=depth("single_blocks"),
            context_dim=context_dim,
            vector_dim=shapes[f"{prefix}vector_in.in_layer.weight"][1],
        )
        expected = config.checkpoint_shapes(prefix)
        blocks = tuple(
            f"{prefix}{b}." for b in ("txt_mode_blocks", "content_mode_blocks", "single_blocks")
        )
        expected |= {
            f"{k}{SCALE_SUFFIX}": s[:1]
            for k, s in expected.items()
            if f"{k}{SCALE_SUFFIX}" in shapes
        }
        wrong = [f"{k} {shapes.get(k)} != {s}" for k, s in expected.items() if shapes.get(k) != s]
        wrong += [
            f"{k} is unexpected" for k in shapes if k.startswith(blocks) and k not in expected
        ]
        if wrong:
            raise ValueError(f"{policy_dir}/model.safetensors disagrees with {config}: {wrong[:8]}")
        return config

    def checkpoint_shapes(self, prefix: str = "dit.") -> dict[str, tuple[int, ...]]:
        """Shape of each ``model.safetensors`` tensor that the DiT reads, for these sizes."""
        h, m = self.hidden, self.mlp
        block = {f"{n}_proj.weight": (h, h) for n in "qkv"}
        block |= {"mlp_in.weight": (2 * m, h), "attn_out.weight": (h, h), "mlp_out.weight": (h, m)}
        block |= {f"norm.{n}_norm.scale": (HEAD_DIM,) for n in ("query", "key")}
        bases = [f"txt_mode_blocks.{i}." for i in range(self.early_depth)]
        bases += [
            f"content_mode_blocks.{CHECKPOINT_STREAM[s]}.{i}."
            for s in CHANNELS
            for i in range(self.early_depth)
        ]
        bases += [f"single_blocks.{i}." for i in range(self.joint_depth)]
        shapes = {f"{prefix}{base}{n}": s for base in bases for n, s in block.items()}
        for stream, channels in CHANNELS.items():
            shapes[f"{prefix}emb_in.{CHECKPOINT_STREAM[stream]}.weight"] = (h, channels)
        for stream in (VIDEO, ACTION):
            head = f"{prefix}final_layer.{CHECKPOINT_STREAM[stream]}"
            shapes[f"{head}.linear.weight"] = (CHANNELS[stream], h)
            shapes[f"{head}.adaLN_modulation.1.weight"] = (2 * h, h)
        shapes[f"{prefix}txt_in.weight"] = (h, self.context_dim)
        shapes[f"{prefix}time_in.in_layer.weight"] = (h, TIME_DIM)
        shapes[f"{prefix}vector_in.in_layer.weight"] = (h, self.vector_dim)
        for embedder in ("time_in", "vector_in"):
            shapes[f"{prefix}{embedder}.out_layer.weight"] = (h, h)
        for kind in ("early_stream_modulations", "single_stream_modulations"):
            for name in (*(CHECKPOINT_STREAM[s] for s in CHANNELS), "txt"):
                shapes[f"{prefix}{kind}.{name}.lin.weight"] = (3 * h, h)
        return shapes


def rope_half_perm(head_dim: int = HEAD_DIM) -> torch.Tensor:
    """Per-head channel order that turns interleaved RoPE pairs into rotate-half halves."""
    return torch.cat([torch.arange(0, head_dim, 2), torch.arange(1, head_dim, 2)])


def times_to_ids(time: torch.Tensor) -> torch.Tensor:
    """Seconds to 10 ms position ticks, as BFL ``positional.times_to_ids``."""
    return (time * 1000 // 10).to(dtype=torch.int64)


def stream_position_ids(text_len: int) -> dict[str, torch.Tensor]:
    """``(t, h, w, l)`` position ids of every stream for the DROID default profile."""
    h, w = LATENT_HW
    frames = times_to_ids(torch.arange(1, 1 + VIDEO_FRAMES).float() * TEMPORAL_DOWNSAMPLE / FPS)
    actions = times_to_ids((torch.arange(CHUNK).float() + 1) / FPS)
    zero = torch.zeros(1, dtype=torch.int64)
    rows, cols = torch.arange(h), torch.arange(w)
    return {
        TXT: torch.cartesian_prod(zero, zero, zero, torch.arange(text_len)),
        VIDEO: torch.cartesian_prod(frames, rows, cols, zero),
        VIDEO_COND: torch.cartesian_prod(times_to_ids(torch.zeros(1)), rows, cols, zero),
        ACTION: torch.cartesian_prod(actions, zero, zero, zero),
        ACTION_COND: torch.cartesian_prod(times_to_ids(torch.zeros(1)), zero, zero, zero),
    }


def rope_tables(ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate-half fp32 ``cos``/``sin`` ``[S, head_dim]`` of 4-axis ids, angles in float64."""
    angles = []
    for axis, dim in enumerate(AXES_DIM):
        scale = torch.arange(0, dim, 2, dtype=torch.float64) / dim
        omega = 1.0 / (THETA**scale)
        angles.append(ids[:, axis].to(torch.float64)[:, None] * omega[None])
    angles = torch.cat(angles, dim=-1)
    cos, sin = torch.cos(angles).float(), torch.sin(angles).float()
    return torch.cat([cos, cos], dim=-1), torch.cat([sin, sin], dim=-1)


def timestep_embedding(timestep: torch.Tensor, dim: int = TIME_DIM) -> torch.Tensor:
    """Sinusoidal fp32 embedding of ``timestep * 1000`` (BFL ``_timestep_embedding``)."""
    scaled = timestep * 1000.0
    half = dim // 2
    frequencies = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32) / half)
    angles = scaled[:, None].float() * frequencies[None]
    return torch.cat((torch.cos(angles), torch.sin(angles)), dim=-1)


def padded(length: int, multiple: int) -> int:
    """Smallest multiple of ``multiple`` that holds ``length`` rows."""
    return -(-length // multiple) * multiple


def can_use_dmajor_ring(x: torch.Tensor, cp_size: int, num_heads: int) -> bool:
    """Whether a CP block on ``x`` ``[B, S, H]`` with ``num_heads`` heads per rank feeds the QKV kernel's d-major
    outputs to the ring kernel: a ring, one batch row, at most ``QK_DMAJOR_OUT_MAX_HEADS`` heads and
    ``DMAJOR_MAX_ROWS`` rows, and the ring kernel available. Other blocks keep ``NF.qkv_proj``."""
    from vllm_omni_neuron.diffusion.device import can_run_kernel
    from vllm_omni_neuron.kernels.kernel_choice import device_reason

    if (
        cp_size < 2
        or x.shape[0] != 1
        or num_heads > QK_DMAJOR_OUT_MAX_HEADS
        or x.shape[1] > DMAJOR_MAX_ROWS
    ):
        return False
    if not can_run_kernel(x):
        return record_kernel_choice("flux3_ring_attention", False, device_reason(x))
    return record_kernel_choice("flux3_ring_attention", True, "eligible")


def can_carry_kmax(rows: int, dense: bool = False) -> bool:
    """Whether a CP shard of ``rows`` tokens has room for the QKV kernel's ``kv_ring_kmax`` carries, one per
    128-token tile of each of the two LNC programs: K pad columns, or with ``dense`` three rows each of K's extra
    column."""
    half = rows // 2
    carries = -(-half // 128) + -(-(rows - half) // 128)
    return 3 * carries <= 128 if dense else -rows % 128 >= carries


def local_first_layout(rows: int, num_heads: int, cp_size: int) -> tuple[bool, bool]:
    """``(local_first, dense)`` for a CP block of ``rows`` tokens and ``num_heads`` heads per rank. The local-first
    bound needs a 2-rank ring, an even head count and room for the K max carries; the pad-free buffer also needs
    each LNC core's heads times its 128-token groups within 128 partitions, and at most ``KV_RING_DENSE_MAX_ROWS``
    rows, where the ring keeps K and V resident in SBUF."""
    if cp_size != 2 or num_heads % 2:
        return False, False
    groups = -(-rows // 128)
    dense = (
        (num_heads // 2) * groups <= 128
        and rows <= KV_RING_DENSE_MAX_ROWS
        and can_carry_kmax(rows, dense=True)
    )
    return dense or can_carry_kmax(rows), dense


def _take(pieces: list[tuple[str, int, int]], count: int) -> list[tuple[str, int, int]]:
    """Remove and return the first ``count`` rows of ``(stream, first, end)`` runs, splitting a run."""
    taken = []
    while count > 0 and pieces:
        stream, first, end = pieces[0]
        n = min(count, end - first)
        taken.append((stream, first, first + n))
        count -= n
        if first + n == end:
            pieces.pop(0)
        else:
            pieces[0] = (stream, first + n, end)
    return taken


def fp8_mlp(n: torch.Tensor, block: "Flux3Block") -> torch.Tensor:
    """``block``'s SwiGLU output of the bf16 rows ``n`` ``[1, S, H]`` on its FP8 weights (``Flux3Block.use_fp8_mlp``):
    the ROW FP8 MLP kernel on rows zero-padded to a multiple of the logical cores, or bf16 matmuls on the dequantized
    weights where the kernel cannot run."""
    from vllm_omni_neuron.diffusion.device import can_run_kernel
    from vllm_omni_neuron.kernels.kernel_choice import device_reason

    weights = (block.mlp_gate, block.mlp_up, block.mlp_down)
    scales = (block.mlp_gate_scale, block.mlp_up_scale, block.mlp_down_scale)
    use_kernel = can_run_kernel(n) and n.shape[0] == 1
    reason = (
        "eligible" if use_kernel else (device_reason(n) if not can_run_kernel(n) else "batch > 1")
    )
    if not record_kernel_choice("flux3_fp8_mlp", use_kernel, reason):
        gate, up, down = (
            (w.view(torch.float8_e4m3fn).float() * s[:1]).to(n.dtype)
            for w, s in zip(weights, scales)
        )
        return torch.matmul(F.silu(torch.matmul(n, gate)) * torch.matmul(n, up), down)
    from vllm_omni_neuron import envs
    from vllm_omni_neuron.kernels.flux3_action.fp8_mlp import fp8_mlp_kernel
    from vllm_omni_neuron.lite_compat import coerce_lnc, wrap_nki_kernel

    rows = n.shape[1]
    pad = -rows % coerce_lnc(envs.NEURON_LOGICAL_NC_CONFIG, supported_lnc=(1, 2))
    launch = wrap_nki_kernel(fp8_mlp_kernel, supported_lnc=(1, 2))
    out = launch(
        F.pad(n, (0, 0, 0, pad)) if pad else n.contiguous(),
        block.mlp_ones,
        block.mlp_zeros,
        *weights,
        *scales,
    )
    return out[:, :rows] if pad else out


@dataclass(frozen=True)
class Modulation:
    """One stream's AdaLN rows: ``mul = 1 + scale``, ``add = shift`` and ``gate``, ``[1, rows, D]``."""

    mul: torch.Tensor
    add: torch.Tensor
    gate: torch.Tensor


@dataclass(frozen=True)
class StreamLayout:
    """Sequence-parallel layout of one stream on this (CP, TP) rank; only ``CP_STREAMS`` split over CP."""

    tokens: int  # real token count
    shard_tokens: int  # tokens padded to tp (tp * cp, then / cp, for a CP stream)
    rows: torch.Tensor  # [shard_tokens / tp] int64 rows of this rank, pads index the last row
    cos: torch.Tensor  # fp32 [tokens, head_dim]; CP stream: this rank's [shard_tokens, head_dim]
    sin: torch.Tensor


@dataclass(frozen=True)
class JointLayout:
    """Joint-sequence layout for one text length on this (CP, TP) rank. CP shard ``k`` starts with
    the video rows that CP rank ``k``'s video mode chain holds, then the next rows of the other streams,
    so the video stream needs no CP gather. Pad rows end the sequence and carry zero modulation, so
    their modulated rows, and with them their K and V, are exactly zero."""

    tokens: int  # real joint tokens: text + video + video_cond + action + action_cond
    padded_tokens: int  # tokens padded to a multiple of tp * cp
    shard_tokens: int  # padded_tokens / cp: the query rows of one CP rank
    rows: torch.Tensor  # [padded_tokens / (tp * cp)] int64 joint rows of this rank, on the host
    head_rows: torch.Tensor  # the same rows in the joint head's cat(video shard, others, pad) input
    cos: torch.Tensor  # fp32 [tokens, head_dim]; under CP this rank's [shard_tokens, head_dim]
    sin: torch.Tensor
    streams: dict[str, StreamLayout]
    pieces: tuple[tuple[str, int, int], ...]  # (stream, first, end) runs of the joint order
    video_tp: StreamLayout | None = None  # the video stream over TP alone (one chip), under CP only
    action_world: StreamLayout | None = (
        None  # the action stream over every rank, with the world-TP action blocks
    )

    def spans(self, stream: str) -> tuple[tuple[int, int], ...]:
        """Joint-order ``(first, end)`` positions of ``stream``'s runs, in stream order."""
        out, at = [], 0
        for s, first, end in self.pieces:
            if s == stream:
                out.append((at, at + end - first))
            at += end - first
        return tuple(out)


class Flux3Block(nn.Module):
    """FLUX.3 block (mode or joint): QKV with QK RMSNorm + RoPE, SwiGLU, parallel attention and MLP,
    TP over heads and MLP channels with this rank's ``1 / tp`` of the rows as its residual."""

    def __init__(
        self,
        tp_size: int,
        tp_group=None,
        cp_size: int = 1,
        cp_group=None,
        hidden: int = HIDDEN,
        mlp: int = MLP,
        shard_rank: int | None = None,
    ):
        super().__init__()
        heads = hidden // HEAD_DIM
        if heads % tp_size or mlp % tp_size:
            raise ValueError(f"tp_size {tp_size} must divide {heads} heads and {mlp} MLP channels")
        self.tp_size = tp_size
        self.tp_group = tp_group
        self.hidden = hidden
        self.full_mlp = mlp
        self.shard_rank = shard_rank
        self.cp_size = cp_size
        self.cp_group = cp_group
        self.cp_coord = get_cp_group() if cp_size > 1 else None
        self.cp_replica_groups = get_cp_replica_groups(tp_size, cp_size) if cp_size > 1 else None
        self.num_heads = heads // tp_size
        self.inner = self.num_heads * HEAD_DIM
        self.mlp = mlp // tp_size
        self.scale = HEAD_DIM**-0.5
        self.qkv_weight = nn.Parameter(torch.empty(hidden, 3 * self.inner))
        self.mlp_in_weight = nn.Parameter(torch.empty(hidden, 2 * self.mlp))
        self.attn_out_weight = nn.Parameter(torch.empty(self.inner, hidden))
        self.mlp_out_weight = nn.Parameter(torch.empty(self.mlp, hidden))
        self.q_scale = nn.Parameter(torch.empty(HEAD_DIM))
        self.k_scale = nn.Parameter(torch.empty(HEAD_DIM))
        self.register_buffer("zero_bias", torch.zeros(1, hidden), persistent=False)
        self.mlp_fp8 = False
        self._set_loaders(mlp)

    def _set_loaders(self, full_mlp: int) -> None:
        perm = rope_half_perm()
        qk_perm = torch.cat([h * HEAD_DIM + perm for h in range(self.num_heads)])
        inner, mlp = self.inner, self.mlp

        def qkv(slices, rank):
            q = slices[0][rank * inner : (rank + 1) * inner][qk_perm]
            k = slices[1][rank * inner : (rank + 1) * inner][qk_perm]
            v = slices[2][rank * inner : (rank + 1) * inner]
            return torch.cat([q, k, v], dim=0).t().contiguous()

        def mlp_in(slices, rank):
            gate = slices[0][rank * mlp : (rank + 1) * mlp]
            value = slices[0][full_mlp + rank * mlp : full_mlp + (rank + 1) * mlp]
            return torch.cat([gate, value], dim=0).t().contiguous()

        set_weight_loader(self.qkv_weight, self._sharded_loader(qkv))
        set_weight_loader(self.mlp_in_weight, self._sharded_loader(mlp_in))
        set_weight_loader(
            self.attn_out_weight,
            self._sharded_loader(
                lambda s, r: s[0][:, r * inner : (r + 1) * inner].t().contiguous()
            ),
        )
        set_weight_loader(
            self.mlp_out_weight,
            self._sharded_loader(lambda s, r: s[0][:, r * mlp : (r + 1) * mlp].t().contiguous()),
        )
        for scale in (self.q_scale, self.k_scale):
            set_weight_loader(scale, SafetensorsWeightLoader(transform=lambda s, r: s[0][:][perm]))

    def _sharded_loader(self, transform) -> SafetensorsWeightLoader:
        """A loader of ``transform``; with ``shard_rank`` set, it loads that rank's shard whatever rank it gets."""
        loader = SafetensorsWeightLoader(transform=transform)
        return loader if self.shard_rank is None else with_rank_override(loader, self.shard_rank)

    def use_fp8_mlp(self, dtype: torch.dtype) -> None:
        """Hold the SwiGLU weights as Trainium2 e4m3 bytes for :func:`fp8_mlp`, loaded from an FP8r checkpoint's
        row-wise ``mlp_in`` and ``mlp_out``, in place of ``mlp_in_weight`` and ``mlp_out_weight``: uint8 ``[K, N]``
        ``mlp_gate``, ``mlp_up`` and ``mlp_down`` with ``[128, N]`` fp32 column scales."""
        del self.mlp_in_weight, self.mlp_out_weight
        mlp = self.mlp
        hidden, full_mlp = self.hidden, self.full_mlp
        shapes = {"mlp_gate": (hidden, mlp), "mlp_up": (hidden, mlp), "mlp_down": (mlp, hidden)}

        def rows(name, slices, rank):
            if name == "mlp_down":
                return slices[0][:, rank * mlp : (rank + 1) * mlp], slices[1][:]
            first = rank * mlp if name == "mlp_gate" else full_mlp + rank * mlp
            return slices[0][first : first + mlp], slices[1][first : first + mlp]

        for name, shape in shapes.items():
            weight = nn.Parameter(torch.empty(shape, dtype=torch.uint8), requires_grad=False)
            scale = nn.Parameter(
                torch.empty(128, shape[1], dtype=torch.float32), requires_grad=False
            )
            set_weight_loader(
                weight,
                self._sharded_loader(lambda s, r, n=name: to_trn2_e4m3(*rows(n, s, r))[0].t()),
            )
            set_weight_loader(
                scale,
                self._sharded_loader(
                    lambda s, r, n=name: to_trn2_e4m3(*rows(n, s, r))[1][None].expand(128, -1)
                ),
            )
            setattr(self, name, weight)
            setattr(self, f"{name}_scale", scale)
        self.register_buffer("mlp_ones", torch.ones(1, hidden, dtype=dtype), persistent=False)
        self.register_buffer("mlp_zeros", torch.zeros(1, hidden, dtype=dtype), persistent=False)
        self.mlp_fp8 = True

    def checkpoint_keys(self, prefix: str) -> dict[str, str | list[str]]:
        """Parameter name -> checkpoint key(s) of this block under ``prefix``."""
        keys = {
            "qkv_weight": [f"{prefix}{name}.weight" for name in ("q_proj", "k_proj", "v_proj")],
            "attn_out_weight": f"{prefix}attn_out.weight",
            "q_scale": f"{prefix}norm.query_norm.scale",
            "k_scale": f"{prefix}norm.key_norm.scale",
        }
        if not self.mlp_fp8:
            return {
                **keys,
                "mlp_in_weight": f"{prefix}mlp_in.weight",
                "mlp_out_weight": f"{prefix}mlp_out.weight",
            }
        for name, linear in (("mlp_gate", "mlp_in"), ("mlp_up", "mlp_in"), ("mlp_down", "mlp_out")):
            source = [f"{prefix}{linear}.weight", f"{prefix}{linear}.weight{SCALE_SUFFIX}"]
            keys[name] = keys[f"{name}_scale"] = source
        return keys

    def _gather(self, x: torch.Tensor, real_len: int) -> torch.Tensor:
        if self.tp_size > 1:
            x = sp_all_gather_seq(x, self.tp_group, self.tp_size)
        return x[:, :real_len] if x.shape[1] > real_len else x

    def gather_rows(self, x: torch.Tensor, real_len: int) -> torch.Tensor:
        """All rows of the joint sequence from this rank's local rows: TP then CP all-gather."""
        if self.cp_size > 1:
            x = sp_all_gather_seq(
                self._gather(x, x.shape[1] * self.tp_size), self.cp_group, self.cp_size
            )
            return x[:, :real_len]
        return self._gather(x, real_len)

    def _scatter(self, x: torch.Tensor, padded_len: int) -> torch.Tensor:
        if x.shape[1] < padded_len:
            x = F.pad(x, (0, 0, 0, padded_len - x.shape[1]))
        if self.tp_size > 1:
            x = sp_reduce_scatter_seq(x, self.tp_group, self.tp_size)
        return x

    def partial(self, n, cos, sin, real_len: int = 0):
        """This rank's attention + MLP output of the modulated rows ``n`` (every row at
        ``cp_size == 1``, else this CP shard), before the TP sum."""
        if can_use_dmajor_ring(n, self.cp_size, self.num_heads):
            return self._partial_dmajor(n, cos, sin, real_len)
        shape = (self.num_heads, HEAD_DIM)
        qkv = NF.qkv_proj(
            n,
            self.qkv_weight,
            d_head=HEAD_DIM,
            num_q_heads=self.num_heads,
            num_kv_heads=self.num_heads,
            cos_cache=cos.unsqueeze(0),
            sin_cache=sin.unsqueeze(0),
            qk_norm_pre_rope_q_norm=NormType.RMS_NORM,
            qk_norm_pre_rope_k_norm=NormType.RMS_NORM,
            qk_norm_pre_rope_eps=QK_EPS,
            qk_norm_pre_rope_q_gamma=self.q_scale.unsqueeze(0),
            qk_norm_pre_rope_k_gamma=self.k_scale.unsqueeze(0),
        )
        q, k, v = qkv.split(self.inner, dim=-1)
        gate_value = self._mlp_in(n)
        if self.cp_size > 1:
            num_pad = self.cp_size * n.shape[1] - real_len
            attn = cp_self_attention(
                *(t.unflatten(-1, shape) for t in (q, k, v)),
                self.scale,
                self.cp_size,
                self.cp_coord,
                self.cp_replica_groups,
                num_pad=num_pad,
                fuse_kv_permute=True,
                early_kv_permute=True,
                load_kernel=_load_ring_kernel,
            )
        else:
            q, k, v = (t.unflatten(-1, shape).transpose(1, 2) for t in (q, k, v))
            attn = nki_attend(q, k, v, self.scale)
        out = o_proj(attn, self.attn_out_weight, self.zero_bias.to(attn.dtype))
        return out + self._mlp_out(n, gate_value)

    def _partial_dmajor(self, n, cos, sin, real_len: int):
        """:meth:`partial` of a CP block whose QKV kernel hands the ring kernel d-major Q, the Q/K norms and (up to
        ``KV_RING_MAX_CP`` ranks) the K|V buffer, pad-free with the local-first bound where the kernels take it."""
        shape = (self.num_heads, HEAD_DIM)
        qkv_kwargs = dict(
            hidden=n,
            qkv_weights=self.qkv_weight,
            d_head=HEAD_DIM,
            num_heads=self.num_heads,
            cos_cache=cos.unsqueeze(0),
            sin_cache=sin.unsqueeze(0),
            qk_norm_pre_rope_eps=QK_EPS,
            qk_norm_pre_rope_q_gamma=self.q_scale.unsqueeze(0),
            qk_norm_pre_rope_k_gamma=self.k_scale.unsqueeze(0),
        )
        num_pad = self.cp_size * n.shape[1] - real_len
        local_first, dense = local_first_layout(n.shape[1], self.num_heads, self.cp_size)
        if self.cp_size <= KV_RING_MAX_CP:
            launch = _bf16_qkv_kv_ring_launch
            if local_first:
                launch = _bf16_qkv_kv_ring_dense_launch if dense else _bf16_qkv_kv_ring_kmax_launch
            kv_ring, q_dmajor, qk_sumsq = launch(**qkv_kwargs)
        else:
            v, q_dmajor, k_dmajor, qk_sumsq = _bf16_qkv_dmajor_launch(**qkv_kwargs)
        gate_value = self._mlp_in(n)
        if self.cp_size <= KV_RING_MAX_CP:
            attn = ring_attend_kv_ring(
                q_dmajor.unflatten(1, shape),
                kv_ring,
                qk_sumsq,
                self.scale,
                self.cp_size,
                self.cp_replica_groups,
                num_pad,
                local_first_bound=local_first,
                kv_ring_dense=dense,
                load_kernel=_load_ring_kernel,
            )
        else:
            attn = ring_attend_dmajor(
                q_dmajor.unflatten(1, shape),
                k_dmajor.unflatten(1, shape),
                v.unflatten(-1, shape),
                qk_sumsq,
                self.scale,
                self.cp_size,
                self.cp_replica_groups,
                num_pad,
                fuse_kv_permute=True,
                early_kv_permute=True,
                load_kernel=_load_ring_kernel,
            )
        out = o_proj(attn, self.attn_out_weight, self.zero_bias.to(attn.dtype))
        return out + self._mlp_out(n, gate_value)

    def _mlp_in(self, n):
        """The bf16 path's ``(gate, value)`` projections of the modulated rows ``n``; None on FP8 weights, whose
        kernel runs the whole MLP in :meth:`_mlp_out`."""
        if self.mlp_fp8:
            return None
        return torch.matmul(n, self.mlp_in_weight).split(self.mlp, dim=-1)

    def _mlp_out(self, n, gate_value):
        """This rank's SwiGLU output of ``n``, before the TP sum: ``silu(gate) * value`` times ``mlp_out_weight``, or
        on FP8 weights :func:`fp8_mlp`."""
        if self.mlp_fp8:
            return fp8_mlp(n, self)
        gate, value = gate_value
        return torch.matmul(F.silu(gate) * value, self.mlp_out_weight)

    def forward(self, x, n, mod: Modulation, cos, sin, real_len: int, padded_len: int):
        """One block on local rows ``x`` (residual) and ``n`` (modulated); returns ``(x, n_next)``."""
        out = self.partial(self._gather(n, real_len), cos, sin, real_len)
        out = self._scatter(out, padded_len)
        return adaln_modulate(
            out,
            mod.mul,
            mod.add,
            eps=NORM_EPS,
            norm_type="layer_norm",
            residual=x,
            gate=mod.gate,
            load_kernel=_load_adaln_kernel,
        )


class NeuronFlux3ActionTransformer(nn.Module):
    """FLUX.3 Action DiT, TP over heads/MLP with sequence-parallel residuals; eager orchestration;
    under CP the joint blocks and the video mode chain split their rows over the CP group."""

    def __init__(self, config: Flux3DiTConfig | None = None, action_world_tp: bool = False):
        super().__init__()
        self.config = config = config or Flux3DiTConfig()
        hidden = config.hidden
        self.tp_size = get_tensor_model_parallel_world_size()
        self.tp_rank = get_tensor_model_parallel_rank()
        self.tp_group = get_tp_group().device_group if self.tp_size > 1 else None
        cp = get_cp_group()
        self.cp_size, self.cp_rank = cp.world_size, cp.rank_in_group
        self.cp_group = cp.device_group if self.cp_size > 1 else None
        self.world_size = self.tp_size * self.cp_size
        if STREAM_TOKENS[VIDEO] % self.world_size:
            raise ValueError(
                f"{STREAM_TOKENS[VIDEO]} video tokens do not split evenly over "
                f"TP {self.tp_size} x CP {self.cp_size}"
            )
        if action_world_tp:
            ranks = dist.get_world_size() if dist.is_initialized() else self.world_size
            heads = hidden // HEAD_DIM
            if (
                self.cp_size < 2
                or ranks != self.world_size
                or heads % self.world_size
                or config.mlp % self.world_size
                or CHUNK % self.world_size
            ):
                raise ValueError(
                    f"action_world_tp needs CP > 1, the whole world as TP x CP (no CFG or data parallelism; "
                    f"{ranks} ranks, TP {self.tp_size} x CP {self.cp_size}) and ranks that divide {heads} "
                    f"heads, {config.mlp} MLP channels and {CHUNK} action rows"
                )
        register_replica_groups(tp_size=self.tp_size, cp_size=self.cp_size)
        self.mode_blocks = nn.ModuleDict(
            {
                s: nn.ModuleList(
                    Flux3Block(self.tp_size, self.tp_group, *self._stream_cp(s), hidden, config.mlp)
                    for _ in range(config.early_depth)
                )
                for s in STREAMS
            }
        )
        self.joint_blocks = nn.ModuleList(
            Flux3Block(self.tp_size, self.tp_group, self.cp_size, self.cp_group, hidden, config.mlp)
            for _ in range(config.joint_depth)
        )
        self.world_rank = 0
        self.action_world_blocks = None
        if action_world_tp:
            world_group, self.world_rank = register_world_group(self.world_size)
            self.action_world_blocks = nn.ModuleList(
                Flux3Block(
                    self.world_size,
                    world_group,
                    hidden=hidden,
                    mlp=config.mlp,
                    shard_rank=self.world_rank,
                )
                for _ in range(config.early_depth)
            )
        self.emb_weights = nn.ParameterDict(
            {s: nn.Parameter(torch.empty(c, hidden)) for s, c in CHANNELS.items()}
        )
        self.txt_in_weight = nn.Parameter(torch.empty(config.context_dim, hidden))
        self.final_weights = nn.ParameterDict(
            {s: nn.Parameter(torch.empty(hidden, CHANNELS[s])) for s in (VIDEO, ACTION)}
        )
        transposed = SafetensorsWeightLoader(transform=lambda s, r: s[0][:].t().contiguous())
        for param in (*self.emb_weights.values(), self.txt_in_weight, *self.final_weights.values()):
            set_weight_loader(param, transposed)

        self._host_weights: dict[str, torch.Tensor] = {}
        self._static: dict[str, Modulation] = {}
        self._layouts: dict[int, JointLayout] = {}
        self._schedules: dict[tuple, list[dict]] = {}
        self._inflight: collections.deque[torch.Tensor] = collections.deque()
        self._text_graph = self._mode_chain
        self._first_streams_graph = self._first_streams
        self._first_vcond_graph = self._first_vcond
        self._exchange_graph = self._exchange
        self._video_tp_blocks = None
        self._pair_graphs = {pair: self._mode_pair for pair in MODE_PAIRS}
        self._first_graph = self._joint_first
        self._joint_graph = self._joint_chain
        self._last_graph = self._joint_last

    def _stream_cp(self, stream: str) -> tuple[int, object]:
        """``(cp_size, cp_group)`` the mode blocks of ``stream`` split their rows over."""
        return (self.cp_size, self.cp_group) if stream in CP_STREAMS else (1, None)

    @property
    def dtype(self) -> torch.dtype:
        return self.txt_in_weight.dtype

    @property
    def device(self) -> torch.device:
        return self.txt_in_weight.device

    def checkpoint_mappings(self, prefix: str = "dit.") -> dict[str, str | list[str]]:
        """Parameter name -> checkpoint key(s) for this module."""
        mappings: dict[str, str | list[str]] = {}
        for stream, blocks in self.mode_blocks.items():
            base = (
                f"{prefix}txt_mode_blocks."
                if stream == TXT
                else (f"{prefix}content_mode_blocks.{CHECKPOINT_STREAM[stream]}.")
            )
            for i in range(len(blocks)):
                for name, key in blocks[i].checkpoint_keys(f"{base}{i}.").items():
                    mappings[f"mode_blocks.{stream}.{i}.{name}"] = key
        for i in range(len(self.joint_blocks)):
            block = self.joint_blocks[i]
            for name, key in block.checkpoint_keys(f"{prefix}single_blocks.{i}.").items():
                mappings[f"joint_blocks.{i}.{name}"] = key
        if self.action_world_blocks is not None:
            base = f"{prefix}content_mode_blocks.{CHECKPOINT_STREAM[ACTION]}."
            for i, block in enumerate(self.action_world_blocks):
                for name, key in block.checkpoint_keys(f"{base}{i}.").items():
                    mappings[f"action_world_blocks.{i}.{name}"] = key
        for stream in CHANNELS:
            mappings[f"emb_weights.{stream}"] = f"{prefix}emb_in.{CHECKPOINT_STREAM[stream]}.weight"
        for stream in (VIDEO, ACTION):
            mappings[f"final_weights.{stream}"] = (
                f"{prefix}final_layer.{CHECKPOINT_STREAM[stream]}.linear.weight"
            )
        mappings["txt_in_weight"] = f"{prefix}txt_in.weight"
        return mappings

    def host_weight_keys(self, prefix: str = "dit.") -> list[str]:
        """Checkpoint keys of the modulation weights, read on the host only."""
        names = [CHECKPOINT_STREAM[s] for s in CHANNELS] + ["txt"]
        keys = [f"{prefix}time_in.{layer}.weight" for layer in ("in_layer", "out_layer")]
        keys += [f"{prefix}vector_in.{layer}.weight" for layer in ("in_layer", "out_layer")]
        for kind in ("early_stream_modulations", "single_stream_modulations"):
            keys += [f"{prefix}{kind}.{name}.lin.weight" for name in names]
        keys += [
            f"{prefix}final_layer.{CHECKPOINT_STREAM[s]}.adaLN_modulation.1.weight"
            for s in (VIDEO, ACTION)
        ]
        return keys

    def fp8_mlp_blocks(self) -> list[Flux3Block]:
        """The blocks whose MLP runs on FP8 weights for an FP8r checkpoint: the joint blocks and the mode blocks of
        ``FP8_MLP_STREAMS``, whose rows are enough for the FP8 kernel to beat bf16. The other mode blocks run on a
        few hundred rows or fewer, on dequantized weights."""
        return [*self.joint_blocks, *(b for s in FP8_MLP_STREAMS for b in self.mode_blocks[s])]

    def _fp8r_mappings(self, mappings: dict, scaled: set[str]) -> dict[str, str | list[str]]:
        """``mappings`` of an FP8r checkpoint: each parameter whose checkpoint weights are FP8 (``scaled``) also
        reads their row scales, and its loader reads the weights dequantized to bf16 (``RowScaledSlice``). The FP8
        MLP weights (``Flux3Block.use_fp8_mlp``) keep their own loaders."""
        params = dict(self.named_parameters())
        out = {}
        for name, mapped in mappings.items():
            keys = [mapped] if isinstance(mapped, str) else mapped
            fp8 = [key in scaled for key in keys]
            if any(key.endswith(SCALE_SUFFIX) for key in keys) or not any(fp8):
                out[name] = mapped
                continue
            if not all(fp8):
                raise ValueError(f"{name}: checkpoint keys {keys} mix FP8 and unquantized weights")
            loader = get_weight_loader(params[name])

            def transform(slices, rank, loader=loader):
                pairs = [RowScaledSlice(w, s) for w, s in zip(slices[::2], slices[1::2])]
                return loader.load(pairs, rank)

            set_weight_loader(params[name], SafetensorsWeightLoader(transform=transform))
            out[name] = [k for key in keys for k in (key, f"{key}{SCALE_SUFFIX}")]
        return out

    def load_weights(self, policy_dir: str, prefix: str = "dit.") -> None:
        """Load this TP rank's shards and the host modulation weights from ``model.safetensors``. An FP8r checkpoint
        keeps the MLP weights of :meth:`fp8_mlp_blocks` in FP8 and dequantizes every other FP8 weight to bf16."""
        path = f"{policy_dir}/model.safetensors"
        scaled = scaled_weight_keys(path)
        if scaled:
            for block in self.fp8_mlp_blocks():
                block.use_fp8_mlp(self.dtype)
        mappings = self.checkpoint_mappings(prefix)
        if scaled:
            mappings = self._fp8r_mappings(mappings, scaled)
        result = SafetensorsCheckpoint(policy_dir).load_sharded_pipelined(
            self.tp_rank,
            self.tp_size,
            self,
            mappings,
            torch.device("cpu"),
        )
        params = dict(self.named_parameters())
        state = {
            k: v.to(params[k].dtype) if v.is_floating_point() else v
            for k, v in result.state_dict.items()
        }
        missing = sorted(name for name in params if name not in state)
        if missing:
            raise RuntimeError(f"FLUX.3 Action checkpoint {policy_dir} is missing {missing[:8]}")
        self.load_state_dict(state, strict=False, assign=True)
        with safe_open(path, framework="pt") as f:
            self._host_weights = {
                k.removeprefix(prefix): (
                    dequantize_rows(f.get_tensor(k), f.get_tensor(f"{k}{SCALE_SUFFIX}"))
                    if k in scaled
                    else f.get_tensor(k).to(torch.bfloat16)
                )
                for k in self.host_weight_keys(prefix)
            }
        self._static = {}
        self._schedules = {}

    def _host_vector(self, timestep: torch.Tensor) -> torch.Tensor:
        """``time_in(t) + vector_in(0)`` in bf16 on the host, as BFL ``_embed_timestep``."""
        w = self._host_weights
        emb = timestep_embedding(timestep).to(torch.bfloat16)
        temb = F.linear(
            F.silu(F.linear(emb, w["time_in.in_layer.weight"])), w["time_in.out_layer.weight"]
        )
        vector = torch.zeros(1, self.config.vector_dim, dtype=torch.bfloat16)
        vemb = F.linear(
            F.silu(F.linear(vector, w["vector_in.in_layer.weight"])),
            w["vector_in.out_layer.weight"],
        )
        return temb.to(torch.bfloat16) + vemb

    def _host_modulation(self, kind: str, stream: str, vector: torch.Tensor):
        """``(1 + scale, shift, gate)`` ``[1, D]`` bf16 rows of one stream modulation."""
        name = "txt" if stream == TXT else CHECKPOINT_STREAM[stream]
        out = F.linear(F.silu(vector), self._host_weights[f"{kind}.{name}.lin.weight"])
        shift, scale, gate = out.chunk(3, dim=-1)
        return 1 + scale, shift, gate

    def _device_modulation(self, rows) -> Modulation:
        hidden = self.config.hidden
        mul, add, gate = (t.reshape(1, -1, hidden).contiguous().to(self.device) for t in rows)
        return Modulation(mul, add, gate)

    def static_modulations(self) -> dict[str, Modulation]:
        """Early (mode-block) modulations of the text and conditioning streams at ``t = 0``."""
        if not self._static:
            vector = self._host_vector(torch.zeros(1))
            self._static = {
                s: self._device_modulation(
                    self._host_modulation("early_stream_modulations", s, vector)
                )
                for s in STATIC_STREAMS
            }
        return self._static

    def _shard(self, tokens: int, cp: int, ids: torch.Tensor):
        """``(total, shard, rows, cos, sin)`` of a ``tokens``-row sequence padded to ``tp * cp`` rows: this
        rank's unclamped rows, and under CP this CP shard's RoPE rows."""
        cp_rank = self.cp_rank if cp > 1 else 0
        total = padded(tokens, self.tp_size * cp)
        shard = total // cp
        local = shard // self.tp_size
        start = cp_rank * shard + self.tp_rank * local
        cos, sin = rope_tables(ids)
        if cp > 1:
            shard_rows = torch.arange(cp_rank * shard, (cp_rank + 1) * shard).clamp(max=tokens - 1)
            cos, sin = cos[shard_rows], sin[shard_rows]
        rows = torch.arange(start, start + local)
        return total, shard, rows, cos.to(self.device), sin.to(self.device)

    def layout(self, text_tokens: int) -> JointLayout:
        """Build (once per text length) this rank's stream and joint layouts and RoPE rows."""
        if text_tokens in self._layouts:
            return self._layouts[text_tokens]
        ids = stream_position_ids(text_tokens)
        tokens = {TXT: text_tokens, **STREAM_TOKENS}
        streams = {}
        for s in STREAMS:
            _, shard, rows, cos, sin = self._shard(tokens[s], self._stream_cp(s)[0], ids[s])
            rows = rows.clamp(max=tokens[s] - 1).to(self.device)
            streams[s] = StreamLayout(tokens[s], shard, rows, cos, sin)
        joint = sum(tokens.values())
        total = padded(joint, self.tp_size * self.cp_size)
        shard = total // self.cp_size
        video = streams[VIDEO].shard_tokens
        others = [(s, 0, tokens[s]) for s in STREAMS if s != VIDEO]
        pieces = []
        for k in range(self.cp_size):
            pieces.append((VIDEO, k * video, (k + 1) * video))
            pieces += _take(others, shard - video)
        total, shard, rows, cos, sin = self._shard(
            joint, self.cp_size, torch.cat([ids[s][a:b] for s, a, b in pieces])
        )
        video_tp = None
        if self.cp_size > 1:
            _, tp_shard, tp_rows, tp_cos, tp_sin = self._shard(tokens[VIDEO], 1, ids[VIDEO])
            tp_rows = tp_rows.clamp(max=tokens[VIDEO] - 1).to(self.device)
            video_tp = StreamLayout(tokens[VIDEO], tp_shard, tp_rows, tp_cos, tp_sin)
        action_world = None
        if self.action_world_blocks is not None:
            world_shard = padded(tokens[ACTION], self.world_size)
            local = world_shard // self.world_size
            world_rows = torch.arange(self.world_rank * local, (self.world_rank + 1) * local)
            world_cos, world_sin = rope_tables(ids[ACTION])
            action_world = StreamLayout(
                tokens[ACTION],
                world_shard,
                world_rows.clamp(max=tokens[ACTION] - 1).to(self.device),
                world_cos.to(self.device),
                world_sin.to(self.device),
            )
        offset = rows - self.cp_rank * shard
        rest = self.cp_rank * (shard - video) + offset - video
        head_rows = torch.where(offset < video, offset, video + rest)
        layout = JointLayout(
            tokens=joint,
            padded_tokens=total,
            shard_tokens=shard,
            rows=rows,
            head_rows=head_rows.to(self.device),
            cos=cos,
            sin=sin,
            streams=streams,
            pieces=tuple(pieces),
            video_tp=video_tp,
            action_world=action_world,
        )
        self._layouts[text_tokens] = layout
        return layout

    def schedule(self, timesteps: Sequence[float], text_tokens: int) -> list[dict]:
        """Per-step device modulations for ``timesteps`` (model t) at one text length: mode
        blocks, this rank's joint rows (zero on the pad rows) and the final heads."""
        key = (tuple(timesteps), text_tokens)
        if key in self._schedules:
            return self._schedules[key]
        layout = self.layout(text_tokens)
        static_vector = self._host_vector(torch.zeros(1))
        static_joint = {
            s: self._host_modulation("single_stream_modulations", s, static_vector)
            for s in STATIC_STREAMS
        }
        w = self._host_weights
        hidden = self.config.hidden
        steps = []
        for t in timesteps:
            vector = self._host_vector(torch.tensor([t], dtype=torch.float32))
            joint = dict(static_joint)
            step = {}
            for s in (VIDEO, ACTION):
                step[s] = self._device_modulation(
                    self._host_modulation("early_stream_modulations", s, vector)
                )
                joint[s] = self._host_modulation("single_stream_modulations", s, vector)
            rows = []
            for part in range(3):
                pad = joint[TXT][part].new_zeros(layout.padded_tokens - layout.tokens, hidden)
                full = torch.cat(
                    [joint[s][part].expand(b - a, hidden) for s, a, b in layout.pieces] + [pad]
                )
                rows.append(full[layout.rows])
            step["joint"] = self._device_modulation(rows)
            activated = F.silu(vector)
            for s in (VIDEO, ACTION):
                shift_w, scale_w = w[
                    f"final_layer.{CHECKPOINT_STREAM[s]}.adaLN_modulation.1.weight"
                ].chunk(2)
                step[f"final_{s}"] = (
                    F.linear(activated, scale_w).add_(1).unsqueeze(1).to(self.device),
                    F.linear(activated, shift_w).unsqueeze(1).to(self.device),
                )
            steps.append(step)
        self._schedules[key] = steps
        return steps

    @staticmethod
    def _mode_chain(
        blocks,
        tokens,
        weight,
        mod: Modulation,
        rows,
        cos,
        sin,
        real_len: int,
        padded_len: int,
    ):
        """Embed this rank's rows of one stream, run its mode blocks and all-gather the stream: the full
        stream over TP and CP, or this CP rank's shard over TP for a CP stream."""
        x = torch.matmul(tokens.index_select(1, rows).to(weight.dtype), weight)
        n = adaln_modulate(
            x,
            mod.mul,
            mod.add,
            eps=NORM_EPS,
            norm_type="layer_norm",
            load_kernel=_load_adaln_kernel,
        )
        for block in blocks:
            x, n = Flux3Block.forward(block, x, n, mod, cos, sin, real_len, padded_len)
        if blocks[0].cp_size > 1:
            return blocks[0]._gather(x, x.shape[1] * blocks[0].tp_size)
        return blocks[0].gather_rows(x, real_len)

    @staticmethod
    def _mode_pair(first: tuple, second: tuple):
        """Two independent streams' ``_mode_chain`` calls in one graph; each tuple holds one call's arguments."""
        return (
            NeuronFlux3ActionTransformer._mode_chain(*first),
            NeuronFlux3ActionTransformer._mode_chain(*second),
        )

    @staticmethod
    def _first_streams(video: tuple, action: tuple, action_cond: tuple, video_rows: int):
        """The first step's video (TP only, every row) and action mode chains and the action_cond chain on
        one chip; returns the exchange payload (the first ``video_rows`` video rows, action, action_cond)
        and the whole video stream."""
        chain = NeuronFlux3ActionTransformer._mode_chain
        video_full = chain(*video)
        payload = torch.cat(
            [video_full[:, :video_rows], chain(*action), chain(*action_cond)], dim=1
        )
        return payload, video_full

    @staticmethod
    def _first_vcond(video_cond: tuple, payload_rows: int):
        """The video_cond mode chain; returns it zero-padded to the exchange payload rows and as is."""
        stream = NeuronFlux3ActionTransformer._mode_chain(*video_cond)
        return F.pad(stream, (0, 0, 0, payload_rows - stream.shape[1])), stream

    @staticmethod
    def _exchange(block, payload, mine, chip: int, video_rows: int, video_cond_rows: int):
        """All-gather both chips' payloads over the CP pair; returns this chip's first-step video shard,
        video_cond, action and action_cond streams (chip 0 ran the VAE and video_cond, chip 1 the rest)."""
        rows = payload.shape[1]
        gathered = sp_all_gather_seq(payload, block.cp_group, block.cp_size)
        other = gathered[:, (1 - chip) * rows : (2 - chip) * rows]
        actions = other if chip == 0 else payload
        action = actions[:, video_rows : video_rows + CHUNK]
        action_cond = actions[:, video_rows + CHUNK : video_rows + CHUNK + 1]
        if chip == 0:
            return other[:, :video_rows], mine, action, action_cond
        video = mine[:, video_rows : 2 * video_rows]
        return video.contiguous(), other[:, :video_cond_rows], action, action_cond

    @staticmethod
    def _joint_head(streams: list[torch.Tensor], padded_len: int, rows, mod: Modulation):
        """This rank's ``rows`` of ``cat(streams)`` zero-padded to ``padded_len`` rows and their
        first-block modulation."""
        full = torch.cat(streams, dim=1)
        full = F.pad(full, (0, 0, 0, padded_len - full.shape[1]))
        x = full.index_select(1, rows)
        return x, adaln_modulate(
            x,
            mod.mul,
            mod.add,
            eps=NORM_EPS,
            norm_type="layer_norm",
            load_kernel=_load_adaln_kernel,
        )

    @staticmethod
    def _joint_chain(blocks, x, n, mod: Modulation, cos, sin, real_len: int, padded_len: int):
        for block in blocks:
            x, n = Flux3Block.forward(block, x, n, mod, cos, sin, real_len, padded_len)
        return x, n

    @staticmethod
    def _joint_first(
        streams, head_len: int, head_rows, blocks, mod: Modulation, cos, sin, real_len, padded_len
    ):
        """The joint head, then the first joint blocks, in one graph."""
        x, n = NeuronFlux3ActionTransformer._joint_head(streams, head_len, head_rows, mod)
        return NeuronFlux3ActionTransformer._joint_chain(
            blocks, x, n, mod, cos, sin, real_len, padded_len
        )

    @staticmethod
    def _joint_last(blocks, x, n, mod: Modulation, cos, sin, real_len: int, padded_len: int, final):
        """The last joint blocks, then ``_final`` with the arguments in ``final``, in one graph."""
        x, _ = NeuronFlux3ActionTransformer._joint_chain(
            blocks, x, n, mod, cos, sin, real_len, padded_len
        )
        return NeuronFlux3ActionTransformer._final(final[0], x, real_len, *final[1:])

    @staticmethod
    def _final(block, x, real_len: int, video_spans, action_spans, weights, video_mod, action_mod):
        """Final LayerNorm + modulation and both output heads on this rank's rows, then one gather of
        the head outputs; returns the video and action rows from their joint-order spans."""
        h = F.layer_norm(x.float(), (x.shape[-1],), eps=NORM_EPS).to(x.dtype)
        heads = [
            torch.matmul(h * scale + shift, weight)
            for weight, (scale, shift) in zip(weights, (video_mod, action_mod))
        ]
        out = block.gather_rows(torch.cat(heads, dim=-1), real_len)
        video, action = out.split([heads[0].shape[-1], heads[1].shape[-1]], dim=-1)
        return (
            torch.cat([video[:, a:b] for a, b in video_spans], dim=1),
            torch.cat([action[:, a:b] for a, b in action_spans], dim=1),
        )

    def _track(self, outputs):
        """Bound the graphs in flight by waiting on the output submitted ``_MAX_INFLIGHT_GRAPHS - 2`` ago;
        ``outputs`` is a graph's tensor or tuple of tensors, returned unchanged."""
        self._inflight.append(outputs[0] if isinstance(outputs, tuple) else outputs)
        if len(self._inflight) > _MAX_INFLIGHT_GRAPHS - 2:
            await_device_tensor(self._inflight.popleft())
        return outputs

    def _mode_args(
        self, stream: str, tokens, mod: Modulation, layout: JointLayout, world: bool = False
    ) -> tuple:
        """``_mode_chain`` arguments of one stream; ``world`` takes the action stream's world-TP blocks."""
        sl = layout.action_world if world else layout.streams[stream]
        weight = self.txt_in_weight if stream == TXT else self.emb_weights[stream]
        return (
            self.action_world_blocks if world else self.mode_blocks[stream],
            tokens,
            weight,
            mod,
            sl.rows,
            sl.cos,
            sl.sin,
            sl.tokens,
            sl.shard_tokens,
        )

    def _run_text(self, tokens, mod: Modulation, layout: JointLayout) -> torch.Tensor:
        return self._track(self._text_graph(*self._mode_args(TXT, tokens, mod, layout)))

    def _run_pair(self, pair: tuple[str, str], tokens, mods, layout: JointLayout):
        """The mode chains of the two streams in ``pair`` as one graph."""
        world = layout.action_world is not None
        args = [
            self._mode_args(s, t, m, layout, world=world and s == ACTION)
            for s, t, m in zip(pair, tokens, mods)
        ]
        return self._track(self._pair_graphs[pair](*args))

    @torch.inference_mode()
    def prepare_text(self, ctx: torch.Tensor) -> torch.Tensor:
        """``[1, L, 20480]`` text context -> the full ``[1, L, D]`` text stream after its mode blocks."""
        return self._run_text(ctx, self.static_modulations()[TXT], self.layout(ctx.shape[1]))

    @torch.inference_mode()
    def prepare_observation(
        self, video_cond: torch.Tensor, action_cond: torch.Tensor, layout: JointLayout
    ):
        """Conditioning tokens ``[1, 340, 96]`` and ``[1, 1, 8]`` -> their full streams after the mode blocks."""
        static = self.static_modulations()
        pair = (VIDEO_COND, ACTION_COND)
        return self._run_pair(pair, (video_cond, action_cond), [static[s] for s in pair], layout)

    @torch.inference_mode()
    def predict_streams(self, video, action, step: dict, layout: JointLayout):
        """Video and action mode chains of one step, shared by every guidance pass."""
        pair = (VIDEO, ACTION)
        return self._run_pair(pair, (video, action), [step[s] for s in pair], layout)

    def _video_tp(self) -> list:
        """The video mode blocks over TP alone: shallow copies sharing the CP blocks' parameters."""
        if self._video_tp_blocks is None:
            blocks = []
            for block in self.mode_blocks[VIDEO]:
                tp_block = copy.copy(block)
                tp_block.cp_size, tp_block.cp_group = 1, None
                tp_block.cp_coord = tp_block.cp_replica_groups = None
                blocks.append(tp_block)
            self._video_tp_blocks = blocks
        return self._video_tp_blocks

    @torch.inference_mode()
    def first_streams(self, video, action, action_cond, step: dict, layout: JointLayout):
        """Chip 1's share of the first step beside chip 0's VAE: the video (TP only) and action mode
        chains and the action_cond chain; returns ``(payload, video stream)`` for :meth:`exchange`."""
        sl = layout.video_tp
        video_args = (
            self._video_tp(),
            video,
            self.emb_weights[VIDEO],
            step[VIDEO],
            sl.rows,
            sl.cos,
            sl.sin,
            sl.tokens,
            sl.shard_tokens,
        )
        static = self.static_modulations()
        out = self._first_streams_graph(
            video_args,
            self._mode_args(ACTION, action, step[ACTION], layout),
            self._mode_args(ACTION_COND, action_cond, static[ACTION_COND], layout),
            layout.streams[VIDEO].shard_tokens,
        )
        return self._track(out)

    @torch.inference_mode()
    def first_video_cond(self, video_cond, layout: JointLayout):
        """Chip 0's video_cond mode chain after its VAE; returns ``(payload, video_cond stream)``."""
        rows = layout.streams[VIDEO].shard_tokens + CHUNK + 1
        args = self._mode_args(
            VIDEO_COND, video_cond, self.static_modulations()[VIDEO_COND], layout
        )
        return self._track(self._first_vcond_graph(args, rows))

    @torch.inference_mode()
    def exchange(self, payload, mine, chip: int, layout: JointLayout):
        """The first step's streams on this chip after one CP all-gather of the two chips' payloads."""
        out = self._exchange_graph(
            self.joint_blocks[0],
            payload,
            mine,
            chip,
            layout.streams[VIDEO].shard_tokens,
            STREAM_TOKENS[VIDEO_COND],
        )
        return self._track(out)

    @torch.inference_mode()
    def predict_joint(
        self, txt, video, video_cond, action, action_cond, step: dict, layout: JointLayout
    ):
        """The joint blocks and the output heads of one pass on this CP rank's video shard ``video`` (the
        whole stream without CP); returns bf16 ``[1, 2720, 96]``, ``[1, 32, 8]``."""
        mod = step["joint"]
        k = JOINT_BLOCKS_PER_GRAPH
        rope = (layout.cos, layout.sin, layout.tokens, layout.shard_tokens)
        head_len = layout.padded_tokens - STREAM_TOKENS[VIDEO] + video.shape[1]
        streams = [video, txt, video_cond, action, action_cond]
        chunks = [self.joint_blocks[i : i + k] for i in range(0, len(self.joint_blocks), k)]
        last = chunks.pop() if len(chunks) > 1 else []
        x, n = self._track(
            self._first_graph(streams, head_len, layout.head_rows, chunks[0], mod, *rope)
        )
        for blocks in chunks[1:]:
            x, n = self._track(self._joint_graph(blocks, x, n, mod, *rope))
        final = (
            self.joint_blocks[0],
            layout.spans(VIDEO),
            layout.spans(ACTION),
            (self.final_weights[VIDEO], self.final_weights[ACTION]),
            step[f"final_{VIDEO}"],
            step[f"final_{ACTION}"],
        )
        out = self._last_graph(last, x, n, mod, *rope, final)
        self._track(out[0])
        return out

    def compile(self, *args, **kwargs) -> "NeuronFlux3ActionTransformer":
        """Compile every unit; NEFFs build lazily on first use."""
        args_ = (TRANSFORMER_COMPILER_ARGS, *args)
        self._text_graph = compile_unit(self._mode_chain, f"flux3_mode_{TXT}", *args_, **kwargs)
        self._first_streams_graph = compile_unit(
            self._first_streams, "flux3_first_streams", *args_, **kwargs
        )
        self._first_vcond_graph = compile_unit(
            self._first_vcond, "flux3_first_vcond", *args_, **kwargs
        )
        self._exchange_graph = compile_unit(
            self._exchange, "flux3_first_exchange", *args_, **kwargs
        )
        self._pair_graphs = {
            pair: compile_unit(self._mode_pair, f"flux3_mode_{'_'.join(pair)}", *args_, **kwargs)
            for pair in MODE_PAIRS
        }
        self._first_graph = compile_unit(
            self._joint_first, f"flux3_joint_head_x{JOINT_BLOCKS_PER_GRAPH}", *args_, **kwargs
        )
        self._joint_graph = compile_unit(
            self._joint_chain, f"flux3_joint_x{JOINT_BLOCKS_PER_GRAPH}", *args_, **kwargs
        )
        self._last_graph = compile_unit(
            self._joint_last, f"flux3_joint_x{JOINT_BLOCKS_PER_GRAPH}_final", *args_, **kwargs
        )
        return self

    def drain(self) -> None:
        """Wait for every tracked graph output."""
        while self._inflight:
            await_device_tensor(self._inflight.popleft())
