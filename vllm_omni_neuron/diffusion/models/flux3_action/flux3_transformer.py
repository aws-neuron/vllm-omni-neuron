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
import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
import vllm_neuron.functional as NF
from nkilib.core.utils.common_types import NormType
from safetensors import safe_open
from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
from vllm.distributed.parallel_state import get_tp_group
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader, set_weight_loader
from vllm_omni.diffusion.distributed.parallel_state import get_sp_group as get_cp_group

from vllm_omni_neuron.diffusion.attention.cp_attention import cp_self_attention, nki_attend, o_proj
from vllm_omni_neuron.diffusion.device import await_device_tensor
from vllm_omni_neuron.diffusion.distributed.parallel_state import (
    get_cp_replica_groups,
    register_replica_groups,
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

HIDDEN = 3072
NUM_HEADS = 24
HEAD_DIM = 128
MLP = 9216
EARLY_DEPTH = 5
JOINT_DEPTH = 28
CONTEXT_DIM = 20480
VECTOR_DIM = 768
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

FPS = 15.0
TEMPORAL_DOWNSAMPLE = 4
STREAM_TOKENS = {
    VIDEO: VIDEO_FRAMES * LATENT_HW[0] * LATENT_HW[1],
    VIDEO_COND: LATENT_HW[0] * LATENT_HW[1],
    ACTION: CHUNK,
    ACTION_COND: 1,
}

JOINT_BLOCKS_PER_GRAPH = 7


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


def timestep_embedding(timestep: torch.Tensor, dim: int = 256) -> torch.Tensor:
    """Sinusoidal fp32 embedding of ``timestep * 1000`` (BFL ``_timestep_embedding``)."""
    scaled = timestep * 1000.0
    half = dim // 2
    frequencies = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32) / half)
    angles = scaled[:, None].float() * frequencies[None]
    return torch.cat((torch.cos(angles), torch.sin(angles)), dim=-1)


def padded(length: int, multiple: int) -> int:
    """Smallest multiple of ``multiple`` that holds ``length`` rows."""
    return -(-length // multiple) * multiple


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
    kv_valid: torch.Tensor | None  # CP pad-key mask [1, shard_tokens], 1 real / 0 pad, else None


@dataclass(frozen=True)
class JointLayout:
    """Joint-sequence layout for one text length on this (CP, TP) rank."""

    tokens: int  # real joint tokens: text + video + video_cond + action + action_cond
    padded_tokens: int  # tokens padded to a multiple of tp * cp
    shard_tokens: int  # padded_tokens / cp: the query rows of one CP rank
    rows: torch.Tensor  # [padded_tokens / (tp * cp)] int64 rows of the zero-padded joint sequence
    cos: torch.Tensor  # fp32 [tokens, head_dim]; under CP this rank's [shard_tokens, head_dim]
    sin: torch.Tensor
    kv_valid: torch.Tensor | None  # CP pad-key mask [1, shard_tokens], 1 real / 0 pad, else None
    streams: dict[str, StreamLayout]
    segments: tuple[int, ...]  # token counts of txt, video, video_cond, action, action_cond


class Flux3Block(nn.Module):
    """FLUX.3 block (mode or joint): QKV with QK RMSNorm + RoPE, SwiGLU, parallel attention and MLP,
    TP over heads and MLP channels with this rank's ``1 / tp`` of the rows as its residual."""

    def __init__(self, tp_size: int, tp_group=None, cp_size: int = 1, cp_group=None):
        super().__init__()
        if NUM_HEADS % tp_size or MLP % tp_size:
            raise ValueError(
                f"tp_size {tp_size} must divide {NUM_HEADS} heads and {MLP} MLP channels"
            )
        self.tp_size = tp_size
        self.tp_group = tp_group
        self.cp_size = cp_size
        self.cp_group = cp_group
        self.cp_coord = get_cp_group() if cp_size > 1 else None
        self.cp_replica_groups = get_cp_replica_groups(tp_size, cp_size) if cp_size > 1 else None
        self.num_heads = NUM_HEADS // tp_size
        self.inner = self.num_heads * HEAD_DIM
        self.mlp = MLP // tp_size
        self.scale = HEAD_DIM**-0.5
        self.qkv_weight = nn.Parameter(torch.empty(HIDDEN, 3 * self.inner))
        self.mlp_in_weight = nn.Parameter(torch.empty(HIDDEN, 2 * self.mlp))
        self.attn_out_weight = nn.Parameter(torch.empty(self.inner, HIDDEN))
        self.mlp_out_weight = nn.Parameter(torch.empty(self.mlp, HIDDEN))
        self.q_scale = nn.Parameter(torch.empty(HEAD_DIM))
        self.k_scale = nn.Parameter(torch.empty(HEAD_DIM))
        self.register_buffer("zero_bias", torch.zeros(1, HIDDEN), persistent=False)
        self._set_loaders()

    def _set_loaders(self) -> None:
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
            value = slices[0][MLP + rank * mlp : MLP + (rank + 1) * mlp]
            return torch.cat([gate, value], dim=0).t().contiguous()

        set_weight_loader(self.qkv_weight, SafetensorsWeightLoader(transform=qkv))
        set_weight_loader(self.mlp_in_weight, SafetensorsWeightLoader(transform=mlp_in))
        set_weight_loader(
            self.attn_out_weight,
            SafetensorsWeightLoader(
                transform=lambda s, r: s[0][:, r * inner : (r + 1) * inner].t().contiguous()
            ),
        )
        set_weight_loader(
            self.mlp_out_weight,
            SafetensorsWeightLoader(
                transform=lambda s, r: s[0][:, r * mlp : (r + 1) * mlp].t().contiguous()
            ),
        )
        for scale in (self.q_scale, self.k_scale):
            set_weight_loader(scale, SafetensorsWeightLoader(transform=lambda s, r: s[0][:][perm]))

    def checkpoint_keys(self, prefix: str) -> dict[str, str | list[str]]:
        """Parameter name -> checkpoint key(s) of this block under ``prefix``."""
        return {
            "qkv_weight": [f"{prefix}{name}.weight" for name in ("q_proj", "k_proj", "v_proj")],
            "mlp_in_weight": f"{prefix}mlp_in.weight",
            "attn_out_weight": f"{prefix}attn_out.weight",
            "mlp_out_weight": f"{prefix}mlp_out.weight",
            "q_scale": f"{prefix}norm.query_norm.scale",
            "k_scale": f"{prefix}norm.key_norm.scale",
        }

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

    def partial(self, n, cos, sin, real_len: int = 0, kv_valid=None):
        """This rank's attention + MLP output of the modulated rows ``n`` (every row at
        ``cp_size == 1``, else this CP shard), before the TP sum."""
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
        gate, value = torch.matmul(n, self.mlp_in_weight).split(self.mlp, dim=-1)
        if self.cp_size > 1:
            num_pad = self.cp_size * n.shape[1] - real_len
            attn = cp_self_attention(
                *(t.unflatten(-1, shape) for t in (q, k, v)),
                self.scale,
                self.cp_size,
                self.cp_coord,
                self.cp_replica_groups,
                kv_valid if num_pad else None,
                num_pad,
                fuse_kv_permute=True,
            )
        else:
            q, k, v = (t.unflatten(-1, shape).transpose(1, 2) for t in (q, k, v))
            attn = nki_attend(q, k, v, self.scale)
        out = o_proj(attn, self.attn_out_weight, self.zero_bias.to(attn.dtype))
        return out + torch.matmul(F.silu(gate) * value, self.mlp_out_weight)

    def forward(
        self, x, n, mod: Modulation, cos, sin, real_len: int, padded_len: int, kv_valid=None
    ):
        """One block on local rows ``x`` (residual) and ``n`` (modulated); returns ``(x, n_next)``."""
        out = self.partial(self._gather(n, real_len), cos, sin, real_len, kv_valid)
        out = self._scatter(out, padded_len)
        return adaln_modulate(
            out,
            mod.mul,
            mod.add,
            eps=NORM_EPS,
            norm_type="layer_norm",
            residual=x,
            gate=mod.gate,
        )


class NeuronFlux3ActionTransformer(nn.Module):
    """FLUX.3 Action DiT, TP over heads/MLP with sequence-parallel residuals; eager orchestration;
    under CP the joint blocks and the video mode chain split their rows over the CP group."""

    def __init__(self):
        super().__init__()
        self.tp_size = get_tensor_model_parallel_world_size()
        self.tp_rank = get_tensor_model_parallel_rank()
        self.tp_group = get_tp_group().device_group if self.tp_size > 1 else None
        cp = get_cp_group()
        self.cp_size, self.cp_rank = cp.world_size, cp.rank_in_group
        self.cp_group = cp.device_group if self.cp_size > 1 else None
        register_replica_groups(tp_size=self.tp_size, cp_size=self.cp_size)
        self.mode_blocks = nn.ModuleDict(
            {
                s: nn.ModuleList(
                    Flux3Block(self.tp_size, self.tp_group, *self._stream_cp(s))
                    for _ in range(EARLY_DEPTH)
                )
                for s in STREAMS
            }
        )
        self.joint_blocks = nn.ModuleList(
            Flux3Block(self.tp_size, self.tp_group, self.cp_size, self.cp_group)
            for _ in range(JOINT_DEPTH)
        )
        self.emb_weights = nn.ParameterDict(
            {s: nn.Parameter(torch.empty(c, HIDDEN)) for s, c in CHANNELS.items()}
        )
        self.txt_in_weight = nn.Parameter(torch.empty(CONTEXT_DIM, HIDDEN))
        self.final_weights = nn.ParameterDict(
            {s: nn.Parameter(torch.empty(HIDDEN, CHANNELS[s])) for s in (VIDEO, ACTION)}
        )
        transposed = SafetensorsWeightLoader(transform=lambda s, r: s[0][:].t().contiguous())
        for param in (*self.emb_weights.values(), self.txt_in_weight, *self.final_weights.values()):
            set_weight_loader(param, transposed)

        self._host_weights: dict[str, torch.Tensor] = {}
        self._static: dict[str, Modulation] = {}
        self._layouts: dict[int, JointLayout] = {}
        self._schedules: dict[tuple, list[dict]] = {}
        self._inflight: collections.deque[torch.Tensor] = collections.deque()
        self._mode_graphs = {s: self._mode_chain for s in STREAMS}
        self._head_graph = self._joint_head
        self._joint_graph = self._joint_chain
        self._final_graph = self._final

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

    def load_weights(self, policy_dir: str, prefix: str = "dit.") -> None:
        """Load this TP rank's shards and the host modulation weights from ``model.safetensors``."""
        result = SafetensorsCheckpoint(policy_dir).load_sharded_pipelined(
            self.tp_rank,
            self.tp_size,
            self,
            self.checkpoint_mappings(prefix),
            torch.device("cpu"),
        )
        state = {
            k: v.to(self.dtype) if v.is_floating_point() else v
            for k, v in result.state_dict.items()
        }
        missing = sorted(name for name, _ in self.named_parameters() if name not in state)
        if missing:
            raise RuntimeError(f"FLUX.3 Action checkpoint {policy_dir} is missing {missing[:8]}")
        self.load_state_dict(state, strict=False, assign=True)
        with safe_open(f"{policy_dir}/model.safetensors", framework="pt") as f:
            self._host_weights = {
                k.removeprefix(prefix): f.get_tensor(k).to(torch.bfloat16)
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
        vector = torch.zeros(1, VECTOR_DIM, dtype=torch.bfloat16)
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
        mul, add, gate = (t.reshape(1, -1, HIDDEN).contiguous().to(self.device) for t in rows)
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
        """``(total, shard, rows, cos, sin, kv_valid)`` of a ``tokens``-row sequence padded to ``tp * cp``
        rows: this rank's unclamped rows, and under CP this CP shard's RoPE rows and pad-key mask."""
        cp_rank = self.cp_rank if cp > 1 else 0
        total = padded(tokens, self.tp_size * cp)
        shard = total // cp
        local = shard // self.tp_size
        start = cp_rank * shard + self.tp_rank * local
        cos, sin = rope_tables(ids)
        kv_valid = None
        if cp > 1:
            shard_rows = torch.arange(cp_rank * shard, (cp_rank + 1) * shard)
            if total != tokens:
                kv_valid = (shard_rows < tokens).to(self.dtype)[None].to(self.device)
            shard_rows = shard_rows.clamp(max=tokens - 1)
            cos, sin = cos[shard_rows], sin[shard_rows]
        rows = torch.arange(start, start + local)
        return total, shard, rows, cos.to(self.device), sin.to(self.device), kv_valid

    def layout(self, text_tokens: int) -> JointLayout:
        """Build (once per text length) this rank's stream and joint layouts and RoPE rows."""
        if text_tokens in self._layouts:
            return self._layouts[text_tokens]
        ids = stream_position_ids(text_tokens)
        tokens = {TXT: text_tokens, **STREAM_TOKENS}
        streams = {}
        for s in STREAMS:
            _, shard, rows, cos, sin, kv_valid = self._shard(
                tokens[s], self._stream_cp(s)[0], ids[s]
            )
            rows = rows.clamp(max=tokens[s] - 1).to(self.device)
            streams[s] = StreamLayout(tokens[s], shard, rows, cos, sin, kv_valid)
        joint = sum(tokens.values())
        total, shard, rows, cos, sin, kv_valid = self._shard(
            joint, self.cp_size, torch.cat([ids[s] for s in STREAMS])
        )
        layout = JointLayout(
            tokens=joint,
            padded_tokens=total,
            shard_tokens=shard,
            rows=rows.to(self.device),
            cos=cos,
            sin=sin,
            kv_valid=kv_valid,
            streams=streams,
            segments=tuple(tokens[s] for s in STREAMS),
        )
        self._layouts[text_tokens] = layout
        return layout

    def schedule(self, timesteps: Sequence[float], text_tokens: int) -> list[dict]:
        """Per-step device modulations for ``timesteps`` (model t) at one text length: mode
        blocks, this rank's joint rows and the final heads."""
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
                full = torch.cat(
                    [joint[s][part].expand(n, HIDDEN) for s, n in zip(STREAMS, layout.segments)]
                    + [joint[TXT][part].expand(layout.padded_tokens - layout.tokens, HIDDEN)]
                )
                rows.append(full[layout.rows.cpu()])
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
        kv_valid=None,
    ):
        """Embed this rank's rows of one stream, run its mode blocks and all-gather the full stream."""
        x = torch.matmul(tokens.index_select(1, rows).to(weight.dtype), weight)
        n = adaln_modulate(x, mod.mul, mod.add, eps=NORM_EPS, norm_type="layer_norm")
        for block in blocks:
            x, n = Flux3Block.forward(block, x, n, mod, cos, sin, real_len, padded_len, kv_valid)
        return blocks[0].gather_rows(x, real_len)

    @staticmethod
    def _joint_head(streams: list[torch.Tensor], padded_len: int, rows, mod: Modulation):
        """This rank's rows of the zero-padded joint sequence and their first-block modulation."""
        full = torch.cat(streams, dim=1)
        full = F.pad(full, (0, 0, 0, padded_len - full.shape[1]))
        x = full.index_select(1, rows)
        return x, adaln_modulate(x, mod.mul, mod.add, eps=NORM_EPS, norm_type="layer_norm")

    @staticmethod
    def _joint_chain(
        blocks, x, n, mod: Modulation, cos, sin, real_len: int, padded_len: int, kv_valid=None
    ):
        for block in blocks:
            x, n = Flux3Block.forward(block, x, n, mod, cos, sin, real_len, padded_len, kv_valid)
        return x, n

    @staticmethod
    def _final(block, x, real_len: int, video_span, action_span, weights, video_mod, action_mod):
        """Final LayerNorm + modulation and both output heads on this rank's rows, then one gather of
        the head outputs; returns the video and action rows."""
        h = F.layer_norm(x.float(), (HIDDEN,), eps=NORM_EPS).to(x.dtype)
        heads = [
            torch.matmul(h * scale + shift, weight)
            for weight, (scale, shift) in zip(weights, (video_mod, action_mod))
        ]
        out = block.gather_rows(torch.cat(heads, dim=-1), real_len)
        video, action = out.split([heads[0].shape[-1], heads[1].shape[-1]], dim=-1)
        (v0, v1), (a0, a1) = video_span, action_span
        return video[:, v0:v1].contiguous(), action[:, a0:a1].contiguous()

    def _track(self, outputs):
        """Bound the graphs in flight by waiting on the output submitted ``_MAX_INFLIGHT_GRAPHS - 2`` ago;
        ``outputs`` is a graph's tensor or tuple of tensors, returned unchanged."""
        self._inflight.append(outputs[0] if isinstance(outputs, tuple) else outputs)
        if len(self._inflight) > _MAX_INFLIGHT_GRAPHS - 2:
            await_device_tensor(self._inflight.popleft())
        return outputs

    def _run_mode(self, stream: str, tokens, mod: Modulation, layout: JointLayout) -> torch.Tensor:
        sl = layout.streams[stream]
        weight = self.txt_in_weight if stream == TXT else self.emb_weights[stream]
        return self._track(
            self._mode_graphs[stream](
                self.mode_blocks[stream],
                tokens,
                weight,
                mod,
                sl.rows,
                sl.cos,
                sl.sin,
                sl.tokens,
                sl.shard_tokens,
                sl.kv_valid,
            )
        )

    @torch.inference_mode()
    def prepare_text(self, ctx: torch.Tensor) -> torch.Tensor:
        """``[1, L, 20480]`` text context -> the full ``[1, L, D]`` text stream after its mode blocks."""
        return self._run_mode(TXT, ctx, self.static_modulations()[TXT], self.layout(ctx.shape[1]))

    @torch.inference_mode()
    def prepare_observation(
        self, video_cond: torch.Tensor, action_cond: torch.Tensor, layout: JointLayout
    ):
        """Conditioning tokens ``[1, 340, 96]`` and ``[1, 1, 8]`` -> their full streams after the mode blocks."""
        static = self.static_modulations()
        return (
            self._run_mode(VIDEO_COND, video_cond, static[VIDEO_COND], layout),
            self._run_mode(ACTION_COND, action_cond, static[ACTION_COND], layout),
        )

    @torch.inference_mode()
    def predict_streams(self, video, action, step: dict, layout: JointLayout):
        """Video and action mode chains of one step, shared by every guidance pass."""
        return (
            self._run_mode(VIDEO, video, step[VIDEO], layout),
            self._run_mode(ACTION, action, step[ACTION], layout),
        )

    @torch.inference_mode()
    def predict_joint(
        self, txt, video, video_cond, action, action_cond, step: dict, layout: JointLayout
    ):
        """28 joint blocks and the output heads of one pass; returns bf16 ``[1, 2720, 96]``, ``[1, 32, 8]``."""
        mod = step["joint"]
        x, n = self._track(
            self._head_graph(
                [txt, video, video_cond, action, action_cond],
                layout.padded_tokens,
                layout.rows,
                mod,
            )
        )
        k = JOINT_BLOCKS_PER_GRAPH
        for i in range(0, JOINT_DEPTH, k):
            x, n = self._track(
                self._joint_graph(
                    self.joint_blocks[i : i + k],
                    x,
                    n,
                    mod,
                    layout.cos,
                    layout.sin,
                    layout.tokens,
                    layout.shard_tokens,
                    layout.kv_valid,
                )
            )
        seg = layout.segments
        video_start = seg[0]
        action_start = seg[0] + seg[1] + seg[2]
        out = self._final_graph(
            self.joint_blocks[0],
            x,
            layout.tokens,
            (video_start, video_start + seg[1]),
            (action_start, action_start + seg[3]),
            (self.final_weights[VIDEO], self.final_weights[ACTION]),
            step[f"final_{VIDEO}"],
            step[f"final_{ACTION}"],
        )
        self._track(out[0])
        return out

    def compile(self, *args, **kwargs) -> "NeuronFlux3ActionTransformer":
        """Compile every unit; NEFFs build lazily on first use."""
        args_ = (TRANSFORMER_COMPILER_ARGS, *args)
        self._mode_graphs = {
            s: compile_unit(self._mode_chain, f"flux3_mode_{s}", *args_, **kwargs) for s in STREAMS
        }
        self._head_graph = compile_unit(self._joint_head, "flux3_joint_head", *args_, **kwargs)
        self._joint_graph = compile_unit(
            self._joint_chain, f"flux3_joint_x{JOINT_BLOCKS_PER_GRAPH}", *args_, **kwargs
        )
        self._final_graph = compile_unit(self._final, "flux3_final", *args_, **kwargs)
        return self

    def drain(self) -> None:
        """Wait for every tracked graph output."""
        while self._inflight:
            await_device_tensor(self._inflight.popleft())
