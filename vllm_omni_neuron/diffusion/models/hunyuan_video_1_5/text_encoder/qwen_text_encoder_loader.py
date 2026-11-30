# SPDX-License-Identifier: Apache-2.0
"""Load-on-encode / offload-after loader for the TP-sharded Qwen2.5-VL text encoder."""

from __future__ import annotations

import torch
import torch.nn as nn

from vllm_omni_neuron.diffusion.models.hunyuan_video_1_5.text_encoder.offload_io import (
    load_state_dict,
    read_shm,
    state_dict_nbytes,
    write_shm,
)
from vllm_omni_neuron.diffusion.models.hunyuan_video_1_5.text_encoder.offload_loader import (
    SharedMemoryModelLoader,
)

from .embed_graphs import install_output_capturing_hooks
from .qwen_tp import (
    _expand_kv_heads,
    _pad_qo_heads,
    _padded_q_heads,
    recompute_rotary_buffers,
    shard_text_encoder_on_meta,
)


class QwenTextEncoderLoader(SharedMemoryModelLoader):
    """Stages the padded-Q checkpoint in /dev/shm once and loads this rank's shard per encode."""

    def __init__(
        self,
        model: nn.Module,
        path: str,
        device,
        *,
        tp_size: int,
        group=None,
        dtype: torch.dtype = torch.float16,
    ) -> None:
        """Create the loader and shard ``model`` (on meta) once.

        Args:
            model: The ``Qwen2_5_VLTextModel`` to manage, on the meta device.
            path: The text encoder's HF model directory.
            device: Device to materialise onto.
            tp_size: TP degree.
            group: The TP process group; None for the world group.
            dtype: dtype floating-point weights are cast to when staged.
        """
        self.tp_size = tp_size
        self.dtype = dtype
        # Shard and install the output-capturing hooks once, not per load: each load then only fills this
        # rank's shard, and the hooks are in place before the embed graph is traced (transformers would
        # otherwise install them lazily inside the trace, which fullgraph cannot compile).
        shard_text_encoder_on_meta(model, tp_size, group)
        model.config.use_cache = False
        install_output_capturing_hooks(model)
        super().__init__(model, path, device)

    def stage_to_shm(self, module: nn.Module, checkpoint_path: str, shm_path: str) -> None:
        """Rank 0: load and cast the checkpoint, convert each layer to the padded-Q layout (pad Q/O,
        expand K/V), and save it to ``shm_path``."""
        state_dict = load_state_dict(checkpoint_path)
        # Cast floating-point tensors to the encoder dtype; leave any other dtype as-is.
        state_dict = {
            k: (v.to(self.dtype) if torch.is_floating_point(v) else v)
            for k, v in state_dict.items()
        }
        # ``module`` already carries the TP structure, so stage on a fresh unsharded build of it.
        with torch.device("meta"):
            unsharded = type(module)(module.config)
        missing, _ = unsharded.load_state_dict(state_dict, assign=True, strict=False)
        if missing:
            # Left on meta, these would only fail at the first encode, without a name.
            raise RuntimeError(
                f"{checkpoint_path}: {len(missing)} text-encoder weights missing, e.g. {missing[:5]}"
            )
        config = unsharded.config
        num_q_heads = config.num_attention_heads
        head_dim = config.hidden_size // num_q_heads
        padded_q_heads = _padded_q_heads(num_q_heads, self.tp_size)
        for layer in unsharded.layers:
            _pad_qo_heads(layer.self_attn, num_q_heads, padded_q_heads, head_dim)
            _expand_kv_heads(layer.self_attn, config, padded_q_heads, head_dim)
        staged = unsharded.state_dict()
        write_shm(shm_path, state_dict_nbytes(staged), lambda dst: torch.save(staged, dst))

    def compute_non_persistent_buffers(self, module: nn.Module) -> None:
        """Recompute the config-derived rotary ``inv_freq`` buffers (absent from the checkpoint)."""
        # fp32, as upstream keeps it: a rounded fp16/bf16 inv_freq skews the rotation angle by an
        # error that grows with position, which the rotary forward's later .float() cannot undo.
        recompute_rotary_buffers(module, torch.float32)

    def load_to_device(self, module: nn.Module, shm_path: str, device) -> None:
        """Fill this rank's shard from ``shm_path`` into the (already sharded) modules on
        ``device``."""
        state_dict = read_shm(shm_path, "cpu")
        self._materialize_shards(module, state_dict, device)
