# SPDX-License-Identifier: Apache-2.0
"""CPU checks that option values the port cannot serve are refused with an error that names the
option."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("vllm_omni.diffusion.registry", reason="vllm_omni not installed")


def test_prompt_token_buckets_is_a_list_of_token_counts():
    from gr00t_neuron.pipeline_gr00t import _token_counts

    assert _token_counts(None, "prompt_token_buckets") == ()
    assert _token_counts([16, 32], "prompt_token_buckets") == (16, 32)
    for value in (16, "16", [16.5], ["16"]):
        with pytest.raises(ValueError, match="prompt_token_buckets"):
            _token_counts(value, "prompt_token_buckets")


@pytest.mark.parametrize(
    "every_n, depth, image_blocks", [(2, 4, True), (1, 4, False), (2, 2, False)]
)
def test_kv_cache_needs_an_image_block(every_n, depth, image_blocks):
    """The check passes exactly when ``cross_keys`` gives the image keys and values that
    ``cached_step`` takes."""
    from gr00t_neuron.action_head import ActionDenoiser, require_image_blocks

    config = SimpleNamespace(
        diffusion_model_cfg={
            "num_attention_heads": 2,
            "attention_head_dim": 4,
            "num_layers": depth,
            "output_dim": 8,
        },
        attend_text_every_n_blocks=every_n,
        input_embedding_dim=8,
        backbone_embedding_dim=6,
        hidden_size=8,
        max_action_dim=5,
        action_horizon=3,
        num_inference_timesteps=4,
    )
    denoiser = ActionDenoiser(config, 0, torch.float32, (1,), 2)
    keys_values = denoiser.cross_keys(torch.randn(1, 5, 6))
    assert (len(keys_values) == 4) == image_blocks
    if image_blocks:
        require_image_blocks(config)
    else:
        with pytest.raises(ValueError, match="cross_attention_kv_cache"):
            require_image_blocks(config)
