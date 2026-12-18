# SPDX-License-Identifier: Apache-2.0
"""CPU tests of YuE2's acoustic stage: the stage hand-off and the static-shape NAR.

The NAR tests build a tiny random checkpoint with the released tensor names. They check
what the Neuron port changes relative to a plain implementation: explicit attention, the
padded AR bucket, tiling, and cutting the stack into several graphs must not change the
latents.
"""

import json
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("vllm_omni")

from vllm_omni_neuron.diffusion.models.yue2 import stage_input  # noqa: E402
from vllm_omni_neuron.diffusion.models.yue2.stage_input import (  # noqa: E402
    CODEC_OFFSET,
    KEY_CODEC,
    KEY_PREFIX,
    MUSIC_END,
    MUSIC_START,
    ar2acoustic,
)
from vllm_omni_neuron.diffusion.models.yue2.yue2_transformer import (  # noqa: E402
    MASKED,
    Yue2NAR,
    attend_causal,
    attend_keys,
    attend_keys_flash,
)

PREFIX = [stage_input.EOD, 11, 12, stage_input.ABC_START, 13, stage_input.ABC_END, MUSIC_START]


def _ar_output(token_ids, cumulative=None):
    output = SimpleNamespace(token_ids=token_ids, cumulative_token_ids=cumulative)
    return [SimpleNamespace(outputs=[output])]


def test_ar2acoustic_builds_the_acoustic_request():
    generated = [CODEC_OFFSET + 5, CODEC_OFFSET + 7, MUSIC_END]
    request = ar2acoustic(
        _ar_output(generated[-1:], cumulative=generated), {"prompt_token_ids": PREFIX, "seed": 9}
    )
    assert request["extra"] == {KEY_PREFIX: PREFIX, KEY_CODEC: [5, 7]}
    assert request["seed"] == 9


def test_ar2acoustic_accepts_a_prompt_list_and_plain_token_ids():
    request = ar2acoustic(_ar_output([CODEC_OFFSET]), [{"prompt_token_ids": PREFIX}])
    assert request["extra"][KEY_CODEC] == [0]
    assert "seed" not in request


@pytest.mark.parametrize(
    "generated, prompt",
    [
        ([17, 18], {"prompt_token_ids": PREFIX}),  # text tokens: an ABC-phase output
        ([CODEC_OFFSET + 1], {"prompt_token_ids": PREFIX[:-1]}),  # not a semantic prompt
        ([CODEC_OFFSET + 1], {"prompt": "text"}),  # no token ids
        ([MUSIC_END], {"prompt_token_ids": PREFIX}),  # no frames
    ],
)
def test_ar2acoustic_rejects_what_the_acoustic_stage_cannot_use(generated, prompt):
    assert ar2acoustic(_ar_output(generated), prompt) is None
    assert ar2acoustic([], prompt) is None


def _reference_attention(q, k, v, mask):
    """SDPA with K/V heads expanded to the query heads; q [Tq, H, D], k / v [Tk, Hkv, D]."""
    groups = q.shape[1] // k.shape[1]
    kh = k.transpose(0, 1).repeat_interleave(groups, dim=0)
    vh = v.transpose(0, 1).repeat_interleave(groups, dim=0)
    return F.scaled_dot_product_attention(q.transpose(0, 1), kh, vh, attn_mask=mask).transpose(0, 1)


@pytest.mark.parametrize("tile", [3, 8, 64])
def test_attend_keys_matches_sdpa(tile):
    torch.manual_seed(0)
    q, k, v = torch.randn(7, 4, 8), torch.randn(19, 2, 8), torch.randn(19, 2, 8)
    key_mask = torch.zeros(1, 19)
    key_mask[:, 5:9] = MASKED
    want = _reference_attention(q, k, v, key_mask == 0)
    torch.testing.assert_close(attend_keys(q, k, v, key_mask, tile), want, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("tile", [3, 8, 64])
def test_attend_causal_matches_sdpa(tile):
    torch.manual_seed(0)
    q, k, v = torch.randn(13, 4, 8), torch.randn(13, 2, 8), torch.randn(13, 2, 8)
    rows = torch.arange(13)
    allowed = rows[None, :] <= rows[:, None]
    mask = torch.where(allowed, 0.0, MASKED)
    want = _reference_attention(q, k, v, allowed)
    torch.testing.assert_close(attend_causal(q, k, v, mask, tile), want, atol=1e-5, rtol=1e-5)


def test_attend_keys_flash_matches_attend_keys():
    """The flash path's wiring: the AR cache as a d-major prefix of ``used`` real keys, the
    NAR's own K/V as the current chunk, and the query heads sharing a K/V head. Off Trainium
    ``flash_attention`` runs its own torch fallback, so this checks the layouts and the
    prefix length, not the kernel."""
    torch.manual_seed(0)
    bucket, used, nar_len = 19, 12, 7
    q = torch.randn(nar_len, 4, 8)
    k = torch.randn(bucket + nar_len, 2, 8)
    v = torch.randn(bucket + nar_len, 2, 8)
    # The padding the kernel must not read: between the real prefix and the NAR's own keys.
    key_mask = torch.zeros(1, bucket + nar_len)
    key_mask[:, used:bucket] = MASKED
    want = attend_keys(q, k, v, key_mask, tile=4096)

    ar_k = k[:bucket].permute(1, 2, 0).contiguous()  # [Hkv, D, bucket]
    ar_v = k.new_tensor(v[:bucket].transpose(0, 1))  # [Hkv, bucket, D]
    got = attend_keys_flash(
        q, k[bucket:], v[bucket:], ar_k, ar_v, torch.tensor([used], dtype=torch.int32)
    )
    assert got.shape == want.shape
    torch.testing.assert_close(got, want, atol=2e-4, rtol=2e-4)


TINY = {
    "hidden_size": 32, "num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 2,
    "head_dim": 8, "intermediate_size": 48, "vocab_size": CODEC_OFFSET + 40, "rms_norm_eps": 1e-6,
    "rope_theta": 1000000, "max_position_embeddings": 256, "max_latent_frames": 256, "timestep_shift": 1.0,
}  # fmt: skip


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory):
    """A random checkpoint with the released tensor names and a tiny config."""
    from safetensors.torch import save_file

    torch.manual_seed(1)
    hidden, inner, head = TINY["hidden_size"], TINY["intermediate_size"], TINY["head_dim"]
    q_dim, kv_dim = TINY["num_attention_heads"] * head, TINY["num_key_value_heads"] * head
    state = {
        "model.embed_tokens.weight": torch.randn(TINY["vocab_size"], hidden) * 0.5,
        "lm_head.weight": torch.randn(TINY["vocab_size"], hidden),
        "model.norm.weight": torch.rand(hidden) + 0.5,
        "latent_pos_embed.pe": torch.randn(TINY["max_latent_frames"], hidden) * 0.1,
        "vae2llm.weight": torch.randn(hidden, 64) * 0.2, "vae2llm.bias": torch.randn(hidden) * 0.1,
        "llm2vae.weight": torch.randn(64, hidden) * 0.2, "llm2vae.bias": torch.randn(64) * 0.1,
        "time_embedder.mlp.0.weight": torch.randn(hidden, 256) * 0.1, "time_embedder.mlp.0.bias": torch.zeros(hidden),
        "time_embedder.mlp.2.weight": torch.randn(hidden, hidden) * 0.1, "time_embedder.mlp.2.bias": torch.zeros(hidden),
    }  # fmt: skip
    for layer in range(TINY["num_hidden_layers"]):
        for attn, mlp, norms in (
            ("self_attn", "mlp", ("input_layernorm", "post_attention_layernorm")),
            ("nar_self_attn", "nar_mlp", ("nar_input_layernorm", "nar_pre_mlp_layernorm")),
        ):
            base = f"model.layers.{layer}."
            state[f"{base}{attn}.q_proj.weight"] = torch.randn(q_dim, hidden) * 0.2
            state[f"{base}{attn}.k_proj.weight"] = torch.randn(kv_dim, hidden) * 0.2
            state[f"{base}{attn}.v_proj.weight"] = torch.randn(kv_dim, hidden) * 0.2
            state[f"{base}{attn}.o_proj.weight"] = torch.randn(hidden, q_dim) * 0.2
            state[f"{base}{attn}.q_norm.weight"] = torch.rand(head) + 0.5
            state[f"{base}{attn}.k_norm.weight"] = torch.rand(head) + 0.5
            state[f"{base}{mlp}.gate_proj.weight"] = torch.randn(inner, hidden) * 0.2
            state[f"{base}{mlp}.up_proj.weight"] = torch.randn(inner, hidden) * 0.2
            state[f"{base}{mlp}.down_proj.weight"] = torch.randn(hidden, inner) * 0.2
            for norm in norms:
                state[f"{base}{norm}.weight"] = torch.rand(hidden) + 0.5
    path = tmp_path_factory.mktemp("yue2_tiny")
    (path / "config.json").write_text(json.dumps(TINY))
    save_file(state, str(path / "model.safetensors"))
    return path


def _latents(checkpoint, **kwargs):
    nar = Yue2NAR(checkpoint, frames=12, dtype=torch.float32, **kwargs)
    return nar.synthesize(PREFIX, list(range(12)), seed=3)


def test_nar_is_invariant_to_bucket_tiling_and_graph_split(tiny_checkpoint):
    """The exact-fit bucket in one untiled graph is the plain computation; nothing the
    Neuron port adds may change it."""
    exact = len(PREFIX) + 12 + 1
    want = _latents(tiny_checkpoint, ar_bucket=exact, layers_per_graph=4, query_tile=4096)
    assert want.shape == (12, 64) and torch.isfinite(want).all() and want.std() > 0
    for kwargs in (
        {"ar_bucket": 64, "layers_per_graph": 4, "query_tile": 4096},  # padded prefix
        {"ar_bucket": exact, "layers_per_graph": 4, "query_tile": 6},  # tiled attention
        {"ar_bucket": exact, "layers_per_graph": 3, "query_tile": 4096},  # uneven graph split
        {"ar_bucket": 40, "layers_per_graph": 1, "query_tile": 10},  # all together
    ):
        torch.testing.assert_close(_latents(tiny_checkpoint, **kwargs), want, atol=2e-4, rtol=2e-4)


def test_nar_flash_attention_matches_the_torch_path(tiny_checkpoint):
    """``attention="flash"`` must produce the same latents as the explicit attention. The
    padded bucket is where the two differ most: the mask excludes the pad keys, the kernel's
    prefix length never reads them."""
    want = _latents(tiny_checkpoint, ar_bucket=64, layers_per_graph=4, query_tile=4096)
    got = _latents(tiny_checkpoint, ar_bucket=64, layers_per_graph=4, attention="flash")
    torch.testing.assert_close(got, want, atol=2e-4, rtol=2e-4)


def test_nar_rejects_an_unknown_attention(tiny_checkpoint):
    with pytest.raises(ValueError, match="attention must be"):
        Yue2NAR(tiny_checkpoint, frames=12, ar_bucket=24, attention="nope")


def test_nar_depends_on_the_seed_and_the_tokens(tiny_checkpoint):
    nar = Yue2NAR(tiny_checkpoint, frames=12, ar_bucket=32, dtype=torch.float32)
    base = nar.synthesize(PREFIX, list(range(12)), seed=3)
    torch.testing.assert_close(nar.synthesize(PREFIX, list(range(12)), seed=3), base)
    assert not torch.allclose(nar.synthesize(PREFIX, list(range(12)), seed=4), base)
    assert not torch.allclose(nar.synthesize(PREFIX, list(range(1, 13)), seed=3), base)


def test_nar_rejects_requests_the_graphs_were_not_compiled_for(tiny_checkpoint):
    nar = Yue2NAR(tiny_checkpoint, frames=12, ar_bucket=24, dtype=torch.float32)
    with pytest.raises(ValueError, match="compiled for 12 frames"):
        nar.synthesize(PREFIX, list(range(11)), seed=0)
    with pytest.raises(ValueError, match="outside 0..32767"):
        nar.synthesize(PREFIX, [40000] * 12, seed=0)
    with pytest.raises(ValueError, match="exceeds the 24-token bucket"):
        nar.synthesize(PREFIX * 2, list(range(12)), seed=0)
    with pytest.raises(ValueError, match="exceeds the model context"):
        Yue2NAR(tiny_checkpoint, frames=12, ar_bucket=250, dtype=torch.float32)
