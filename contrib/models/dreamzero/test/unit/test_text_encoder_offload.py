# SPDX-License-Identifier: Apache-2.0
"""CPU check of the text encoder's offload and of the prompt cache, on a small UMT5."""

import pytest
import torch

pytest.importorskip("vllm_omni_neuron.diffusion.models.umt5_encoder", reason="plugin not installed")

SMALL = {
    "d_model": 32,
    "d_kv": 8,
    "d_ff": 64,
    "num_heads": 4,
    "num_layers": 2,
    "vocab_size": 64,
    "relative_attention_num_buckets": 32,
    "relative_attention_max_distance": 128,
}


@pytest.fixture
def model_dir(tmp_path, monkeypatch):
    """A checkpoint directory with random text-encoder weights of the small configuration."""
    from dreamzero_neuron import text_encoder
    from safetensors.torch import save_file

    monkeypatch.setattr(text_encoder, "CONFIG", SMALL)
    names = {"embed_tokens.weight": "token_embedding.weight", "final_norm.weight": "norm.weight"}
    for i in range(SMALL["num_layers"]):
        for ours, theirs in text_encoder.BLOCK_KEYS.items():
            names[f"blocks.{i}.{ours}.weight"] = f"blocks.{i}.{theirs}.weight"
    generator = torch.Generator().manual_seed(0)
    encoder = text_encoder.UMT5TextEncoder()
    tensors = {
        text_encoder.TEXT_ENCODER + names[name]: torch.randn(param.shape, generator=generator)
        for name, param in encoder.named_parameters()
    }
    save_file(tensors, str(tmp_path / "model.safetensors"))
    return str(tmp_path)


def _prompt():
    ids = torch.zeros(1, 16, dtype=torch.long)
    ids[0, :5] = torch.tensor([7, 21, 3, 40, 1])
    return ids, (ids != 0).long()


def test_offload_frees_the_encoder_and_reproduces_the_embeddings(model_dir):
    from dreamzero_neuron.text_encoder import UMT5TextEncoder

    device = torch.device("cpu")
    encoders = [UMT5TextEncoder(offload=offload).eval() for offload in (False, True)]
    embeds = []
    for encoder in encoders:
        encoder.load_weights(model_dir)
        for _ in range(2):
            with torch.no_grad(), encoder.device_session(device):
                assert {p.device.type for p in encoder.parameters()} == {"cpu"}
                embeds.append(encoder(*_prompt()).last_hidden_state.clone())
    assert {p.device.type for p in encoders[0].parameters()} == {"cpu"}
    assert {p.device.type for p in encoders[1].parameters()} == {"meta"}
    assert embeds[0].abs().max() > 0
    for other in embeds[1:]:
        assert torch.equal(other, embeds[0])


class _DeviceShard(torch.Tensor):
    """A host shard whose ``.to()`` makes a new tensor, as a copy to a device does."""

    def to(self, *args, **kwargs):
        return torch.Tensor.clone(self).as_subclass(torch.Tensor)


def test_load_in_inference_mode_keeps_the_traced_graph(model_dir):
    from dreamzero_neuron.text_encoder import UMT5TextEncoder

    traced = []

    def backend(graph, example_inputs, **kwargs):
        traced.append(graph)
        return graph.forward

    encoder = UMT5TextEncoder(offload=True).eval()
    encoder.load_weights(model_dir)
    encoder._shards = {name: s.as_subclass(_DeviceShard) for name, s in encoder._shards.items()}
    encoder.compile(backend=backend)
    embeds = []
    # A request runs in inference mode; its load must not make Dynamo trace the graph again.
    with torch.inference_mode():
        for _ in range(3):
            with encoder.device_session(torch.device("cpu")):
                embeds.append(encoder(*_prompt()).last_hidden_state.clone())
    assert len(traced) == 1
    assert embeds[0].abs().max() > 0
    assert torch.equal(embeds[1], embeds[0]) and torch.equal(embeds[2], embeds[0])


def test_prompt_cache_encodes_a_known_prompt_once():
    from dreamzero_neuron.text_encoder import PromptCache

    encoded = []

    def encode(ids, mask):
        encoded.append(int(ids[0, 0]))
        return ids.float()

    cache = PromptCache(encode, size=2)
    mask = torch.ones(1, 4, dtype=torch.long)
    a, b, c = (torch.full((1, 4), value) for value in (1, 2, 3))
    first = cache(a, mask)
    assert cache(a.clone(), mask) is first
    cache(b, mask)
    cache(a, mask)
    # A third prompt replaces the one used least recently, b.
    cache(c, mask)
    cache(a, mask)
    assert encoded == [1, 2, 3]
    cache(b, mask)
    assert encoded == [1, 2, 3, 2]
