# SPDX-License-Identifier: Apache-2.0
"""CPU checks of ``sharded_patch_mergers`` and ``compact_uploads`` on a small vision tower with
random weights and on the language model's token interleaving."""

import threading
from types import SimpleNamespace

import pytest
import torch

GRID = (4, 4)
TP = 4
VISION = SimpleNamespace(
    hidden_size=32,
    num_heads=4,
    intermediate_size=64,
    depth=2,
    deepstack_visual_indexes=[0],
    spatial_merge_size=2,
    out_hidden_size=24,
    in_channels=3,
    temporal_patch_size=2,
    patch_size=2,
)


@pytest.fixture
def checkpoint(tmp_path):
    """A checkpoint directory with random tensors under the vision tower's names."""
    from gr00t_neuron.checkpoint import VISION as PREFIX
    from gr00t_neuron.checkpoint import Gr00tCheckpoint
    from safetensors.torch import save_file

    generator = torch.Generator().manual_seed(0)
    width, mlp_dim, inner = VISION.hidden_size, VISION.intermediate_size, VISION.hidden_size * 4
    shapes = {
        "patch_embed.proj.weight": (width, 3, 2, 2, 2),
        "patch_embed.proj.bias": (width,),
        "pos_embed.weight": (GRID[0] * GRID[1], width),
    }
    for merger, norm in (("merger.", width), ("deepstack_merger_list.0.", inner)):
        shapes |= {
            merger + "norm.weight": (norm,),
            merger + "norm.bias": (norm,),
            merger + "linear_fc1.weight": (inner, inner),
            merger + "linear_fc1.bias": (inner,),
            merger + "linear_fc2.weight": (VISION.out_hidden_size, inner),
            merger + "linear_fc2.bias": (VISION.out_hidden_size,),
        }
    for block in (f"blocks.{i}." for i in range(VISION.depth)):
        shapes |= {
            block + "norm1.weight": (width,),
            block + "norm1.bias": (width,),
            block + "norm2.weight": (width,),
            block + "norm2.bias": (width,),
            block + "attn.qkv.weight": (3 * width, width),
            block + "attn.qkv.bias": (3 * width,),
            block + "attn.proj.weight": (width, width),
            block + "attn.proj.bias": (width,),
            block + "mlp.linear_fc1.weight": (mlp_dim, width),
            block + "mlp.linear_fc1.bias": (mlp_dim,),
            block + "mlp.linear_fc2.weight": (width, mlp_dim),
            block + "mlp.linear_fc2.bias": (width,),
        }
    tensors = {
        PREFIX + name: 0.2 * torch.randn(shape, generator=generator)
        for name, shape in shapes.items()
    }
    save_file(tensors, str(tmp_path / "model.safetensors"))
    return Gr00tCheckpoint(str(tmp_path))


def _encoder(checkpoint, **options):
    from gr00t_neuron.vision import Qwen3VisionEncoder

    encoder = Qwen3VisionEncoder(VISION, GRID, torch.float32, **options).eval()
    encoder.load_weights(checkpoint)
    return encoder


def _run_ranks(checkpoint, patches, **options):
    """Rank 0's outputs of ``TP`` ranks run in step: a barrier adds what the ranks hand to each
    all-reduce."""
    parts, total, outputs = {}, {}, {}
    barrier = threading.Barrier(TP, action=lambda: total.update(sum=sum(parts.values())))

    def run(rank):
        def all_reduce(x):
            parts[rank] = x
            barrier.wait(timeout=60)
            return total["sum"]

        encoder = _encoder(checkpoint, tp=TP, tp_rank=rank, all_reduce=all_reduce, **options)
        with torch.no_grad():
            outputs[rank] = encoder(patches)

    threads = [threading.Thread(target=run, args=(rank,)) for rank in range(TP)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return outputs[0]


def test_sharded_mergers_match_replicated(checkpoint):
    patches = torch.randn(2, GRID[0] * GRID[1], 24, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        tokens, deepstack = _encoder(checkpoint)(patches)
    for options in ({}, {"sharded_mergers": True}):
        shard_tokens, shard_deepstack = _run_ranks(checkpoint, patches, **options)
        torch.testing.assert_close(shard_tokens, tokens, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(shard_deepstack, deepstack, rtol=1e-4, atol=1e-5)


def test_uint8_patches_match_image_processor(checkpoint):
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor

    processor = Qwen2VLImageProcessor()
    generator = torch.Generator().manual_seed(2)
    size = (GRID[0] * VISION.patch_size, GRID[1] * VISION.patch_size)
    images = torch.randint(0, 256, (2, 3, *size), dtype=torch.uint8, generator=generator)
    floats = processor.rescale_and_normalize(images, True, 1 / 255, True, (0.5,) * 3, (0.5,) * 3)
    patches, _, _ = processor.patchify(floats, VISION.patch_size, 2, 2)
    pixels, _, _ = processor.patchify(images, VISION.patch_size, 2, 1)

    encoder = _encoder(checkpoint, uint8_patches=True)
    assert torch.equal(encoder._patches(pixels), patches)
    with torch.no_grad():
        tokens, deepstack = encoder(pixels)
        expected_tokens, expected_deepstack = _encoder(checkpoint)(patches)
    assert torch.equal(tokens, expected_tokens)
    assert torch.equal(deepstack, expected_deepstack)


def test_text_rows_interleave():
    from gr00t_neuron.qwen import QwenLanguageModel

    config = SimpleNamespace(num_attention_heads=4, num_key_value_heads=2, intermediate_size=8)
    starts, tokens, length = (2, 9), 4, 15
    image = torch.zeros(length, dtype=torch.bool)
    for start in starts:
        image[start : start + tokens] = True
    text, image_tokens = torch.randn(1, length, 6), torch.randn(len(starts), tokens, 6)
    whole = QwenLanguageModel(config, 0, starts, torch.float32)
    rows = QwenLanguageModel(config, 0, starts, torch.float32, text_rows=True)
    expected = whole._interleave(text, image_tokens)
    assert torch.equal(expected[0, image], image_tokens.flatten(0, 1))
    assert torch.equal(expected[0, ~image], text[0, ~image])
    assert torch.equal(rows._interleave(text[:, ~image], image_tokens), expected)
