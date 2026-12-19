# SPDX-License-Identifier: Apache-2.0
"""Module test (Neuron): bounded attention_cte vs dense-mask SDPA (fp32 reference) at the Omni-Reason shapes.

One NeuronCore, LNC=2, 8 heads (one TP4 rank's share), head_dim 128, bf16 inputs, the packed mask
(condition rows attend condition keys; target rows attend every key). The bf16 CPU SDPA error is the
comparison floor.

    NEURON_RT_VISIBLE_CORES=0 python -m pytest contrib/models/omni_reason/test/module/test_bounded_attention.py -v -s
"""

import os

import pytest

os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
os.environ.setdefault("VLLM_NEURON_BACKEND", "neuron_native")
os.environ.setdefault("VLLM_NEURON_LIBTORCH_NEURONX_LITE", "1")
os.environ.setdefault("NEURON_RT_ROOT_COMM_ID", "localhost:61239")   # LNC=2 needs a root comm id at world size 1

# (tokens, condition prefix): 25 frames, 49 frames + reference image, 97 frames
SHAPES = [(1008, 560), (2704, 2256), (3696, 2240)]


@pytest.mark.neuron
@pytest.mark.parametrize("tokens,prefix", SHAPES)
def test_bounded_attention_matches_dense_mask(tokens, prefix):
    import vllm_omni_neuron.bootstrap  # noqa: F401
    import libtorch_neuronx_lite  # noqa: F401
    import torch
    import torch.nn.functional as F
    from vllm_neuron.envs import get_compile_backend_name

    from omni_reason_neuron.omni_reason_attention import (
        Q_TILE, bounded_attend, get_bounded_launch, kernel_bounds, row_bounds_from_mask)

    get_bounded_launch()                       # build the HOP eagerly, outside the traced region
    torch.manual_seed(tokens)
    h, d = 8, 128
    q, k, v = (torch.randn(1, tokens, h, d, dtype=torch.bfloat16) for _ in range(3))
    mask = torch.zeros(1, 1, tokens, tokens, dtype=torch.bool)
    mask[..., :prefix, :prefix] = True
    mask[..., prefix:, :] = True
    lo, hi = row_bounds_from_mask(mask[:, 0])
    bmin, bmax = kernel_bounds(lo, hi, h, -(-tokens // Q_TILE) * Q_TILE)
    scale = d ** -0.5

    def sdpa(*t):
        return F.scaled_dot_product_attention(*(x.transpose(1, 2) for x in t), attn_mask=mask,
                                              scale=scale).transpose(1, 2)

    ref = sdpa(q.float(), k.float(), v.float())
    floor = ((sdpa(q, k, v).float() - ref).norm() / ref.norm()).item()
    fn = torch.compile(lambda *a: bounded_attend(*a[:3], scale, *a[3:]), backend=get_compile_backend_name(),
                       fullgraph=True, dynamic=False)
    out = fn(*(t.to(torch.device("neuron:0")) for t in (q, k, v, bmin, bmax))).cpu().float()
    err = ((out - ref).norm() / ref.norm()).item()
    print(f"tokens={tokens} rel_l2={err:.4f} (bf16 SDPA floor {floor:.4f})")
    assert torch.isfinite(out).all()
    assert err < 2 * floor + 1e-3
