# SPDX-License-Identifier: Apache-2.0
"""Module test (CPU, fp32): the vLLM-Omni Omni-Reason transformer equals the reference VideoDiT.

Same random weights loaded into both (through this package's name mapping), a real packed batch from
the reference packer, conditioned and unconditioned pass. TP1; SDPA with the dense mask.

    VLLM_NEURON_CPU_MODE=1 python -m pytest contrib/models/omni_reason/test/module/test_transformer_cpu.py -v
"""

import os

import pytest

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")
os.environ.setdefault("VLLM_NEURON_DISABLE_NKI_KERNELS", "1")
pytest.importorskip("omni_reason.components", reason="the Omni-Reason reference package is not installed")


def test_transformer_matches_reference_videodit():
    import vllm_omni_neuron.bootstrap  # noqa: F401
    import torch
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import init_distributed_environment, initialize_model_parallel

    init_distributed_environment(world_size=1, rank=0, distributed_init_method="tcp://127.0.0.1:29571",
                                 local_rank=0, backend="gloo")
    with set_current_vllm_config(VllmConfig()):
        initialize_model_parallel(1)
        from vllm_omni_neuron.diffusion.attention.backends.sdpa import install_neuron_sdpa_fallback

        install_neuron_sdpa_fallback()
        from omni_reason.components import OmniReasonTransformer
        from omni_reason._vendor.reason.data.packing import (AlignmentType, Condition, RoleType, build_example,
                                                             collate)

        from omni_reason_neuron.omni_reason_attention import kernel_bounds, row_bounds_from_mask
        from omni_reason_neuron.omni_reason_transformer import OmniReasonTransformer3DModel, rope_tables

        cfg = dict(dim=512, layers=2, heads=4, head_dim=128, caption_dim=512)
        torch.manual_seed(0)
        ref = OmniReasonTransformer(**cfg).float().eval()
        for p in ref.parameters():
            torch.nn.init.normal_(p, std=0.05)
        port = OmniReasonTransformer3DModel(**cfg).float().eval()
        port.load_weights(iter(ref.state_dict().items()))
        g = torch.Generator().manual_seed(7)
        shape = (4, 8, 14)
        cond = Condition(torch.randn(128, *shape, generator=g), role=RoleType.SOURCE,
                         alignment=AlignmentType.ALIGNED)
        example = build_example(torch.zeros(128, *shape), [cond], text=torch.randn(1024, 512, generator=g),
                                text_mask=(torch.arange(1024) < 300).float(), fps=24, null_ref=(8, 14),
                                pad_to_buckets=[1008, 2704, 3696])
        b = collate([example])
        dm = b.denoise_mask.float()
        x = torch.where(dm.unsqueeze(-1).bool(), torch.randn(b.tokens.shape, generator=g), b.tokens.float())
        rope = rope_tables(b.positions, 4, 128, torch.float32)
        lo, hi = row_bounds_from_mask(b.attention_mask[:, 0])
        self_mask = {"mask": b.attention_mask, "kv_bounds": kernel_bounds(lo, hi, 4, 1024)}
        ids = (b.roles, b.role_position_ids, b.alignments, b.modality_ids)
        st = dict(roles=b.roles, role_position_ids=b.role_position_ids, alignments=b.alignments,
                  modality_ids=b.modality_ids)
        with torch.inference_mode():
            for ctx, cm in ((b.context.float(), b.context_mask), (None, None)):
                y = port(x, dm * 0.7, rope, ids, self_mask, ctx, cm)
                y_ref = ref(x, dm * 0.7, b.positions, mask=b.attention_mask, context=ctx, context_mask=cm, **st)
                rel = ((y - y_ref).norm() / y_ref.norm()).item()
                assert rel < 1e-5, rel
