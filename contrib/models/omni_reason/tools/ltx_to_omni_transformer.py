# SPDX-License-Identifier: Apache-2.0
"""LTX-2.3 22B (video stream) -> Omni-Reason-1 ``transformer/`` component (the base model before fine-tuning).

Omni-Reason-1 is fine-tuned from LTX-2.3; its paper reports this base as "LTX-2.3 Base". The DiT
shapes match 1:1 (48 blocks, 9-row AdaLN, prompt AdaLN, gated attention, 4096 caption dim). The
Omni-Reason additions with no LTX source are set to their trained-from-zero init:
structural embedding = 0 (exact no-op, as at the start of Omni-Reason training), text registers =
LTX's video-connector learnable registers (the base connector's padding substitution).

usage: python ltx_to_omni_transformer.py --ltx <ltx-2.3-22b-dev.safetensors> --out <model dir>/transformer
"""
import argparse, json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

p = argparse.ArgumentParser()
p.add_argument("--ltx", required=True)
p.add_argument("--out", required=True)
a = p.parse_args()
P = "model.diffusion_model."

def ref_name(k):
    """LTX video-stream key (without prefix) -> omni_reason.components.OmniReasonTransformer key, or None."""
    if k.startswith("adaln_single."):
        return "adaln." + k[len("adaln_single."):].replace("emb.timestep_embedder.linear_1", "emb.mlp.0") \
            .replace("emb.timestep_embedder.linear_2", "emb.mlp.2").replace("linear.", "out.")
    if k.startswith("prompt_adaln_single."):
        return "prompt_adaln." + k[len("prompt_adaln_single."):].replace("emb.timestep_embedder.linear_1", "emb.mlp.0") \
            .replace("emb.timestep_embedder.linear_2", "emb.mlp.2").replace("linear.", "out.")
    if k in ("patchify_proj.weight", "patchify_proj.bias", "proj_out.weight", "proj_out.bias", "scale_shift_table"):
        return k
    if k.startswith("transformer_blocks."):
        _, i, rest = k.split(".", 2)
        if rest.startswith(("audio", "video_to_audio", "audio_to_video")) or "a2v" in rest or "v2a" in rest:
            return None
        rest = rest.replace("attn1.", "attn.", 1).replace("q_norm", "q_norm").replace("to_out.0.", "to_out.") \
            .replace("ff.net.0.proj.", "ff.0.").replace("ff.net.2.", "ff.2.")
        return f"blocks.{i}.{rest}"
    return None

sd = {}
with safe_open(a.ltx, framework="pt") as f:
    cfg = json.loads(f.metadata()["config"])["transformer"]
    for k in f.keys():
        if not k.startswith(P):
            continue
        n = ref_name(k[len(P):])
        if n is not None:
            sd[n] = f.get_tensor(k).to(torch.bfloat16)
    regs = f.get_tensor(P + "video_embeddings_connector.learnable_registers").to(torch.bfloat16)
dim = 4096
sd["text_pad.registers"] = regs
for name, n in (("role_embed", 3), ("role_pos_embed", 4), ("align_embed", 2), ("modality_embed", 3)):
    sd[f"structural.{name}.weight"] = torch.zeros(n, dim, dtype=torch.bfloat16)

# check against the reference module
import sys, os
sys.path.insert(0, os.environ.get("OMNI_REASON_SRC", ""))
from omni_reason.components import OmniReasonTransformer  # noqa: E402

with torch.device("meta"):
    ref = OmniReasonTransformer(layers=cfg["num_layers"])
want = {k: tuple(v.shape) for k, v in ref.state_dict().items()}
missing = sorted(set(want) - set(sd)); extra = sorted(set(sd) - set(want))
bad = sorted(k for k in set(want) & set(sd) if tuple(sd[k].shape) != want[k])
assert not missing and not extra and not bad, (missing[:8], extra[:8], [(k, sd[k].shape, want[k]) for k in bad[:4]])
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
(out / "config.json").write_text(json.dumps({k: v for k, v in dict(ref.config).items() if not k.startswith("_")}, indent=1))
keys = sorted(sd); shards, cur, size = [], {}, 0
for k in keys:
    cur[k] = sd[k].contiguous(); size += sd[k].numel() * 2
    if size > 5e9:
        shards.append(cur); cur, size = {}, 0
shards.append(cur)
wm = {}
for i, s in enumerate(shards):
    fn = f"diffusion_pytorch_model-{i+1:05d}-of-{len(shards):05d}.safetensors"
    save_file(s, str(out / fn)); wm.update({k: fn for k in s})
(out / "diffusion_pytorch_model.safetensors.index.json").write_text(json.dumps({"metadata": {"source": "LTX-2.3 22B dev video stream"}, "weight_map": wm}))
print("ok", len(sd), "tensors", len(shards), "shards")
