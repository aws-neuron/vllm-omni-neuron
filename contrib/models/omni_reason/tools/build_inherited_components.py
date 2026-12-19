# SPDX-License-Identifier: Apache-2.0
"""Build Omni-Reason-1's inherited components from the public LTX-2.3 + Gemma-3-12B checkpoints.

Omni-Reason-1 ships transformer/ (its fine-tuned DiT) plus components it inherits unchanged from
LTX-2.3: the video VAE, the text connectors (feature extractor + 8-layer video connector with 128
learnable registers) and the Gemma-3 text encoder. When the release is not readable, this script
builds those inherited components in the release's diffusers layout so the full text -> VAE -> DiT
-> VAE path can run. The release's own vae/ and connectors/ (same architecture, same LTX lineage)
replace these for real outputs.

usage: python build_inherited_components.py --src <omni-reason repo> --ltx <ltx-2.3-22b-dev.safetensors>
           --gemma <gemma-3-12b dir> --out <model dir>
"""
import argparse, json, os, shutil, sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

p = argparse.ArgumentParser()
p.add_argument("--src", required=True)
p.add_argument("--ltx", required=True)
p.add_argument("--gemma", required=True)
p.add_argument("--out", required=True)
a = p.parse_args()
sys.path.insert(0, os.path.join(a.src, "model"))
from omni_reason.components import OmniReasonConnectors, OmniReasonVAE  # noqa: E402

out = Path(a.out)
with safe_open(a.ltx, framework="pt") as f:
    cfg = json.loads(f.metadata()["config"])
    keys = list(f.keys())
    # --- VAE: vae.encoder.* -> encoder.*, vae.decoder.* -> decoder.*, per-channel stats into both
    vae = OmniReasonVAE(architecture=cfg["vae"])
    want = vae.state_dict()
    sd = {}
    for k in keys:
        if k.startswith("vae.encoder."):
            sd["encoder." + k[len("vae.encoder."):]] = f.get_tensor(k)
        elif k.startswith("vae.decoder."):
            sd["decoder." + k[len("vae.decoder."):]] = f.get_tensor(k)
        elif k.startswith("vae.per_channel_statistics."):
            t = f.get_tensor(k)
            rest = k[len("vae."):]
            for side in ("encoder.", "decoder."):
                if side + rest in want:
                    sd[side + rest] = t
    missing = set(want) - set(sd)
    unexpected = set(sd) - set(want)
    assert not missing and not unexpected, (sorted(missing)[:5], sorted(unexpected)[:5])
    vae.load_state_dict(sd, strict=True)
    vae.save_pretrained(str(out / "vae"))
    print("vae", len(sd))
    # --- connectors: text_embedding_projection.video_aggregate_embed -> processor.feature_extractor...,
    #     model.diffusion_model.video_embeddings_connector -> processor.video_connector
    con = OmniReasonConnectors(architecture=cfg["transformer"])
    want = {k for k in con.state_dict()}
    sd = {}
    for k in keys:
        for src, dst in (("text_embedding_projection.video_aggregate_embed.", "processor.feature_extractor.video_aggregate_embed."),
                         ("text_embedding_projection.aggregate_embed.", "processor.feature_extractor.aggregate_embed."),
                         ("model.diffusion_model.video_embeddings_connector.", "processor.video_connector.")):
            if k.startswith(src) and dst + k[len(src):] in want:
                sd[dst + k[len(src):]] = f.get_tensor(k)
    missing = want - set(sd)
    assert not missing, sorted(missing)[:8]
    con.to_empty(device="cpu")
    con.load_state_dict(sd, strict=True)
    con.save_pretrained(str(out / "connectors"))
    print("connectors", len(sd))

# --- Gemma-3 text encoder (text-only Gemma3TextModel, as the release loads it) + tokenizer
from transformers import AutoTokenizer, Gemma3ForConditionalGeneration, Gemma3TextConfig  # noqa: E402

full = Gemma3ForConditionalGeneration.from_pretrained(a.gemma, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
lm = full.model.language_model if hasattr(full.model, "language_model") else full.language_model
tcfg = Gemma3TextConfig(**full.config.text_config.to_dict())
lm.config = tcfg
lm.save_pretrained(str(out / "text_encoder"), safe_serialization=True)
AutoTokenizer.from_pretrained(a.gemma).save_pretrained(str(out / "tokenizer"))
print("text_encoder", tcfg.num_hidden_layers, "layers")
