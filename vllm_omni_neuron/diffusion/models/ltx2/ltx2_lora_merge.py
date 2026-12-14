# SPDX-License-Identifier: Apache-2.0
"""Merge the LTX-2 distilled LoRA into a copy of the base checkpoint, for the refine phase.

The two-stage pipeline refines the upsampled video with the base DiT plus the distilled
LoRA. Upstream adds the LoRA at runtime in the linear modules. The Neuron kernels read
packed weights and do not call those modules. Thus the refine DiT loads a checkpoint with
the LoRA merged into the weights. Merge one time, offline, with this module.

The merge is the upstream fusion of vLLM-Omni: ``delta = B @ A`` in the weight dtype, then
``delta + W`` in the weight dtype (see
``vllm_omni.diffusion.models.ltx2.ltx2_phase_adapter._PhaseAdapterLinear._fused_weight``).

The merge keeps all tensors of the checkpoint in host memory. Make sure that the host has
more free memory than the size of the base checkpoint.

Example::

    python -m vllm_omni_neuron.diffusion.models.ltx2.ltx2_lora_merge \\
        --base /ckpt/ltx-2.3-22b-dev.safetensors \\
        --lora /ckpt/ltx-2.3-22b-distilled-lora-384-1.1.safetensors \\
        --out /ckpt/ltx-2.3-22b-distilled-merged.safetensors
"""

from __future__ import annotations

import argparse
import logging
from typing import Iterable

import torch

logger = logging.getLogger(__name__)

#: The DiT prefix of the single-file base checkpoint.
BASE_PREFIX = "model.diffusion_model."
#: The prefix of the official LoRA keys.
LORA_PREFIX = "diffusion_model."
#: Official LoRA modules that are not in the DiT. Upstream ignores them too.
IGNORED_LORA_MODULES = frozenset({"text_embedding_projection.aggregate_embed"})


def lora_pairs(names: Iterable[str]) -> dict[str, tuple[str, str]]:
    """Map each LoRA module name to its ``(A key, B key)``.

    Example::

        lora_pairs(["diffusion_model.proj_out.lora_A.weight",
                    "diffusion_model.proj_out.lora_B.weight"])
        # {"proj_out": ("diffusion_model.proj_out.lora_A.weight", "...lora_B.weight")}
    """
    names = set(names)
    pairs: dict[str, tuple[str, str]] = {}
    for name in names:
        if not name.endswith(".lora_A.weight"):
            continue
        module = name[: -len(".lora_A.weight")].removeprefix(LORA_PREFIX)
        key_b = name[: -len(".lora_A.weight")] + ".lora_B.weight"
        if key_b not in names:
            raise ValueError(f"The LoRA has no B tensor for {module!r}. Use a complete LoRA file.")
        if module not in IGNORED_LORA_MODULES:
            pairs[module] = (name, key_b)
    missing_a = (
        {
            n[: -len(".lora_B.weight")].removeprefix(LORA_PREFIX)
            for n in names
            if n.endswith(".lora_B.weight")
        }
        - set(pairs)
        - IGNORED_LORA_MODULES
    )
    if missing_a:
        raise ValueError(
            f"The LoRA has no A tensor for {sorted(missing_a)[:3]}. Use a complete LoRA file."
        )
    return pairs


def merged_weight(weight: torch.Tensor, lora_a: torch.Tensor, lora_b: torch.Tensor) -> torch.Tensor:
    """``B @ A + W`` with the upstream rounding: both steps in the dtype of ``weight``.

    Example::

        w2 = merged_weight(w, a, b)  # w [out, in], a [r, in], b [out, r]
    """
    if lora_b.shape[1] != lora_a.shape[0] or (lora_b.shape[0], lora_a.shape[1]) != tuple(
        weight.shape
    ):
        raise ValueError(
            f"The LoRA shapes A {tuple(lora_a.shape)} and B {tuple(lora_b.shape)} do not match "
            f"the weight {tuple(weight.shape)}. Check that the LoRA belongs to this checkpoint."
        )
    delta = torch.matmul(lora_b.to(weight.dtype), lora_a.to(weight.dtype))
    return delta.add_(weight)


def merge_distilled_lora(base: str, lora: str, out: str) -> int:
    """Write ``out``: the checkpoint ``base`` with the LoRA ``lora`` merged into the DiT.

    The other components and the metadata stay the same. Returns the number of merged
    weights. Each LoRA module must have a weight in the base checkpoint.

    Example::

        merge_distilled_lora("dev.safetensors", "lora.safetensors", "merged.safetensors")
    """
    from safetensors import safe_open
    from safetensors.torch import save_file

    with safe_open(lora, framework="pt", device="cpu") as lf:
        pairs = lora_pairs(lf.keys())
        factors = {m: (lf.get_tensor(a), lf.get_tensor(b)) for m, (a, b) in pairs.items()}
    tensors: dict[str, torch.Tensor] = {}
    merged = set()
    with safe_open(base, framework="pt", device="cpu") as bf:
        metadata = bf.metadata() or {}
        for key in bf.keys():
            tensor = bf.get_tensor(key)
            module = (
                key[len(BASE_PREFIX) : -len(".weight")]
                if (key.startswith(BASE_PREFIX) and key.endswith(".weight"))
                else None
            )
            if module in factors:
                tensor = merged_weight(tensor, *factors[module])
                merged.add(module)
            tensors[key] = tensor
    unmatched = sorted(set(factors) - merged)
    if unmatched:
        raise ValueError(
            f"{len(unmatched)} LoRA modules have no weight in {base!r}, for example "
            f"{unmatched[:3]}. Check that the LoRA belongs to this checkpoint."
        )
    save_file(tensors, out, metadata=metadata)
    logger.info("Merged %d LoRA weights into %s", len(merged), out)
    return len(merged)


def main() -> None:
    """Command-line entry. See the module docstring."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--base", required=True, help="the base single-file checkpoint")
    parser.add_argument("--lora", required=True, help="the official distilled LoRA file")
    parser.add_argument("--out", required=True, help="the merged checkpoint to write")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    merge_distilled_lora(args.base, args.lora, args.out)


if __name__ == "__main__":
    main()
