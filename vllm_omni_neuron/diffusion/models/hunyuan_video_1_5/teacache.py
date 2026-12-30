# SPDX-License-Identifier: Apache-2.0
"""TeaCache extractor for HunyuanVideo-1.5 on Neuron.

Registers the per-transformer extractor vLLM-Omni's ``tea_cache`` backend needs to skip denoise steps
for ``HunyuanVideo15Transformer3DModel``. The polynomial coefficients come from the stage YAML
(``cache_config.coefficients``).

The prologue, blocks, epilogue and decision signal are the model's own methods, not copies, so a change
to ``forward`` cannot leave the cached path behind. Under Lite, :func:`make_teacache_lite_safe` swaps in
:class:`LiteTeaCacheHook`, which runs the hook's step-skip math as compiled graphs.
"""

from __future__ import annotations

import functools
import weakref
from typing import Any

import torch
from vllm_omni.diffusion.cache.teacache.hook import TeaCacheHook

TRANSFORMER_CLS_NAME = "HunyuanVideo15Transformer3DModel"


#: Each DiT's compiled decision signal, dropped with the DiT. Held here rather than on the DiT: Dynamo's
#: caching precompile serializes the callable attributes of every module a graph guards on, and a compiled
#: closure does not serialize.
_SIGNAL_FNS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _decision_signal(module):
    """Return the compiled TeaCache decision signal for ``module``, built on first use and cached.

    The signal is block 0's modulated video stream over the full, unpadded sequence (gathered over CP),
    so every rank makes the same skip/compute decision. Only that decision reads it.
    """
    fn = _SIGNAL_FNS.get(module)
    if fn is not None:
        return fn

    from vllm_omni_neuron.diffusion.models.hunyuan_video_1_5.compile_utils import compile_graph
    from vllm_omni_neuron.diffusion.models.hunyuan_video_1_5.hunyuan_video_1_5_transformer import (
        cp_all_gather,
    )

    block0 = module.transformer_blocks[0]
    block0 = getattr(block0, "_orig_mod", block0)  # unwrap the torch.compile wrapper, if any
    # Captured by value: a reference to the DiT here would keep it alive through _SIGNAL_FNS.
    cp_size, cp_group = module.cp_size, module.cp_group

    def signal(hidden, temb, video_len_full: int):
        modulated = block0.modulated_input(hidden, temb)
        if cp_size == 1:
            return modulated
        # A per-rank shard would let ranks decide differently and desync the block collectives. The
        # pad rows are the gathered stream's tail, as in the output head.
        return cp_all_gather(modulated, dim=1, group=cp_group)[:, :video_len_full]

    # The CP gather must run inside a compiled graph: the process groups are Gloo-only, so device
    # collectives exist only inside compiled graphs.
    fn = compile_graph(signal, "hunyuan_teacache_signal")
    _SIGNAL_FNS[module] = fn
    return fn


def extract_hunyuan_context(
    module,
    hidden_states: torch.Tensor,
    timestep: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    encoder_attention_mask: torch.Tensor,
    encoder_hidden_states_2: torch.Tensor,
    encoder_perm: torch.Tensor,
    encoder_out_mask: torch.Tensor,
    rotary_emb: tuple[torch.Tensor, torch.Tensor],
    **kwargs,
):
    """Build the TeaCache ``CacheContext`` for HunyuanVideo-1.5.

    TeaCacheHook calls this in place of the transformer's ``forward``, forwarding that call's arguments,
    so the signature mirrors ``HunyuanVideo15Transformer3DModel.forward`` and lets Python bind them
    either positionally or by keyword. ``**kwargs`` absorbs ``return_dict``, which ``forward`` also
    ignores, and carries ``timestep_key`` (the AdaLN-bank key) when the pipeline passes one.

    Returns:
        A ``CacheContext`` carrying the modulated decision signal, the prepared streams and temb, and
        closures to run the transformer blocks and finalize the output.
    """
    from vllm_omni.diffusion.cache.teacache.extractors import CacheContext

    prep = module._prologue(
        hidden_states,
        timestep,
        encoder_hidden_states,
        encoder_attention_mask,
        encoder_hidden_states_2,
        encoder_perm,
        encoder_out_mask,
        rotary_emb,
        timestep_key=kwargs.get("timestep_key"),
    )

    modulated = _decision_signal(module)(prep.hidden, prep.temb, prep.video_len_full)

    def run_transformer_blocks():
        """Run every transformer block; return ``(video, encoder)``."""
        return module._run_blocks(prep, prep.hidden, prep.encoder)

    def postprocess(video):
        """Finalize the video stream into ``forward``'s output: always a 1-tuple, never a dict."""
        return (module._finalize(video, prep),)

    return CacheContext(
        modulated_input=modulated,
        hidden_states=prep.hidden,
        # None: the output depends only on the video stream and the prologue rebuilds the encoder tokens
        # every step, so an encoder residual would be wasted device work.
        encoder_hidden_states=None,
        temb=prep.temb,
        run_transformer_blocks=run_transformer_blocks,
        postprocess=postprocess,
    )


def register() -> bool:
    """Register the extractor with vLLM-Omni.

    Returns:
        True on success; False if ``register_extractor`` cannot be imported.
    """
    try:
        from vllm_omni.diffusion.cache.teacache.extractors import register_extractor

        register_extractor(TRANSFORMER_CLS_NAME, extract_hunyuan_context)
        return True
    except ImportError:  # pragma: no cover - register_extractor not importable
        return False


# --- Lite runtime: upstream TeaCacheHook with its eager device math compiled ---
# vLLM-Omni's hook does the rel-L1 reduction and residual add/sub as eager device ops, which Lite would
# run through its per-op CPU fallback (host round trips every step); LiteTeaCacheHook keeps upstream's
# decision logic and routes that math through small compiled graphs.


def _rel_l1(current: torch.Tensor, previous: torch.Tensor) -> torch.Tensor:
    """Upstream's ``(current - previous).abs().mean() / (previous.abs().mean() + 1e-8)``, reduced in fp32."""
    # Upstream reduces in the input dtype, bf16, whose rounding adds noise to the signal. The YAML
    # coefficients and thresholds are fitted to the bf16 form; the fp32 form changes a skip decision
    # only for signals very close to the threshold.
    current, previous = current.float(), previous.float()
    return ((current - previous).abs().mean() / (previous.abs().mean() + 1e-8)).reshape(1)


def _add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return a + b


def _sub(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return a - b


@functools.cache
def _compiled_graph(fn):
    """Return ``fn`` compiled once as graph ``hunyuan_teacache<fn.__name__>`` (e.g.
    ``hunyuan_teacache_add``)."""
    from vllm_omni_neuron.diffusion.models.hunyuan_video_1_5.compile_utils import compile_graph

    return compile_graph(fn, f"hunyuan_teacache{fn.__name__}")


class LiteTeaCacheHook(TeaCacheHook):
    """``TeaCacheHook`` whose device math runs in compiled graphs.

    Supports only what :func:`extract_hunyuan_context` above, its one user, produces: a
    video-stream-only context (``encoder_hidden_states=None``) with no ``extra_states``.
    """

    #: Read by the DiT's ``apply_compiler`` under Lite: this hook's device math is compiled.
    lite_safe = True

    # new_forward and _should_compute_full_transformer follow upstream (vllm-omni 0.32.0), except that
    # tensor arithmetic goes through _compiled_graph and the input stream is referenced, not cloned (the
    # compiled blocks never write their inputs). Upstream's sequence-parallel averaging of the L1 stats
    # and its ``synchronize_cache_decision`` extra state are not used: the modulated input is
    # CP-gathered, so every rank computes the same distance and decides alike.

    def new_forward(self, module: torch.nn.Module, *args: Any, **kwargs: Any) -> Any:
        ctx = self.extractor_fn(module, *args, **kwargs)

        cache_branch = self._explicit_cfg_branch(module, ctx)
        if cache_branch is None:
            cache_branch = self._infer_cfg_branch(module)
        self.state_manager.set_context(f"teacache_{cache_branch}")
        state = self.state_manager.get_state()

        should_compute = self._should_compute_full_transformer(state, ctx.modulated_input)
        if not should_compute and state.previous_residual is not None:
            output = _compiled_graph(_add)(ctx.hidden_states, state.previous_residual)
        else:
            output = ctx.run_transformer_blocks()[0]
            state.previous_residual = _compiled_graph(_sub)(output, ctx.hidden_states).detach()

        state.previous_modulated_input = ctx.modulated_input.detach()
        state.cnt += 1
        self._forward_cnt += 1
        return ctx.postprocess(output)

    def _should_compute_full_transformer(self, state, modulated_inp: torch.Tensor) -> bool:
        if state.cnt == 0:
            state.accumulated_rel_l1_distance = 0.0
            return True
        if state.previous_modulated_input is None:
            return True
        # One-element host read of the decision scalar, as upstream's ``.item()``.
        rel_distance = (
            _compiled_graph(_rel_l1)(modulated_inp, state.previous_modulated_input).cpu().item()
        )
        state.accumulated_rel_l1_distance += abs(float(self.rescale_func(rel_distance)))
        rel_l1_thresh = self.config.rel_l1_thresh
        assert rel_l1_thresh is not None
        if state.accumulated_rel_l1_distance < rel_l1_thresh:
            return False
        state.accumulated_rel_l1_distance = 0.0
        return True


def make_teacache_lite_safe(module: torch.nn.Module) -> bool:
    """Swap an installed upstream ``TeaCacheHook`` on ``module`` for :class:`LiteTeaCacheHook`.

    Returns True if ``module`` has hooks and every one is now a :class:`LiteTeaCacheHook`; any other hook
    would run its device math eagerly.
    """
    # A class change on the live hook, so its config, rescale polynomial, extractor and state carry over.
    registry = getattr(module, "_hook_registry", None)
    hooks = getattr(registry, "_hooks", None) or {}
    for hook in hooks.values():
        if type(hook) is TeaCacheHook:
            hook.__class__ = LiteTeaCacheHook
    return bool(hooks) and all(type(hook) is LiteTeaCacheHook for hook in hooks.values())
