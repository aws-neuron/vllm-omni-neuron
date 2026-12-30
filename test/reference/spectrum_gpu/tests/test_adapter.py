# SPDX-License-Identifier: Apache-2.0
"""Tests of the GPU reference adapter on a small stand-in model. CPU only; needs upstream vLLM-Omni.

Run from the repository root in the GPU reference environment, where the plugin is not installed:

    python -m pytest test/reference/spectrum_gpu/tests -q

The stand-in has the shape of upstream's ``HunyuanVideo15Transformer3DModel.forward`` (a prologue,
a loop over ``transformer_blocks`` whose elements return two streams, an output head) and its class
name, so that the backend picks the same adapter as for the real model.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("vllm_omni.diffusion.hooks")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import spectrum_gpu_ref  # noqa: E402
from spectrum_gpu_ref.adapter import BlockGate, install_gate  # noqa: E402

spectrum_gpu_ref.register()

import vllm_omni.diffusion.cache.selector as selector  # noqa: E402
import vllm_omni.diffusion.worker.diffusion_model_runner as runner  # noqa: E402

core = spectrum_gpu_ref.load_generic()
DEFAULT_REAL_STEPS = [0, 1, 2, 3, 4, 6, 8, 11, 15, 20, 25, 31, 38, 46]


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 4)
        self.calls = 0

    def forward(self, hidden_states, encoder_hidden_states, temb, mask, *, hidden_states_mask=None):
        assert mask == "mask" and hidden_states_mask == "hidden-mask"
        self.calls += 1
        return torch.tanh(self.linear(hidden_states)) + temb, encoder_hidden_states + 1.0


class HunyuanVideo15Transformer3DModel(torch.nn.Module):
    def __init__(self, num_blocks: int = 3):
        super().__init__()
        self.embed = torch.nn.Linear(4, 4)
        self.transformer_blocks = torch.nn.ModuleList(Block() for _ in range(num_blocks))
        self.norm_out = torch.nn.Linear(4, 4)
        self.head_calls = 0
        self.last_feature = None

    def forward(self, hidden_states, timestep):
        temb = 0.01 * timestep
        hidden_states = self.embed(hidden_states)
        encoder_hidden_states = torch.zeros(1)
        for block in self.transformer_blocks:
            hidden_states, encoder_hidden_states = block(
                hidden_states, encoder_hidden_states, temb, "mask", hidden_states_mask="hidden-mask"
            )
        self.last_feature = hidden_states
        self.head_calls += 1
        return (self.norm_out(hidden_states),)


def _models():
    torch.manual_seed(0)
    plain = HunyuanVideo15Transformer3DModel()
    return plain, copy.deepcopy(plain)


def _run(model, num_steps=50):
    x = torch.linspace(-1.0, 1.0, 8).reshape(2, 4)
    with torch.no_grad():
        return x, [model(x, float(step))[0] for step in range(num_steps)]


def _enable(model, config, num_steps=50):
    backend = selector.get_cache_backend("spectrum", config)
    pipeline = SimpleNamespace(transformer=model)
    backend.enable(pipeline)
    backend.refresh(pipeline, num_steps)
    return backend


# ----------------------------------------------------------------------------- registration


def test_spectrum_resolves_to_the_generic_backend_with_the_gpu_adapter():
    backend = selector.get_cache_backend("spectrum", {"spectrum_params": {"warmup_steps": 2}})
    assert type(backend).__name__ == "GpuReferenceSpectrumBackend"
    assert backend.params == core.SpectrumParams(warmup_steps=2)
    assert list(backend.adapters) == [
        "HunyuanVideo15Transformer3DModel",
        "WanTransformer3DModel",
        "FluxTransformer2DModel",
        "MiniMaxH3DiTModel",
    ]


def test_other_names_still_go_to_upstream():
    assert selector.get_cache_backend(None, {}) is None
    assert selector.get_cache_backend("none", {}) is None
    with pytest.raises(ValueError, match="Unsupported cache backend"):
        selector.get_cache_backend("no_such_backend", {})


def test_the_runners_binding_is_replaced_too():
    assert runner.get_cache_backend is selector.get_cache_backend


def test_registering_again_changes_nothing():
    before = selector.get_cache_backend
    spectrum_gpu_ref.register()
    assert selector.get_cache_backend is before


def test_the_generic_subpackage_is_loaded_by_path_without_the_plugin():
    assert core.__name__ == spectrum_gpu_ref.GENERIC
    assert "vllm_omni_neuron" not in sys.modules


# ----------------------------------------------------------------------------- the gate


def test_the_gate_runs_the_blocks_as_the_loop_did():
    plain, gated = _models()
    install_gate(gated)
    x, expected = _run(plain, num_steps=3)
    _, actual = _run(gated, num_steps=3)
    assert all(torch.equal(a, e) for a, e in zip(actual, expected, strict=True))
    gate = gated.transformer_blocks[0]
    assert isinstance(gate, BlockGate) and len(gated.transformer_blocks) == 1
    assert torch.equal(gate.captured, plain.last_feature)
    assert [block.calls for block in gate.blocks] == [3, 3, 3]


def test_installing_twice_does_not_nest_and_keeps_every_parameter():
    plain, gated = _models()
    install_gate(gated)
    install_gate(gated)
    assert isinstance(gated.transformer_blocks[0].blocks[0], Block)
    assert sum(p.numel() for p in gated.parameters()) == sum(p.numel() for p in plain.parameters())


def test_the_gate_answers_for_the_first_block():
    """Upstream's pipeline reads ``transformer_blocks[0].norm1.linear.weight.dtype``."""
    plain, gated = _models()
    install_gate(gated)
    gate = gated.transformer_blocks[0]
    assert gate.linear is gate.blocks[0].linear
    assert gate.linear.weight.dtype == plain.transformer_blocks[0].linear.weight.dtype
    with pytest.raises(AttributeError):
        gate.no_such_attribute


def test_with_an_injected_feature_the_gate_runs_no_block():
    plain, gated = _models()
    install_gate(gated)
    gate = gated.transformer_blocks[0]
    feature = torch.full((2, 4), 0.5)
    gate.inject = feature
    with torch.no_grad():
        out = gated(torch.zeros(2, 4), 0.0)[0]
        expected = plain.norm_out(feature)
    assert torch.equal(out, expected)
    assert [block.calls for block in gate.blocks] == [0, 0, 0]


# ----------------------------------------------------------------------------- through the backend


def test_blocks_run_on_the_real_steps_only():
    _, model = _models()
    _enable(model, {})
    _run(model)
    assert [block.calls for block in model.transformer_blocks[0].blocks] == [14, 14, 14]
    assert model.head_calls == 50


def test_real_steps_equal_the_unhooked_model_bit_for_bit():
    plain, model = _models()
    _enable(model, {})
    _, expected = _run(plain)
    _, actual = _run(model)
    assert all(torch.equal(actual[step], expected[step]) for step in DEFAULT_REAL_STEPS)


def test_forecast_steps_are_the_head_of_the_weighted_sum_of_real_features():
    plain, model = _models()
    backend = _enable(model, {})
    x, actual = _run(model, num_steps=8)  # steps 5 and 7 are forecasts
    features = {}
    with torch.no_grad():
        for step in (0, 1, 2, 3, 4, 6):
            plain(x, float(step))
            features[step] = plain.last_feature
        for target, real in ((5, [0, 1, 2, 3, 4]), (7, [0, 1, 2, 3, 4, 6])):
            weights = core.forecast_weights(real, target, backend.params)
            forecast = core.eager_forecast([features[s] for s in real], weights)
            torch.testing.assert_close(actual[target], plain.norm_out(forecast))


def test_with_warmup_covering_the_run_the_output_is_bit_identical():
    plain, model = _models()
    _enable(model, {"spectrum_params": {"warmup_steps": 50}})
    _, expected = _run(plain)
    _, actual = _run(model)
    assert all(torch.equal(a, e) for a, e in zip(actual, expected, strict=True))
    assert [block.calls for block in model.transformer_blocks[0].blocks] == [50, 50, 50]


# ----------------------------------------------------------------------------- Wan2.2


class WanBlock(torch.nn.Module):
    """A block with the call convention of upstream's ``WanTransformerBlock``: the video stream and
    more arguments in, the video stream out."""

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 4)
        self.calls = 0

    def forward(self, hidden_states, encoder_hidden_states, temb, rotary, mask, seq_shape, keep):
        assert rotary == "rope" and mask is None and seq_shape == (1, 2, 3) and keep is False
        self.calls += 1
        return torch.tanh(self.linear(hidden_states) + encoder_hidden_states.mean()) + temb


class WanTransformer3DModel(torch.nn.Module):
    """The shape of upstream's ``WanTransformer3DModel.forward``: a prologue, a loop over a slice of
    ``blocks``, an output head; called with keyword arguments as the Wan pipeline calls it."""

    def __init__(self, num_blocks: int = 3, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        self.embed = torch.nn.Linear(4, 4)
        self.blocks = torch.nn.ModuleList(WanBlock() for _ in range(num_blocks))
        self.start_layer, self.end_layer = 0, num_blocks
        self.norm_out = torch.nn.Linear(4, 4)
        self.last_feature = None

    def forward(
        self,
        hidden_states,
        timestep,
        encoder_hidden_states,
        attention_kwargs=None,
        return_dict=True,
    ):
        temb = 0.01 * timestep
        hidden_states = self.embed(hidden_states)
        for block in self.blocks[self.start_layer : self.end_layer]:
            hidden_states = block(
                hidden_states, encoder_hidden_states, temb, "rope", None, (1, 2, 3), False
            )
        self.last_feature = hidden_states
        out = self.norm_out(hidden_states)
        return (out,) if not return_dict else {"sample": out}


def _wan_pipeline(seed: int = 0):
    high, low = WanTransformer3DModel(seed=seed), WanTransformer3DModel(seed=seed + 1)
    return (
        SimpleNamespace(transformer=high, transformer_2=low),
        copy.deepcopy(high),
        copy.deepcopy(low),
    )


def _wan_denoise(pipeline, num_steps: int, switch: int, publish: bool = True):
    """Upstream Wan2.2's loop: the step is published, the high-noise expert runs the first
    ``switch`` steps, and each step calls the positive branch and then the negative one, with the
    same two context tensors on every step."""
    from vllm_omni.diffusion.forward_context import (
        set_forward_context,
        set_forward_context_denoise_step_idx,
    )

    x = torch.linspace(-1.0, 1.0, 8).reshape(2, 4)
    positive, negative = torch.full((2, 4), 0.25), torch.full((2, 4), -0.75)
    outputs = []
    with torch.no_grad(), set_forward_context():
        for step in range(num_steps):
            if publish:
                set_forward_context_denoise_step_idx(step)
            model = pipeline.transformer if step < switch else pipeline.transformer_2
            for context in (positive, negative):
                outputs.append(
                    model(
                        hidden_states=x,
                        timestep=float(step),
                        encoder_hidden_states=context,
                        return_dict=False,
                    )[0]
                )
    return outputs


def _wan_enable(pipeline, config, num_steps):
    backend = selector.get_cache_backend("spectrum", config)
    backend.enable(pipeline)
    backend.refresh(pipeline, num_steps)
    return backend


def _summaries(pipeline):
    return {
        name: getattr(pipeline, name)._hook_registry.get_hook("spectrum").summaries
        for name in ("transformer", "transformer_2")
    }


def test_the_wan_gate_runs_single_output_blocks_as_the_loop_did():
    plain = WanTransformer3DModel()
    gated = copy.deepcopy(plain)
    install_gate(gated, "blocks", pair_output=False)
    x, context = torch.ones(2, 4), torch.zeros(2, 4)
    with torch.no_grad():
        expected = plain(x, 1.0, context, return_dict=False)[0]
        actual = gated(x, 1.0, context, return_dict=False)[0]
    assert torch.equal(actual, expected)
    gate = gated.blocks[0]
    assert len(gated.blocks) == 1 and torch.equal(gate.captured, plain.last_feature)
    gate.inject = torch.full((2, 4), 0.5)
    with torch.no_grad():
        assert torch.equal(
            gated(x, 1.0, context, return_dict=False)[0], plain.norm_out(gate.inject)
        )
    assert [block.calls for block in gate.blocks] == [1, 1, 1]


def test_two_wan_experts_and_two_cfg_branches_keep_four_schedules():
    """The high-noise expert runs steps 0-4 and the low-noise one 5-9, each with its own warm-up."""
    pipeline, _, _ = _wan_pipeline()
    backend = _wan_enable(pipeline, {"spectrum_params": {"warmup_steps": 2}}, 10)
    _wan_denoise(pipeline, 10, switch=5)
    summaries = _summaries(pipeline)
    for branch in ("positive", "negative"):
        assert summaries["transformer"][branch]["real_steps"] == [0, 1, 3]
        assert summaries["transformer_2"][branch]["real_steps"] == [5, 6, 8]
    assert core.planned_real_steps(backend.params, 5) == [0, 1, 3]
    for name in ("transformer", "transformer_2"):
        gate = getattr(pipeline, name).blocks[0]
        assert [block.calls for block in gate.blocks] == [6, 6, 6]  # 3 real steps x 2 branches


def test_wan_real_steps_equal_the_unhooked_experts_bit_for_bit():
    pipeline, high, low = _wan_pipeline()
    _wan_enable(pipeline, {"spectrum_params": {"warmup_steps": 2}}, 10)
    actual = _wan_denoise(pipeline, 10, switch=5)
    expected = _wan_denoise(
        SimpleNamespace(transformer=high, transformer_2=low), 10, switch=5, publish=False
    )
    for step in (0, 1, 3, 5, 6, 8):
        for branch in (0, 1):
            assert torch.equal(actual[2 * step + branch], expected[2 * step + branch])
    assert not torch.equal(actual[2 * 2], expected[2 * 2])  # step 2 is a forecast


def test_wan_with_warmup_covering_the_run_is_bit_identical():
    pipeline, high, low = _wan_pipeline()
    _wan_enable(pipeline, {"spectrum_params": {"warmup_steps": 10}}, 10)
    actual = _wan_denoise(pipeline, 10, switch=5)
    expected = _wan_denoise(
        SimpleNamespace(transformer=high, transformer_2=low), 10, switch=5, publish=False
    )
    assert all(torch.equal(a, e) for a, e in zip(actual, expected, strict=True))


def test_wan_branches_are_told_apart_by_their_context_on_the_second_expert_too():
    """Upstream stamps ``cfg_branch`` on ``pipeline.transformer`` only."""
    pipeline, _, _ = _wan_pipeline()
    _wan_enable(pipeline, {"spectrum_params": {"warmup_steps": 2}}, 10)
    _wan_denoise(pipeline, 10, switch=5)
    states = pipeline.transformer_2._hook_registry.get_hook("spectrum").state_manager._states
    assert sorted(states) == ["spectrum_negative", "spectrum_positive"]


# ----------------------------------------------------------------------------- output capture


def test_the_output_capture_saves_outputs_and_summaries_and_returns_no_media(tmp_path):
    import types

    module = types.ModuleType("fake_pipeline_module_for_capture")

    class FakePipeline:
        def __init__(self):
            self.transformer, self.transformer_2 = (
                WanTransformer3DModel(),
                WanTransformer3DModel(seed=1),
            )
            self.device = torch.device("cpu")

        def forward(self, req):
            # Wan2.2's way: the decoded video in typed media, ``output`` left None.
            video = SimpleNamespace(tensor=torch.ones(1, 3, 2, 4, 4, dtype=torch.bfloat16))
            return [
                SimpleNamespace(output=None, media=SimpleNamespace(video=video), custom_output=None)
            ]

    module.FakePipeline = FakePipeline
    sys.modules[module.__name__] = module
    try:
        spectrum_gpu_ref._patch_output_capture(module.__name__, "FakePipeline")
        pipeline = FakePipeline()
        _wan_enable(pipeline, {"spectrum_params": {"warmup_steps": 2}}, 10)
        _wan_denoise(pipeline, 10, switch=5)
        path = tmp_path / "run"
        req = SimpleNamespace(
            sampling_params_list=[
                SimpleNamespace(extra_args={spectrum_gpu_ref.OUTPUT_PATH_KEY: str(path)})
            ]
        )
        (out,) = pipeline.forward(req)
        assert out.output is None and out.media is None
        assert out.custom_output["spectrum_ref_output"].endswith(".rank0.pt")
        saved = torch.load(f"{path}.rank0.pt", weights_only=False)
        assert saved["outputs"][0].dtype == torch.float32 and saved["outputs"][0].shape == (
            1,
            3,
            2,
            4,
            4,
        )
        assert saved["spectrum"]["transformer_2"]["negative"]["real_steps"] == [5, 6, 8]
        # Without the key the forward is untouched.
        (plain,) = pipeline.forward(
            SimpleNamespace(sampling_params_list=[SimpleNamespace(extra_args={})])
        )
        assert plain.media is not None
    finally:
        del sys.modules[module.__name__]


# ----------------------------------------------------------------------------- FLUX.1


class FluxDualBlock(torch.nn.Module):
    """Upstream ``FluxTransformerBlock``'s convention: keywords in, (encoder, hidden) out."""

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 4)
        self.calls = 0

    def forward(
        self,
        hidden_states,
        encoder_hidden_states,
        temb,
        image_rotary_emb,
        joint_attention_kwargs=None,
    ):
        assert image_rotary_emb == "rope"
        self.calls += 1
        return encoder_hidden_states + 0.5, torch.tanh(self.linear(hidden_states)) + temb


class FluxSingleBlock(FluxDualBlock):
    def forward(
        self,
        hidden_states,
        encoder_hidden_states,
        temb,
        image_rotary_emb,
        joint_attention_kwargs=None,
    ):
        self.calls += 1
        joint = torch.cat([encoder_hidden_states, hidden_states], dim=0)
        joint = torch.tanh(self.linear(joint)) + temb
        return joint[: encoder_hidden_states.shape[0]], joint[encoder_hidden_states.shape[0] :]


class FluxTransformer2DModel(torch.nn.Module):
    """The shape of upstream's ``FluxTransformer2DModel.forward``: two block loops, then the head
    reads the image stream only."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.x_embedder = torch.nn.Linear(4, 4)
        self.transformer_blocks = torch.nn.ModuleList(FluxDualBlock() for _ in range(2))
        self.single_transformer_blocks = torch.nn.ModuleList(FluxSingleBlock() for _ in range(3))
        self.proj_out = torch.nn.Linear(4, 4)
        self.last_feature = None

    def forward(self, hidden_states, encoder_hidden_states, timestep, return_dict=False):
        temb = 0.01 * timestep
        hidden_states = self.x_embedder(hidden_states)
        for block in self.transformer_blocks:
            encoder_hidden_states, hidden_states = block(
                hidden_states=hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                temb=temb,
                image_rotary_emb="rope",
                joint_attention_kwargs=None,
            )
        for block in self.single_transformer_blocks:
            encoder_hidden_states, hidden_states = block(
                hidden_states=hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                temb=temb,
                image_rotary_emb="rope",
                joint_attention_kwargs=None,
            )
        self.last_feature = hidden_states
        return (self.proj_out(hidden_states),)


def _flux_run(model, num_steps):
    x, context = torch.linspace(-1.0, 1.0, 12).reshape(3, 4), torch.full((2, 4), 0.3)
    with torch.no_grad():
        return [model(x, context, float(step))[0] for step in range(num_steps)]


def test_the_flux_gate_takes_both_block_lists_and_gives_the_same_output():
    from spectrum_gpu_ref.adapter import FluxBlockGate, install_flux_gate

    plain = FluxTransformer2DModel()
    gated = copy.deepcopy(plain)
    install_flux_gate(gated)
    install_flux_gate(gated)  # idempotent
    assert len(gated.transformer_blocks) == 1 and len(gated.single_transformer_blocks) == 0
    gate = gated.transformer_blocks[0]
    assert isinstance(gate, FluxBlockGate) and len(gate.single_blocks) == 3
    assert all(
        torch.equal(a, e) for a, e in zip(_flux_run(gated, 3), _flux_run(plain, 3), strict=True)
    )
    assert torch.equal(gate.captured, plain.last_feature)
    assert sum(p.numel() for p in gated.parameters()) == sum(p.numel() for p in plain.parameters())


def test_flux_real_steps_equal_the_unhooked_model_and_forecasts_skip_every_block():
    plain = FluxTransformer2DModel()
    model = copy.deepcopy(plain)
    backend = _enable(model, {}, num_steps=28)
    actual, expected = _flux_run(model, 28), _flux_run(plain, 28)
    real = core.planned_real_steps(backend.params, 28)
    assert real == [0, 1, 2, 3, 4, 6, 8, 11, 15, 20, 25]
    assert all(torch.equal(actual[step], expected[step]) for step in real)
    gate = model.transformer_blocks[0]
    assert {block.calls for block in [*gate.blocks, *gate.single_blocks]} == {11}


# ----------------------------------------------------------------------------- MiniMax-H3


class H3Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 4)
        self.calls = 0

    def forward(self, hidden, *, t_emb, combined_indices):
        self.calls += 1
        return torch.tanh(self.linear(hidden)) + t_emb


class MiniMaxH3DiTModel(torch.nn.Module):
    """The shape of upstream's ``MiniMaxH3DiTModel.forward``: keywords only, packed rows tagged
    text 1, audio 2, video 0, one block loop, then (video, audio) outputs."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.embed = torch.nn.Linear(4, 4)
        self.blocks = torch.nn.ModuleList(H3Block() for _ in range(3))
        self.head = torch.nn.Linear(4, 4)
        self.last_feature = None

    def forward(self, **kwargs):
        x, token_tags, t = kwargs["x"], kwargs["token_tags"], kwargs["unique_timesteps"]
        hidden = self.embed(x[0])
        for block in self.blocks:
            hidden = block(hidden, t_emb=0.01 * t, combined_indices=None)
        self.last_feature = hidden
        out = self.head(hidden)
        return out[token_tags == 0], out[token_tags == 2]


H3_TAGS = torch.tensor([1, 1, 2, 2, 2, 0, 0, 0, 0])


def _h3_run(model, num_steps):
    x = torch.linspace(-1.0, 1.0, 36).reshape(1, 9, 4)
    from vllm_omni.diffusion.forward_context import (
        set_forward_context,
        set_forward_context_denoise_step_idx,
        set_forward_context_denoise_total_steps,
    )

    outputs = []
    with torch.no_grad(), set_forward_context():
        for step in range(num_steps):
            set_forward_context_denoise_step_idx(step)
            set_forward_context_denoise_total_steps(num_steps)
            outputs.append(
                model(x=x, token_tags=H3_TAGS, unique_timesteps=torch.tensor(float(step)))
            )
    return outputs


def test_h3_forecast_holds_audio_rows_and_averages_video_rows_with_the_newest():
    from spectrum_gpu_ref.adapter import H3_HISTORY_SLOTS, h3_row_weights

    plain = MiniMaxH3DiTModel()
    model = copy.deepcopy(plain)
    backend = _enable(model, {"spectrum_params": {"warmup_steps": 3}}, num_steps=8)
    actual = _h3_run(model, 8)
    hook = model._hook_registry.get_hook("spectrum")
    assert hook.adapter.max_history == H3_HISTORY_SLOTS == 8
    assert hook.summaries["positive"]["real_steps"] == [0, 1, 2, 4, 6]
    # Step 3 is the first forecast: the head of the row-weighted sum of steps 0-2.
    features = []
    x = torch.linspace(-1.0, 1.0, 36).reshape(1, 9, 4)
    with torch.no_grad():
        for step in range(3):
            plain(x=x, token_tags=H3_TAGS, unique_timesteps=torch.tensor(float(step)))
            features.append(plain.last_feature)
        weights = core.forecast_weights([0, 1, 2], 3, backend.params)
        rows = h3_row_weights(weights)
        audio = (H3_TAGS == 2)[:, None]
        expected = sum(
            f
            * torch.where(
                audio,
                torch.tensor(rows[1, k], dtype=torch.float32),
                torch.tensor(rows[0, k], dtype=torch.float32),
            )
            for k, f in enumerate(features)
        )
        assert torch.allclose(expected[audio.squeeze(1)], features[-1][audio.squeeze(1)])
        out = plain.head(expected)
    torch.testing.assert_close(actual[3][0], out[H3_TAGS == 0])
    torch.testing.assert_close(actual[3][1], out[H3_TAGS == 2])
    np.testing.assert_allclose(rows[1], [0.0, 0.0, 1.0])


def test_h3_with_warmup_covering_the_run_is_bit_identical():
    plain = MiniMaxH3DiTModel()
    model = copy.deepcopy(plain)
    _enable(model, {"spectrum_params": {"warmup_steps": 1000}}, num_steps=8)
    for (av, aa), (ev, ea) in zip(_h3_run(model, 8), _h3_run(plain, 8), strict=True):
        assert torch.equal(av, ev) and torch.equal(aa, ea)
