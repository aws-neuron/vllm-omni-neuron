# SPDX-License-Identifier: Apache-2.0
"""Spectrum on the real Neuron MiniMax-H3 DiT, small and with random weights. CPU mode, no device.

The MiniMax-H3 DiT's kernels have a PyTorch fallback, so the real class runs here: its Spectrum
graphs are compared with its own ``forward``, the hook runs on it, and the pipeline's own denoise
loop runs around both. What stays outside: more than one rank (so the CP and SP branches of the
epilogue), the Lite runtime, and neuronx-cc (in CPU mode the backend hands a traced graph back to
run on the CPU).
"""

from __future__ import annotations

import functools
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("vllm_neuron")  # absent where only upstream vLLM-Omni is installed

from diffusers.modular_pipelines.minimax_h3.before_denoise import (  # noqa: E402
    MiniMaxH3PrepareLayoutStep,
)
from diffusers.modular_pipelines.minimax_h3.modular_pipeline import (  # noqa: E402
    MINIMAX_H3_AUDIO_CHANNELS,
    MINIMAX_H3_AUDIO_TAG,
    MINIMAX_H3_TEXT_TAG,
    MINIMAX_H3_VIDEO_TAG,
)
from diffusers.schedulers import MiniMaxH3Scheduler  # noqa: E402
from torch._dynamo.utils import counters  # noqa: E402
from vllm_neuron.envs import get_compile_backend_name  # noqa: E402
from vllm_omni.diffusion.forward_context import (  # noqa: E402
    get_forward_context,
    set_forward_context,
)

from vllm_omni_neuron.diffusion.cache import get_neuron_cache_backend, spectrum_neuron  # noqa: E402
from vllm_omni_neuron.diffusion.cache.spectrum import core  # noqa: E402
from vllm_omni_neuron.diffusion.distributed.autoencoders.autoencoder_kl_minimax_h3_audio import (  # noqa: E402
    _MAX_INFLIGHT_GRAPHS as LITE_QUEUE,
)
from vllm_omni_neuron.diffusion.models.minimax_h3 import minimax_h3_transformer as h3  # noqa: E402
from vllm_omni_neuron.diffusion.models.minimax_h3 import pipeline_minimax_h3 as h3_pipeline  # noqa: E402
from vllm_omni_neuron.diffusion.models.minimax_h3 import spectrum as hs  # noqa: E402

pytestmark = pytest.mark.usefixtures("one_process_parallel_state")

EXAMPLES = Path(__file__).resolve().parents[3] / "examples" / "minimax_h3"
THREE_WAY = Path(__file__).resolve().parent / "data" / "spectrum_sglang_three_way.npz"

HIDDEN = 32
TEXT_ROWS = 5
#: The arguments of ``forward`` that the whole-model graph takes, in its order.
FULL_ARGS = [
    "hidden_states",
    "audio_hidden_states",
    "encoder_hidden_states",
    "timestep",
    "timestep_indices",
    "token_tags",
    "position_ids",
    "video_indices",
    "audio_indices",
    "packed_sources",
    "block_modulations",
]


def _tiny_h3(seed: int = 0, **config) -> h3.MiniMaxH3Transformer3DModel:
    dit = h3.MiniMaxH3Transformer3DModel(
        num_attention_heads=2,
        attention_head_dim=16,
        hidden_size=HIDDEN,
        num_layers=3,
        num_refiner_layers=1,
        ffn_dim=48,
        in_channels=4,
        audio_in_channels=6,
        patch_size=(1, 2, 2),
        text_dim=20,
        freq_dim=16,
        time_embed_hidden_dim=24,
        time_embed_dim=12,
        rope_freq_dim=2,
        **config,
    )
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in dit.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.05)
    return dit.eval()


def _twin(dit, **config) -> h3.MiniMaxH3Transformer3DModel:
    """A second DiT with the same weights, to stay unhooked."""
    twin = _tiny_h3(**config)
    twin.load_state_dict(dit.state_dict())
    return twin


def _request(keyframes: tuple[str, ...] = (), seed: int = 3) -> SimpleNamespace:
    """What the pipeline prepares for one request: the packed layout and the DiT's constant inputs.

    Five text rows, a keyframe's six conditioning rows if there is one, six audio rows and twelve
    video rows, in that order.
    """
    generator = torch.Generator().manual_seed(seed)
    text_tags = torch.full((TEXT_ROWS,), MINIMAX_H3_TEXT_TAG, dtype=torch.long)
    layout = MiniMaxH3PrepareLayoutStep.build_packed_sequence(
        text_tags,
        2,
        4,
        6,
        3,
        (1, 2, 2),
        MINIMAX_H3_AUDIO_CHANNELS,
        MINIMAX_H3_AUDIO_TAG,
        MINIMAX_H3_VIDEO_TAG,
        keyframe_anchors=keyframes,
    )
    position_ids, token_tags, video_indices, audio_indices, text_indices, num_condition, _ = layout
    timestep_indices = (token_tags == MINIMAX_H3_AUDIO_TAG).long()
    timestep_indices[video_indices[:num_condition]] = 2
    return SimpleNamespace(
        layout=layout,
        conditioned=num_condition > 0,
        token_tags=token_tags,
        prompt=torch.randn(1, TEXT_ROWS, 20, generator=generator),
        video_rows=torch.randn(video_indices.numel(), 16, generator=generator),
        audio_rows=torch.randn(audio_indices.numel(), 6, generator=generator),
        constant=dict(
            timestep_indices=timestep_indices,
            token_tags=token_tags,
            position_ids=position_ids.float(),
            video_indices=video_indices,
            audio_indices=audio_indices,
            packed_sources=h3._packed_sources(text_indices, video_indices, audio_indices),
        ),
    )


def _timestep(step: int, conditioned: bool = False) -> torch.Tensor:
    t = 0.1 + 0.05 * step
    return torch.tensor([t, 0.9 * t, max(t, 0.3)] if conditioned else [t, 0.9 * t])


def _inputs(dit, r, step: int) -> dict:
    """The keyword arguments of one DiT call of the pipeline's loop."""
    timestep = _timestep(step, r.conditioned)
    return dict(
        hidden_states=r.video_rows[None],
        audio_hidden_states=r.audio_rows[None],
        encoder_hidden_states=r.prompt,
        timestep=timestep,
        block_modulations=dit.block_modulations(timestep),
        **r.constant,
    )


def _full(dit, r, step: int):
    """The whole-model graph of a step: ``(video_output, audio_output, the last block's output)``."""
    inputs = _inputs(dit, r, step)
    return dit._spectrum_full(*(inputs[name] for name in FULL_ARGS))


def _feature(dit, r, step: int) -> torch.Tensor:
    return _full(dit, r, step)[2]


def _epilogue(dit, r, step: int, feature: torch.Tensor):
    """The DiT's own epilogue on ``feature``, the way ``forward`` runs it on one rank."""
    return dit._epilogue(
        feature,
        dit._time_embedding(_timestep(step, r.conditioned)),
        r.constant["timestep_indices"],
        r.constant["video_indices"],
        r.constant["audio_indices"],
        None,
    )


def _skip(dit, r, step: int, features: list[torch.Tensor], weights: np.ndarray):
    """The skip graph of a step, with ``weights`` uploaded the way the adapter uploads them."""
    uploaded = hs.upload_weights(hs.row_weights(weights), torch.device("cpu"), hs.HISTORY_SLOTS)
    return dit._spectrum_skip(
        uploaded,
        r.constant["token_tags"],
        _timestep(step, r.conditioned),
        r.constant["timestep_indices"],
        r.constant["video_indices"],
        r.constant["audio_indices"],
        *spectrum_neuron.pad_features(features, hs.HISTORY_SLOTS),
    )


def _enabled(dit, num_steps: int, config=None):
    backend = get_neuron_cache_backend(
        "spectrum", config or {"spectrum_params": {"warmup_steps": 3}}
    )
    pipeline = SimpleNamespace(transformer=dit)
    backend.enable(pipeline)
    backend.refresh(pipeline, num_steps)
    return backend


def _hook(dit):
    return dit._hook_registry.get_hook("spectrum")


def _count(dit, name: str) -> list[tuple]:
    """Record the calls of the Spectrum graph ``name``, which then runs uncompiled."""
    calls: list[tuple] = []
    graph = getattr(dit, f"_spectrum_{name}")

    def counting(*args):
        calls.append(args)
        return graph(*args)

    setattr(dit, f"_compiled_spectrum_{name}", counting)
    return calls


def _sglang_blend(features: list[torch.Tensor], weights: np.ndarray, token_tags) -> torch.Tensor:
    """SGLang's MiniMax-H3 forecast, written its way: forecast, then blend with the last output."""
    predicted = core.eager_forecast(features, weights)
    held = features[-1]
    video = torch.lerp(held, predicted, 0.5)
    audio = (token_tags == MINIMAX_H3_AUDIO_TAG)[None, :, None]
    return torch.where(audio, held, video)


# ----------------------------------------------------------------------------- the graphs


def test_the_adapter_is_registered_for_the_dit_class():
    adapter = spectrum_neuron.NEURON_SPECTRUM_ADAPTERS[hs.TRANSFORMER_CLS_NAME]
    assert hs.TRANSFORMER_CLS_NAME == h3.MiniMaxH3Transformer3DModel.__name__
    assert adapter.build_context is hs.build_context and adapter.install is hs.install
    assert adapter.forecast is None  # per call: it needs the call's token tags
    assert adapter.error_fn is hs.forecast_error
    assert adapter.max_history == hs.HISTORY_SLOTS == 8
    assert adapter.default_steps == h3_pipeline.DEFAULT_NUM_STEPS


def test_the_adapter_takes_the_arguments_of_the_dits_forward():
    """The hook hands ``build_context`` whatever ``forward`` was called with."""
    forward = [
        name for name in inspect.signature(h3.MiniMaxH3Transformer3DModel.forward).parameters
    ]
    build_context = list(inspect.signature(hs.build_context).parameters)
    assert forward[0] == "self" and forward[-2:] == ["_return_block_output", "_blocks_only"]
    assert build_context == ["module", *forward[1:-2]]
    full = list(inspect.signature(h3.MiniMaxH3Transformer3DModel._spectrum_full).parameters)
    assert full == ["self", *FULL_ARGS] == forward[:-3]


@torch.no_grad()
@pytest.mark.parametrize("keyframes", [(), ("first",), ("first", "last")])
def test_the_whole_model_graph_is_the_forward_with_the_last_blocks_output_added(keyframes):
    dit = _tiny_h3()
    r = _request(keyframes)
    inputs = _inputs(dit, r, 2)
    expected_video, expected_audio = dit(**inputs, return_dict=False)
    video, audio, feature = _full(dit, r, 2)
    assert torch.equal(video, expected_video) and torch.equal(audio, expected_audio)
    assert feature.shape == (1, r.token_tags.numel(), HIDDEN)
    # The third output is what the epilogue was given: the epilogue on it is the output again.
    again = _epilogue(dit, r, 2, feature)
    assert torch.equal(again[0], expected_video) and torch.equal(again[1], expected_audio)
    as_dict = dit(**inputs)
    assert torch.equal(as_dict["sample"], expected_video)
    assert torch.equal(as_dict["audio_sample"], expected_audio)


@torch.no_grad()
@pytest.mark.parametrize("keyframes", [(), ("first",)])
def test_the_two_graphs_of_a_split_step_are_the_whole_model_graph(keyframes):
    dit = _tiny_h3()
    r = _request(keyframes)
    video, audio, feature = _full(dit, r, 2)
    inputs = _inputs(dit, r, 2)
    blocks = dit._spectrum_blocks(*(inputs[name] for name in FULL_ARGS))
    assert torch.equal(blocks, feature)
    epilogue = dit._spectrum_epilogue(
        blocks,
        inputs["timestep"],
        *(r.constant[name] for name in ("timestep_indices", "video_indices", "audio_indices")),
    )
    assert torch.equal(epilogue[0], video) and torch.equal(epilogue[1], audio)


@torch.no_grad()
@pytest.mark.parametrize("keyframes", [(), ("first",)])
def test_the_skip_graph_is_the_epilogue_on_the_forecast(keyframes):
    dit = _tiny_h3()
    r = _request(keyframes)
    generator = torch.Generator().manual_seed(7)
    features = [torch.randn(1, r.token_tags.numel(), HIDDEN, generator=generator) for _ in range(3)]
    weights = np.array([0.4, -0.9, 1.3])
    video, audio = _skip(dit, r, 5, features, weights)
    uploaded = hs.upload_weights(hs.row_weights(weights), torch.device("cpu"), hs.HISTORY_SLOTS)
    forecast = dit._spectrum_forecast(
        uploaded, r.token_tags, *spectrum_neuron.pad_features(features, hs.HISTORY_SLOTS)
    )
    expected = _epilogue(dit, r, 5, forecast)
    assert torch.equal(video, expected[0]) and torch.equal(audio, expected[1])
    theirs = _epilogue(dit, r, 5, _sglang_blend(features, weights, r.token_tags))
    torch.testing.assert_close(video, theirs[0], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(audio, theirs[1], rtol=1e-5, atol=1e-6)


def test_one_rank_holds_every_row():
    dit = _tiny_h3()
    rows, sp_lengths = dit._spectrum_rows(23, torch.device("cpu"))
    assert rows.tolist() == list(range(23)) and sp_lengths is None


def test_a_ranks_rows_under_cp_and_sp(monkeypatch):
    """More than one rank cannot be built here, so the methods run on a stand-in for the DiT, with
    rank tensors shaped like the ones the plugin stamps on its groups ([1], int32)."""
    monkeypatch.setattr(h3, "get_logical_nc_config", lambda: 2)
    cls = h3.MiniMaxH3Transformer3DModel

    def rows(cp_rank: int, tp_rank: int | None = None, cp_size: int = 4):
        stand_in = SimpleNamespace(
            cp_size=cp_size,
            cp_group=SimpleNamespace(
                rank_in_group_tensor=torch.tensor([cp_rank], dtype=torch.int32)
            ),
            sequence_parallel=tp_rank is not None,
            tp_coord=SimpleNamespace(
                rank_in_group_tensor=torch.tensor([tp_rank or 0], dtype=torch.int32)
            ),
            tp_size=2,
        )
        stand_in._static_geometry = functools.partial(cls._static_geometry, stand_in)
        stand_in._rank_rows = functools.partial(cls._rank_rows, stand_in)
        selected, sp_lengths = cls._spectrum_rows(stand_in, 23, torch.device("cpu"))
        return selected.tolist(), sp_lengths

    # 23 rows pad to 24 for CP 4 x LNC 2: six rows a CP rank, the pad row repeating the last one.
    assert rows(0) == (list(range(6)), None)
    assert rows(3) == ([18, 19, 20, 21, 22, 22], None)
    assert rows(1, cp_size=2) == ([*range(12, 23), 22], None)
    # Under SP a TP rank keeps half of its CP slice, which pads from 6 rows to 8 (TP 2 x LNC 2).
    assert rows(1, 0) == ([6, 7, 8, 9], (6, 8))
    assert rows(1, 1) == ([10, 11, 11, 11], (6, 8))


def test_the_spectrum_graphs_are_made_of_the_forwards_own_parts():
    """The CP and SP branches cannot run here. So this pins that the graphs do not repeat them:
    the rows come from the helper ``_prologue`` uses, and the skip graph and the second graph of a
    split step end in ``_epilogue``."""
    cls = h3.MiniMaxH3Transformer3DModel
    assert "self._rank_rows(" in inspect.getsource(cls._prologue)
    assert "self._rank_rows(" in inspect.getsource(cls._spectrum_rows)
    assert "self._static_geometry(" in inspect.getsource(cls._spectrum_rows)
    for graph in (cls._spectrum_skip, cls._spectrum_epilogue):
        source = inspect.getsource(graph)
        assert "self._epilogue(" in source and "self._time_embedding(" in source
        assert "self._spectrum_rows(" in source
    for graph in (cls._spectrum_full, cls._spectrum_blocks):
        assert "MiniMaxH3Transformer3DModel.forward(" in inspect.getsource(graph)


# ----------------------------------------------------------------------------- the forecast


def test_the_audio_rows_are_held_and_the_video_rows_averaged_with_the_newest():
    weights = np.array([0.3, -0.5, 1.2])
    rows = hs.row_weights(weights)
    assert rows.shape == (2, 3)
    np.testing.assert_allclose(rows[0], [0.15, -0.25, 1.1])  # half the forecast, half the newest
    np.testing.assert_array_equal(rows[1], [0.0, 0.0, 1.0])  # the newest alone
    np.testing.assert_array_equal(weights, [0.3, -0.5, 1.2])  # not changed in place


@torch.no_grad()
@pytest.mark.parametrize("count", [1, 3, hs.HISTORY_SLOTS])
def test_the_forecast_is_sglangs_blend_row_by_row(count):
    dit = _tiny_h3()
    r = _request()
    generator = torch.Generator().manual_seed(11)
    features = [
        torch.randn(1, r.token_tags.numel(), HIDDEN, generator=generator) for _ in range(count)
    ]
    weights = np.linspace(-0.8, 1.4, count)
    context = hs.build_context(dit, **_inputs(dit, r, 5))
    predicted = context.forecast(features, context.prepare(weights))
    expected = _sglang_blend(features, weights, r.token_tags)
    audio = r.token_tags == MINIMAX_H3_AUDIO_TAG
    assert audio.sum() == 6
    assert torch.equal(predicted[:, audio], features[-1][:, audio])  # held exactly
    torch.testing.assert_close(predicted, expected, rtol=1e-5, atol=1e-6)


@torch.no_grad()
def test_the_forecast_of_bf16_features_is_the_fp32_sum_rounded_once():
    dit = _tiny_h3()
    r = _request()
    generator = torch.Generator().manual_seed(12)
    wide = [torch.randn(1, r.token_tags.numel(), HIDDEN, generator=generator) for _ in range(4)]
    features = [feature.to(torch.bfloat16) for feature in wide]
    weights = np.array([0.7, -1.9, 0.4, 1.8])
    context = hs.build_context(dit, **_inputs(dit, r, 5))
    predicted = context.forecast(features, context.prepare(weights))
    assert predicted.dtype == torch.bfloat16
    exact = _sglang_blend([feature.float() for feature in features], weights, r.token_tags)
    # Within half a BF16 step of the FP32 value (8 significant bits), which a sum that rounds each
    # BF16 product would not be.
    half_step = torch.pow(2.0, torch.floor(torch.log2(exact.abs())) - 8)
    assert ((predicted.float() - exact).abs() <= 1.01 * half_step + 1e-12).all()
    audio = r.token_tags == MINIMAX_H3_AUDIO_TAG
    assert torch.equal(predicted[:, audio], features[-1][:, audio])


@torch.no_grad()
def test_every_forecast_fills_the_eight_slots():
    dit = _tiny_h3()
    r = _request()
    launches = _count(dit, "forecast")
    features = [torch.randn(1, r.token_tags.numel(), HIDDEN) for _ in range(3)]
    context = hs.build_context(dit, **_inputs(dit, r, 5))
    context.forecast(features, context.prepare(np.ones(3)))
    (launch,) = launches
    weight_tensor, token_tags, *history = launch
    assert weight_tensor.shape == (2, hs.HISTORY_SLOTS) and weight_tensor.dtype == torch.float32
    assert token_tags is r.constant["token_tags"]
    assert len(history) == hs.HISTORY_SLOTS and len({id(tensor) for tensor in history}) == 8
    assert all(a is b for a, b in zip(history, features, strict=False))
    assert not weight_tensor[:, 3:].any()


@torch.no_grad()
def test_a_step_that_skips_the_blocks_is_one_launch_with_the_eight_slots_filled():
    dit = _tiny_h3()
    r = _request()
    launches = _count(dit, "skip")
    features = [torch.randn(1, r.token_tags.numel(), HIDDEN) for _ in range(3)]
    inputs = _inputs(dit, r, 5)
    context = hs.build_context(dit, **inputs, return_dict=False)
    video, audio = context.skip(features, context.prepare(np.array([0.4, -0.9, 1.3])))
    (launch,) = launches
    weight_tensor, token_tags, timestep, timestep_indices, video_indices, audio_indices = launch[:6]
    history = launch[6:]
    assert weight_tensor.shape == (2, hs.HISTORY_SLOTS) and weight_tensor.dtype == torch.float32
    assert token_tags is r.constant["token_tags"] and timestep is inputs["timestep"]
    assert timestep_indices is r.constant["timestep_indices"]
    assert video_indices is r.constant["video_indices"]
    assert audio_indices is r.constant["audio_indices"]
    assert len(history) == hs.HISTORY_SLOTS and len({id(tensor) for tensor in history}) == 8
    assert all(a is b for a, b in zip(history, features, strict=False))
    expected = _skip(dit, r, 5, features, np.array([0.4, -0.9, 1.3]))
    assert torch.equal(video, expected[0]) and torch.equal(audio, expected[1])


# ----------------------------------------------------------------------------- the hook on the DiT


@torch.no_grad()
def test_enabling_marks_the_dit_for_its_compile():
    dit = _tiny_h3()
    assert not getattr(dit, "_spectrum_enabled", False)
    _enabled(dit, 8)
    assert dit._spectrum_enabled is True
    assert type(_hook(dit)) is spectrum_neuron.NeuronSpectrumHook


def test_the_single_device_layout_is_refused():
    """It runs the DiT block by block for want of HBM, and Spectrum keeps eight block outputs."""
    dit = _tiny_h3(compile_per_block=True)
    with pytest.raises(NotImplementedError, match="compile_per_block"):
        _enabled(dit, 8)
    assert not getattr(dit, "_spectrum_enabled", False)
    assert getattr(dit, "_hook_registry", None) is None or _hook(dit) is None


def test_the_split_is_refused_where_every_step_launches_the_adaln_graph():
    """Two split steps would then fill the Lite runtime's queue (see the launches in flight below)."""
    config = {"spectrum_split_epilogue": True}
    dit = _tiny_h3()
    with pytest.raises(NotImplementedError, match="spectrum_split_epilogue needs adaln_cache"):
        _enabled(dit, 8, config)
    assert not getattr(dit, "_spectrum_enabled", False)
    assert getattr(dit, "_hook_registry", None) is None or _hook(dit) is None
    for option in ("adaln_cache", "adaln_on_host"):  # no such launch in the loop
        dit = _tiny_h3(**{option: True})
        _enabled(dit, 8, config)
        assert dit._spectrum_enabled is True and dit._spectrum_split_epilogue is True


@torch.no_grad()
@pytest.mark.parametrize("keyframes", [(), ("first",)])
def test_a_hooked_dit_runs_the_blocks_on_the_planned_steps(keyframes):
    dit = _tiny_h3()
    plain = _twin(dit)
    r = _request(keyframes)
    backend = _enabled(dit, 8)
    full, skips, forecasts = _count(dit, "full"), _count(dit, "skip"), _count(dit, "forecast")
    outputs = [dit(**_inputs(plain, r, step), return_dict=False) for step in range(8)]
    real = core.planned_real_steps(backend.params, 8)
    # One launch a step, as without Spectrum: the whole model, or the skip graph.
    assert real == [0, 1, 2, 4, 6] and len(full) == len(real) and len(skips) == 8 - len(real)
    assert forecasts == []  # the forecast alone is for debug mode
    for step in real:
        expected = plain(**_inputs(plain, r, step), return_dict=False)
        assert all(torch.equal(a, b) for a, b in zip(outputs[step], expected, strict=True))
    assert _hook(dit).summaries["positive"]["real_steps"] == real


@torch.no_grad()
def test_with_the_epilogue_split_off_every_step_gives_the_same_output(capsys):
    dit = _tiny_h3()
    split = _twin(dit, adaln_cache=True)
    r = _request()
    _enabled(dit, 8)
    _enabled(split, 8, {"spectrum_params": {"warmup_steps": 3}, "spectrum_split_epilogue": True})
    launches = {name: _count(split, name) for name in ("full", "blocks", "epilogue", "skip")}
    for step in range(8):
        inputs = _inputs(dit, r, step)
        whole, ours = dit(**inputs, return_dict=False), split(**inputs, return_dict=False)
        assert all(torch.equal(a, b) for a, b in zip(ours, whole, strict=True))
    # Two launches for each of the five steps that run the blocks, one for each of the others.
    counts = {name: len(calls) for name, calls in launches.items()}
    assert counts == {"full": 0, "blocks": 5, "epilogue": 5, "skip": 3}
    whole, ours = capsys.readouterr().out.splitlines()
    assert whole.startswith("SPECTRUM_SUMMARY rank=0 branch=positive steps=8 real=5 ")
    assert ours == whole.replace("branch=positive", "branch=positive split_epilogue=True")


@torch.no_grad()
def test_a_forecast_step_is_the_epilogue_on_the_blended_weighted_sum():
    dit = _tiny_h3()
    plain = _twin(dit)
    r = _request()
    backend = _enabled(dit, 8)
    outputs = [dit(**_inputs(plain, r, step), return_dict=False) for step in range(4)]
    features = [_feature(plain, r, step) for step in range(3)]  # step 3 is the first forecast
    weights = core.forecast_weights([0, 1, 2], 3, backend.params)
    expected = _epilogue(plain, r, 3, _sglang_blend(features, weights, r.token_tags))
    for ours, theirs in zip(outputs[3], expected, strict=True):
        torch.testing.assert_close(ours, theirs, rtol=1e-5, atol=1e-6)


@torch.no_grad()
def test_the_weights_of_a_request_go_to_the_device_on_its_first_step(monkeypatch):
    """Like the pipeline's scheduler coefficients: a copy on a later step would wait for the queue."""
    uploads = spectrum_neuron.WeightUploads()
    monkeypatch.setattr(spectrum_neuron, "_uploads", uploads)
    dit = _tiny_h3()
    r = _request()
    _enabled(dit, 8)
    skips = _count(dit, "skip")
    dit(**_inputs(dit, r, 0), return_dict=False)
    assert len(uploads) == 3 and skips == []  # steps 3, 5 and 7, before any of them runs
    held = list(uploads._tensors.values())
    assert all(tensor.shape == (2, hs.HISTORY_SLOTS) for tensor in held)
    for step in range(1, 8):
        dit(**_inputs(dit, r, step), return_dict=False)
    assert len(uploads) == 3 and len(skips) == 3
    # Each skip graph got one of the tensors uploaded on step 0, in the order of the steps.
    assert all(launch[0] is tensor for launch, tensor in zip(skips, held, strict=True))


@torch.no_grad()
def test_the_output_is_a_dict_unless_the_caller_asks_for_a_tuple():
    dit = _tiny_h3()
    r = _request()
    _enabled(dit, 8)
    as_dict = dit(**_inputs(dit, r, 0))
    assert sorted(as_dict) == ["audio_sample", "sample"]


@torch.no_grad()
def test_the_history_is_capped_at_eight_and_released_after_the_last_step(capsys):
    dit = _tiny_h3()
    r = _request()
    backend = _enabled(dit, 14, {"spectrum_params": {"warmup_steps": 10}})
    launches = _count(dit, "skip")
    for step in range(13):
        dit(**_inputs(dit, r, step), return_dict=False)
    stepper = _hook(dit).state_manager.get_state()
    assert core.planned_real_steps(backend.params, 14) == [*range(10), 11, 13]
    assert stepper.real_steps == [3, 4, 5, 6, 7, 8, 9, 11] and len(stepper.features) == 8
    dit(**_inputs(dit, r, 13), return_dict=False)
    assert stepper.features == []
    summary = _hook(dit).summaries["positive"]
    assert summary["max_history"] == 8 and summary["capped_forecasts"] == 2
    assert len(launches) == 2 and all(len(launch) == 6 + hs.HISTORY_SLOTS for launch in launches)
    assert "history_cap=8 capped_forecasts=2" in capsys.readouterr().out


@torch.no_grad()
def test_in_debug_mode_the_errors_come_from_the_compiled_measure(monkeypatch, capsys):
    monkeypatch.setenv("VLLM_OMNI_NEURON_SPECTRUM_DEBUG", "1")
    seen = []
    monkeypatch.setattr(
        hs, "_error_graph", lambda: lambda a, b: (seen.append(1), core.relative_l2_ratio(a, b))[1]
    )
    dit = _tiny_h3()
    r = _request()
    backend = _enabled(dit, 8)
    assert backend.debug is True
    forecasts = _count(dit, "forecast")
    for step in range(8):
        dit(**_inputs(dit, r, step), return_dict=False)
    errors = _hook(dit).summaries["positive"]["shadow_errors"]
    assert sorted(errors) == [4, 6] and len(seen) == 2  # the real steps after warm-up
    assert len(forecasts) == 2  # each compared a launch of the forecast alone
    assert all(np.isfinite(error) and error > 0 for error in errors.values())
    assert "SPECTRUM_SUMMARY rank=0 branch=positive steps=8 real=5" in capsys.readouterr().out


def test_the_adapter_waits_for_nothing():
    """A step is as many launches as without Spectrum, so the pipeline's bound on the steps in
    flight still bounds the Lite runtime's queue. A wait here would hold the host every step."""
    assert not hasattr(hs, "await_device_tensor") and not hasattr(hs, "_lite_on_device")
    source = inspect.getsource(hs)
    assert ".item()" not in source.replace(".cpu().item()", "")  # only the debug error is read


# ----------------------------------------------------------------------------- the pipeline's loop


def _pipeline(dit) -> h3_pipeline.NeuronMiniMaxH3Pipeline:
    """The pipeline with only what ``denoise`` reads: the DiT, the two schedulers, the update."""
    pipeline = object.__new__(h3_pipeline.NeuronMiniMaxH3Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.transformer = dit
    pipeline.scheduler = MiniMaxH3Scheduler(shift=12.0)
    pipeline.audio_scheduler = MiniMaxH3Scheduler(shift=8.0)
    pipeline.dtype = torch.float32
    pipeline.device = torch.device("cpu")
    pipeline._denoise_update = h3_pipeline.denoise_update
    pipeline._adaln_cache = None
    pipeline._vae_swap_dit_blocks = 0
    pipeline._resize_keyframes = SimpleNamespace(keyframe_noise_aug=0.3)
    return pipeline


def _denoise(pipeline, r, num_steps: int):
    with set_forward_context():
        return pipeline.denoise(r.prompt, r.layout, r.video_rows, r.audio_rows, num_steps)


@torch.no_grad()
def test_the_loop_runs_one_step_fewer_than_the_request_and_the_hook_follows(capsys):
    """The runner refreshes with the request's step count; the scheduler counts the last grid point."""
    dit = _tiny_h3()
    r = _request()
    pipeline = _pipeline(dit)
    backend = get_neuron_cache_backend("spectrum", {"spectrum_params": {"warmup_steps": 3}})
    backend.enable(pipeline)
    backend.refresh(pipeline, 10)
    blocks = _count(dit, "full")
    video, audio, seconds = _denoise(pipeline, r, 10)
    assert len(seconds) == 9
    real = core.planned_real_steps(backend.params, 9)
    summary = _hook(dit).summaries["positive"]
    assert summary["steps"] == 9 and summary["real_steps"] == real == [0, 1, 2, 4, 6]
    assert len(blocks) == len(real)
    assert _hook(dit).state_manager.get_state().features == []  # released after step 8, the last
    assert torch.isfinite(video).all() and torch.isfinite(audio).all()
    assert (
        "SPECTRUM_SUMMARY rank=0 branch=positive steps=9 real=5 forecast=4"
        in capsys.readouterr().out
    )
    # The next request starts clean and gives the same result.
    backend.refresh(pipeline, 10)
    again = _denoise(pipeline, r, 10)
    assert torch.equal(again[0], video) and torch.equal(again[1], audio)


@torch.no_grad()
def test_the_loop_publishes_its_steps_and_clears_them_afterwards():
    """In vLLM-Omni's forward context, as upstream's MiniMax-H3 loop does, with Spectrum or not."""
    dit = _tiny_h3()
    pipeline, r = _pipeline(dit), _request()
    forward, seen = dit.forward, []

    def published():
        context = get_forward_context()
        return context.denoise_step_idx, context.total_denoise_steps

    def recording(*args, **kwargs):
        seen.append(published())
        return forward(*args, **kwargs)

    dit.forward = recording
    with set_forward_context():
        pipeline.denoise(r.prompt, r.layout, r.video_rows, r.audio_rows, 10)
        assert published() == (None, None)
    assert seen == [(step, 9) for step in range(9)]


@torch.no_grad()
@pytest.mark.parametrize("keyframes", [(), ("first",)])
@pytest.mark.parametrize(
    ("adaln", "split"),
    [(None, False), ("adaln_cache", False), ("adaln_cache", True), ("adaln_on_host", True)],
)
def test_with_warmup_covering_the_run_the_loop_gives_the_plain_result(keyframes, adaln, split):
    """The check to run first on a device: every step runs the whole-model graph of Spectrum, or
    its two halves."""
    options = {adaln: True} if adaln else {}
    dit = _tiny_h3(**options)
    r = _request(keyframes)
    expected = _denoise(_pipeline(_twin(dit, **options)), r, 10)
    pipeline = _pipeline(dit)
    config = {"spectrum_params": {"warmup_steps": 50}, "spectrum_split_epilogue": split}
    backend = get_neuron_cache_backend("spectrum", config)
    backend.enable(pipeline)
    backend.refresh(pipeline, 10)
    video, audio, _ = _denoise(pipeline, r, 10)
    assert torch.equal(video, expected[0]) and torch.equal(audio, expected[1])
    assert _hook(dit).summaries["positive"]["real"] == 9


@torch.no_grad()
@pytest.mark.parametrize("adaln", ["adaln_cache", "adaln_on_host", None])
def test_the_launches_in_flight_leave_room_in_the_lite_runtimes_queue(
    adaln, launch_queue, monkeypatch
):
    """The loop keeps two steps in flight, and the adapter adds no wait of its own. There is room for
    one launch more, before the loop."""

    def run(split: bool):
        queue = launch_queue()
        monkeypatch.setattr(h3_pipeline, "await_device_tensor", queue.wait)
        dit = _tiny_h3(**({adaln: True} if adaln else {}))
        pipeline = _pipeline(dit)
        config = {"spectrum_params": {"warmup_steps": 3}, "spectrum_split_epilogue": split}
        backend = get_neuron_cache_backend("spectrum", config)
        backend.enable(pipeline)
        backend.refresh(pipeline, 10)
        pipeline.compile_transformer()
        pipeline.compile_denoise_update()
        _denoise(pipeline, _request(), 10)
        prefix = "minimax_h3_transformer_spectrum"
        return queue.deepest, [name for name in queue.launched if name.startswith(prefix)]

    whole, whole_launches = run(split=False)
    assert whole_launches.count("minimax_h3_transformer_spectrum") == 5
    assert len(whole_launches) == 9
    if adaln is None:
        # Every step launches the AdaLN graph too. Split, two steps would be two launches more, all
        # that the queue takes.
        assert whole + 2 == LITE_QUEUE
        with pytest.raises(NotImplementedError, match="adaln_cache"):
            run(split=True)
        return
    split, split_launches = run(split=True)
    assert split_launches.count("minimax_h3_transformer_spectrum_blocks") == 5
    assert split_launches.count("minimax_h3_transformer_spectrum_epilogue") == 5
    assert len(split_launches) == len(whole_launches) + 5
    assert whole + 2 == split < LITE_QUEUE  # one launch more in each of the two steps


@torch.no_grad()
def test_with_the_default_schedule_the_loop_forecasts_ten_of_nineteen_steps():
    dit = _tiny_h3()
    r = _request()
    expected = _denoise(_pipeline(_twin(dit)), r, 20)
    pipeline = _pipeline(dit)
    backend = get_neuron_cache_backend("spectrum", {})
    backend.enable(pipeline)
    backend.refresh(pipeline, 20)
    video, audio, _ = _denoise(pipeline, r, 20)
    summary = _hook(dit).summaries["positive"]
    assert summary["real_steps"] == [0, 1, 2, 3, 4, 6, 8, 11, 15] and summary["forecast"] == 10
    assert not torch.equal(video, expected[0]) and not torch.equal(audio, expected[1])
    print(
        "relative L2 to the plain run:",
        core.relative_l2(video, expected[0]),
        core.relative_l2(audio, expected[1]),
    )
    assert torch.isfinite(video).all() and torch.isfinite(audio).all()


# ----------------------------------------------------------------------------- compiled


@pytest.fixture
def traced():
    """Dynamo's graph count from zero."""
    torch._dynamo.reset()
    hs._error_graph.cache_clear()
    counters.clear()
    yield counters
    hs._error_graph.cache_clear()
    torch._dynamo.reset()


@torch.no_grad()
@pytest.mark.parametrize("split", [False, True])
def test_the_graphs_trace_as_fullgraphs_and_give_the_eager_result(split, traced):
    """In CPU mode the backend runs the traced graph on the CPU: this covers the trace, not neuronx-cc."""
    dit = _tiny_h3(adaln_cache=True)
    plain = _twin(dit)
    r = _request()
    backend = _enabled(
        dit, 8, {"spectrum_params": {"warmup_steps": 3}, "spectrum_split_epilogue": split}
    )
    dit.compile(backend=get_compile_backend_name(), fullgraph=True, dynamic=False)
    assert dit._compiled_call_impl is None  # the module's call stays the hook's
    outputs = [dit(**_inputs(dit, r, step), return_dict=False) for step in range(8)]
    for step in core.planned_real_steps(backend.params, 8):
        expected = plain(**_inputs(plain, r, step), return_dict=False)
        for ours, theirs in zip(outputs[step], expected, strict=True):
            torch.testing.assert_close(ours, theirs, rtol=1e-5, atol=1e-6)
    features = [_feature(plain, r, step) for step in range(3)]
    weights = core.forecast_weights([0, 1, 2], 3, backend.params)
    expected = _epilogue(plain, r, 3, _sglang_blend(features, weights, r.token_tags))
    for ours, theirs in zip(outputs[3], expected, strict=True):
        torch.testing.assert_close(ours, theirs, rtol=1e-5, atol=1e-6)
    # The modulations, the whole model or its two halves, and one skip graph for histories of 3, 4
    # and 5.
    assert traced["stats"]["unique_graphs"] == (4 if split else 3)


def test_the_error_is_a_small_graph_of_its_own(traced):
    a, b = (torch.randn(1, 8, HIDDEN).to(torch.bfloat16) for _ in range(2))
    assert hs.forecast_error(a, b) == pytest.approx(core.relative_l2(a, b), rel=1e-6)
    assert hs.forecast_error(b, a) == pytest.approx(core.relative_l2(b, a), rel=1e-6)
    assert traced["stats"]["unique_graphs"] == 1


# ----------------------------------------------------------------------------- the DiT's compile


@pytest.fixture
def compiled(monkeypatch):
    """``torch.compile`` replaced by a recorder: model name -> (function name, keyword arguments)."""
    graphs = {}

    def fake_compile(fn, *args, **kwargs):
        graphs[kwargs["options"]["model_name"]] = (fn.__name__, kwargs)
        return fn

    monkeypatch.setattr(h3.torch, "compile", fake_compile)
    return graphs


def test_the_error_graph_has_the_documented_name_and_the_dits_flags(compiled):
    hs._error_graph.__wrapped__()
    ((name, (function, kwargs)),) = compiled.items()
    assert (name, function) == ("minimax_h3_spectrum_error", "relative_l2_ratio")
    assert kwargs["fullgraph"] is True and kwargs["dynamic"] is False
    flags = list(h3_pipeline.TRANSFORMER_COMPILER_ARGS)
    assert kwargs["options"]["compiler_args"] == flags


def test_with_spectrum_compile_names_its_graphs_and_leaves_the_module_uncompiled(compiled):
    dit = _tiny_h3()
    hs.install(dit)
    options = {"model_name": "minimax_h3_transformer", "compiler_args": ["-O2"]}
    dit.compile(backend="some-backend", options=options, fullgraph=True, dynamic=False)
    assert {name: fn for name, (fn, _) in compiled.items()} == {
        "minimax_h3_transformer_spectrum": "_spectrum_full",
        "minimax_h3_transformer_spectrum_skip": "_spectrum_skip",
        "minimax_h3_transformer_spectrum_forecast": "_spectrum_forecast",
        "minimax_h3_transformer_adaln": "block_modulations",
    }
    for _, kwargs in compiled.values():
        assert kwargs["backend"] == "some-backend" and kwargs["fullgraph"] is True
        assert kwargs["options"]["compiler_args"] == ["-O2"]
    assert dit._compiled_call_impl is None
    assert options == {"model_name": "minimax_h3_transformer", "compiler_args": ["-O2"]}


def test_with_the_epilogue_split_off_two_graphs_replace_the_whole_model(compiled):
    dit = _tiny_h3(adaln_cache=True)
    _enabled(dit, 8, {"spectrum_split_epilogue": True})
    dit.compile(backend="some-backend", options={"model_name": "minimax_h3_transformer"})
    assert {name: fn for name, (fn, _) in compiled.items()} == {
        "minimax_h3_transformer_spectrum_blocks": "_spectrum_blocks",
        "minimax_h3_transformer_spectrum_epilogue": "_spectrum_epilogue",
        "minimax_h3_transformer_spectrum_skip": "_spectrum_skip",
        "minimax_h3_transformer_spectrum_forecast": "_spectrum_forecast",
        "minimax_h3_transformer_adaln": "block_modulations",
    }


def test_without_spectrum_compile_is_what_it_was(compiled):
    dit = _tiny_h3()
    dit.compile(backend="some-backend", options={"model_name": "minimax_h3_transformer"})
    assert {name: fn for name, (fn, _) in compiled.items()} == {
        "minimax_h3_transformer": "_call_impl",
        "minimax_h3_transformer_adaln": "block_modulations",
    }
    assert not hasattr(dit, "_compiled_spectrum_full")


def test_with_adaln_on_the_host_the_modulations_are_not_compiled(compiled):
    """As without Spectrum: ``adaln_on_host`` keeps ``block_modulations`` on the host."""
    dit = _tiny_h3(adaln_on_host=True)
    hs.install(dit)
    dit.compile(backend="some-backend", options={"model_name": "minimax_h3_transformer"})
    assert sorted(compiled) == [
        "minimax_h3_transformer_spectrum",
        "minimax_h3_transformer_spectrum_forecast",
        "minimax_h3_transformer_spectrum_skip",
    ]


def test_the_pipeline_leaves_the_choice_of_graphs_to_the_dit():
    calls = []
    dit = SimpleNamespace(compile=lambda *args, **kwargs: calls.append(kwargs))
    pipeline = SimpleNamespace(transformer=dit)
    h3_pipeline.NeuronMiniMaxH3Pipeline.compile_transformer(pipeline, backend="some-backend")
    (kwargs,) = calls
    assert kwargs["fullgraph"] is True and kwargs["dynamic"] is False
    assert kwargs["options"]["model_name"] == "minimax_h3_transformer"
    assert "-O2" in kwargs["options"]["compiler_args"]  # the DiT's own flags


# ----------------------------------------------------------------------------- example configs


def test_the_example_configs_with_spectrum_are_the_documented_ones():
    assert sorted(path.name for path in EXAMPLES.glob("*spectrum*.yaml")) == [
        "minimax_h3_stage_spectrum.yaml",
        "minimax_h3_stage_spectrum_smoke.yaml",
    ]


def test_the_example_configs_count_the_terminal_grid_point(spectrum_stage_config):
    """Its scheduler counts the terminal grid point: a request for N steps is N - 1 DiT calls."""
    params, steps = spectrum_stage_config(EXAMPLES / "minimax_h3_stage_spectrum.yaml")
    real = core.planned_real_steps(params, steps - 1)
    assert (steps, real) == (50, [*range(11), 15, 21, 28, 36, 45])  # SGLang's H3 recipe
    # The blend weight changes no schedule. 0.5 met the SSIM bar on GPUs where SGLang's 1.0 did
    # not, as the config's header comment says.
    assert params.w == 0.5
    params, steps = spectrum_stage_config(EXAMPLES / "minimax_h3_stage_spectrum_smoke.yaml")
    real = core.planned_real_steps(params, steps - 1)
    assert (steps, real) == (10, [0, 1, 3, 5, 8])  # as its header comment says
    assert params.w == 1.0


def test_the_three_way_case_of_h3_keeps_the_history_of_this_adapter():
    """``test_spectrum_three_way.py`` compares the forecast on a case with SGLang's H3 recipe."""
    with np.load(THREE_WAY) as data:
        source = json.loads(str(data["source"]))
    (case,) = [case for case in source["cases"] if case["name"] == "h3_recipe"]
    assert case["params"]["history_size"] == hs.HISTORY_SLOTS
    assert len(case["real_steps"]) == 16
