# SPDX-License-Identifier: Apache-2.0
"""CPU lifecycle tests; model loading and Neuron compilation are mocked."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from diffusers import FlowMatchEulerDiscreteScheduler, Flux2KleinPipeline
from vllm_omni.diffusion.models.diffusers_adapter.pipeline_diffusers_adapter import (
    DiffusersAdapterPipeline,
)

from vllm_omni_neuron.diffusion.models.diffusers_adapter import NeuronDiffusersAdapterPipeline


@pytest.fixture
def config():
    return SimpleNamespace(
        model="black-forest-labs/FLUX.2-klein-4B",
        model_class_name="Flux2KleinPipeline",
        dtype=torch.bfloat16,
        parallel_config=SimpleNamespace(
            world_size=1, tensor_parallel_size=1, cfg_parallel_size=1, sequence_parallel_size=1
        ),
        diffusion_offload_config=None,
        enable_cpu_offload=False,
        enable_layerwise_offload=False,
        vae_use_slicing=False,
        vae_use_tiling=False,
        cache_backend=None,
        enforce_eager=False,
        quantization_config=None,
        diffusers_load_kwargs={},
        diffusers_call_kwargs={},
        diffusers_pipeline_cls=Flux2KleinPipeline,
        model_config={},
        enable_diffusion_pipeline_profiler=False,
        diffusion_attention_config=SimpleNamespace(default=None),
        output_type=None,
    )


@pytest.fixture
def adapter(config):
    result = NeuronDiffusersAdapterPipeline(od_config=config, device=torch.device("cpu"))
    result._pipeline = MagicMock(spec=Flux2KleinPipeline)
    result._pipeline.transformer = MagicMock(dtype=torch.float32)
    result._pipeline.text_encoder = None
    result._pipeline.vae = SimpleNamespace(decode=MagicMock())
    result._pipeline.scheduler = FlowMatchEulerDiscreteScheduler()
    result._pipeline._execution_device = torch.device("cpu")
    return result


def test_to_moves_wrapped_pipeline(adapter):
    assert adapter.to(torch.device("cpu"), torch.bfloat16) is adapter
    adapter._pipeline.to.assert_called_once_with(device=torch.device("cpu"), dtype=torch.bfloat16)
    assert adapter.device == torch.device("cpu")


def test_to_flushes_neuron_copies(adapter, monkeypatch):
    synchronize = MagicMock()
    monkeypatch.setattr(torch, "neuron", SimpleNamespace(synchronize=synchronize), raising=False)
    adapter._pipeline._execution_device = SimpleNamespace(type="neuron")
    adapter.to("neuron:0")
    synchronize.assert_called_once_with()


def test_compile_wraps_transformer_and_decoder_and_returns_adapter(adapter, monkeypatch):
    original = adapter._pipeline.transformer
    compiled = MagicMock()
    compile_model = MagicMock(return_value=compiled)
    monkeypatch.setattr(torch, "compile", compile_model)
    assert adapter.compile(backend="neuron", options={"compiler_workdir": "/tmp/test"}) is adapter
    assert compile_model.call_count == 6
    compile_model.assert_any_call(
        original,
        backend="neuron",
        options={"compiler_workdir": "/tmp/test"},
        fullgraph=True,
        dynamic=False,
    )
    assert adapter._pipeline.transformer is compiled


def test_native_attention(adapter):
    adapter._set_attention_backend()
    adapter._pipeline.transformer.set_attention_backend.assert_called_once_with("native")


def test_explicit_unsupported_attention_is_not_silently_ignored(adapter):
    adapter.od_config.diffusion_attention_config.default = SimpleNamespace(backend="FLASH_ATTN")
    with pytest.raises(ValueError, match="TORCH_SDPA"):
        adapter._set_attention_backend()


@pytest.mark.parametrize(
    "field,value,match",
    [
        ("enable_cpu_offload", True, "CPU offload"),
        ("enable_layerwise_offload", True, "CPU offload"),
        ("vae_use_tiling", True, "VAE"),
        ("vae_use_slicing", True, "VAE"),
        ("dtype", torch.float32, "bfloat16"),
        ("diffusers_load_kwargs", {"device_map": "balanced"}, "placement"),
        ("diffusers_load_kwargs", {"quantization_config": {}}, "unquantized"),
        ("model_config", {"tensor_capture": {"modules": ["blocks.0"]}}, "tensor_capture"),
    ],
)
def test_rejects_unsupported_options(config, field, value, match):
    setattr(config, field, value)
    with pytest.raises(ValueError, match=match):
        NeuronDiffusersAdapterPipeline(od_config=config, device=torch.device("cpu"))


def test_rejects_multiple_workers(config):
    config.parallel_config.world_size = 2
    with pytest.raises(ValueError, match="world_size=1"):
        NeuronDiffusersAdapterPipeline(od_config=config, device=torch.device("cpu"))


def test_preserves_upstream_tp_rejection(config):
    config.parallel_config.tensor_parallel_size = 2
    with pytest.raises(NotImplementedError, match="Tensor parallel"):
        NeuronDiffusersAdapterPipeline(od_config=config, device=torch.device("cpu"))


def test_rejects_other_pipeline_families(adapter, monkeypatch):
    monkeypatch.setattr(
        DiffusersAdapterPipeline, "_load_pipeline_from_pretrained", lambda *args: object()
    )
    with pytest.raises(ValueError, match="Flux2KleinPipeline"):
        adapter._load_pipeline_from_pretrained("other-model", {})


def test_forward_preserves_cpu_generator_and_wraps_output(adapter):
    generator = torch.Generator("cpu").manual_seed(42)
    adapter._accept_call_kwargs = {"prompt", "generator", "height", "width", "num_inference_steps"}
    sampling = SimpleNamespace(
        generator=generator,
        generator_device="cpu",
        seed=42,
        output_type=None,
        num_outputs_per_prompt=1,
        enable_frame_interpolation=False,
        height=256,
        width=256,
        num_inference_steps=4,
    )
    adapter._pipeline.return_value = SimpleNamespace(images=["generated-image"])
    result = adapter.forward(
        SimpleNamespace(prompts=["a cat"], sampling_params=sampling, is_dummy_run=lambda: False)
    )
    kwargs = adapter._pipeline.call_args.kwargs
    assert kwargs["generator"] is generator
    assert kwargs["prompt"] == "a cat"
    assert kwargs["height"] == kwargs["width"] == 256
    assert result.output == ["generated-image"]


def test_runner_selects_adapter_without_native_loader(config, monkeypatch):
    from vllm_omni_neuron.diffusion.worker import diffusion_model_runner as runner_module

    runner = object.__new__(runner_module.NeuronDiffusionModelRunner)
    runner.od_config = config
    runner.device = torch.device("cpu")
    lifecycle = []

    def load_weights(adapter):
        lifecycle.append("load")
        adapter._pipeline = MagicMock(spec=Flux2KleinPipeline)
        adapter._pipeline._execution_device = torch.device("cpu")
        adapter._pipeline.to.side_effect = lambda **kwargs: lifecycle.append("move")

    monkeypatch.setattr(NeuronDiffusersAdapterPipeline, "load_weights", load_weights)
    native_loader = MagicMock(side_effect=AssertionError("native loader must not run"))
    monkeypatch.setattr(runner_module, "DiffusersPipelineLoader", native_loader)
    compile_adapter = MagicMock(side_effect=AssertionError("CPU mode must not compile for Neuron"))
    monkeypatch.setattr(NeuronDiffusersAdapterPipeline, "compile", compile_adapter)
    runner.load_model(load_format="diffusers")
    assert lifecycle == ["load", "move"]
    assert isinstance(runner.pipeline, NeuronDiffusersAdapterPipeline)
    assert runner.cache_backend is None


def _tiny_klein_pipeline():
    from diffusers import AutoencoderKLFlux2, Flux2Transformer2DModel

    torch.manual_seed(0)
    pipe = Flux2KleinPipeline(
        scheduler=FlowMatchEulerDiscreteScheduler(),
        text_encoder=None,
        tokenizer=None,
        transformer=Flux2Transformer2DModel(
            patch_size=1,
            in_channels=4,
            num_layers=1,
            num_single_layers=1,
            attention_head_dim=16,
            num_attention_heads=2,
            joint_attention_dim=16,
            timestep_guidance_channels=256,
            axes_dims_rope=[4, 4, 4, 4],
            guidance_embeds=False,
        ),
        vae=AutoencoderKLFlux2(
            sample_size=32,
            in_channels=3,
            out_channels=3,
            down_block_types=("DownEncoderBlock2D",),
            up_block_types=("UpDecoderBlock2D",),
            block_out_channels=(4,),
            layers_per_block=1,
            latent_channels=1,
            norm_num_groups=1,
            use_quant_conv=False,
            use_post_quant_conv=False,
        ),
        is_distilled=True,
    ).to(dtype=torch.bfloat16)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def _tiny_klein_adapter(config, monkeypatch):
    pipe = _tiny_klein_pipeline()
    adapter = NeuronDiffusersAdapterPipeline(od_config=config, device=torch.device("cpu"))
    monkeypatch.setattr(adapter, "_load_pipeline_from_pretrained", lambda *args: pipe)
    adapter.load_weights()
    adapter.to("cpu")
    return adapter, pipe


def test_step_count_does_not_recompile(config, monkeypatch):
    adapter, pipe = _tiny_klein_adapter(config, monkeypatch)
    graphs = []

    def counting_backend(gm, example_inputs):
        graphs.append(gm)
        return gm.forward

    embeddings = torch.randn(1, 4, 16, dtype=torch.bfloat16)

    def generate(size, steps):
        with torch.inference_mode():
            pipe(
                prompt_embeds=embeddings,
                height=size,
                width=size,
                num_inference_steps=steps,
                guidance_scale=1.0,
                generator=torch.Generator("cpu").manual_seed(42),
                output_type="pt",
            )

    torch._dynamo.reset()
    with torch._dynamo.config.patch(recompile_limit=64):
        adapter.compile(backend=counting_backend)
        generate(8, 2)
        graphs_per_shape = len(graphs)
        generate(8, 4)
        generate(8, 8)
        assert len(graphs) == graphs_per_shape
        generate(16, 4)
        assert len(graphs) == 2 * graphs_per_shape


@pytest.mark.parametrize("compile_transformer", [False, True])
def test_tiny_klein_cpu_matches_direct_diffusers(config, monkeypatch, compile_transformer):
    import inspect

    monkeypatch.setenv("VLLM_OMNI_NEURON_DIFFUSERS_RESOLUTIONS", "8x8")
    pipe = _tiny_klein_pipeline()
    adapter = NeuronDiffusersAdapterPipeline(od_config=config, device=torch.device("cpu"))
    monkeypatch.setattr(adapter, "_load_pipeline_from_pretrained", lambda *args: pipe)
    adapter.load_weights()
    adapter.to("cpu")
    assert adapter._accept_call_kwargs == set(inspect.signature(pipe.__call__).parameters)
    assert not pipe.transformer.training
    embeddings = torch.randn(1, 4, 16, dtype=torch.bfloat16)
    with torch.inference_mode():
        expected = pipe(
            prompt_embeds=embeddings,
            height=8,
            width=8,
            num_inference_steps=2,
            guidance_scale=1.0,
            generator=torch.Generator("cpu").manual_seed(42),
            output_type="pt",
        ).images
    sampling = SimpleNamespace(
        prompt_embeds=embeddings,
        height=8,
        width=8,
        num_inference_steps=2,
        guidance_scale=1.0,
        generator=None,
        generator_device="cpu",
        seed=42,
        output_type="pt",
        num_outputs_per_prompt=1,
        enable_frame_interpolation=False,
    )
    if compile_transformer:
        adapter.compile(backend="eager")
    actual = adapter.forward(
        SimpleNamespace(
            prompts=[{"prompt": None}], sampling_params=sampling, is_dummy_run=lambda: False
        )
    ).output
    assert actual.shape == (1, 3, 8, 8)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_startup_warmup_is_text_to_image(adapter, monkeypatch):
    monkeypatch.setattr(
        DiffusersAdapterPipeline,
        "_build_call_kwargs",
        lambda *args: {"prompt": "dummy", "image": object(), "height": 512, "width": 512},
    )
    kwargs = adapter._build_call_kwargs(SimpleNamespace(is_dummy_run=lambda: True))
    assert "image" not in kwargs
    assert kwargs["height"] == kwargs["width"] == 256
    assert kwargs["guidance_scale"] == 1.0


def test_startup_warmup_uses_first_declared_resolution(adapter, monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_NEURON_DIFFUSERS_RESOLUTIONS", "512x768,256x256")
    monkeypatch.setattr(DiffusersAdapterPipeline, "_build_call_kwargs", lambda *args: {})
    kwargs = adapter._build_call_kwargs(SimpleNamespace(is_dummy_run=lambda: True))
    assert (kwargs["height"], kwargs["width"]) == (512, 768)


def _request_kwargs(adapter, monkeypatch, **kwargs):
    monkeypatch.setattr(DiffusersAdapterPipeline, "_build_call_kwargs", lambda *args: dict(kwargs))
    return adapter._build_call_kwargs(SimpleNamespace(is_dummy_run=lambda: False))


@pytest.mark.parametrize("steps", [None, 2, 4, 50])
def test_declared_resolutions_accept_any_step_count(adapter, monkeypatch, steps):
    monkeypatch.setenv("VLLM_OMNI_NEURON_DIFFUSERS_RESOLUTIONS", "256x256,512x512")
    kwargs = _request_kwargs(adapter, monkeypatch, height=512, width=512, num_inference_steps=steps)
    assert (kwargs["height"], kwargs["width"], kwargs["num_inference_steps"]) == (512, 512, steps)


@pytest.mark.parametrize("height,width", [(1024, 1024), (256, 512)])
def test_undeclared_resolutions_are_rejected_before_compiling(adapter, monkeypatch, height, width):
    from vllm_omni.errors import OmniClientError

    with pytest.raises(OmniClientError, match="Supported HxW: 256x256") as error:
        _request_kwargs(adapter, monkeypatch, height=height, width=width)
    assert error.value.status_code == 400


def test_unset_resolution_defaults_to_first_declared_resolution(adapter, monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_NEURON_DIFFUSERS_RESOLUTIONS", "512x512,256x256")
    kwargs = _request_kwargs(adapter, monkeypatch, height=None)
    assert (kwargs["height"], kwargs["width"]) == (512, 512)


def test_resolution_parsing():
    from vllm_omni_neuron.envs import parse_resolutions

    assert parse_resolutions("256x256, 512X768,256x256") == [(256, 256), (512, 768)]
    with pytest.raises(ValueError, match="HxW"):
        parse_resolutions("256x256x4")


def test_warmup_runs_every_declared_resolution(adapter, monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_NEURON_DIFFUSERS_RESOLUTIONS", "256x256,512x512")
    adapter.warmup()
    resolutions = [
        (call.kwargs["height"], call.kwargs["width"]) for call in adapter._pipeline.call_args_list
    ]
    assert resolutions == [(256, 256), (512, 512)]


def test_compile_raises_recompile_limit_to_cover_declared_resolutions(adapter, monkeypatch):
    monkeypatch.setenv(
        "VLLM_OMNI_NEURON_DIFFUSERS_RESOLUTIONS", ",".join(f"{64 * i}x64" for i in range(1, 13))
    )
    with torch._dynamo.config.patch(recompile_limit=8):
        adapter.compile(backend="eager")
        assert torch._dynamo.config.recompile_limit == 12


def _set_schedule(scheduler, steps, seq_len):
    from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu

    sigmas = torch.linspace(1.0, 1 / steps, steps).numpy()
    scheduler.set_timesteps(sigmas=sigmas, mu=compute_empirical_mu(seq_len, steps))
    scheduler.set_begin_index(0)


def test_scheduler_step_compiles_once_per_shape_not_per_step(adapter):
    graphs = []

    def counting_backend(gm, example_inputs):
        graphs.append(gm)
        return gm.forward

    scheduler = adapter._pipeline.scheduler
    adapter.compile(backend=counting_backend)
    for seq_len, steps in [(16, 2), (16, 4), (16, 4), (64, 4), (16, 8)]:
        _set_schedule(scheduler, steps, seq_len)
        latents = torch.randn(1, seq_len, 8, dtype=torch.bfloat16)
        for t in scheduler.timesteps:
            latents = scheduler.step(torch.randn_like(latents), t, latents, return_dict=False)[0]
    # 2 latent shapes. Per-step specialization would give 2 + 4 + 4 + 8 = 18 graphs.
    assert len(graphs) == 2


def test_compiled_scheduler_step_matches_diffusers_bitwise(adapter):
    reference = FlowMatchEulerDiscreteScheduler()
    compiled = adapter._pipeline.scheduler
    adapter.compile(backend="eager")
    torch.manual_seed(0)
    expected = actual = torch.randn(1, 16, 8, dtype=torch.bfloat16)
    for scheduler in (reference, compiled):
        _set_schedule(scheduler, 4, 16)
    for t in reference.timesteps:
        noise = torch.randn_like(expected)
        expected = reference.step(noise, t, expected, return_dict=False)[0]
        actual = compiled.step(noise, t, actual).prev_sample
    assert compiled.step_index == reference.step_index == 4
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_compiled_scheduler_timesteps_are_in_pipeline_dtype(adapter):
    from diffusers.pipelines.flux2.pipeline_flux2_klein import retrieve_timesteps

    reference = FlowMatchEulerDiscreteScheduler()
    scheduler = adapter._pipeline.scheduler
    adapter.compile(backend="eager")
    sigmas = torch.linspace(1.0, 1 / 4, 4).numpy()
    for s in (reference, scheduler):
        # retrieve_timesteps checks set_timesteps' signature for ``sigmas``.
        retrieve_timesteps(s, 4, "cpu", sigmas=sigmas, mu=1.0)
    assert scheduler.timesteps.dtype == torch.bfloat16
    torch.testing.assert_close(
        scheduler.timesteps, reference.timesteps.to(torch.bfloat16), rtol=0, atol=0
    )
    latents = torch.zeros(2, 16, 8, dtype=torch.bfloat16)
    t = scheduler.timesteps[0]
    # Klein's broadcast is now a view: no dtype-changing copy for the lite eager kernels.
    timestep = t.expand(latents.shape[0]).to(latents.dtype)
    assert timestep.data_ptr() == t.data_ptr()
    assert torch.equal(timestep, reference.timesteps[0].expand(2).to(torch.bfloat16))


def test_compiled_scheduler_step_keeps_two_steps_in_flight(adapter, monkeypatch):
    waited = []
    monkeypatch.setattr(torch.Tensor, "cpu", lambda self: waited.append(self) or self)
    scheduler = adapter._pipeline.scheduler
    adapter.compile(backend="eager")
    _set_schedule(scheduler, 4, 16)
    latents = torch.randn(1, 16, 8, dtype=torch.bfloat16)
    outputs = []
    for t in scheduler.timesteps:
        latents = scheduler.step(torch.randn_like(latents), t, latents, return_dict=False)[0]
        outputs.append(latents)
    # Each step waits for the previous one; the last step's sample is consumed by the pipeline.
    assert [id(x) for x in waited] == [id(x) for x in outputs[:-1]]
    assert scheduler.step._in_flight is None


def test_compile_rejects_unsupported_scheduler(adapter):
    adapter._pipeline.scheduler = FlowMatchEulerDiscreteScheduler(stochastic_sampling=True)
    with pytest.raises(ValueError, match="Stochastic"):
        adapter.compile(backend="eager")


def test_lite_accelerator_synchronize_uses_neuron_synchronize(monkeypatch):
    from vllm_omni_neuron.lite_compat import ensure_accelerator_synchronize

    original = MagicMock()
    neuron_synchronize = MagicMock()
    monkeypatch.setattr(torch.accelerator, "synchronize", original)
    monkeypatch.setattr(
        torch, "neuron", SimpleNamespace(synchronize=neuron_synchronize), raising=False
    )
    accelerator = SimpleNamespace(type="neuron")
    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda: accelerator)
    ensure_accelerator_synchronize()
    ensure_accelerator_synchronize()  # idempotent
    torch.accelerator.synchronize()
    neuron_synchronize.assert_called_once_with(None)
    original.assert_not_called()
    accelerator.type = "cuda"
    torch.accelerator.synchronize()
    original.assert_called_once_with(None)


def test_user_image_editing_is_rejected(adapter, monkeypatch):
    monkeypatch.setattr(
        DiffusersAdapterPipeline, "_build_call_kwargs", lambda *args: {"image": object()}
    )
    with pytest.raises(ValueError, match="text-to-image"):
        adapter._build_call_kwargs(SimpleNamespace(is_dummy_run=lambda: False))


def test_compiled_latent_packing_materializes_contiguous_output(adapter):
    adapter._pipeline._pack_latents = Flux2KleinPipeline._pack_latents
    adapter.compile(backend="eager")
    latents = torch.randn(1, 4, 4, 4)
    expected = Flux2KleinPipeline._pack_latents(latents)
    actual = adapter._pipeline._pack_latents(latents)
    assert actual.is_contiguous()
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("batch_size", [1, 2])
def test_prompt_embeds_from_concatenated_layers_match_diffusers(batch_size):
    from vllm_omni_neuron.diffusion.models.diffusers_adapter import (
        _prompt_embeds_from_concatenated_layers,
    )

    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1, dtype=torch.bfloat16))
            self.hidden_states = tuple(
                torch.randn(batch_size, 4, 8, dtype=torch.bfloat16) for _ in range(4)
            )

        @property
        def dtype(self):
            return self.weight.dtype

        @property
        def device(self):
            return self.weight.device

        def forward(self, **kwargs):
            return SimpleNamespace(hidden_states=self.hidden_states)

    tokenizer = MagicMock(
        return_value={
            "input_ids": torch.ones(1, 4, dtype=torch.long),
            "attention_mask": torch.ones(1, 4, dtype=torch.long),
        }
    )
    kwargs = dict(
        text_encoder=Encoder(),
        tokenizer=tokenizer,
        prompt=["prompt"] * batch_size,
        max_sequence_length=4,
        hidden_states_layers=(3, 1, 2),
    )
    expected = Flux2KleinPipeline._get_qwen3_prompt_embeds(**kwargs)
    wrapped = _prompt_embeds_from_concatenated_layers(Flux2KleinPipeline._get_qwen3_prompt_embeds)
    actual = wrapped(**kwargs)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.is_contiguous()


def test_compiled_latent_unpacking_materializes_contiguous_output(adapter):
    adapter._pipeline._unpack_latents_with_ids = Flux2KleinPipeline._unpack_latents_with_ids
    adapter._pipeline._unpatchify_latents = Flux2KleinPipeline._unpatchify_latents
    adapter.compile(backend="eager")
    latents = torch.randn(1, 4 * 4, 8)
    ids = Flux2KleinPipeline._prepare_latent_ids(torch.zeros(1, 8, 4, 4))
    expected = Flux2KleinPipeline._unpack_latents_with_ids(latents, ids, 4, 4)
    actual = adapter._pipeline._unpack_latents_with_ids(latents, ids, 4, 4)
    assert actual.is_contiguous()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(
        adapter._pipeline._unpatchify_latents(actual),
        Flux2KleinPipeline._unpatchify_latents(expected),
        rtol=0,
        atol=0,
    )
