# SPDX-License-Identifier: Apache-2.0
"""CPU checks of FLUX.1 MagCache: schedule, residual capture, reuse step and pipeline loop.

The model runs the real transformer code with tiny random weights and the torch kernel fallbacks.
Modules of the Neuron stack that are not installed are stubbed while a test uses them.
"""

import contextlib
import dataclasses
import gc
import importlib.abc
import importlib.machinery
import importlib.util
import json
import math
import sys
import types
import weakref
from pathlib import Path
from unittest import mock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from diffusers.pipelines.flux.pipeline_flux import calculate_shift
from safetensors import safe_open

FLUX = "vllm_omni_neuron.diffusion.models.flux"
ROOT = Path(__file__).resolve().parents[2]
SIZE = 512  # height and width: 1024 image tokens, 1536 joint tokens
SCHEDULER = {  # FLUX.1-dev's scheduler_config.json
    "base_image_seq_len": 256,
    "base_shift": 0.5,
    "max_image_seq_len": 4096,
    "max_shift": 1.15,
    "shift": 3.0,
    "use_dynamic_shifting": True,
}
DTYPES = [(torch.float32, 1e-5), (torch.bfloat16, 2e-2)]


def timestep_shift(image_tokens):
    """The scheduler's ``mu``, as ``FluxPipeline`` computes it from the scheduler config."""
    keys = ("base_image_seq_len", "max_image_seq_len", "base_shift", "max_shift")
    return calculate_shift(image_tokens, *(SCHEDULER[key] for key in keys))


class _StubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Import any module below ``roots`` as a stub whose attributes are mocks."""

    def __init__(self, roots):
        self.roots = roots

    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in self.roots:
            return importlib.machinery.ModuleSpec(name, self, is_package=True)

    def create_module(self, spec):
        return mock.MagicMock(name=spec.name)

    def exec_module(self, module):
        pass


class _ShardLoader:
    """vLLM-Neuron's ``SafetensorsWeightLoader``: ``transform(slices, rank)`` makes the shard."""

    def __init__(self, transform):
        self.transform = transform

    def load(self, slices, rank):
        return self.transform(slices, rank)


def _sharding_loader(shard_dim, shard_size, num_shards, is_storage_transposed=False):
    def transform(slices, rank):
        full = slices[0][:].t() if is_storage_transposed else slices[0][:]
        assert full.shape[shard_dim] == shard_size * num_shards
        return full.narrow(shard_dim, rank * shard_size, shard_size).contiguous()

    return _ShardLoader(transform)


def _fused_qkv_loader(q_size, kv_size, shard_dim, num_shards, is_storage_transposed):
    parts = [
        _sharding_loader(shard_dim, size, num_shards, is_storage_transposed)
        for size in (q_size, kv_size, kv_size)
    ]
    return _ShardLoader(
        lambda slices, rank: torch.cat(
            [part.load([one], rank) for part, one in zip(parts, slices, strict=True)], shard_dim
        )
    )


class _Checkpoint:
    """vLLM-Neuron's ``SafetensorsCheckpoint`` for a directory with one safetensors file."""

    def __init__(self, path):
        (self.file,) = Path(path).glob("*.safetensors")

    def load_sharded_pipelined(self, rank, tp_size, model, mappings, device):
        state = {}
        with safe_open(self.file, "pt") as checkpoint:
            for name, param in model.named_parameters():
                keys = mappings.get(name, name)
                keys = [keys] if isinstance(keys, str) else keys
                slices = [checkpoint.get_slice(key) for key in keys]
                state[name] = _get_loader(param).load(slices, rank)
                assert state[name].shape == param.shape, name
        return types.SimpleNamespace(state_dict=state)


def _get_loader(param):
    return getattr(param, "_loader", None) or _ShardLoader(lambda slices, rank: slices[0][:])


def _stub_weight_loading():
    """Working stand-ins for the vLLM-Neuron loaders, so ``load_weights`` really shards."""
    sys.modules["vllm_neuron.utils.weight_loader"] = types.SimpleNamespace(
        SafetensorsWeightLoader=_ShardLoader,
        sharding_weight_loader=_sharding_loader,
        fused_qkv_weight_loader=_fused_qkv_loader,
        get_weight_loader=_get_loader,
        set_weight_loader=lambda param, loader: setattr(param, "_loader", loader),
    )
    sys.modules["vllm_neuron.utils.checkpoints"] = types.SimpleNamespace(
        SafetensorsCheckpoint=_Checkpoint
    )


def _ids(height, width, device, dtype):
    """vLLM-Omni's ``FluxPipelineMixin._prepare_latent_image_ids``: ``[h * w, 3]`` (0, row, col)."""
    rows, cols = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    return torch.stack([torch.zeros_like(rows), rows, cols], dim=-1).reshape(-1, 3).to(dtype)


class _Coord:
    """The parts of vLLM's group coordinator that the transformer uses."""

    def __init__(self, group=None, world_size=1, rank_in_group=0):
        self.device_group, self.world_size, self.rank_in_group = group, world_size, rank_in_group

    def all_gather(self, x, dim):
        parts = [torch.empty_like(x) for _ in range(self.world_size)]
        dist.all_gather(parts, x.contiguous(), group=self.device_group)
        return torch.cat(parts, dim=dim)


@contextlib.contextmanager
def _private_modules(roots):
    """Drop the modules below ``roots`` on entry and exit, then restore the ones loaded before."""

    def pop():
        names = [name for name in sys.modules if name.split(".")[0] in roots]
        return {name: sys.modules.pop(name) for name in names}

    saved = pop()
    try:
        yield
    finally:
        pop()
        sys.modules.update(saved)


@contextlib.contextmanager
def flux_module(tp=None, cp=None):
    """Import ``flux_transformer`` for CPU with the given TP and CP groups; undone on exit."""
    tp, cp = tp or _Coord(), cp or _Coord()
    roots = {"vllm", "vllm_neuron", "vllm_omni", "nki", "nkilib", "libtorch_neuronx_lite"}
    finder = _StubFinder({name for name in roots if importlib.util.find_spec(name) is None})
    with (
        _private_modules(finder.roots | {"vllm_omni_neuron"}),
        mock.patch.object(sys, "meta_path", [finder, *sys.meta_path]),
    ):
        if "vllm_neuron" in finder.roots:
            _stub_weight_loading()
        # Skip the package __init__ files that register the plugin and import the pipeline.
        for name in ("vllm_omni_neuron", FLUX):
            package = types.ModuleType(name)
            package.__path__ = [str(ROOT / name.replace(".", "/"))]
            sys.modules[name] = package
        for name in ("gather_attention", "ring_attention"):
            sys.modules[f"vllm_omni_neuron.kernels.flux.{name}"] = mock.MagicMock()
        ft = importlib.import_module(f"{FLUX}.flux_transformer")
        device = importlib.import_module("vllm_omni_neuron.diffusion.device")
        feed_forward = importlib.import_module("vllm_omni_neuron.diffusion.layers.feed_forward")
        kernel_choice = importlib.import_module("vllm_omni_neuron.kernels.kernel_choice")
        no_kernels = types.SimpleNamespace(VLLM_NEURON_DISABLE_NKI_KERNELS=True)
        size = {"get_tensor_model_parallel_world_size": lambda: tp.world_size}
        group = {"get_tp_group": lambda: tp}
        ids = types.SimpleNamespace(_prepare_latent_image_ids=_ids)
        with (
            mock.patch.object(device, "_can_run_kernel_impl", lambda: lambda tensor: False),
            mock.patch.object(kernel_choice, "vllm_neuron_envs", no_kernels),
            mock.patch.multiple(feed_forward, **size, **group),
            mock.patch.multiple(
                ft,
                **size,
                **group,
                get_tensor_model_parallel_rank=lambda: tp.rank_in_group,
                get_cp_group=lambda: cp,
                get_cp_replica_groups=lambda *args: None,
                register_replica_groups=lambda **kwargs: None,
                FluxPipelineMixin=ids,
                _NF_QKV_MAX_WIDTH=0,  # NF.qkv_proj has no torch fallback
            ),
        ):
            yield ft


class _Case:
    """A tiny model with 2 double and 4 single blocks, one request and its three steps."""

    def __init__(self, ft, dtype=torch.float32):
        torch.manual_seed(0)
        self.model = ft.NeuronFluxTransformer2DModel(
            num_layers=2,
            num_single_layers=4,
            attention_head_dim=16,
            num_attention_heads=4,
            joint_attention_dim=32,
            pooled_projection_dim=24,
            axes_dims_rope=(4, 6, 6),
            blocks_per_graph=(2, 2),
        )
        for param in self.model.parameters():
            torch.nn.init.normal_(param, std=0.1)
        self.model.to(dtype).requires_grad_(False)
        self.layout = self.model.sequence_layout(SIZE, SIZE)
        assert self.model.folds(self.layout)
        self.latents = torch.randn(1, self.layout.image_tokens, 64, dtype=dtype)
        self.other_latents = torch.randn_like(self.latents)
        self.dt = [torch.tensor([value]) for value in (-0.1, -0.2, -0.3)]
        t_proj = self.model.time_projection(torch.tensor([1000.0, 600.0, 200.0]))
        g_proj = self.model.time_projection(torch.tensor([3500.0]))
        pooled = torch.randn(1, 24, dtype=dtype)
        text = torch.randn(1, 512, 32, dtype=dtype)
        self.cond = self.model.condition(text, pooled, t_proj, g_proj, self.layout)
        embed = self.model.time_text_embed
        self.temb = embed.timestep_embedder(t_proj) + embed.guidance_embedder(g_proj)
        self.temb = self.temb + embed.text_embedder(pooled)

    def capture(self, step=0, cond=None):
        """A full step through the capture tail: ``(latents, residual, last hidden states)``."""
        model, layout, cond = self.model, self.layout, cond or self.cond
        blocks, index = model.single_transformer_blocks, cond.steps[step]
        rope = (layout.joint_cos, layout.joint_sin)
        h = model._head_graph(
            model,
            model.transformer_blocks,
            self.latents,
            layout.img_index_tp,
            cond.context,
            cond.double,
            index,
            layout.cos,
            layout.sin,
            layout.txt_rows_tp,
        )
        h = model._single_graph(blocks[:2], h, cond.single[:2], index, *rope)
        latents, residual = model._tail_capture_graph(
            model,
            blocks[2:],
            h,
            cond.single[2:],
            cond.final,
            index,
            *rope,
            layout.joint_image_rows,
            self.latents,
            self.dt[step],
            layout.img_index_tp,
        )
        return latents, residual, model._single_chain(blocks[2:], h, cond.single[2:], index, *rope)

    def reuse(self, latents, residual, step):
        return self.model._mag_reuse_graph(
            self.model,
            latents,
            residual,
            self.layout.img_index_tp,
            self.cond.final,
            self.cond.steps[step],
            self.dt[step],
        )

    def expected_reuse(self, latents, full_residual, step):
        """The reuse step on all image rows at once, with the diffusers output norm."""
        h = self.model.x_embedder(latents) + full_residual
        out = self.model.proj_out(self.model.norm_out(h, self.temb[step : step + 1]))
        return latents + self.dt[step] * out


@pytest.fixture(params=DTYPES, ids=["fp32", "bf16"])
def case(request):
    dtype, tolerance = request.param
    with flux_module() as ft:
        built = _Case(ft, dtype)
        built.tolerance = tolerance
        yield built


def _close(actual, expected, tolerance):
    torch.testing.assert_close(
        actual.float(), expected.float(), rtol=tolerance, atol=tolerance, check_dtype=False
    )


def test_capture_matches_the_plain_full_step(case):
    latents, residual, h = case.capture()
    assert torch.equal(latents, case.model(case.latents, case.cond, 0, case.layout, case.dt[0]))
    assert residual.shape == (1, 1024, 64) and residual.dtype == case.latents.dtype
    assert torch.equal(residual, h[:, 512:] - case.model.x_embedder(case.latents))
    assert residual.abs().mean() > 0.01


def test_same_step_reuse_reconstructs_the_full_step(case):
    latents, residual, _ = case.capture()
    _close(case.reuse(case.latents, residual, 0), latents, case.tolerance)


def test_reuse_with_new_latents_and_timestep(case):
    _, residual, _ = case.capture()
    # A reuse step must not reach a block.
    for block in (*case.model.transformer_blocks, *case.model.single_transformer_blocks):
        for param in block.parameters():
            param.fill_(float("nan"))
    outputs = {}
    for step in (1, 2):
        for name in ("latents", "other_latents"):
            latents = getattr(case, name)
            outputs[step, name] = out = case.reuse(latents, residual, step)
            _close(out, case.expected_reuse(latents, residual, step), case.tolerance)
    # The step row and the latents both change the prediction, not only the Euler update.
    predictions = {
        key: (out - getattr(case, key[1])).float() / case.dt[key[0]] for key, out in outputs.items()
    }
    base = predictions[1, "latents"]
    assert (predictions[2, "latents"] - base).abs().max() > 0.01
    assert (predictions[1, "other_latents"] - base).abs().max() > 0.01


def test_default_forward_does_not_use_the_magcache_units(case):
    case.model._tail_capture_graph = case.model._mag_reuse_graph = mock.Mock(
        side_effect=AssertionError
    )
    for step in range(3):
        case.model(case.latents, case.cond, step, case.layout, case.dt[step])


def _compile_worker(rank):
    names = []

    def backend(graph, inputs, options):
        names.append(options["model_name"])
        return graph

    with flux_module() as ft:
        case = _Case(ft)
        eager = case.capture()[1]
        case.model.compile(backend=backend)
        for step in range(3):
            _, residual, _ = case.capture(step)
            if step == 0:
                _close(residual, eager, 1e-5)
            case.reuse(case.other_latents, residual, step)
    assert sorted(names) == ["flux_head", "flux_mag_reuse", "flux_single_x2", "flux_tail_capture"]


def test_units_compile_once_across_steps():
    # In its own process: Dynamo caches the modules it imports, and flux_module reloads them.
    mp.spawn(_compile_worker)


@contextlib.contextmanager
def process_group(init_file, rank=0, tp_size=1, cp_size=1):
    """Join a gloo world of TP x CP ranks, left on exit; yields this rank's TP and CP groups."""
    world = tp_size * cp_size
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
    try:
        tp_groups = [dist.new_group(range(b, b + tp_size)) for b in range(0, world, tp_size)]
        cp_groups = [dist.new_group(range(r, world, tp_size)) for r in range(tp_size)]
        cp_rank, tp_rank = divmod(rank, tp_size)
        tp = _Coord(tp_groups[cp_rank], tp_size, tp_rank)
        yield tp, _Coord(cp_groups[tp_rank], cp_size, cp_rank)
    finally:
        dist.destroy_process_group()


def _parallel_worker(rank, tp_size, cp_size, init_file):
    """Check the residual's rows and the gathered reuse output on one rank of TP x CP."""
    torch.set_num_threads(1)
    with process_group(init_file, rank, tp_size, cp_size) as (tp, cp), flux_module(tp, cp) as ft:
        case = _Case(ft)
        model, layout = case.model, case.layout
        latents, residual, h = case.capture()
        assert torch.equal(latents, model(case.latents, case.cond, 0, layout, case.dt[0]))
        assert residual.shape == (1, 1024 // (tp_size * cp_size), 64)

        # The rows _final reads, in natural order, give the same residual as the local slice.
        rows = tp.all_gather(h, dim=1).index_select(1, layout.joint_image_rows)
        local = rows - model.x_embedder(case.latents.index_select(1, layout.img_index))
        assert torch.equal(residual, local.chunk(tp_size, dim=1)[tp.rank_in_group])

        # With every gate zero the blocks are the identity, so any other row order is nonzero.
        idle = dataclasses.replace(
            case.cond,
            double=[tuple(torch.zeros_like(m) for m in mods) for mods in case.cond.double],
            single=[torch.zeros_like(mod) for mod in case.cond.single],
        )
        assert not case.capture(cond=idle)[1].any()

        # The orchestrated steps are the same two units.
        args = (case.cond, 0, layout, case.dt[0])
        stepped, kept = model.magcache_step(case.latents, *args, None)
        assert torch.equal(stepped, latents) and torch.equal(kept, residual)
        reused, same = model.magcache_step(case.latents, *args, residual)
        assert torch.equal(reused, case.reuse(case.latents, residual, 0)) and same is residual

        _close(case.reuse(case.latents, residual, 0), latents, 1e-5)
        full = cp.all_gather(tp.all_gather(residual, dim=1), dim=1)
        out = case.reuse(case.other_latents, residual, 2)
        _close(out, case.expected_reuse(case.other_latents, full, 2), 1e-5)


@pytest.mark.parametrize("tp_size, cp_size", [(2, 1), (1, 2), (2, 2)])
def test_parallel_token_order(tp_size, cp_size, tmp_path):
    args = (tp_size, cp_size, tmp_path / "init")
    mp.spawn(_parallel_worker, args=args, nprocs=tp_size * cp_size)


class _FluxPipelineStub(torch.nn.Module):
    """The parts of vLLM-Omni's ``FluxPipeline`` that the Neuron pipeline inherits."""

    @staticmethod
    def _pack_latents(latents, batch, channels, height, width):
        latents = latents.view(batch, channels, height // 2, 2, width // 2, 2)
        return latents.permute(0, 2, 4, 1, 3, 5).reshape(batch, -1, channels * 4)

    def prepare_timesteps(self, num_steps, sigmas, image_tokens):
        sigmas = torch.linspace(1, 1 / num_steps, num_steps, dtype=torch.float64).tolist()
        self.scheduler.set_timesteps(sigmas=sigmas, mu=timestep_shift(image_tokens))
        return self.scheduler.timesteps, num_steps


class _Pipelines:
    """Builds ``NeuronFluxPipeline`` with the tiny transformer and records what its steps do.

    ``__init__`` and ``forward`` are the real ones; the text encoders, tokenizers and VAE are not
    built, ``encode_prompt`` draws embeddings from the prompt and ``decode`` returns the latents.
    """

    def __init__(self, ft, pf):
        self.ft, self.pf = ft, pf
        self.updates = []  # (sample, dt, result) of every Euler update
        self.residuals = []  # weak references to every captured residual
        self.live_at_decode = []  # residuals alive when each image is decoded

    def build(self, magcache=None):
        """A pipeline; ``magcache`` are the options ``cache_backend: mag_cache`` would enable."""
        torch.manual_seed(0)
        pipe = self.pf.NeuronFluxPipeline(
            od_config=types.SimpleNamespace(
                enforce_eager=False,
                model="unused",
                dtype=torch.bfloat16,
                model_config={},
                parallel_config=types.SimpleNamespace(vae_patch_parallel_size=1),
            )
        )
        for param in pipe.transformer.parameters():
            torch.nn.init.normal_(param, std=0.1)
        pipe.transformer.to(torch.bfloat16).requires_grad_(False)
        if magcache is not None:
            pipe.enable_magcache(**magcache)
        pipe.encode_prompt = self._encode_prompt
        pipe.decode = self._decode
        self.calls = []
        for name in ("tail", "tail_capture", "mag_reuse", "final"):
            self._record(pipe.transformer, name)
        return pipe

    def _record(self, transformer, name):
        unit = getattr(transformer, f"_{name}_graph")

        def call(*args):
            self.calls.append(name)
            out = unit(*args)
            if name == "tail_capture":
                self.residuals.append(weakref.ref(out[1]))
            return out

        setattr(transformer, f"_{name}_graph", call)

    def _encode_prompt(self, prompt):
        generator = torch.Generator().manual_seed(len(prompt))
        text, pooled = (
            torch.randn(shape, generator=generator).to(torch.bfloat16)
            for shape in ((1, 512, 32), (1, 24))
        )
        return self.pf.FluxPromptEmbeds(text, pooled)

    def _decode(self, latents, height, width):
        gc.collect()
        self.live_at_decode.append(sum(ref() is not None for ref in self.residuals))
        return latents

    @staticmethod
    def generate(pipe, prompt="a fox", seeds=(1,), num_steps=28):
        """One request through ``forward``; the final latents ``[len(seeds), N, 64]``."""
        params = types.SimpleNamespace(
            true_cfg_scale=None,
            output_type="pil",
            height=SIZE,
            width=SIZE,
            num_inference_steps=num_steps,
            guidance_scale_provided=False,
            num_outputs_per_prompt=len(seeds),
        )
        request = types.SimpleNamespace(
            num_reqs=1,
            sampling_params_list=[params],
            prompts=[prompt],
            collate_request_generators=lambda n, default: [
                torch.Generator().manual_seed(seed) for seed in seeds
            ],
        )
        return pipe.forward(request)[0].output


@contextlib.contextmanager
def pipeline_module(tp=None, cp=None, blocks=(2, 4)):
    """:func:`flux_module` with the pipeline, its DiT with this many double and single blocks:
    yields a ``_Pipelines``."""
    config = {
        "num_layers": blocks[0],
        "num_single_layers": blocks[1],
        "attention_head_dim": 16,
        "num_attention_heads": 4,
        "joint_attention_dim": 32,
        "pooled_projection_dim": 24,
        "axes_dims_rope": (4, 6, 6),
        "blocks_per_graph": (2, 2),
        "guidance_embeds": True,
    }
    with flux_module(tp, cp) as ft:
        upstream = importlib.import_module("vllm_omni.diffusion.models.flux.pipeline_flux")
        if isinstance(upstream, mock.MagicMock):
            upstream.FluxPipeline = _FluxPipelineStub
        autoencoders = "vllm_omni_neuron.diffusion.distributed.autoencoders"
        sys.modules[f"{autoencoders}.autoencoder_kl_flux"] = mock.MagicMock()
        sys.modules[f"{FLUX}.text_encoders"] = mock.MagicMock()
        pf = importlib.import_module(f"{FLUX}.pipeline_flux")
        built = _Pipelines(ft, pf)
        euler = built.euler = ft.flow_match_euler_step

        def record_euler(sample, model_output, dt):
            result = euler(sample, model_output, dt)
            built.updates.append((sample, dt, result))
            return result

        scheduler = pf.FlowMatchEulerDiscreteScheduler(**SCHEDULER)
        with (
            mock.patch.object(ft, "flow_match_euler_step", record_euler),
            mock.patch.multiple(
                pf,
                dist=mock.Mock(get_rank=lambda: 0),
                get_local_device=lambda: torch.device("cpu"),
                get_world_group=mock.Mock(),
                build_flux_vae=lambda *args: (None, None),
                CLIPTokenizer=mock.Mock(),
                T5TokenizerFast=mock.Mock(),
                NeuronCLIPTextEncoder=mock.Mock(return_value=None),
                NeuronT5Encoder=mock.Mock(return_value=None),
                DiffusionOutput=types.SimpleNamespace,
            ),
            mock.patch.object(
                pf.FlowMatchEulerDiscreteScheduler, "from_pretrained", lambda *a, **k: scheduler
            ),
            mock.patch.object(
                pf.DiffusersFluxTransformer2DModel, "load_config", lambda *a, **k: dict(config)
            ),
        ):
            yield built


@pytest.fixture
def pipelines():
    with pipeline_module() as built:
        yield built


def test_default_schedule_runs_9_full_and_19_reuse_steps(pipelines, magcache):
    pipelines.generate(pipelines.build(magcache={}))
    assert pipelines.calls == [
        "mag_reuse" if decision.reuse else "tail_capture" for decision in magcache.build_schedule()
    ]
    assert pipelines.calls.count("tail_capture") == 9
    assert pipelines.calls.count("mag_reuse") == 19


@pytest.mark.parametrize("options", [None, {}], ids=["off", "on"])
def test_every_step_applies_its_euler_update(pipelines, options):
    pipe = pipelines.build(options)
    out = pipelines.generate(pipe)
    _, _, dt = pipe._schedule(SIZE, SIZE, 28, 3.5)
    updates = pipelines.updates
    assert len(updates) == 28
    assert all(used is expected for (_, used, _), expected in zip(updates, dt, strict=True))
    # Each update starts from the previous one's result, and the last result is the image.
    assert all(after[0] is before[2] for before, after in zip(updates, updates[1:]))
    assert torch.equal(updates[-1][2], out)
    assert all(not torch.equal(sample, result) for sample, _, result in updates)


@pytest.mark.parametrize("options, full, reused", [(None, 28, 0), ({}, 9, 19)], ids=["off", "on"])
def test_perf_metrics_count_the_executed_steps(
    pipelines, tmp_path, monkeypatch, options, full, reused
):
    plain = pipelines.generate(pipelines.build(options), seeds=(1, 2))
    monkeypatch.setenv("WORKLOAD_OUTPUT_RW", str(tmp_path))
    # Collecting metrics adds waits, not changes to the images.
    assert torch.equal(pipelines.generate(pipelines.build(options), seeds=(1, 2)), plain)
    metrics = json.loads((tmp_path / "metrics" / "pipeline_perf_metrics.json").read_text())
    assert (metrics["num_steps"], metrics["num_full_steps"]) == (28, full)
    assert metrics["num_reuse_steps"] == reused
    assert metrics["device_hbm_used_bytes"] is None  # no Neuron runtime here


def test_residuals_do_not_outlive_an_image(pipelines):
    pipe = pipelines.build(magcache={})
    first = pipelines.generate(pipe, "a fox", seeds=(1, 2))
    second = pipelines.generate(pipe, "a lighthouse", seeds=(3,))
    assert len(pipelines.residuals) == 27 and pipelines.live_at_decode == [0, 0, 0]
    # Every image starts with a full step.
    assert [pipelines.calls[start] for start in (0, 28, 56)] == ["tail_capture"] * 3
    # Each image equals the same image generated alone by a new pipeline.
    for prompt, seed, image in (
        ("a fox", 1, first[:1]),
        ("a fox", 2, first[1:]),
        ("a lighthouse", 3, second),
    ):
        alone = pipelines.generate(pipelines.build(magcache={}), prompt, seeds=(seed,))
        assert torch.equal(alone, image)


def _uncached(pipelines):
    """The baseline image: the plain ``forward`` loop, without the pipeline's step selection."""
    pipe = pipelines.build()
    embeds = pipe.encode_prompt("a fox")
    latents = pipe.prepare_latents(SIZE, SIZE, torch.Generator().manual_seed(1))
    cond = pipe.condition(embeds, SIZE, SIZE, 28, 3.5)
    layout = pipe.transformer.sequence_layout(SIZE, SIZE)
    for step, dt in enumerate(pipe._schedule(SIZE, SIZE, 28, 3.5)[2]):
        latents = pipe.transformer(latents, cond, step, layout, dt)
    return latents


@pytest.mark.parametrize("options", [None, {"max_skips": 0}], ids=["off", "max_skips=0"])
def test_without_reuse_the_baseline_runs(pipelines, options):
    baseline = _uncached(pipelines)
    image = pipelines.generate(pipelines.build(options))
    assert pipelines.calls == ["tail"] * 28
    assert torch.equal(image, baseline)


def test_all_full_magcache_steps_reproduce_the_baseline(pipelines):
    baseline = _uncached(pipelines)
    pipe = pipelines.build(magcache={"max_skips": 0})
    # max_skips=0 selects the plain path; run the capture steps it stands for as well.
    pipe._magcache_reuse = lambda layout, num_steps: [False] * num_steps
    assert torch.equal(pipelines.generate(pipe), baseline)
    assert pipelines.calls == ["tail_capture"] * 28


def test_magcache_changes_the_image(pipelines):
    assert not torch.equal(pipelines.generate(pipelines.build(magcache={})), _uncached(pipelines))


def test_unsupported_layout_runs_uncached(pipelines, caplog):
    with mock.patch.object(pipelines.ft, "_CHAIN_MAX_TOKENS", 0):
        baseline = pipelines.generate(pipelines.build(), num_steps=4)
        pipe = pipelines.build(magcache={})
        images = [pipelines.generate(pipe, num_steps=4) for _ in range(2)]
    assert pipelines.calls == ["final"] * 8
    assert all(torch.equal(image, baseline) for image in images)
    assert caplog.text.count("MagCache supports folded layouts only") == 1


@pytest.fixture(scope="module")
def magcache():
    path = ROOT / FLUX.replace(".", "/") / "magcache.py"
    spec = importlib.util.spec_from_file_location("flux_magcache", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _reference_skips(ratios, num_steps, threshold, max_skips, retention):
    """The skip rule of MagCache4FLUX/magcache_flux.py."""
    ratio, error, skips, plan = 1.0, 0.0, 0, []
    for step in range(num_steps):
        index = round(step * (27 / (num_steps - 1)))
        skip = False
        if step >= int(retention * num_steps + 0.5):
            ratio *= ratios[index]
            skips += 1
            error += abs(1 - ratio)
            skip = error <= threshold and skips <= max_skips and index != 11
            if not skip:
                ratio, error, skips = 1.0, 0.0, 0
        plan.append(skip)
    return plan


@pytest.mark.parametrize("threshold", [0.06, 0.24, 0.5])
@pytest.mark.parametrize("max_skips", [0, 1, 5])
def test_schedule_matches_the_reference(magcache, threshold, max_skips):
    for num_steps in range(5, 101):
        plan = magcache.build_schedule(num_steps, threshold=threshold, max_skips=max_skips)
        expected = _reference_skips(magcache.FLUX_RATIOS, num_steps, threshold, max_skips, 0.1)
        assert [decision.reuse for decision in plan] == expected


@pytest.mark.parametrize("num_steps", [1, 2, 4, 28, 50])
def test_schedule_reuses_only_the_last_computed_step(magcache, num_steps):
    plan = magcache.build_schedule(num_steps)
    assert len(plan) == num_steps and not plan[0].reuse
    anchor = 0
    for step, decision in enumerate(plan):
        anchor = anchor if decision.reuse else step
        assert decision.residual_from == anchor and math.isfinite(decision.candidate_error)


def test_short_runs_compute_the_first_step(magcache):
    """5 steps as the original; for fewer it fails, and computing the first one is our addition."""
    plans = {n: [step.reuse for step in magcache.build_schedule(n)] for n in range(1, 6)}
    assert plans == {n: [False] + [True] * (n - 1) for n in range(1, 6)}
    assert _reference_skips(magcache.FLUX_RATIOS, 5, 0.24, 5, 0.1) == plans[5]
