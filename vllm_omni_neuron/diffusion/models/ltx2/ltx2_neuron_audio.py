# SPDX-License-Identifier: Apache-2.0
"""Decode the LTX-2 audio latent on one Neuron rank, the audio rank: the audio VAE decoder,
the vocoder and the band-width extension (BWE). The audio rank is the last rank. It is rank 0
with one rank, and with ``VLLM_OMNI_NEURON_LTX2_AUDIO_OVERLAP=0`` or
``VLLM_OMNI_NEURON_LTX2_AUDIO_PARALLEL_COMPILE=0``.
On trn2 at 64 ranks, a helper rank runs some vocoder stages for the audio rank (``_ChainSplit``).

The math is the same as ltx_core ``decode_audio`` with the fp32 decoder.

The changes are only for the Neuron compile:

- The decode runs in stages, and each stage is its own compiled graph. The decoder in one graph
  fails in neuronx-cc (NCC_ITIN902), and each stage alone compiles. All ops run inside a stage, so
  no eager op touches a device tensor between the graphs.
- The vocoder has fp32 weights, so autocast to fp32 does nothing. ``NeuronAudioDecode.forward``
  restates the BWE forward without ``torch.autocast``. ``_bwe_mel`` skips the unused STFT phase.
- ``rewrite_vocoder_convs`` writes the transposed and the depthwise 1-D convolutions again.
- ``VLLM_OMNI_NEURON_LTX2_AUDIO_POLYPHASE`` selects the activation form (see ``polyphase_mode``).

The Neuron decode gives the same waveform as the host decode, except for fp32 rounding. The
audio latent is short (126 frames for 121 video frames at 24 fps), so one rank decodes it. On
the first request of a new latent shape, all ranks compile the stages in parallel (see
``install_neuron_audio_decode``). Then the first decode on the audio rank traces the stages and
loads their NEFFs, which takes some minutes. The pipeline calls the hooks for this compile and
for the overlap. To skip this compile, set ``model_config["audio_decoder"]`` to ``"host"``
(``--audio-decoder host`` in ``examples/ltx2/run.py``).
The NEFF cache key of a stage includes the line numbers of its code. Add new code at the end.
Keep all other lines at their numbers.

Example::

    install_neuron_audio_decode(pipe.audio_vae, "/ckpt/ltx-2.3-22b-dev.safetensors",
                                torch.device("neuron:0"), normalize)
"""

from __future__ import annotations

import contextlib
import copy
import gc
import logging
import time
import types
import weakref
from typing import Any, Callable, Iterable, Iterator

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

#: The compiler args of the audio stages. With the backend default
#: (``--model-type transformer``), a long stage takes longer to compile, and its NEFF is
#: larger.
#:
#: In a pipeline worker, the stages also get ``-O1``. The native compiler keeps the
#: ``NEURON_CC_FLAGS`` of the first compile in the process. This is the DiT compile, with
#: ``-O1`` from ``env_profiles``. The compiler puts these flags before the args of each
#: graph, and a later ``-O2`` does not cancel ``-O1``. See
#: ``NeuronAudioDecode.RB_STEP_CHANNELS``.
AUDIO_COMPILER_ARGS = ["--model-type=unet-inference", "--auto-cast=none"]


def _dw_conv1d(x: torch.Tensor, taps: list[float], stride: int = 1) -> torch.Tensor:
    """A depthwise conv1d with one fixed filter for all channels (no padding), as shifted
    slices.

    neuronx-cc does not compile the depthwise filters of the vocoder on long signals
    (NCC_INLA001: 2-512 channels by 80k-160k samples). This form is a few elementwise ops,
    with the same math. ``taps`` are Python floats, so the filter is a graph constant.

    Example::

        y = _dw_conv1d(x, [0.25, 0.5, 0.25])
    """
    k = len(taps)
    length = (x.shape[-1] - k) // stride + 1
    out = None
    for i, tap in enumerate(taps):
        term = x[..., i : i + (length - 1) * stride + 1 : stride] * tap
        out = term if out is None else out + term
    return out


def _zero_insert(x: torch.Tensor, stride: int) -> torch.Tensor:
    """Put ``stride - 1`` zeros between each two adjacent samples. A plain conv on this result,
    with padding and a flipped kernel, gives the transposed conv of ``x``.

    Example::

        _zero_insert(torch.tensor([[[1., 2.]]]), 2)  # [[[1, 0, 2]]]
    """
    if stride == 1:
        return x
    bsz, c, t = x.shape
    z = torch.zeros(bsz, c, t, stride - 1, dtype=x.dtype, device=x.device)
    return torch.cat([x.unsqueeze(-1), z], dim=-1).reshape(bsz, c, t * stride)[
        ..., : (t - 1) * stride + 1
    ]


def _pad_to_hop(x: torch.Tensor, hop: int) -> torch.Tensor:
    """Pad ``x`` on the right to a multiple of ``hop`` samples, as ``VocoderWithBWE`` does."""
    rem = x.shape[-1] % hop
    return F.pad(x, (0, hop - rem)) if rem != 0 else x


def rewrite_vocoder_convs(module: nn.Module) -> None:
    """Rewrite the transposed and the depthwise 1-D convolutions of the vocoder in place, for
    neuronx-cc.

    - ``ConvTranspose1d``: zero insertion, then a plain conv1d with the flipped, transposed
      kernel.
    - ``LowPassFilter1d`` (depthwise): ``_dw_conv1d``.
    - ``UpSample1d`` (depthwise transposed): zero insertion, then ``_dw_conv1d`` with the
      flipped kernel.

    The math is the same. Only the fp32 summation order changes. A plain ``Conv1d`` does
    not change.

    Example::

        rewrite_vocoder_convs(vocoder)
    """
    from ltx_core.model.audio_vae.vocoder import LowPassFilter1d, UpSample1d

    def convt_fwd(self, x):
        k = self.kernel_size[0]
        pad = self.dilation[0] * (k - 1) - self.padding[0]
        xz = F.pad(_zero_insert(x, self.stride[0]), (pad, pad + self.output_padding[0]))
        return F.conv1d(xz, self._conv_weight, self.bias, 1, 0, self.dilation[0], self.groups)

    def lowpass_fwd(self, x):
        if self.padding:
            x = F.pad(x, (self.pad_left, self.pad_right), mode=self.padding_mode)
        # Run the taps at stride 1, then keep each stride-th output. Strided taps directly after the
        # replicate pad give the same output, but compile to one indirect load and one transpose for
        # each sample. That NEFF is large and slow to compile.
        return _dw_conv1d(x, self._taps, 1)[..., :: self.stride]

    def upsample_fwd(self, x):
        x = F.pad(x, (self.pad, self.pad), mode="replicate")
        k = len(self._taps_flipped)
        xz = F.pad(_zero_insert(x, self.stride), (k - 1, k - 1))
        x = self.ratio * _dw_conv1d(xz, self._taps_flipped, 1)
        return x[..., self.pad_left : -self.pad_right]

    # Build the flipped and transposed weights here, on the host, before the move to the
    # device. A flip or a permute of a weight in the traced graph fails in the lowering.
    for m in module.modules():
        if isinstance(m, nn.ConvTranspose1d):
            g, (cin, cout_g, k) = m.groups, m.weight.shape
            wc = m.weight.detach().reshape(g, cin // g, cout_g, k).permute(0, 2, 1, 3)
            m.register_buffer(
                "_conv_weight",
                wc.reshape(g * cout_g, cin // g, k).flip(-1).contiguous(),
                persistent=False,
            )
            m.forward = types.MethodType(convt_fwd, m)
        elif isinstance(m, LowPassFilter1d):
            m._taps = [float(v) for v in m.filter.detach().float().reshape(-1)]
            m.forward = types.MethodType(lowpass_fwd, m)
        elif isinstance(m, UpSample1d):
            m._taps_flipped = [float(v) for v in m.filter.detach().float().reshape(-1).flip(0)]
            m.forward = types.MethodType(upsample_fwd, m)


class _AudioStage(nn.Module):
    """One compiled piece of the audio decode: ``fn(owner, *tensors)``. ``owner`` holds the
    weights."""

    def __init__(self, owner: nn.Module, fn: Callable) -> None:
        super().__init__()
        self.owner = owner
        self.fn = fn

    # Use fixed arguments, not *xs. With a varargs forward, the vocoder up-stages fail in
    # the lowering ([UNKNOWN_SCALAR] device_data, std::bad_alloc).
    def forward(self, x, y=None):
        return self.fn(self.owner, x) if y is None else self.fn(self.owner, x, y)


def nearest_2x(x: torch.Tensor) -> torch.Tensor:
    """Upsample ``x`` (``[B, C, H, W]``) to ``[B, C, 2H, 2W]`` with the nearest value.

    The values are the values of ``F.interpolate(x, scale_factor=2.0, mode="nearest")``. The
    function uses an explicit repeat, because neuronx-cc of the vLLM 0.32 image cannot compile
    that interpolate at some short inputs (NCC_EBIR033 at ``[1, 256, 35, 32]``, the audio of
    17 frames).

    Example::

        y = nearest_2x(torch.ones(1, 2, 3, 4))  # [1, 2, 6, 8]
    """
    b, c, h, w = x.shape
    return x[:, :, :, None, :, None].expand(b, c, h, 2, w, 2).reshape(b, c, 2 * h, 2 * w)


def audio_upsample(ups: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Run ``Upsample.forward`` of the ltx_core audio VAE, with ``nearest_2x``.

    The causal convolution follows the upsample. Then the first element on the causal axis
    goes, as in ltx_core. ``CausalityAxis.NONE`` and ``WIDTH_COMPATIBILITY`` keep the output.

    Example::

        x = audio_upsample(decoder.up[1].upsample, x)
    """
    x = nearest_2x(x)
    if ups.with_conv:
        x = ups.conv(x)
        # Compare the enum member by name, so that the function does not import ltx_core.
        axis = getattr(ups.causality_axis, "name", "")
        if axis == "HEIGHT":
            x = x[:, :, 1:, :]
        elif axis == "WIDTH":
            x = x[:, :, :, 1:]
    return x


class NeuronAudioDecode(nn.Module):
    """The audio VAE decoder, the vocoder and the BWE on Neuron: audio latent -> waveform
    ``[B, C, T]``.

    See the module docstring. Each stage compiles on its first call. ``vocoder`` is the
    ltx_core ``VocoderWithBWE`` of LTX-2.3. For ``polyphase``, see ``polyphase_mode``.

    Example::

        aud = NeuronAudioDecode(decoder, vocoder).eval().to("neuron:0")
        aud.compile_stages("neuron_native_lite", AUDIO_COMPILER_ARGS)
        wave = aud(latent.to("neuron:0"))
    """

    #: A resblock on a signal longer than this runs as two stages for each dilation step.
    RB_STEP_LEN = 50000
    #: A resblock with this many channels or more also runs as dilation steps. With ``-O1`` (see
    #: ``AUDIO_COMPILER_ARGS``), the whole resblock at 768 channels fails with NCC_EBIR026.
    RB_STEP_CHANNELS = 768
    #: Above this length, each of a1, c1, a2 and c2 is a separate stage. With fewer stages,
    #: the compile fails with NCC_ITEN406.
    RB_SPLIT_LEN = 160000
    #: The maximum number of NEFF executions that the decode keeps in the runtime queue. The
    #: queue holds 8 executions, and the decode has more than 100 stages. Without this limit,
    #: the runtime fails with "status=7 Execution Queue Full".
    MAX_PENDING = 4

    def __init__(
        self, decoder: nn.Module, vocoder: nn.Module, polyphase: str | None = None
    ) -> None:
        super().__init__()
        self.decoder, self.vocoder = decoder, vocoder
        rewrite_vocoder_convs(vocoder)
        _init_polyphase(self, polyphase)  # VLLM_OMNI_NEURON_LTX2_AUDIO_POLYPHASE, at the end
        self._stages: dict[str, nn.Module] = {}
        self._pending: list[torch.Tensor] = []
        self._backend: str | None = None
        self._compiler_args: list[str] | None = None

    def compile_stages(self, backend: str, compiler_args: list[str] | None = None) -> None:
        """Compile each stage with ``backend`` on its first call. ``compiler_args`` replace
        the default neuronx-cc args of the backend. In a pipeline worker, the compiler also
        puts the first ``NEURON_CC_FLAGS`` of the process before them (see
        ``AUDIO_COMPILER_ARGS``).

        Example::

            aud.compile_stages("neuron_native_lite", AUDIO_COMPILER_ARGS)
        """
        self._backend = backend
        self._compiler_args = compiler_args

    def _owner_paths(self) -> dict[str, nn.Module]:
        """The modules that own the stages, by attribute path."""
        owners = {"decoder": self.decoder, "vocoder": self.vocoder}
        for name in ("vocoder", "bwe_generator"):
            if hasattr(self.vocoder, name):
                owners[f"vocoder.{name}"] = getattr(self.vocoder, name)
        return owners

    def precompile(self, plan: list[tuple], rank: int, ranks: int) -> int:
        """Compile the stages ``i`` of ``plan`` with ``i % ranks == rank``, with zero inputs.

        ``plan`` is the output of ``stage_plan``. All ranks must use one NEFF cache. Then
        each rank compiles a part of the stages, and the decode on the audio rank finds all
        NEFFs in the cache. Returns the number of stages that this rank compiled.

        Example::

            aud.precompile(stage_plan(dec_copy, voc_copy, latent.shape), rank, ranks)
        """
        owners = self._owner_paths()
        mine = plan[rank::ranks]
        with torch.no_grad():
            for key, path, fn, specs in mine:
                xs = [
                    None if spec is None else torch.zeros(spec[0], dtype=spec[1]).to(self._device())
                    for spec in specs
                ]
                try:
                    self._run(key, owners[path], fn, *xs)
                except Exception:
                    logger.error(
                        "[NeuronLTX2] audio stage %s failed to compile, inputs %s",
                        key,
                        [None if spec is None else tuple(spec[0]) for spec in specs],
                    )
                    raise
            for out in self._pending:
                _ = out.flatten()[0].cpu()
        self._pending.clear()
        return len(mine)

    def _device(self) -> torch.device:
        return next(self.vocoder.parameters()).device

    def _run(self, key: str, owner: nn.Module, fn: Callable, *xs: torch.Tensor) -> torch.Tensor:
        # Each stage function is a closure (see _voc_ups), and Dynamo cannot save the guards of
        # a closure. Thus these graphs compile with the caching precompile off. torch.compile
        # makes the precompile package when it makes the wrapper, so make the wrapper with the
        # precompile off. Then the wrapper has no package to save.
        import torch._dynamo.config as dynamo_config

        st = self._stages.get(key)
        if st is None:
            st = _AudioStage(owner, fn)
            if self._backend:
                options: dict[str, Any] = {"model_name": f"ltx2_audio_{key}"}
                if self._compiler_args is not None:
                    options["compiler_args"] = self._compiler_args
                with dynamo_config.patch(caching_precompile=False):
                    st = torch.compile(st, backend=self._backend, fullgraph=True, options=options)
            self._stages[key] = st
        # All stages share the code of _AudioStage.forward, so dynamo keeps one cache entry for
        # each stage (about 200, or 450 in the polyphase mode "split"). Increase the limit here.
        with dynamo_config.patch(
            recompile_limit=1024,
            accumulated_recompile_limit=max(dynamo_config.accumulated_recompile_limit, 4096),
            caching_precompile=False,
        ):
            out = st(*xs)
        # NEFF execution is async. Touch one element of the oldest output to wait for it.
        self._pending.append(out)
        if len(self._pending) > self.MAX_PENDING:
            _ = self._pending.pop(0).flatten()[0].cpu()
        return out

    @staticmethod
    def _target_shape(d: nn.Module, shape: torch.Size) -> Any:
        """The target shape of ``AudioDecoder._denormalize_latents``, from the latent shape
        only (no device op)."""
        from ltx_core.model.audio_vae.audio_vae import LATENT_DOWNSAMPLE_FACTOR
        from ltx_core.model.audio_vae.causality_axis import CausalityAxis
        from ltx_core.types import AudioLatentShape

        frames = shape[2] * LATENT_DOWNSAMPLE_FACTOR
        if d.causality_axis != CausalityAxis.NONE:
            frames = max(frames - (LATENT_DOWNSAMPLE_FACTOR - 1), 1)
        return AudioLatentShape(
            batch=shape[0],
            channels=d.out_ch,
            frames=frames,
            mel_bins=d.mel_bins if d.mel_bins is not None else shape[3],
        )

    # ---- decoder stages ----
    @staticmethod
    def _dec_in(d, latent):
        x, _ = d._denormalize_latents(latent)
        return d.conv_in(x)

    @staticmethod
    def _dec_mid(d, x):
        from ltx_core.model.audio_vae.audio_vae import run_mid_block

        return run_mid_block(d.mid, x)

    @staticmethod
    def _dec_up(level):
        def f(d, x):
            stage = d.up[level]
            for bi, blk in enumerate(stage.block):
                x = blk(x, temb=None)
                if stage.attn:
                    x = stage.attn[bi](x)
            if level != 0 and hasattr(stage, "upsample"):
                x = audio_upsample(stage.upsample, x)
            return x

        return f

    @staticmethod
    def _dec_out(target_shape):
        def f(d, x):
            return d._adjust_output_shape(d._finalize_output(x), target_shape)

        return f

    # ---- vocoder stages ----
    @staticmethod
    def _voc_in(v, x):
        import einops

        x = x.transpose(2, 3)
        if x.dim() == 4:
            x = einops.rearrange(x, "b s c t -> b (s c) t")
        return v.conv_pre(x)

    @staticmethod
    def _voc_ups(i):
        def f(v, x):
            if not v.is_amp:
                x = F.leaky_relu(x, 0.1)
            return v.ups[i](x)

        return f

    @staticmethod
    def _voc_rb(j, last):
        # One resblock for each stage: the last up-stage in one graph fails in neuronx-cc
        # (NCC_ITIN902). Add, then divide by a Python int: torch.mean adds a 0-d CPU tensor
        # to the graph, and this fails in the lowering ([UNKNOWN_SCALAR] device_data).
        def f(v, x, acc=None):
            y = v.resblocks[j](x)
            if acc is not None:
                y = acc + y
            return y / v.num_kernels if last else y

        return f

    # On a long signal, one resblock (and one dilation step of it) also fails with
    # NCC_ITIN902. Then each dilation step x + c2(a2(c1(a1(x)))) is two stages, and
    # _voc_acc adds the output.
    @staticmethod
    def _voc_rb_a(j, k, part="both"):
        # part "act" or "conv" runs only a1 or only c1 (see RB_SPLIT_LEN).
        def f(v, x):
            rb = v.resblocks[j]
            if part != "conv":
                x = rb.acts1[k](x)
            return x if part == "act" else rb.convs1[k](x)

        return f

    @staticmethod
    def _voc_rb_b(j, k, part="both"):
        # part "act" runs only a2 (one input). part "conv" runs x + c2(h).
        def f(v, x, h=None):
            rb = v.resblocks[j]
            if part == "act":
                return rb.acts2[k](x)
            if part == "both":
                h = rb.acts2[k](h)
            return x + rb.convs2[k](h)

        return f

    @staticmethod
    def _voc_acc(last):
        def f(v, y, acc=None):
            if acc is not None:
                y = acc + y
            return y / v.num_kernels if last else y

        return f

    @staticmethod
    def _voc_out(v, x):
        x = v.act_post(x)
        x = v.conv_post(x)
        if v.apply_final_activation:
            x = torch.tanh(x) if v.use_tanh_at_final else torch.clamp(x, -1, 1)
        return x

    def _vocode(
        self, tag: str, v: nn.Module, x: torch.Tensor, chains: _ChainSplit | None = None
    ) -> torch.Tensor:
        """Run the vocoder ``v`` ("voc" or "bwe" in ``tag``) on ``x`` as stages. With
        ``chains``, helper ranks run some resblock chains (see ``_ChainSplit``)."""
        x = self._run(f"{tag}.in", v, self._voc_in, x)
        for i in range(v.num_upsamples):
            x = self._run(f"{tag}.up{i}", v, self._voc_ups(i), x)
            js = list(range(i * v.num_kernels, (i + 1) * v.num_kernels))
            acc = None
            # A full BWE resblock compiles, but gives wrong values or NaN (any length). Each
            # dilation step alone is correct, so the BWE resblocks always use the split form.
            if (
                x.shape[-1] <= self.RB_STEP_LEN
                and x.shape[1] < self.RB_STEP_CHANNELS
                and tag != "bwe"
            ):
                for j in js:
                    acc = self._run(f"{tag}.rb{j}", v, self._voc_rb(j, j == js[-1]), x, acc)
            elif chains is not None and chains.splits(x):
                # The chains of this level run on more ranks. The .acc stages keep their order.
                for j, y in zip(js, chains(self, tag, v, js, x)):
                    acc = self._run(f"{tag}.rb{j}.acc", v, self._voc_acc(j == js[-1]), y, acc)
            else:
                # Each chain runs on this rank, and then its .acc stage.
                for j in js:
                    y = self._chain(tag, v, j, x)
                    acc = self._run(f"{tag}.rb{j}.acc", v, self._voc_acc(j == js[-1]), y, acc)
            x = acc
        return self._run(f"{tag}.out", v, self._out_stage(v, x), x)

    # ---- BWE stages ----
    @staticmethod
    def _bwe_mel(voc, x):
        """Pad to a multiple of hop_length, then compute the causal log-mel (magnitude only)."""
        x = _pad_to_hop(x, voc.hop_length)
        batch, n_channels, _ = x.shape
        y = x.reshape(batch * n_channels, 1, -1)
        stft = voc.mel_stft.stft_fn
        y = F.pad(y, (max(0, stft.win_length - stft.hop_length), 0))
        spec = F.conv1d(y, stft.forward_basis, stride=stft.hop_length, padding=0)
        n_freqs = spec.shape[1] // 2
        real, imag = spec[:, :n_freqs], spec[:, n_freqs:]
        magnitude = torch.sqrt(real**2 + imag**2)
        mel = torch.matmul(voc.mel_stft.mel_basis.to(magnitude.dtype), magnitude)
        mel = torch.log(torch.clamp(mel, min=1e-5))
        return (
            mel.reshape(batch, n_channels, mel.shape[1], mel.shape[2]).transpose(2, 3).contiguous()
        )

    @staticmethod
    def _bwe_skip(voc, x):
        return voc.resampler(_pad_to_hop(x, voc.hop_length))

    @staticmethod
    def _bwe_sum(output_length):
        def f(voc, residual, skip):
            return torch.clamp(residual + skip, -1, 1)[..., :output_length].contiguous()

        return f

    def forward(self, latent: torch.Tensor, chains: _ChainSplit | None = None) -> torch.Tensor:
        """Decode ``latent`` to the waveform. With ``chains``, helper ranks run some resblock
        chains (see ``_ChainSplit``).

        Example::

            wave = aud(latent, chains=split)
        """
        voc = self.vocoder
        if not hasattr(voc, "bwe_generator"):
            raise ValueError(
                "The Neuron audio decode supports only the LTX-2.3 vocoder with BWE. "
                "Set model_config['audio_decoder'] to 'host' for this checkpoint."
            )
        d = self.decoder
        target_shape = self._target_shape(d, latent.shape)
        x = self._run("dec.in", d, self._dec_in, latent)
        x = self._run("dec.mid", d, self._dec_mid, x)
        for level in reversed(range(d.num_resolutions)):
            x = self._run(f"dec.up{level}", d, self._dec_up(level), x)
        mel_spec = self._run("dec.out", d, self._dec_out(target_shape), x)
        x = self._vocode("voc", voc.vocoder, mel_spec, chains)
        output_length = x.shape[-1] * voc.output_sampling_rate // voc.input_sampling_rate
        mel = self._run("bwe.mel", voc, self._bwe_mel, x)
        residual = self._vocode("bwe", voc.bwe_generator, mel, chains)
        skip = self._run("bwe.skip", voc, self._bwe_skip, x)
        out = self._run(
            f"bwe.sum{output_length}", voc, self._bwe_sum(output_length), residual, skip
        )
        self._pending.clear()
        return out

    # The methods below are host code. No compiled graph holds their source lines.
    def _chain(self, tag: str, v: nn.Module, j: int, x: torch.Tensor) -> torch.Tensor:
        """Resblock ``j`` of ``v`` on ``x`` as dilation-step stages, without its ``.acc``
        stage.

        Example::

            y = aud._chain("bwe", aud.vocoder.bwe_generator, 12, x)
        """
        y = x
        for k in range(len(v.resblocks[j].convs1)):
            if x.shape[-1] <= self.RB_SPLIT_LEN:
                h = self._run(f"{tag}.rb{j}.{k}a", v, self._voc_rb_a(j, k), y)
                y = self._run(f"{tag}.rb{j}.{k}b", v, self._voc_rb_b(j, k), y, h)
                continue
            h = self._run(f"{tag}.rb{j}.{k}a1", v, self._act_stage(v, j, k, 1, y), y)
            h = self._run(f"{tag}.rb{j}.{k}c1", v, self._voc_rb_a(j, k, "conv"), h)
            h = self._run(f"{tag}.rb{j}.{k}a2", v, self._act_stage(v, j, k, 2, h), h)
            y = self._run(f"{tag}.rb{j}.{k}c2", v, self._voc_rb_b(j, k, "conv"), y, h)
        return y

    def _act_stage(self, v: nn.Module, j: int, k: int, n: int, x: torch.Tensor) -> Callable:
        """The function of the act-only stage of activation ``k`` in ``acts{n}`` of resblock
        ``j``, for the input ``x``. If the polyphase mode is not "0", it is the polyphase form.

        Example::

            fn = aud._act_stage(voc, 12, 0, 1, x)
        """
        acts = getattr(v.resblocks[j], f"acts{n}", None)
        if self.polyphase != "0" and acts is not None and _polyphase_fits(acts[k], x):
            return _polyphase_act_stage(j, k, n)
        return self._voc_rb_a(j, k, "act") if n == 1 else self._voc_rb_b(j, k, "act")

    def _out_stage(self, v: nn.Module, x: torch.Tensor) -> Callable:
        """The function of the stage of ``act_post`` and ``conv_post``, for the input ``x``.
        The polyphase mode "split" uses the polyphase form of ``act_post``.

        Example::

            fn = aud._out_stage(voc, x)
        """
        if self.polyphase == "split" and _polyphase_fits(getattr(v, "act_post", None), x):
            return _polyphase_voc_out
        return self._voc_out


def _drop_compiled_stages() -> None:
    """Remove dynamo's compiled graphs of ``_AudioStage.forward`` from this process.

    This frees host objects only. A loaded NEFF stays loaded, so compile the stages of a
    rank that does not decode under ``_persist_only``. The NEFF cache on disk keeps them.
    """
    torch._dynamo.reset_code(_AudioStage.forward.__code__)


@contextlib.contextmanager
def _persist_only() -> Iterator[None]:
    """Compile the graphs of this scope and write their NEFFs to the cache, but load none.

    The native backend returns placeholder outputs in this scope and builds no executor.
    Without ``native_precompile`` (an older Lite build), the NEFFs load as usual.

    Example::

        with _persist_only():
            aud.precompile(plan, rank, ranks)
    """
    try:
        from libtorch_neuronx_lite.compile.native_backend import native_precompile
    except ImportError:
        yield
        return
    with native_precompile():
        yield


class _PlanRecorder(NeuronAudioDecode):
    """Run each stage in eager mode, and record it. Use on the meta device only."""

    def __init__(
        self, decoder: nn.Module, vocoder: nn.Module, polyphase: str | None = None
    ) -> None:
        super().__init__(decoder, vocoder, polyphase)
        self.plan: list[tuple] = []
        self._keys: set[str] = set()

    def _run(
        self, key: str, owner: nn.Module, fn: Callable, *xs: torch.Tensor | None
    ) -> torch.Tensor:
        if key not in self._keys:
            path = next(p for p, m in self._owner_paths().items() if m is owner)
            specs = [None if x is None else (x.shape, x.dtype) for x in xs]
            self.plan.append((key, path, fn, specs))
            self._keys.add(key)
        return fn(owner, *xs)


def stage_plan(
    decoder: nn.Module,
    vocoder: nn.Module,
    latent_shape: torch.Size,
    polyphase: str | None = None,
) -> list[tuple]:
    """The stages of the decode of one latent shape, in call order.

    Each stage is ``(key, owner path, stage function, input specs)``. An input spec is
    ``(shape, dtype)``, or None for an unused input. The stages run on the meta device, so
    the plan uses no memory for the activations. ``decoder`` and ``vocoder`` must be host
    modules that ``rewrite_vocoder_convs`` did not change. This function moves them to the meta
    device. ``polyphase`` is the polyphase mode (default: ``polyphase_mode``).

    Example::

        plan = stage_plan(copy.deepcopy(dec), copy.deepcopy(voc), (1, 8, 126, 16))
    """
    rec = _PlanRecorder(decoder, vocoder, polyphase).eval().to("meta")
    with torch.no_grad():
        rec(torch.zeros(latent_shape, device="meta"))
    return rec.plan


#: The helper ranks of the chain split on trn2 at 64 ranks (see ``audio_split_ranks``).
DEFAULT_SPLIT_RANKS = (62,)
#: The gloo tag of the chain exchange between the audio rank and its helper ranks. The video
#: tiles and the audio hand-off to rank 0 use other tags.
SPLIT_TAG = 13
#: The length of the int64 header of a chain request. The header holds the operation, the
#: index of the vocoder in ``_VOCODER_TAGS`` and the resblock index. Then it holds the number
#: of dimensions and the shape of the level input.
_SPLIT_HEADER_LEN = 8
_SPLIT_STOP, _SPLIT_CHAIN = 0, 1
#: The status before a chain output in the reply of a helper rank.
_CHAIN_FAILED, _CHAIN_OK = 0, 1
_VOCODER_TAGS = ("voc", "bwe")
#: The default of ``VLLM_OMNI_NEURON_LTX2_AUDIO_SPLIT_MIN_LEN`` (see ``_ChainSplit``).
DEFAULT_SPLIT_MIN_LEN = 20000


def overlap_audio_rank(world: int) -> int:
    """The audio rank at ``world`` ranks: the last rank with the audio overlap, else rank 0.

    The overlap needs the parallel compile. Without it, the last rank compiles all stages
    alone on a cold cache, and rank 0 waits for the waveform in a receive.

    Example::

        overlap_audio_rank(64)  # 63 by default
    """
    from vllm_omni_neuron import envs

    if (
        world <= 1
        or not envs.VLLM_OMNI_NEURON_LTX2_AUDIO_OVERLAP
        or not envs.VLLM_OMNI_NEURON_LTX2_AUDIO_PARALLEL_COMPILE
    ):
        return 0
    return world - 1


def parse_split_ranks(value: str) -> list[int]:
    """The ranks of a ``VLLM_OMNI_NEURON_LTX2_AUDIO_SPLIT_RANKS`` value, in order. "" and "0"
    give no rank.

    Example::

        parse_split_ranks("62,47")  # [62, 47]
    """
    text = value.strip()
    if text in ("", "0"):
        return []
    try:
        ranks = [int(part) for part in text.split(",")]
    except ValueError:
        ranks = []
    if not ranks or len(set(ranks)) != len(ranks) or min(ranks) <= 0:
        raise ValueError(
            f"VLLM_OMNI_NEURON_LTX2_AUDIO_SPLIT_RANKS={value!r} is not valid. Give different "
            'ranks above 0, for example "62", or give "0" for no split.'
        )
    return ranks


def audio_split_ranks(world: int) -> list[int]:
    """The helper ranks that run resblock chains for the audio rank, at ``world`` ranks.

    ``VLLM_OMNI_NEURON_LTX2_AUDIO_SPLIT_RANKS`` sets the ranks, for example "62". "" or "0"
    turns the split off. Unset: ``DEFAULT_SPLIT_RANKS`` on trn2 at 64 ranks, else no rank. The
    split needs the audio overlap (see ``overlap_audio_rank``). Without the overlap, this
    function gives no rank.

    Select ranks with no video tile. The video decode leaves the helper ranks out of the tiles
    if the tile size and the number of tile rounds stay the same. A helper rank that has a
    tile in a request runs no chain in that request (see ``_ChainSplit.begin``).

    The trn2 default is rank 62. The video decode skips rank 0 and the ranks 32-47
    (``default_skip_ranks``), and the last rank decodes the audio. At 1920x1088, the 45 tiles
    use the ranks 1-31 and 48-61, so rank 62 has no tile. Rank 62 has the same DiT state as
    the audio rank 63, which loads the NEFFs of all audio stages. A helper rank loads the NEFFs
    of its chain stages (36 at 1920x1088), and these NEFFs stay loaded. The ranks 32-47 have no
    tile, but the video decoder does not fit next to their DiT. The precompile loads no NEFF on
    these ranks, and no run has measured their device memory with the chain NEFFs. Thus a rank
    in 32-47 (for example "62,47") is an opt-in value. A chain on rank 0 delays the video,
    because rank 0 receives and blends the tiles.

    Example::

        audio_split_ranks(64)  # [62] on trn2
    """
    from vllm_omni_neuron import envs

    audio = overlap_audio_rank(world)
    if audio == 0:
        return []
    value = envs.VLLM_OMNI_NEURON_LTX2_AUDIO_SPLIT_RANKS
    if value is None:
        if world != 64:
            return []
        from vllm_omni_neuron.diffusion.models.ltx2.ltx2_transformer import on_trn2

        return list(DEFAULT_SPLIT_RANKS) if on_trn2() else []
    ranks = parse_split_ranks(value)
    bad = [r for r in ranks if r >= world or r == audio]
    if bad:
        raise ValueError(
            f"VLLM_OMNI_NEURON_LTX2_AUDIO_SPLIT_RANKS={value!r} has the ranks {bad}. Give "
            f"helper ranks below {world} that are not the audio rank {audio}."
        )
    return ranks


def split_min_len() -> int:
    """The minimum number of samples of a vocoder level with chains on helper ranks, from
    ``VLLM_OMNI_NEURON_LTX2_AUDIO_SPLIT_MIN_LEN``. Unset: ``DEFAULT_SPLIT_MIN_LEN``.

    Example::

        split_min_len()  # 20000 by default
    """
    from vllm_omni_neuron import envs

    value = envs.VLLM_OMNI_NEURON_LTX2_AUDIO_SPLIT_MIN_LEN
    if value is None or not value.strip():
        return DEFAULT_SPLIT_MIN_LEN
    try:
        length = int(value)
    except ValueError:
        length = 0
    if length <= 0:
        raise ValueError(
            f"VLLM_OMNI_NEURON_LTX2_AUDIO_SPLIT_MIN_LEN={value!r} is not valid. Give a number "
            f"of samples above 0, for example {DEFAULT_SPLIT_MIN_LEN}."
        )
    return length


def _tag_vocoder(vocoder: nn.Module, tag: str) -> nn.Module:
    """The vocoder of ``tag`` ("voc" or "bwe") in the ``VocoderWithBWE`` ``vocoder``.

    A chain request comes only from ``NeuronAudioDecode.forward``, which needs the BWE.
    """
    return vocoder.vocoder if tag == "voc" else vocoder.bwe_generator


def _split_header(op: int, tag: str = "voc", j: int = 0, shape: tuple = ()) -> torch.Tensor:
    """The int64 header of a chain request (see ``_SPLIT_HEADER_LEN``)."""
    head = [op, _VOCODER_TAGS.index(tag), j, len(shape), *shape]
    if len(head) > _SPLIT_HEADER_LEN:
        raise ValueError(f"A chain input has too many dimensions: {tuple(shape)}.")
    return torch.tensor(head + [0] * (_SPLIT_HEADER_LEN - len(head)), dtype=torch.int64)


class _ChainSplit:
    """Run some resblock chains of the long vocoder levels on helper ranks.

    The vocoder can run a resblock as dilation-step stages. Then the ``num_kernels`` chains of
    one level start from the same input, and only their ``.acc`` stages combine them. The
    audio rank sends the level input to each helper rank on the host group. Each helper rank
    runs one chain with the same stage graphs, and sends the chain output back. The helpers
    get the last chains, which have the largest kernels. The audio rank runs the other
    chains, then all ``.acc`` stages in the original order. On the CPU, the waveform is the
    same as on one rank, bit for bit.

    A level shorter than ``min_len`` samples stays on the audio rank. On another
    rank, the chains of the 256-channel BWE level (6012 samples) can give other
    values when other NEFFs run before them. The default of 20000 keeps that level
    on the audio rank.

    ``begin`` selects the helper ranks of a request. A helper rank with a video tile in the
    request runs no chain. If a helper rank cannot run a chain, the audio rank runs it and
    gives that helper no chain again. If an exchange with a helper rank fails, the audio rank
    runs the chains of that helper. Then the two ranks send no message to each other again.

    Example::

        split = _ChainSplit(group, audio_rank=63, helpers=[62], min_len=20000)
        split.begin(busy_ranks)  # on each rank, for each request
        wave = aud(latent, chains=split)  # on the audio rank
        split.stop()  # on the audio rank, also after an error
        split.serve(run_chain)  # on each rank in split.active, at the same time
    """

    def __init__(self, group: Any, audio_rank: int, helpers: list[int], min_len: int) -> None:
        self.group, self.audio_rank = group, audio_rank
        self.helpers, self.min_len = list(helpers), min_len
        #: The helper ranks of the current request (see ``begin``).
        self.active: list[int] = list(self.helpers)
        #: The helper ranks that get no chain again.
        self.failed: set[int] = set()
        #: The helper ranks with a failed exchange. No rank sends them a chain message again.
        #: On a helper rank, this set holds its own rank after a failed exchange.
        self.lost: set[int] = set()
        #: The number of split levels, and the time that the audio rank waited for the replies.
        self.levels, self.wait_s = 0, 0.0

    def begin(self, busy: Iterable[int] = ()) -> list[int]:
        """Select the helper ranks of one request: each helper rank with no video tile
        (``busy`` holds the tile ranks) and with no failed exchange. Call it on each rank with
        the same ``busy``. Returns the helper ranks that have a tile.

        Example::

            split.begin({1, 2, 3})  # [] for the helper rank 62
        """
        busy = set(busy)
        self.active = [h for h in self.helpers if h not in busy and h not in self.lost]
        return [h for h in self.helpers if h in busy]

    def splits(self, x: torch.Tensor) -> bool:
        """True when the chains of the level with the input ``x`` run on more ranks."""
        return (
            x.shape[-1] >= self.min_len
            and x.dtype == torch.float32
            and any(h not in self.failed for h in self.active)
        )

    def __call__(
        self, aud: NeuronAudioDecode, tag: str, v: nn.Module, js: list[int], x: torch.Tensor
    ) -> list[torch.Tensor]:
        """The outputs of the chains ``js`` of ``v`` on the level input ``x``, in the order of
        ``js``. Call it on the audio rank."""
        live = [h for h in self.active if h not in self.failed][: len(js) - 1]
        remote = dict(zip(live, js[len(js) - len(live) :]))
        shape = tuple(x.shape)
        ys: dict[int, torch.Tensor] = {}
        works: dict[int, Any] = {}
        try:
            x_host = x.detach().cpu().contiguous() if remote else x
            for h, j in remote.items():
                try:
                    head = _split_header(_SPLIT_CHAIN, tag, j, shape)
                    dist.send(head, dst=h, group=self.group, tag=SPLIT_TAG)
                    works[h] = dist.isend(x_host, dst=h, group=self.group, tag=SPLIT_TAG)
                except Exception:  # noqa: BLE001 - the audio rank runs the chain below
                    self._lose(h, f"the request of chain {tag}.rb{j}")
            for j in js[: len(js) - len(live)]:
                ys[j] = aud._chain(tag, v, j, x)
        finally:
            # Receive the reply of each helper rank, also after an error, so that no helper
            # rank waits in a send. A failed exchange with one helper rank does not stop the
            # exchange with the others (see _reply).
            start = time.perf_counter()
            replies = {h: self._reply(h, works[h], shape, f"{tag}.rb{remote[h]}") for h in works}
            self.wait_s += time.perf_counter() - start
        self.levels += 1
        for h, j in remote.items():
            y = replies.get(h)
            if y is not None:
                ys[j] = y.to(x.device)
                continue
            if h not in self.lost:
                self.failed.add(h)
                logger.warning(
                    "[NeuronLTX2] Rank %d could not run the audio chain %s.rb%d. The audio rank "
                    "runs it, and gives rank %d no chain again. Examine the log of rank %d.",
                    h,
                    tag,
                    j,
                    h,
                    h,
                )
            ys[j] = aud._chain(tag, v, j, x)
        return [ys[j] for j in js]

    def _reply(self, h: int, work: Any, shape: tuple, chain: str) -> torch.Tensor | None:
        """The chain output of helper rank ``h``. None when ``h`` sent a failure, or when the
        exchange failed."""
        try:
            work.wait()
            return self._recv_reply(h, shape)
        except Exception:  # noqa: BLE001 - the audio rank runs the chain
            self._lose(h, f"the reply of chain {chain}")
            return None

    def _recv_reply(self, h: int, shape: tuple) -> torch.Tensor | None:
        """The chain output of helper rank ``h``, or None when ``h`` could not run the chain."""
        status = torch.zeros(1, dtype=torch.int64)
        dist.recv(status, src=h, group=self.group, tag=SPLIT_TAG)
        if int(status.item()) != _CHAIN_OK:
            return None
        y = torch.empty(shape, dtype=torch.float32)
        dist.recv(y, src=h, group=self.group, tag=SPLIT_TAG)
        return y

    def _lose(self, h: int, what: str) -> None:
        """Mark helper rank ``h`` after a failed exchange (``what``) on the audio rank."""
        self.failed.add(h)
        self.lost.add(h)
        logger.exception(
            "[NeuronLTX2] The audio rank could not exchange %s with rank %d. The audio rank "
            "runs the chains of rank %d, and sends it no message again. Examine the logs of "
            "both ranks.",
            what,
            h,
            h,
        )

    def stop(self) -> None:
        """End the decode on each helper rank of the request. Call it on the audio rank after
        each decode, also after an error. A failed send has the same result as a failed reply
        (see ``_lose``).

        Example::

            split.stop()
        """
        for h in self.active:
            if h in self.lost:
                continue
            try:
                dist.send(_split_header(_SPLIT_STOP), dst=h, group=self.group, tag=SPLIT_TAG)
            except Exception:  # noqa: BLE001 - the decode does not need this helper rank
                self._lose(h, "the end message")

    def serve(self, run_chain: Callable[[str, int, torch.Tensor], torch.Tensor]) -> int:
        """Run the chain requests of the audio rank until the audio rank ends the decode.
        Call it on each helper rank in ``active``. Returns the number of chains that this rank
        ran.

        ``run_chain(tag, j, x)`` returns the host output of chain ``j`` of the vocoder
        ``tag`` on the host level input ``x``. After an error in a chain, this rank sends a
        failure for each request, and the audio rank runs the chain. After a failed exchange,
        this rank logs the error and returns. Then it serves no request again.

        Example::

            split.serve(lambda tag, j, x: aud._chain(tag, _tag_vocoder(aud.vocoder, tag), j, x))
        """
        count, failed = 0, False
        rank = dist.get_rank(self.group)
        try:
            while True:
                head = torch.zeros(_SPLIT_HEADER_LEN, dtype=torch.int64)
                dist.recv(head, src=self.audio_rank, group=self.group, tag=SPLIT_TAG)
                op, tag_index, j, ndim = (int(v) for v in head[:4])
                if op != _SPLIT_CHAIN:
                    return count
                shape = tuple(int(v) for v in head[4 : 4 + ndim])
                x = torch.empty(shape, dtype=torch.float32)
                dist.recv(x, src=self.audio_rank, group=self.group, tag=SPLIT_TAG)
                y = None
                if not failed:
                    tag = _VOCODER_TAGS[tag_index]
                    try:
                        y = run_chain(tag, j, x).float().contiguous()
                        if tuple(y.shape) != shape:
                            raise RuntimeError(
                                f"The chain output has the shape {tuple(y.shape)}, not {shape}."
                            )
                        count += 1
                    except Exception:  # noqa: BLE001 - the audio rank runs the chain instead
                        logger.exception(
                            "[NeuronLTX2] The audio chain %s.rb%d failed on rank %d. Rank %d "
                            "runs the chains of this rank.",
                            tag,
                            j,
                            rank,
                            self.audio_rank,
                        )
                        failed, y = True, None
                status = _CHAIN_FAILED if y is None else _CHAIN_OK
                dist.send(
                    torch.tensor([status], dtype=torch.int64),
                    dst=self.audio_rank,
                    group=self.group,
                    tag=SPLIT_TAG,
                )
                if y is not None:
                    dist.send(y, dst=self.audio_rank, group=self.group, tag=SPLIT_TAG)
        except Exception:  # noqa: BLE001 - the audio rank runs the chains of this rank
            self.lost.add(rank)
            logger.exception(
                "[NeuronLTX2] Rank %d could not exchange an audio chain with the audio rank %d. "
                "The audio rank runs the chains, and this rank runs no audio chain again. "
                "Examine the logs of both ranks.",
                rank,
                self.audio_rank,
            )
            return count


#: The gloo tag of the audio hand-off from the last rank to rank 0 (see
#: ``install_neuron_audio_decode``). The video tiles use another tag.
AUDIO_TAG = 12
#: The gloo tag of the audio latent that rank 0 sends to the audio rank before the decode.
LATENT_TAG = 14
#: The length of the int64 header of the audio hand-off. The header holds the number of
#: dimensions of the waveform, then its shape.
_WAVE_HEADER_LEN = 5


def install_neuron_audio_decode(
    module: nn.Module,
    checkpoint: str,
    device: torch.device,
    normalize: Callable[[torch.Tensor], torch.Tensor],
) -> None:
    """Replace ``module.decode`` (the diffusers audio VAE) with the Neuron audio decode.

    Rank 0 returns ``(waveform,)``, ``[1, C, T]`` at the vocoder output rate (48 kHz with
    BWE), on the host, as the host reference decode does. The other ranks return a
    placeholder, which the engine discards. ``normalize`` maps the denormalized upstream
    latent ``[B, C, T, F]`` to the normalized latent of the ltx_core decoder. The first
    decode builds the decoder, and each stage compiles on its first call.

    Upstream calls the decode on rank 0 only, and ``NeuronLTX2Pipeline._decode_output``
    calls the hooks below.

    Call ``module.decode.precompile(shape)`` on each rank before the decode. For a new latent
    shape, all ranks then compile a part of the stages into the shared NEFF cache (see
    ``NeuronAudioDecode.precompile``). Set ``VLLM_OMNI_NEURON_LTX2_AUDIO_PARALLEL_COMPILE=0``
    to compile on rank 0 only. If this compile fails with a polyphase mode other than "0",
    all ranks select the zero-insert form (mode "0") and compile one more time.

    With ``VLLM_OMNI_NEURON_LTX2_AUDIO_OVERLAP`` (default on), the last rank decodes the
    audio while the other ranks decode the video tiles. Call ``module.decode.prelaunch``
    on each rank before the video decode. In ``prelaunch``, rank 0 sends its audio latent to
    the last rank, and the last rank decodes this latent. Thus the waveform always comes
    from the latent that rank 0 returns, also if the copy of another rank differs by rounding.
    Call ``module.decode.finish`` on each rank after the video decode, also after an error.
    The last rank then sends the waveform to rank 0. The tiled video decode can leave the last
    rank out (``reserve_last_rank``).

    With the overlap, the helper ranks of ``audio_split_ranks`` run some resblock chains for
    the last rank in ``prelaunch`` (see ``_ChainSplit``). Give ``prelaunch`` the ranks with a
    video tile (``busy_ranks``): a helper rank with a tile runs no chain. A helper rank builds
    its own vocoder on the first chain, and keeps only the resblocks of its chains on the
    device. The tiled video decode can leave the helper ranks out (``reserve_ranks``).

    Example::

        install_neuron_audio_decode(pipe.audio_vae, ckpt, pipe.device, normalize)
    """
    from vllm_omni_neuron import envs
    from vllm_omni_neuron.diffusion.models.ltx2.ltx2_neuron_vae import _host_group
    from vllm_omni_neuron.diffusion.models.ltx2.pipeline_ltx2 import (
        _PLACEHOLDER_AUDIO_SHAPE,
        _decodes_output,
        _stub_cuda_for_ltx_pipelines,
        batch_first_waveform,
    )

    # Check the switches at load, so that a bad value stops the engine before a request.
    state: dict[str, Any] = {"planned": set(), "polyphase": polyphase_mode()}
    split_min_len()
    parse_split_ranks(envs.VLLM_OMNI_NEURON_LTX2_AUDIO_SPLIT_RANKS or "")
    try:
        load_group = _host_group()
        load_world = dist.get_world_size(load_group) if load_group is not None else 1
    except (AssertionError, RuntimeError):  # no world group yet, so the request checks the ranks
        load_world = None
    if load_world is not None:
        audio_split_ranks(load_world)

    def _audio_rank(group: Any) -> int:
        """The rank that decodes the audio: the last rank (overlap) or rank 0."""
        return 0 if group is None else overlap_audio_rank(dist.get_world_size(group))

    def _split(group: Any) -> _ChainSplit | None:
        """The chain split of this process, or None without helper ranks."""
        if "split" not in state:
            world = dist.get_world_size(group)
            helpers = audio_split_ranks(world)
            split = None
            if helpers:
                split = _ChainSplit(group, overlap_audio_rank(world), helpers, split_min_len())
                low = split.min_len < DEFAULT_SPLIT_MIN_LEN
                if low and dist.get_rank(group) == split.audio_rank:
                    logger.warning(
                        "[NeuronLTX2] VLLM_OMNI_NEURON_LTX2_AUDIO_SPLIT_MIN_LEN=%d is below %d, "
                        "so the helper ranks also run chains of the short BWE levels. On "
                        "another rank, the chains of the 6012-sample BWE level can give other "
                        "values. Set %d or more to keep these levels on the audio "
                        "rank.",
                        split.min_len,
                        DEFAULT_SPLIT_MIN_LEN,
                        DEFAULT_SPLIT_MIN_LEN,
                    )
            state["split"] = split
        return state["split"]

    def _host_modules(with_decoder: bool = True) -> tuple[nn.Module | None, nn.Module]:
        _stub_cuda_for_ltx_pipelines()
        from ltx_pipelines.utils.blocks import AudioDecoder

        cpu = torch.device("cpu")
        blocks = AudioDecoder(checkpoint_path=checkpoint, dtype=torch.float32, device=cpu)
        dec = None
        if with_decoder:
            dec = blocks._decoder_builder.build(device=cpu, dtype=torch.float32).eval()
        voc = blocks._vocoder_builder.build(device=cpu, dtype=torch.float32).eval()
        return dec, voc

    def _new_decoder(dec: nn.Module, voc: nn.Module) -> NeuronAudioDecode:
        from vllm_neuron.envs import get_compile_backend_name

        aud = NeuronAudioDecode(dec, voc, state["polyphase"]).eval().to(device)
        aud.compile_stages(get_compile_backend_name(), AUDIO_COMPILER_ARGS)
        return aud

    def _decoder() -> NeuronAudioDecode:
        aud = state.get("decoder")
        if aud is None:
            aud = state["decoder"] = _new_decoder(*_host_modules())
            group = _host_group()
            logger.info(
                "[NeuronLTX2] audio decode -> Neuron rank %d (fp32)",
                dist.get_rank(group) if group is not None else 0,
            )
        return aud

    def _reset_for(aud: NeuronAudioDecode, shape: tuple) -> NeuronAudioDecode:
        # aud._stages keeps the stages by name, and some stages hold the latent shape. Keep one
        # shape: for a new shape, drop the stages of the old shape.
        if state.get("shape") not in (None, shape):
            _drop_compiled_stages()
            aud._stages.clear()
            aud._pending.clear()
        state["shape"] = shape
        return aud

    def _helper_decoder() -> NeuronAudioDecode:
        # The vocoder of a helper rank stays on the host. _run_chain moves each resblock that
        # this rank runs to the device. The audio VAE decoder is not necessary.
        aud = state.get("helper")
        if aud is None:
            from vllm_neuron.envs import get_compile_backend_name

            voc = _host_modules(with_decoder=False)[1]
            aud = NeuronAudioDecode(nn.Identity(), voc, state["polyphase"]).eval()
            aud.compile_stages(get_compile_backend_name(), AUDIO_COMPILER_ARGS)
            state["helper"], state["placed"] = aud, set()
            group = _host_group()
            logger.info(
                "[NeuronLTX2] Rank %d runs audio resblock chains for rank %d (fp32)",
                dist.get_rank(group),
                _audio_rank(group),
            )
        return aud

    def _run_chain(tag: str, j: int, x: torch.Tensor) -> torch.Tensor:
        # The chain exchange uses gloo, so the input and the output of a chain are host tensors.
        aud = _reset_for(_helper_decoder(), state["helper_shape"])
        v = _tag_vocoder(aud.vocoder, tag)
        if (tag, j) not in state["placed"]:
            v.resblocks[j].to(device)
            state["placed"].add((tag, j))
        with torch.no_grad():
            y = aud._chain(tag, v, j, x.to(device)).cpu()
        aud._pending.clear()
        return y

    def _use_zero_insert(rank: int) -> None:
        # All ranks select the zero-insert form together, after the all-reduce of a failure.
        # A decoder sets its polyphase mode at construction. Drop the decoders of the failed mode.
        if rank == 0:
            logger.warning(
                "[NeuronLTX2] The audio stage compile failed with "
                "VLLM_OMNI_NEURON_LTX2_AUDIO_POLYPHASE=%s. All ranks now use the zero-insert "
                "form (mode 0), and they compile again. Set "
                "VLLM_OMNI_NEURON_LTX2_AUDIO_POLYPHASE=0 to skip the failed compile.",
                state["polyphase"],
            )
        state["polyphase"] = "0"
        for key in ("decoder", "helper", "shape"):
            state.pop(key, None)
        _drop_compiled_stages()
        gc.collect()

    def _precompile(shape: torch.Size, group: Any, retry: bool) -> bool:
        # Each rank compiles a part of the stages for this latent shape. Then the audio rank
        # finds all NEFFs in the cache. The other ranks free their decoder after the compile.
        # Returns False after a failure on a rank if retry is set, else the failure raises.
        rank, ranks = dist.get_rank(group), dist.get_world_size(group)
        audio_rank = _audio_rank(group)
        start = time.perf_counter()
        if rank == 0:
            logger.info(
                "[NeuronLTX2] audio decode: compile the stages for latent %s on %d ranks",
                tuple(shape),
                ranks,
            )
        plan, count, error = [], 0, None
        try:
            dec, voc = _host_modules()
            plan = stage_plan(copy.deepcopy(dec), copy.deepcopy(voc), shape, state["polyphase"])
            aud = state.get("decoder") if rank == audio_rank else None
            if aud is None:
                aud = _new_decoder(dec, voc)
            if rank == audio_rank:
                state["decoder"] = aud
                count = _reset_for(aud, tuple(shape)).precompile(plan, rank, ranks)
            else:
                # Write the NEFFs to the cache and load none. A loaded NEFF keeps its code,
                # DMA rings and scratchpad on the device, and the video decode needs that memory.
                with _persist_only():
                    count = aud.precompile(plan, rank, ranks)
            alive = weakref.ref(voc)
            del aud, dec, voc
            if rank != audio_rank:
                _drop_compiled_stages()
            gc.collect()
            if rank != audio_rank and alive() is not None:
                logger.warning(
                    "[NeuronLTX2] Rank %d keeps a reference to its audio decoder after the stage "
                    "compile, so its device memory stays in use. Remove the reference to free the "
                    "memory.",
                    rank,
                )
        except Exception as exc:  # noqa: BLE001 - raised on each rank below
            error = exc
        # Wait for all ranks. If one rank failed, fail on each rank. dist.barrier selects the
        # current device, and the Neuron device does not support it. Thus all-reduce a host
        # tensor on the host group.
        failed = torch.tensor([int(error is not None)], dtype=torch.int32)
        dist.all_reduce(failed, op=dist.ReduceOp.MAX, group=group)
        if failed.item() and retry:
            if error is not None:
                logger.error(
                    "[NeuronLTX2] The audio stage compile failed on rank %d.", rank, exc_info=error
                )
            return False
        if error is not None:
            raise error
        if failed.item():
            raise RuntimeError(
                "The audio stage compile failed on another rank. Examine the logs of all ranks."
            )
        state["planned"].add(tuple(shape))
        if rank == 0:
            logger.info(
                "[NeuronLTX2] audio decode: %d stages compiled on %d ranks (%d on rank 0), %.1f s",
                len(plan),
                ranks,
                count,
                time.perf_counter() - start,
            )
        return True

    def precompile(shape: torch.Size) -> None:
        # normalize keeps the shape, so the plan uses the shape of the upstream latent. After a
        # failure with a polyphase mode, compile again in mode "0". The frame of the failed
        # compile is gone then, so its decoder does not stay on the device.
        group = _host_group()
        if (
            group is not None
            and envs.VLLM_OMNI_NEURON_LTX2_AUDIO_PARALLEL_COMPILE
            and tuple(shape) not in state["planned"]
            and not _precompile(shape, group, retry=state["polyphase"] != "0")
        ):
            _use_zero_insert(dist.get_rank(group))
            _precompile(shape, group, retry=False)

    def _local_decode(latents: torch.Tensor, chains: _ChainSplit | None = None) -> torch.Tensor:
        start = time.perf_counter()
        latent = normalize(latents.detach().cpu().float())
        levels, wait_s = (chains.levels, chains.wait_s) if chains is not None else (0, 0.0)
        with torch.no_grad():
            aud = _reset_for(_decoder(), tuple(latents.shape))
            wave = aud(latent.to(device), chains=chains).cpu().float()
        split = ""
        if chains is not None:
            split = ", %d levels with chains on ranks %s (wait %.2f s)" % (
                chains.levels - levels,
                ",".join(str(h) for h in chains.active if h not in chains.failed) or "none",
                chains.wait_s - wait_s,
            )
        logger.info(
            "[NeuronLTX2] Neuron audio decode: %s samples, %.2f s%s",
            wave.shape[-1],
            time.perf_counter() - start,
            split,
        )
        return batch_first_waveform(wave).contiguous()

    def _send_wave(group: Any) -> BaseException | None:
        # The audio rank sends one header for each request, then the samples. The header is
        # the number of dimensions and the shape. A number of -1 tells rank 0 that the decode
        # failed. Return the error of the decode.
        wave, error = state.pop("wave", None), state.pop("error", None)
        head = [-1] if wave is None else [wave.dim(), *wave.shape]
        head += [0] * (_WAVE_HEADER_LEN - len(head))
        dist.send(torch.tensor(head, dtype=torch.int64), dst=0, group=group, tag=AUDIO_TAG)
        if wave is not None:
            dist.send(wave, dst=0, group=group, tag=AUDIO_TAG)
        return error

    def _recv_wave(group: Any, src: int) -> torch.Tensor | None:
        # Rank 0 receives the header and the samples. None means that the decode failed.
        head = torch.zeros(_WAVE_HEADER_LEN, dtype=torch.int64)
        dist.recv(head, src=src, group=group, tag=AUDIO_TAG)
        ndim = int(head[0])
        if ndim < 0:
            return None
        wave = torch.empty(tuple(head[1 : 1 + ndim].tolist()), dtype=torch.float32)
        dist.recv(wave, src=src, group=group, tag=AUDIO_TAG)
        return wave

    def _wait_latent_send() -> None:
        # Rank 0: wait for the send of its audio latent (see prelaunch).
        sent = state.pop("latent_send", None)
        if sent is not None:
            sent[0].wait()

    def prelaunch(latents: torch.Tensor, busy_ranks: Iterable[int] = ()) -> None:
        # On the audio rank, decode now: the other ranks start the video decode. The helper
        # ranks of the chain split run chains until the audio rank ends the decode. A helper
        # rank in busy_ranks (the ranks with a video tile) runs no chain in this request.
        _wait_latent_send()
        for key in ("remote", "wave", "error"):
            state.pop(key, None)
        group = _host_group()
        audio_rank = _audio_rank(group)
        if audio_rank == 0:
            return
        state["remote"] = True
        rank, split = dist.get_rank(group), _split(group)
        if rank == 0:
            # The audio rank decodes the latent of rank 0, as the decode without the overlap
            # does. Do not wait for the send: rank 0 starts the video decode now, and decode()
            # or finish() waits for the send.
            latent = latents.detach().cpu().contiguous()
            send = dist.isend(latent, dst=audio_rank, group=group, tag=LATENT_TAG)
            state["latent_send"] = (send, latent)
        if rank == audio_rank:
            rank0_latents = None
            try:
                # Receive before each other step. Thus the send of rank 0 completes also after
                # an error in a later step, and finish() reports the error to rank 0.
                rank0_latents = torch.empty(tuple(latents.shape), dtype=latents.dtype)
                dist.recv(rank0_latents, src=0, group=group, tag=LATENT_TAG)
            except Exception as exc:  # noqa: BLE001 - finish() sends the failure, then raises it
                state["error"] = exc
            try:
                busy = split.begin(busy_ranks) if split is not None else []
                if busy and tuple(busy) not in state.setdefault("busy_logged", set()):
                    state["busy_logged"].add(tuple(busy))
                    logger.info(
                        "[NeuronLTX2] The audio helper ranks %s decode a video tile, so they run "
                        "no audio chain in this request. Set "
                        "VLLM_OMNI_NEURON_LTX2_AUDIO_SPLIT_RANKS to ranks with no tile.",
                        busy,
                    )
                if "error" not in state:
                    state["wave"] = _local_decode(rank0_latents, split)
            except Exception as exc:  # noqa: BLE001 - finish() sends the failure, then raises it
                state.setdefault("error", exc)
            finally:
                if split is not None:
                    split.stop()
            return
        if split is not None:
            split.begin(busy_ranks)
        if split is not None and rank in split.active:
            state["helper_shape"] = tuple(latents.shape)
            start = time.perf_counter()
            count = split.serve(_run_chain)
            logger.info(
                "[NeuronLTX2] Rank %d ran %d audio chains for rank %d, %.2f s",
                rank,
                count,
                audio_rank,
                time.perf_counter() - start,
            )

    def finish() -> None:
        # Call this on each rank after the video decode, also after an error. The audio rank
        # sends the waveform to rank 0. After an earlier error, decode() did not receive it
        # on rank 0. Then rank 0 receives it here and drops it, so that no rank waits.
        _wait_latent_send()
        if not state.pop("remote", False):
            return
        group = _host_group()
        src, rank = _audio_rank(group), dist.get_rank(group)
        if rank == src:
            error = _send_wave(group)
            if error is not None:
                raise error
        elif rank == 0:
            _recv_wave(group, src)

    def decode(latents: torch.Tensor, *args: Any, **kwargs: Any):
        if not _decodes_output():
            return (torch.zeros(_PLACEHOLDER_AUDIO_SHAPE),)
        if state.pop("remote", False):
            _wait_latent_send()
            group = _host_group()
            src = _audio_rank(group)
            wave = _recv_wave(group, src)
            if wave is None:
                raise RuntimeError(
                    f"The Neuron audio decode failed on rank {src}. Examine the log of rank {src}."
                )
            return (wave,)
        return (_local_decode(latents),)

    decode.precompile = precompile
    decode.prelaunch = prelaunch
    decode.finish = finish
    module.decode = decode


# ---- Polyphase vocoder activations (VLLM_OMNI_NEURON_LTX2_AUDIO_POLYPHASE) ----
#
# NeuronAudioDecode calls this code with one-line hooks (_init_polyphase, _act_stage and
# _out_stage). This code is at the end of the module, so the stage code above keeps its
# source lines. The NEFF cache key of a stage includes these lines (see the module docstring).
# The hooks also select the polyphase stage functions on the host. Thus the activation modules
# keep their forward, and each other stage graph is the same as in the zero-insert form.

#: The values of ``VLLM_OMNI_NEURON_LTX2_AUDIO_POLYPHASE`` (see ``polyphase_mode``).
POLYPHASE_MODES = ("0", "1", "split")
#: The polyphase form of an activation needs this number of input samples or more.
POLYPHASE_MIN_LEN = 8


def polyphase_mode() -> str:
    """The form of the anti-aliased vocoder activations (2x upsample, activation, 2x
    low-pass), from ``VLLM_OMNI_NEURON_LTX2_AUDIO_POLYPHASE``.

    The zero-insert form multiplies the inserted zeros in half of the upsample products. Its
    low-pass computes each output and then drops half of them. The polyphase form
    (``polyphase_activation``) computes only the non-zero products and the kept outputs. The
    fp32 products and sums stay in the same order.

    - ``"1"`` (the default): the polyphase form for each act-only stage. These are the
      resblock activations on inputs longer than ``NeuronAudioDecode.RB_SPLIT_LEN`` (the last
      BWE level at 121 frames). Each other stage graph does not change.
    - ``"split"``: each resblock runs as act-only and conv-only stages, and each activation
      uses the polyphase form. This adds about 250 stages to compile.
    - ``"0"``: the zero-insert form.

    On the CPU, the three modes give the same waveform, bit for bit. On trn2, the default
    switches give the same wav as mode "0" with no chain split.

    On trn2, mode "split" can differ from mode "0" by fp32 rounding.

    Example::

        polyphase_mode()  # "1" by default
    """
    from vllm_omni_neuron import envs

    mode = envs.VLLM_OMNI_NEURON_LTX2_AUDIO_POLYPHASE
    if mode not in POLYPHASE_MODES:
        raise ValueError(
            f"VLLM_OMNI_NEURON_LTX2_AUDIO_POLYPHASE={mode!r} is not valid. Use one of "
            f"{', '.join(POLYPHASE_MODES)}."
        )
    return mode


def _init_polyphase(aud: NeuronAudioDecode, polyphase: str | None) -> None:
    """Set the polyphase mode of ``aud`` (default: ``polyphase_mode``). In mode "split",
    each resblock runs as act-only and conv-only stages."""
    mode = polyphase_mode() if polyphase is None else polyphase
    if mode not in POLYPHASE_MODES:
        raise ValueError(
            f"The polyphase mode {mode!r} is not valid. Use one of {', '.join(POLYPHASE_MODES)}."
        )
    aud.polyphase = mode
    if mode == "split":
        aud.RB_STEP_LEN = 0
        aud.RB_SPLIT_LEN = 0


def _shift_sum(terms: list[tuple[torch.Tensor, int, float]], length: int) -> torch.Tensor:
    """Add ``src[..., off : off + length] * tap`` for each ``(src, off, tap)`` of ``terms``,
    in the order of ``terms``."""
    out = None
    for src, off, tap in terms:
        term = src[..., off : off + length] * tap
        out = term if out is None else out + term
    return out


def _upsample_planes(
    x: torch.Tensor, taps: list[float], ratio: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """The even and the odd output samples of the 2x upsample of ``rewrite_vocoder_convs``.

    The upsample pads ``x`` with 5 copies of the edge sample on each side (``xp``). Then it
    puts a zero after each sample and applies the 12 flipped ``taps``. In each output sample,
    every second tap multiplies an inserted zero. Output ``2n + e`` uses only the taps ``i``
    with ``i % 2 == e``, on ``xp[n + 2 + (i + e) // 2]``. The function adds the same non-zero
    products in the same order. The inner outputs read ``x`` directly, and only the 3 outputs
    at each edge read the pad. A padded copy as the source of all slices compiles to a slow
    graph.
    """
    length = x.shape[-1]

    def planes(src, start, first, count):
        # src[t] is xp[t + start]. Compute the outputs first to first + count - 1.
        even = _shift_sum(
            [(src, first + 2 + i // 2 - start, taps[i]) for i in range(0, 12, 2)], count
        )
        odd = _shift_sum(
            [(src, first + 2 + (i + 1) // 2 - start, taps[i]) for i in range(1, 12, 2)], count
        )
        return even, odd

    head, tail = x[..., :1], x[..., -1:]
    left = planes(torch.cat([head, head, head, x[..., :6]], dim=-1), 2, 0, 3)  # xp[2:11]
    mid = planes(x, 5, 3, length - 6)  # xp[5 + t] is x[t]
    right = planes(  # xp[length - 1 : length + 8]
        torch.cat([x[..., length - 6 :], tail, tail, tail], dim=-1), length - 1, length - 3, 3
    )
    even = ratio * torch.cat([left[0], mid[0], right[0]], dim=-1)
    odd = ratio * torch.cat([left[1], mid[1], right[1]], dim=-1)
    return even, odd


def _lowpass_planes(even: torch.Tensor, odd: torch.Tensor, taps: list[float]) -> torch.Tensor:
    """The 2x low-pass of ``rewrite_vocoder_convs`` (replicate pad 5 and 6, 12 taps, stride 2)
    of the interleaved signal ``even[0], odd[0], even[1], odd[1]`` and so on.

    The function computes only the kept outputs. Output ``n`` is
    ``sum_i zp[2n + i] * taps[i]``, where ``zp`` is the padded interleaved signal. An odd ``i``
    reads ``even[n + (i - 5) // 2]``, and an even ``i`` reads ``odd[n + i // 2 - 3]``. The inner
    outputs read the two planes directly. Only the 3 outputs at each edge read the pad
    (``even[0]`` on the left, ``odd[-1]`` on the right). The function adds the same terms in
    the same order.
    """
    length = even.shape[-1]

    def terms(ev, od, e0, o0):
        # Output n0 + t reads ev[t + e0 + 2 + (i - 5) // 2] for an odd i, and od[t + o0 + i // 2]
        # for an even i. Each caller gives ev, od, e0 and o0 so that these samples are
        # even[n0 + t + (i - 5) // 2] and odd[n0 + t + i // 2 - 3].
        return [
            (ev, e0 + 2 + (i - 5) // 2, taps[i]) if i % 2 else (od, o0 + i // 2, taps[i])
            for i in range(12)
        ]

    head, tail = even[..., :1], odd[..., -1:]
    left = _shift_sum(
        terms(
            torch.cat([head, head, even[..., :6]], dim=-1),
            torch.cat([head, head, head, odd[..., :5]], dim=-1),
            0,
            0,
        ),
        3,
    )
    mid = _shift_sum(terms(even, odd, 1, 0), length - 6)
    right = _shift_sum(
        terms(
            torch.cat([even[..., length - 5 :], tail, tail, tail], dim=-1),
            torch.cat([odd[..., length - 6 :], tail, tail], dim=-1),
            0,
            0,
        ),
        3,
    )
    return torch.cat([left, mid, right], dim=-1)


def polyphase_activation(m: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """The ``Activation1d`` ``m`` (2x upsample, activation, 2x low-pass) on ``x``, in
    polyphase form.

    Call ``rewrite_vocoder_convs`` on ``m`` first. ``m`` and ``x`` must fit the polyphase form
    (``_polyphase_fits``). The values are the same as the values of ``m(x)``. Only the sign of
    an exact zero can change.

    Example::

        rewrite_vocoder_convs(act)
        y = polyphase_activation(act, x)  # the values of act(x)
    """
    length = x.shape[-1]
    even, odd = _upsample_planes(x, m.upsample._taps_flipped, m.upsample.ratio)
    # The activation is elementwise, so one call on the two planes gives the same values.
    z = m.act(torch.cat([even, odd], dim=-1))
    return _lowpass_planes(z[..., :length], z[..., length:], m.downsample.lowpass._taps)


def _supports_polyphase(m: nn.Module | None) -> bool:
    """True when the activation ``m`` has the shape of the polyphase form. The upsample must
    have 12 taps, a ratio of 2 and a replicate pad of 5. The low-pass must have 12 taps, a
    stride of 2 and a replicate pad."""
    up = getattr(m, "upsample", None)
    lp = getattr(getattr(m, "downsample", None), "lowpass", None)
    if up is None or lp is None:
        return False
    if len(getattr(up, "_taps_flipped", ())) != 12 or len(getattr(lp, "_taps", ())) != 12:
        return False  # rewrite_vocoder_convs did not run
    return (
        (up.ratio, up.stride, up.kernel_size, up.pad, up.pad_left, up.pad_right)
        == (2, 2, 12, 5, 15, 15)
        and (lp.stride, lp.kernel_size, lp.pad_left, lp.pad_right) == (2, 12, 5, 6)
        and bool(lp.padding)
        and lp.padding_mode == "replicate"
    )


def _polyphase_fits(m: nn.Module | None, x: torch.Tensor) -> bool:
    """True when the activation ``m`` can run on ``x`` in polyphase form."""
    return x.shape[-1] >= POLYPHASE_MIN_LEN and _supports_polyphase(m)


def _polyphase_act_stage(j: int, k: int, n: int) -> Callable:
    """The act-only stage of activation ``k`` in ``acts{n}`` of resblock ``j``, in polyphase
    form.

    Example::

        fn = _polyphase_act_stage(12, 0, 1)  # fn(vocoder, x)
    """
    attr = f"acts{n}"

    def f(v, x):
        return polyphase_activation(getattr(v.resblocks[j], attr)[k], x)

    return f


def _polyphase_voc_out(v: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """``NeuronAudioDecode._voc_out`` with ``act_post`` in polyphase form."""
    x = polyphase_activation(v.act_post, x)
    x = v.conv_post(x)
    if v.apply_final_activation:
        x = torch.tanh(x) if v.use_tanh_at_final else torch.clamp(x, -1, 1)
    return x
