# SPDX-License-Identifier: Apache-2.0
"""The LTX-2 video VAE encoder and decoder in plain torch, for the Neuron compile.

This module is a new implementation of the ltx-core video VAE. It uses only ``nn.Module``
and ``nn.Parameter``, so that this plugin controls the graph that the Neuron compiler
gets. The modeling code does not import ltx-core.

Architecture:
    Encoder: patchify → conv_in → down_blocks → norm → SiLU → conv_out → normalize
    Decoder: un_normalize → conv_in → up_blocks → norm → SiLU → conv_out → unpatchify

    Standard LTX-2 compression: (B, 3, F, H, W) ↔ (B, 128, F', H', W')
    where F'=1+(F-1)/8, H'=H/32, W'=W/32

The convolutions are torch ops. The module has no NKI Conv3d path, no tensor parallelism
and no timestep conditioning. It ends the graph after the convolution of each
depth-to-space block (see ``DepthToSpaceUpsample.forward``). ``ltx2_neuron_vae`` runs the
decoder and the encoder on Neuron.
"""
# Adapted from vllm_neuron/model/ltx2/video_vae.py of vllm-neuron at commit 7a134e1ed2.

import json
import logging
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    get_weight_loader,
    set_weight_loader,
)

if TYPE_CHECKING:
    from safetensors import PySafeSlice

logger = logging.getLogger(__name__)


# ============================================================================
# Weight Loader Factory for Conv3d
# ============================================================================


def _conv3d_weight_loader() -> SafetensorsWeightLoader:
    """Return a loader that permutes a Conv3d weight to the ``CausalConv3d`` layout.

    The checkpoint weight has the layout [C_out, C_in, K_d, K_h, K_w]. ``CausalConv3d``
    stores it as [K_d, K_h, K_w, C_in, C_out].
    """

    def transform(slices: list["PySafeSlice"], rank: int) -> torch.Tensor:
        assert len(slices) == 1
        return slices[0][:].permute(2, 3, 4, 1, 0).contiguous()

    return SafetensorsWeightLoader(transform=transform)


# ============================================================================
# Configuration
# ============================================================================


@dataclass
class VideoVAEConfig:
    """The configuration of the video VAE encoder and decoder.

    The defaults are the defaults of the ltx-core VAE configurator. ``from_safetensors``
    reads the values from the ``"vae"`` entry of the ``"config"`` metadata of the
    checkpoint.
    """

    convolution_dimensions: int = 3
    in_channels: int = 3
    out_channels: int = 3
    latent_channels: int = 128
    patch_size: int = 4
    norm_layer: str = "pixel_norm"  # "pixel_norm" or "group_norm"
    latent_log_var: str = "uniform"  # "uniform", "per_channel", "constant", "none"
    causal_decoder: bool = False
    timestep_conditioning: bool = True
    decoder_base_channels: int = 128
    encoder_spatial_padding_mode: str = "zeros"
    decoder_spatial_padding_mode: str = "reflect"
    norm_num_groups: int = 32

    # Block specifications — lists of (block_name, block_params) tuples
    encoder_blocks: list[tuple[str, Any]] = field(default_factory=list)
    decoder_blocks: list[tuple[str, Any]] = field(default_factory=list)

    torch_dtype: torch.dtype = torch.bfloat16

    @classmethod
    def from_safetensors(cls, safetensors_path: str) -> "VideoVAEConfig":
        """Read the VAE configuration from the metadata of an LTX-2 safetensors checkpoint.

        Args:
            safetensors_path: Path to the .safetensors checkpoint file.

        Returns:
            A VideoVAEConfig populated from the checkpoint's VAE config.
        """
        import safetensors

        with safetensors.safe_open(safetensors_path, framework="pt") as f:
            meta = f.metadata()

        if meta is None or "config" not in meta:
            raise ValueError(
                f"The safetensors file {safetensors_path!r} has no 'config' key in its "
                "metadata. Use an LTX-2 checkpoint that holds the model config in its metadata."
            )

        raw = json.loads(meta["config"])
        vae_cfg = raw.get("vae", {})

        return cls(
            convolution_dimensions=vae_cfg.get("dims", 3),
            in_channels=vae_cfg.get("in_channels", 3),
            out_channels=vae_cfg.get("out_channels", 3),
            latent_channels=vae_cfg.get("latent_channels", 128),
            patch_size=vae_cfg.get("patch_size", 4),
            norm_layer=vae_cfg.get("norm_layer", "pixel_norm"),
            latent_log_var=vae_cfg.get("latent_log_var", "uniform"),
            causal_decoder=vae_cfg.get("causal_decoder", False),
            timestep_conditioning=vae_cfg.get("timestep_conditioning", True),
            decoder_base_channels=vae_cfg.get("decoder_base_channels", 128),
            encoder_spatial_padding_mode=vae_cfg.get("spatial_padding_mode", "zeros"),
            decoder_spatial_padding_mode=vae_cfg.get("spatial_padding_mode", "reflect"),
            norm_num_groups=32,
            encoder_blocks=vae_cfg.get("encoder_blocks", []),
            decoder_blocks=vae_cfg.get("decoder_blocks", []),
        )


# ============================================================================
# Primitive layers
# ============================================================================


class PixelNorm(nn.Module):
    """Per-pixel (per-location) RMS normalization.

    Normalizes each spatial location across the channel dimension:
        y = x / sqrt(mean(x^2, dim=1, keepdim=True) + eps)

    Args:
        dim: Dimension to normalize over (default: 1 = channels).
        eps: Epsilon for numerical stability.
    """

    def __init__(
        self,
        dim: int = 1,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x / torch.sqrt(torch.mean(x**2, dim=self.dim, keepdim=True) + self.eps)


class CausalConv3d(nn.Module):
    """3D convolution with causal or symmetric time padding.

    The convolution is a torch ``F.conv3d`` op on each device.

    Args:
        in_channels: Number of input channels.
        out_channels: Number of output channels.
        kernel_size: Kernel size (applied to all 3 dims).
        stride: Stride (int or 3-tuple).
        dilation: Dilation factor.
        groups: Number of groups for grouped convolution.
        bias: Whether to include bias.
        spatial_padding_mode: Padding mode for spatial dims.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int | tuple[int, int, int] = 1,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
        spatial_padding_mode: str = "zeros",
    ) -> None:
        super().__init__()
        self.time_kernel_size = kernel_size
        self.spatial_padding_mode = spatial_padding_mode
        self._stride = (stride, stride, stride) if isinstance(stride, int) else tuple(stride)
        self._dilation = (dilation, 1, 1)
        self._height_pad = kernel_size // 2
        self._width_pad = kernel_size // 2
        self._groups = groups
        # Store the weight as [K_d, K_h, K_w, C_in, C_out]. The weight loader permutes the
        # checkpoint weight [C_out, C_in, K_d, K_h, K_w] to this layout, and the forward
        # permutes it back for F.conv3d. The permute is part of the compiled graphs.
        self.weight = nn.Parameter(
            torch.empty(kernel_size, kernel_size, kernel_size, in_channels, out_channels)
        )
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None
        set_weight_loader(self.weight, _conv3d_weight_loader())

    def forward(self, x: torch.Tensor, causal: bool = True) -> torch.Tensor:
        # Pad the time axis. Repeat the first frame (causal), or the first and the last frame.
        if causal:
            first_frame_pad = x[:, :, :1, :, :].repeat(1, 1, self.time_kernel_size - 1, 1, 1)
            x = torch.cat([first_frame_pad, x], dim=2)
        else:
            first_pad = x[:, :, :1, :, :].repeat(1, 1, (self.time_kernel_size - 1) // 2, 1, 1)
            last_pad = x[:, :, -1:, :, :].repeat(1, 1, (self.time_kernel_size - 1) // 2, 1, 1)
            x = torch.cat([first_pad, x, last_pad], dim=2)

        # Permute the weight to the F.conv3d layout [C_out, C_in, K_d, K_h, K_w].
        w = self.weight.permute(4, 3, 0, 1, 2).contiguous()
        if self.spatial_padding_mode == "reflect":
            x = F.pad(
                x,
                (self._width_pad, self._width_pad, self._height_pad, self._height_pad, 0, 0),
                mode="reflect",
            )
            pad = (0, 0, 0)
        else:
            pad = (0, self._height_pad, self._width_pad)
        # Assign the result to x. Dynamo names each graph node after its variable, so a
        # direct return changes the node names in the compiled graphs.
        x = F.conv3d(
            x,
            w,
            self.bias,
            stride=self._stride,
            padding=pad,
            dilation=self._dilation,
            groups=self._groups,
        )
        return x


class PerChannelStatistics(nn.Module):
    """The per-channel mean and std of the latents, to normalize and denormalize a latent.

    The checkpoint holds the ``mean-of-means`` and ``std-of-means`` buffers. They are
    statistics of the training data, not learned weights.
    """

    def __init__(self, latent_channels: int = 128) -> None:
        super().__init__()
        self.register_buffer("std-of-means", torch.ones(latent_channels))
        self.register_buffer("mean-of-means", torch.zeros(latent_channels))

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize: (x - mean) / std, per channel."""
        mean = self.get_buffer("mean-of-means").view(1, -1, 1, 1, 1).to(x)
        std = self.get_buffer("std-of-means").view(1, -1, 1, 1, 1).to(x)
        return (x - mean) / std

    def un_normalize(self, x: torch.Tensor) -> torch.Tensor:
        """Denormalize: x * std + mean, per channel."""
        mean = self.get_buffer("mean-of-means").view(1, -1, 1, 1, 1).to(x)
        std = self.get_buffer("std-of-means").view(1, -1, 1, 1, 1).to(x)
        return x * std + mean


# ============================================================================
# Patchify / Unpatchify (space-to-depth / depth-to-space)
# ============================================================================


def patchify(x: torch.Tensor, patch_size_hw: int, patch_size_t: int = 1) -> torch.Tensor:
    """Space-to-depth: move the spatial pixels into the channel dimension.

    (B, C, F, H, W) → (B, C*patch_t*patch_hw^2, F/patch_t, H/patch_hw, W/patch_hw)
    """
    if patch_size_hw == 1 and patch_size_t == 1:
        return x
    B, C, T, H, W = x.shape
    p_t, p_h, p_w = patch_size_t, patch_size_hw, patch_size_hw
    x = x.reshape(B, C, T // p_t, p_t, H // p_h, p_h, W // p_w, p_w)
    x = x.permute(0, 1, 3, 7, 5, 2, 4, 6)  # B, C, p_t, p_w, p_h, T', H', W'
    x = x.reshape(B, C * p_t * p_w * p_h, T // p_t, H // p_h, W // p_w)
    return x


def unpatchify(x: torch.Tensor, patch_size_hw: int, patch_size_t: int = 1) -> torch.Tensor:
    """Depth-to-space: move channels back into spatial dimensions.

    (B, C*patch_t*patch_hw^2, F', H', W') → (B, C, F'*patch_t, H'*patch_hw, W'*patch_hw)
    """
    if patch_size_hw == 1 and patch_size_t == 1:
        return x
    B, C_total, Fp, Hp, Wp = x.shape
    p_t, p_h, p_w = patch_size_t, patch_size_hw, patch_size_hw
    C = C_total // (p_t * p_h * p_w)
    x = x.reshape(B, C, p_t, p_w, p_h, Fp, Hp, Wp)
    x = x.permute(0, 1, 5, 2, 6, 4, 7, 3)  # B, C, Fp, p_t, Hp, p_h, Wp, p_w
    x = x.reshape(B, C, Fp * p_t, Hp * p_h, Wp * p_w)
    return x


# ============================================================================
# ResNet blocks
# ============================================================================


def _make_norm(norm_layer: str, channels: int, num_groups: int = 32) -> nn.Module:
    """Create a normalization layer."""
    if norm_layer == "group_norm":
        return nn.GroupNorm(num_groups=num_groups, num_channels=channels, eps=1e-6, affine=True)
    elif norm_layer == "pixel_norm":
        return PixelNorm()
    else:
        raise ValueError(
            f"The norm layer {norm_layer!r} is not known. Use a checkpoint with the norm "
            "layer 'pixel_norm' or 'group_norm'."
        )


class ResnetBlock3D(nn.Module):
    """3D residual block.

    Args:
        in_channels: Number of input channels.
        out_channels: Number of output channels (default: in_channels).
        norm_layer: Normalization type ("pixel_norm" or "group_norm").
        norm_num_groups: Number of groups for GroupNorm.
        inject_noise: Whether to inject spatial noise (for decoder).
        spatial_padding_mode: Padding mode for spatial dims.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int | None = None,
        norm_layer: str = "pixel_norm",
        norm_num_groups: int = 32,
        inject_noise: bool = False,
        spatial_padding_mode: str = "zeros",
    ) -> None:
        super().__init__()
        out_channels = out_channels or in_channels
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.inject_noise = inject_noise

        self.norm1 = _make_norm(norm_layer, in_channels, norm_num_groups)

        self.conv1 = CausalConv3d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            spatial_padding_mode=spatial_padding_mode,
        )

        self.norm2 = _make_norm(norm_layer, out_channels, norm_num_groups)

        self.conv2 = CausalConv3d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            spatial_padding_mode=spatial_padding_mode,
        )

        if in_channels != out_channels:
            # 1x1x1 conv for channel projection in shortcut
            self.conv_shortcut = nn.Conv3d(in_channels, out_channels, kernel_size=1)
            self.norm3 = nn.GroupNorm(num_groups=1, num_channels=in_channels, eps=1e-6, affine=True)
        else:
            self.conv_shortcut = nn.Identity()
            self.norm3 = nn.Identity()

        if inject_noise:
            self.per_channel_scale1 = nn.Parameter(torch.zeros(in_channels, 1, 1))
            self.per_channel_scale2 = nn.Parameter(torch.zeros(in_channels, 1, 1))

    def forward(
        self,
        x: torch.Tensor,
        causal: bool = True,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        h = self.norm1(x)
        h = F.silu(h)
        h = self.conv1(h, causal=causal)

        if self.inject_noise:
            noise = torch.randn(h.shape[-2:], device=h.device, dtype=h.dtype, generator=generator)[
                None
            ]
            h = h + (noise * self.per_channel_scale1.to(h))[None, :, None, ...]

        h = self.norm2(h)
        h = F.silu(h)
        h = self.conv2(h, causal=causal)

        if self.inject_noise:
            noise = torch.randn(h.shape[-2:], device=h.device, dtype=h.dtype, generator=generator)[
                None
            ]
            h = h + (noise * self.per_channel_scale2.to(h))[None, :, None, ...]

        x = self.norm3(x)
        x = self.conv_shortcut(x)
        return x + h


class UNetMidBlock3D(nn.Module):
    """Mid-level block with multiple ResnetBlock3D layers."""

    def __init__(
        self,
        in_channels: int,
        num_layers: int = 1,
        norm_layer: str = "pixel_norm",
        norm_num_groups: int = 32,
        inject_noise: bool = False,
        spatial_padding_mode: str = "zeros",
    ) -> None:
        super().__init__()
        self.res_blocks = nn.ModuleList(
            [
                ResnetBlock3D(
                    in_channels=in_channels,
                    out_channels=in_channels,
                    norm_layer=norm_layer,
                    norm_num_groups=norm_num_groups,
                    inject_noise=inject_noise,
                    spatial_padding_mode=spatial_padding_mode,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(
        self,
        x: torch.Tensor,
        causal: bool = True,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        for block in self.res_blocks:
            x = block(x, causal=causal, generator=generator)
        return x


# ============================================================================
# Up/Down sampling blocks
# ============================================================================


class DepthToSpaceUpsample(nn.Module):
    """Upsample via depth-to-space (pixel shuffle 3D) with optional residual.

    Applies a CausalConv3d then rearranges channels into spatial dimensions.
    """

    def __init__(
        self,
        in_channels: int,
        stride: tuple[int, int, int],
        residual: bool = False,
        out_channels_reduction_factor: int = 1,
        spatial_padding_mode: str = "zeros",
    ) -> None:
        super().__init__()
        self.stride = stride
        self.residual = residual
        self.out_channels_reduction_factor = out_channels_reduction_factor
        self.out_channels = math.prod(stride) * in_channels // out_channels_reduction_factor

        self.conv = CausalConv3d(
            in_channels,
            self.out_channels,
            kernel_size=3,
            stride=1,
            spatial_padding_mode=spatial_padding_mode,
        )

    def forward(self, x: torch.Tensor, causal: bool = True) -> torch.Tensor:
        p1, p2, p3 = self.stride

        if self.residual:
            # Skip connection: rearrange input to match output spatial dims
            B, C, D, H, W = x.shape
            x_in = x.reshape(B, C // (p1 * p2 * p3), p1, p2, p3, D, H, W)
            x_in = x_in.permute(0, 1, 5, 2, 6, 3, 7, 4)  # B, C', D, p1, H, p2, W, p3
            x_in = x_in.reshape(B, C // (p1 * p2 * p3), D * p1, H * p2, W * p3)
            num_repeat = math.prod(self.stride) // self.out_channels_reduction_factor
            x_in = x_in.repeat(1, num_repeat, 1, 1, 1)
            if p1 == 2:
                x_in = x_in[:, :, 1:, :, :]

        x = self.conv(x, causal=causal)
        # End the graph after the convolution. On the native backend, neuronx-cc fails on
        # the convolution and the depth-to-space step in one graph (NCC_IBIR412: DMACopy
        # has invalid memory location type: PSUM), for example at [1, 512, 31, 16, 16].
        torch._dynamo.graph_break()

        # Depth-to-space rearrange
        B, C_out, D, H, W = x.shape
        x = x.reshape(B, C_out // (p1 * p2 * p3), p1, p2, p3, D, H, W)
        x = x.permute(0, 1, 5, 2, 6, 3, 7, 4)
        x = x.reshape(B, C_out // (p1 * p2 * p3), D * p1, H * p2, W * p3)

        if p1 == 2:
            x = x[:, :, 1:, :, :]

        if self.residual:
            x = x + x_in

        return x


class SpaceToDepthDownsample(nn.Module):
    """Downsample via space-to-depth with residual connection.

    Applies a CausalConv3d then rearranges spatial dimensions into channels.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: tuple[int, int, int],
        spatial_padding_mode: str = "zeros",
    ) -> None:
        super().__init__()
        self.stride = stride
        self.group_size = in_channels * math.prod(stride) // out_channels

        self.conv = CausalConv3d(
            in_channels,
            out_channels // math.prod(stride),
            kernel_size=3,
            stride=1,
            spatial_padding_mode=spatial_padding_mode,
        )

    def forward(self, x: torch.Tensor, causal: bool = True) -> torch.Tensor:
        p1, p2, p3 = self.stride

        if p1 == 2:
            # Repeat the first frame for the causal time padding.
            x = torch.cat([x[:, :, :1, :, :], x], dim=2)

        B, C, D, H, W = x.shape

        # Skip connection: space-to-depth rearrange + group mean
        # einops equivalent: "b c (d p1) (h p2) (w p3) -> b (c p1 p2 p3) d h w"
        x_in = x.reshape(B, C, D // p1, p1, H // p2, p2, W // p3, p3)
        x_in = x_in.permute(0, 1, 3, 5, 7, 2, 4, 6)  # B, C, p1, p2, p3, D', H', W'
        x_in = x_in.reshape(B, C * p1 * p2 * p3, D // p1, H // p2, W // p3)
        # Average each channel group.
        Dp, Hp, Wp = D // p1, H // p2, W // p3
        x_in = x_in.reshape(B, -1, self.group_size, Dp, Hp, Wp)
        x_in = x_in.mean(dim=2)

        # Conv path: CausalConv3d then space-to-depth rearrange
        x = self.conv(x, causal=causal)
        B2, C2, D2, H2, W2 = x.shape
        x = x.reshape(B2, C2, D2 // p1, p1, H2 // p2, p2, W2 // p3, p3)
        x = x.permute(0, 1, 3, 5, 7, 2, 4, 6)  # B, C, p1, p2, p3, D', H', W'
        x = x.reshape(B2, C2 * p1 * p2 * p3, D2 // p1, H2 // p2, W2 // p3)

        return x + x_in


# ============================================================================
# Block factory functions
# ============================================================================


def _make_decoder_block(
    block_name: str,
    block_config: dict[str, Any],
    in_channels: int,
    norm_layer: str,
    norm_num_groups: int,
    spatial_padding_mode: str,
) -> tuple[nn.Module, int]:
    """Create a decoder block from its name and config."""
    out_channels = in_channels

    if block_name == "res_x":
        block = UNetMidBlock3D(
            in_channels=in_channels,
            num_layers=block_config["num_layers"],
            norm_layer=norm_layer,
            norm_num_groups=norm_num_groups,
            inject_noise=block_config.get("inject_noise", False),
            spatial_padding_mode=spatial_padding_mode,
        )
    elif block_name == "res_x_y":
        out_channels = in_channels // block_config.get("multiplier", 2)
        block = ResnetBlock3D(
            in_channels=in_channels,
            out_channels=out_channels,
            norm_layer=norm_layer,
            norm_num_groups=norm_num_groups,
            inject_noise=block_config.get("inject_noise", False),
            spatial_padding_mode=spatial_padding_mode,
        )
    elif block_name == "compress_time":
        out_channels = in_channels // block_config.get("multiplier", 1)
        block = DepthToSpaceUpsample(
            in_channels=in_channels,
            stride=(2, 1, 1),
            out_channels_reduction_factor=block_config.get("multiplier", 1),
            spatial_padding_mode=spatial_padding_mode,
        )
    elif block_name == "compress_space":
        out_channels = in_channels // block_config.get("multiplier", 1)
        block = DepthToSpaceUpsample(
            in_channels=in_channels,
            stride=(1, 2, 2),
            out_channels_reduction_factor=block_config.get("multiplier", 1),
            spatial_padding_mode=spatial_padding_mode,
        )
    elif block_name == "compress_all":
        out_channels = in_channels // block_config.get("multiplier", 1)
        block = DepthToSpaceUpsample(
            in_channels=in_channels,
            stride=(2, 2, 2),
            residual=block_config.get("residual", False),
            out_channels_reduction_factor=block_config.get("multiplier", 1),
            spatial_padding_mode=spatial_padding_mode,
        )
    else:
        raise ValueError(
            f"The decoder block {block_name!r} is not known. Use a checkpoint with only these "
            "decoder blocks: res_x, res_x_y, compress_time, compress_space, compress_all."
        )

    return block, out_channels


def _make_encoder_block(
    block_name: str,
    block_config: dict[str, Any],
    in_channels: int,
    norm_layer: str,
    norm_num_groups: int,
    spatial_padding_mode: str,
) -> tuple[nn.Module, int]:
    """Create an encoder block from its name and config."""
    out_channels = in_channels

    if block_name == "res_x":
        block = UNetMidBlock3D(
            in_channels=in_channels,
            num_layers=block_config["num_layers"],
            norm_layer=norm_layer,
            norm_num_groups=norm_num_groups,
            spatial_padding_mode=spatial_padding_mode,
        )
    elif block_name == "res_x_y":
        out_channels = in_channels * block_config.get("multiplier", 2)
        block = ResnetBlock3D(
            in_channels=in_channels,
            out_channels=out_channels,
            norm_layer=norm_layer,
            norm_num_groups=norm_num_groups,
            spatial_padding_mode=spatial_padding_mode,
        )
    elif block_name == "compress_time":
        block = CausalConv3d(
            in_channels,
            in_channels,
            kernel_size=3,
            stride=(2, 1, 1),
            spatial_padding_mode=spatial_padding_mode,
        )
    elif block_name == "compress_space":
        block = CausalConv3d(
            in_channels,
            in_channels,
            kernel_size=3,
            stride=(1, 2, 2),
            spatial_padding_mode=spatial_padding_mode,
        )
    elif block_name == "compress_all":
        block = CausalConv3d(
            in_channels,
            in_channels,
            kernel_size=3,
            stride=(2, 2, 2),
            spatial_padding_mode=spatial_padding_mode,
        )
    elif block_name == "compress_all_x_y":
        out_channels = in_channels * block_config.get("multiplier", 2)
        block = CausalConv3d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=(2, 2, 2),
            spatial_padding_mode=spatial_padding_mode,
        )
    elif block_name == "compress_all_res":
        out_channels = in_channels * block_config.get("multiplier", 2)
        block = SpaceToDepthDownsample(
            in_channels=in_channels,
            out_channels=out_channels,
            stride=(2, 2, 2),
            spatial_padding_mode=spatial_padding_mode,
        )
    elif block_name == "compress_space_res":
        out_channels = in_channels * block_config.get("multiplier", 2)
        block = SpaceToDepthDownsample(
            in_channels=in_channels,
            out_channels=out_channels,
            stride=(1, 2, 2),
            spatial_padding_mode=spatial_padding_mode,
        )
    elif block_name == "compress_time_res":
        out_channels = in_channels * block_config.get("multiplier", 2)
        block = SpaceToDepthDownsample(
            in_channels=in_channels,
            out_channels=out_channels,
            stride=(2, 1, 1),
            spatial_padding_mode=spatial_padding_mode,
        )
    else:
        raise ValueError(
            f"The encoder block {block_name!r} is not known. Use a checkpoint with only these "
            "encoder blocks: res_x, res_x_y, compress_time, compress_space, compress_all, "
            "compress_all_x_y, compress_all_res, compress_space_res, compress_time_res."
        )

    return block, out_channels


# ============================================================================
# Checkpoint load
# ============================================================================


class _VideoVAEModule(nn.Module):
    """The checkpoint load that ``LTX2VideoDecoder`` and ``LTX2VideoEncoder`` share."""

    #: The checkpoint key prefix of the module, and its name in the log messages.
    _CKPT_PREFIX = ""
    _LOG_NAME = ""

    def _build_checkpoint_mappings(self) -> dict[str, str]:
        """Map each parameter name and buffer name to its checkpoint key.

        The keys are under ``_CKPT_PREFIX``, and the per-channel statistics are under
        ``vae.``. The weight and the bias of a ``CausalConv3d`` map to ``conv.weight`` and
        ``conv.bias``, as in the checkpoint.

        Returns:
            Dictionary mapping model parameter/buffer names to checkpoint tensor keys.
        """
        prefix = self._CKPT_PREFIX
        stats_prefix = "vae."
        mappings: dict[str, str] = {}

        for name, _ in self.named_parameters():
            if name.startswith("per_channel_statistics."):
                # per_channel_statistics lives under vae. directly
                mappings[name] = stats_prefix + name
            elif name.endswith(".weight") and self._is_causal_conv3d_param(name):
                # CausalConv3d weight: checkpoint uses conv.weight
                ckpt_key = prefix + name.replace(".weight", ".conv.weight")
                mappings[name] = ckpt_key
            elif name.endswith(".bias") and self._is_causal_conv3d_param(name):
                # CausalConv3d bias: checkpoint uses conv.bias
                ckpt_key = prefix + name.replace(".bias", ".conv.bias")
                mappings[name] = ckpt_key
            else:
                mappings[name] = prefix + name

        for name, _ in self.named_buffers():
            if name.startswith("per_channel_statistics."):
                mappings[name] = stats_prefix + name
            else:
                mappings[name] = prefix + name

        return mappings

    def _is_causal_conv3d_param(self, param_name: str) -> bool:
        """Return True if the parameter ``param_name`` is in a ``CausalConv3d``."""
        parts = param_name.rsplit(".", 1)
        if len(parts) < 2:
            return False
        module_path = parts[0]
        try:
            module = self
            for attr in module_path.split("."):
                if attr.isdigit():
                    module = module[int(attr)]
                else:
                    module = getattr(module, attr)
            return isinstance(module, CausalConv3d)
        except (AttributeError, IndexError, TypeError):
            return False

    @classmethod
    def from_safetensors(
        cls,
        safetensors_path: str,
        dtype: torch.dtype = torch.bfloat16,
        device: str = "cpu",
    ) -> "_VideoVAEModule":
        """Create the module and load its weights from an LTX-2 safetensors checkpoint.

        Args:
            safetensors_path: Path to the .safetensors checkpoint file.
            dtype: Model dtype.
            device: Device to load weights onto.

        Returns:
            An instance of ``cls`` with the loaded weights.
        """
        config = VideoVAEConfig.from_safetensors(safetensors_path)
        config.torch_dtype = dtype
        model = cls(config).to(dtype=dtype)
        model.load_checkpoint(safetensors_path, device=device)
        model.eval()
        return model

    def load_checkpoint(self, safetensors_path: str, device: str = "cpu") -> None:
        """Load the weights and the buffers from an LTX-2 safetensors checkpoint.

        The weight loader of each ``CausalConv3d`` weight permutes the checkpoint weight to
        the ``[K_d, K_h, K_w, C_in, C_out]`` layout.

        Args:
            safetensors_path: Path to the .safetensors checkpoint file.
            device: Device to load tensors onto.
        """
        from safetensors import safe_open

        mappings = self._build_checkpoint_mappings()
        params = dict(self.named_parameters())
        state_dict: dict[str, torch.Tensor] = {}
        # Read only this file. Another .safetensors file in the same directory (for example
        # the merged refine checkpoint) can hold the same keys.
        with safe_open(safetensors_path, framework="pt", device="cpu") as f:
            keys = set(f.keys())
            for name, key in mappings.items():
                if key not in keys:
                    continue  # load_state_dict below reports the missing names
                if name in params:
                    tensor = get_weight_loader(params[name]).load([f.get_slice(key)], 0)
                else:
                    tensor = f.get_slice(key)[:]
                state_dict[name] = tensor.to(device).to(self.config.torch_dtype)

        missing = self.load_state_dict(state_dict, strict=False, assign=True).missing_keys
        if missing:
            logger.warning(
                "%s: %d weights are not in the checkpoint, for example %s. They keep their "
                "initial values. Examine the %s keys of the checkpoint.",
                self._LOG_NAME,
                len(missing),
                missing[:10],
                self._CKPT_PREFIX.rstrip("."),
            )


# ============================================================================
# Video Decoder
# ============================================================================


class LTX2VideoDecoder(_VideoVAEModule):
    """The LTX-2 video VAE decoder.

    Decodes latent representations into video frames:
        Input:  (B, 128, F', H', W') latent
        Output: (B, 3, F, H, W) video pixels

    where F = 8*(F'-1) + 1, H = 32*H', W = 32*W'.

    Args:
        config: VideoVAEConfig with decoder parameters.
    """

    _CKPT_PREFIX = "vae.decoder."
    _LOG_NAME = "Video decoder"

    def __init__(self, config: VideoVAEConfig) -> None:
        super().__init__()
        self.config = config
        self.patch_size = config.patch_size
        self.causal = config.causal_decoder
        if config.timestep_conditioning:
            raise ValueError(
                "This video decoder does not support timestep conditioning. Set "
                "model_config['video_decoder'] to 'host'."
            )

        out_channels = config.out_channels * config.patch_size**2
        feature_channels = config.decoder_base_channels * 8

        self.per_channel_statistics = PerChannelStatistics(config.latent_channels)

        self.conv_in = CausalConv3d(
            config.latent_channels,
            feature_channels,
            kernel_size=3,
            stride=1,
            spatial_padding_mode=config.decoder_spatial_padding_mode,
        )

        self.up_blocks = nn.ModuleList()
        for block_name, block_params in reversed(config.decoder_blocks):
            block_config = (
                {"num_layers": block_params} if isinstance(block_params, int) else block_params
            )
            block, feature_channels = _make_decoder_block(
                block_name=block_name,
                block_config=block_config,
                in_channels=feature_channels,
                norm_layer=config.norm_layer,
                norm_num_groups=config.norm_num_groups,
                spatial_padding_mode=config.decoder_spatial_padding_mode,
            )
            self.up_blocks.append(block)

        self.conv_norm_out = _make_norm(config.norm_layer, feature_channels, config.norm_num_groups)
        self.conv_act = nn.SiLU()
        self.conv_out = CausalConv3d(
            feature_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            spatial_padding_mode=config.decoder_spatial_padding_mode,
        )

    def forward(
        self,
        sample: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Decode latent to video.

        Args:
            sample: Latent tensor (B, 128, F', H', W').
            generator: Optional RNG for noise injection.

        Returns:
            Video tensor (B, 3, F, H, W).
        """
        # Denormalize latents
        sample = self.per_channel_statistics.un_normalize(sample)

        sample = self.conv_in(sample, causal=self.causal)

        for up_block in self.up_blocks:
            if isinstance(up_block, (UNetMidBlock3D, ResnetBlock3D)):
                sample = up_block(sample, causal=self.causal, generator=generator)
            else:
                sample = up_block(sample, causal=self.causal)

        sample = self.conv_norm_out(sample)
        sample = self.conv_act(sample)
        sample = self.conv_out(sample, causal=self.causal)

        # Unpatchify: channels → spatial
        sample = unpatchify(sample, patch_size_hw=self.patch_size, patch_size_t=1)

        return sample


# ============================================================================
# Video Encoder
# ============================================================================


class LTX2VideoEncoder(_VideoVAEModule):
    """The LTX-2 video VAE encoder.

    Encodes video frames into latent representations:
        Input:  (B, 3, F, H, W) video pixels
        Output: (B, 128, F', H', W') normalized latent

    where F' = 1+(F-1)/8, H' = H/32, W' = W/32.

    Args:
        config: VideoVAEConfig with encoder parameters.
    """

    _CKPT_PREFIX = "vae.encoder."
    _LOG_NAME = "Video encoder"

    def __init__(self, config: VideoVAEConfig) -> None:
        super().__init__()
        self.config = config
        self.patch_size = config.patch_size
        self.latent_log_var = config.latent_log_var

        in_channels = config.in_channels * config.patch_size**2
        feature_channels = config.latent_channels

        self.per_channel_statistics = PerChannelStatistics(config.latent_channels)

        self.conv_in = CausalConv3d(
            in_channels,
            feature_channels,
            kernel_size=3,
            stride=1,
            spatial_padding_mode=config.encoder_spatial_padding_mode,
        )

        self.down_blocks = nn.ModuleList()
        for block_name, block_params in config.encoder_blocks:
            block_config = (
                {"num_layers": block_params} if isinstance(block_params, int) else block_params
            )
            block, feature_channels = _make_encoder_block(
                block_name=block_name,
                block_config=block_config,
                in_channels=feature_channels,
                norm_layer=config.norm_layer,
                norm_num_groups=config.norm_num_groups,
                spatial_padding_mode=config.encoder_spatial_padding_mode,
            )
            self.down_blocks.append(block)

        self.conv_norm_out = _make_norm(config.norm_layer, feature_channels, config.norm_num_groups)
        self.conv_act = nn.SiLU()

        # The number of conv_out channels depends on the log-variance mode.
        conv_out_channels = config.latent_channels
        if config.latent_log_var == "per_channel":
            conv_out_channels *= 2
        elif config.latent_log_var in ("uniform", "constant"):
            conv_out_channels += 1

        self.conv_out = CausalConv3d(
            feature_channels,
            conv_out_channels,
            kernel_size=3,
            stride=1,
            spatial_padding_mode=config.encoder_spatial_padding_mode,
        )

    def forward(self, sample: torch.Tensor) -> torch.Tensor:
        """Encode video to latent.

        Args:
            sample: Video tensor (B, 3, F, H, W). The encoder drops the last frames to get
                1 + 8 * k frames.

        Returns:
            Normalized latent (B, 128, F', H', W').
        """
        # Drop the last frames, so that the frame count is 1 + 8 * k.
        frames_count = sample.shape[2]
        if ((frames_count - 1) % 8) != 0:
            frames_to_crop = (frames_count - 1) % 8
            sample = sample[:, :, :-frames_to_crop, ...]

        # Patchify: spatial → channels
        sample = patchify(sample, patch_size_hw=self.patch_size, patch_size_t=1)
        sample = self.conv_in(sample, causal=True)

        for down_block in self.down_blocks:
            sample = down_block(sample, causal=True)

        sample = self.conv_norm_out(sample)
        sample = self.conv_act(sample)
        sample = self.conv_out(sample, causal=True)

        # Handle log variance modes
        if self.latent_log_var == "uniform":
            means = sample[:, :-1, ...]
            logvar = sample[:, -1:, ...]
            num_channels = means.shape[1]
            repeat_shape = [1, num_channels] + [1] * (sample.ndim - 2)
            repeated_logvar = logvar.repeat(*repeat_shape)
            sample = torch.cat([means, repeated_logvar], dim=1)
        elif self.latent_log_var == "constant":
            sample = sample[:, :-1, ...]
            approx_ln_0 = -30
            sample = torch.cat(
                [sample, torch.ones_like(sample) * approx_ln_0],
                dim=1,
            )

        # Split means/logvar, normalize means
        means, _ = torch.chunk(sample, 2, dim=1)
        return self.per_channel_statistics.normalize(means)
