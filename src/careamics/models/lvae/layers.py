"""Script containing the common basic blocks (nn.Module) reused by the LadderVAE."""

from collections.abc import Callable, Iterable, Sequence
from copy import deepcopy
from typing import Literal, Union

import numpy as np
import torch
import torch.nn as nn

from .stochastic import NormalStochasticBlock
from .utils import (
    LinearUpsample,
    crop_img_tensor,
    interleave,
    pad_img_tensor,
)

ConvType = Union[nn.Conv2d, nn.Conv3d]
NormType = Union[nn.BatchNorm2d, nn.BatchNorm3d]
DropoutType = Union[nn.Dropout2d, nn.Dropout3d]

_DEFAULT_NONLIN = nn.LeakyReLU()


class ResidualBlock(nn.Module):
    """
    Residual block with 2 convolutional layers.

    ``bacdbacd`` (default) repeats batch norm, activation, convolution and dropout.
    The output is ``f(x) + x``. ``bacbac`` repeats batch norm, activation and
    convolution, registers no dropout, and returns ``(f(x) + x) / rescale``.
    A gate is appended when ``gated`` is True.

    Some architectural notes:
        - The number of input, intermediate, and output channels is the same,
        - Padding is always 'same',
        - The 2 convolutional layers have the same groups,
        - No stride allowed,
        - Kernel size is fixed to 3.

    Parameters
    ----------
    channels : int
        The number of input and output channels (they are the same).
    nonlin : Callable
        The non-linearity function used in the block (e.g., `nn.ReLU`).
    dropout : float
        The dropout probability in dropout layers. Unused by ``bacbac``.
    conv_strides : Sequence[int], optional
        The convolution strides, used to infer the convolution dimensionality.
    groups : int, optional
        The number of groups to consider in the convolutions. Default is 1.
    gated : bool, optional
        Whether to append a gating layer at the end of the block. Default is `False`.
    res_block_type : {"bacdbacd", "bacbac"}, optional
        Residual block layout. Default is ``bacdbacd``.
    gate_nonlin : Callable or None, optional
        Activation applied inside the gate. ``None`` uses ``nonlin``.
        Default is ``None``.
    scale_initialisation : bool, optional
        For ``bacbac``, ``rescale`` is the square root of ``channels`` when True
        and 1 when False. Ignored by ``bacdbacd``. Default is False.
    """

    default_kernel_size = (3, 3)

    def __init__(
        self,
        channels: int,
        nonlin: Callable,
        dropout: float,
        conv_strides: Sequence[int] = (2, 2),
        groups: int = 1,
        gated: bool = False,
        res_block_type: Literal["bacdbacd", "bacbac"] = "bacdbacd",
        gate_nonlin: Callable | None = None,
        scale_initialisation: bool = False,
    ):
        """
        Constructor.

        Parameters
        ----------
        channels : int
            The number of input and output channels (they are the same).
        nonlin : Callable
            The non-linearity function used in the block (e.g., `nn.ReLU`).
        dropout : float
            The dropout probability in dropout layers. Unused by ``bacbac``.
        conv_strides : tuple of int, optional
            The convolution strides, used to infer the convolution dimensionality.
            Default is `(2, 2)`.
        groups : int, optional
            The number of groups to consider in the convolutions. Default is 1.
        gated : bool, optional
            Whether to append a gating layer at the end of the block. Default is
            `False`.
        res_block_type : {"bacdbacd", "bacbac"}, optional
            Residual block layout. Default is ``bacdbacd``.
        gate_nonlin : Callable or None, optional
            Activation applied inside the gate. ``None`` uses ``nonlin``.
            Default is ``None``.
        scale_initialisation : bool, optional
            For ``bacbac``, ``rescale`` is the square root of ``channels`` when
            True and 1 when False. Ignored by ``bacdbacd``. Default is False.
        """
        super().__init__()
        self.res_block_type = res_block_type
        if res_block_type == "bacbac" and scale_initialisation:
            self.rescale = channels**0.5
        else:
            self.rescale = 1.0

        kernel = list(self.default_kernel_size)

        conv_layer: ConvType = getattr(nn, f"Conv{len(conv_strides)}d")
        norm_layer: NormType = getattr(nn, f"BatchNorm{len(conv_strides)}d")
        dropout_layer: DropoutType = getattr(nn, f"Dropout{len(conv_strides)}d")

        modules = []
        for i in range(2):
            modules.append(norm_layer(channels))
            modules.append(nonlin)
            modules.append(
                conv_layer(
                    channels,
                    channels,
                    kernel[i],
                    padding="same",
                    groups=groups,
                )
            )
            if res_block_type == "bacdbacd":
                modules.append(dropout_layer(dropout))

        # Optional gating mechanism
        if gated:
            modules.append(
                GateLayer(
                    channels=channels,
                    conv_strides=conv_strides,
                    kernel_size=1,
                    nonlin=nonlin if gate_nonlin is None else gate_nonlin,
                )
            )

        self.block = nn.Sequential(*modules)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (B, C, [Z], Y, X).

        Returns
        -------
        torch.Tensor
            Output tensor of the same shape as the input.
        """
        out = self.block(x)
        assert (
            out.shape == x.shape
        ), f"output shape: {out.shape} != input shape: {x.shape}"
        out = out + x
        if self.res_block_type == "bacbac":
            out = out / self.rescale
        return out


class GateLayer(nn.Module):
    """
    Layer class that implements a gating mechanism.

    Double the number of channels through a convolutional layer, then use
    half the channels as gate for the other half.

    Parameters
    ----------
    channels : int
        The number of input (and output) channels.
    conv_strides : Sequence[int], optional
        The convolution strides, used to infer the convolution dimensionality.
        Default is `(2, 2)`.
    kernel_size : int, optional
        The size of the convolution kernel. Default is 3.
    nonlin : Callable, optional
        The non-linearity applied to the non-gate half. Default is `nn.LeakyReLU`.
    """

    def __init__(
        self,
        channels: int,
        conv_strides: Sequence[int] = (2, 2),
        kernel_size: int = 3,
        nonlin: Callable = _DEFAULT_NONLIN,
    ):
        """Constructor.

        Parameters
        ----------
        channels : int
            The number of input (and output) channels.
        conv_strides : Sequence[int], optional
            The convolution strides, used to infer the convolution dimensionality.
            Default is `(2, 2)`.
        kernel_size : int, optional
            The size of the convolution kernel. Default is 3.
        nonlin : Callable, optional
            The non-linearity applied to the non-gate half. Default is `nn.LeakyReLU`.
        """
        super().__init__()
        assert kernel_size % 2 == 1
        pad = kernel_size // 2
        conv_layer: ConvType = getattr(nn, f"Conv{len(conv_strides)}d")
        self.conv = conv_layer(channels, 2 * channels, kernel_size, padding=pad)
        self.nonlin = nonlin

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (B, C, [Z], Y, X).

        Returns
        -------
        torch.Tensor
            The gated output tensor of shape (B, C, [Z], Y, X).
        """
        x = self.conv(x)
        x, gate = torch.chunk(x, 2, dim=1)
        x = self.nonlin(x)
        gate = torch.sigmoid(gate)
        return x * gate


def _make_pre_conv(
    direction: Literal["top-down", "bottom-up"],
    c_in: int,
    c_out: int,
    conv_strides: Sequence[int],
    resample: bool,
    groups: int,
    resample_type: Literal["strided", "interpolate"] = "strided",
    scale: Sequence[int] | None = None,
) -> Union[nn.Module, None]:
    """
    Build the input convolution of a deterministic resampling residual block.

    With ``resample_type="strided"`` and no ``scale`` (the default):
        - if `resample` is `True`: a strided (transposed) convolution that downsamples
          ("bottom-up") or upsamples ("top-down"),
        - elif `c_in != c_out`: a 1x1 convolution mapping the channels,
        - else: `None`.

    ``resample_type="interpolate"`` downsamples with a stride-``scale`` convolution
    and upsamples with interpolation followed by a 1x1 convolution. A scale of 1
    on every axis still builds that operator.

    Parameters
    ----------
    direction : Literal["top-down", "bottom-up"]
        The resampling direction. "bottom-up" downsamples, "top-down" upsamples.
    c_in : int
        The number of input channels.
    c_out : int
        The number of output channels.
    conv_strides : tuple of int
        The convolution strides, used to infer the convolution dimensionality.
        Also the resampling factor when ``scale`` is ``None``.
    resample : bool
        Whether this block resamples.
    groups : int
        The number of groups to consider in the convolution.
    resample_type : {"strided", "interpolate"}, optional
        Resampling operator. Default is ``"strided"``.
    scale : Sequence of int or None, optional
        Per-axis resampling factor. ``None`` uses ``conv_strides``. Default is
        ``None``.

    Returns
    -------
    torch.nn.Module or None
        The input convolution, or `None` if no channel change nor resampling is
        required.
    """
    conv_layer: ConvType = getattr(nn, f"Conv{len(conv_strides)}d")

    if not resample:
        if c_in != c_out:
            return conv_layer(c_in, c_out, 1, groups=groups)
        return None

    stride = tuple(conv_strides if scale is None else scale)
    if direction == "bottom-up":  # downsample
        return conv_layer(
            in_channels=c_in,
            out_channels=c_out,
            kernel_size=3,
            padding=1,
            stride=stride,
            groups=groups,
        )

    # top-down: upsample
    if resample_type == "interpolate":
        return nn.Sequential(
            LinearUpsample(stride),
            conv_layer(c_in, c_out, 1, groups=groups),
        )
    if scale is None:
        output_padding: int | tuple[int, ...] = (
            1 if len(conv_strides) == 2 else (0, 1, 1)
        )
    else:
        output_padding = tuple(step - 1 for step in stride)
    transp_conv_layer: ConvType = getattr(nn, f"ConvTranspose{len(conv_strides)}d")
    return transp_conv_layer(
        in_channels=c_in,
        out_channels=c_out,
        kernel_size=3,
        padding=1,
        stride=stride,
        groups=groups,
        output_padding=output_padding,
    )


class BottomUpDeterministicResBlock(nn.Module):
    """
    Resnet block for bottom-up (downsampling) deterministic layers.

    It is structured as an (optional) downsampling `pre_conv` strided convolution
    followed by a `ResidualBlock`.

    Parameters
    ----------
    c_in : int
        The number of input channels.
    c_out : int
        The number of output channels.
    conv_strides : Sequence[int]
        The convolution strides, used to infer the convolution dimensionality.
    dropout : float
        The dropout probability in dropout layers.
    nonlin : Callable, optional
        The non-linearity function used in the block. Default is `nn.LeakyReLU`.
    downsample : bool, optional
        Whether to downsample in `pre_conv`. Default is `False`.
    groups : int, optional
        The number of groups to consider in the convolutions. Default is 1.
    gated : bool, optional
        Whether to use a gated residual block. Default is `False`.
    res_block_type : {"bacdbacd", "bacbac"}, optional
        Layout forwarded to the residual block. Default is ``bacdbacd``.
    gate_nonlin : Callable or None, optional
        Gate activation forwarded to the residual block. ``None`` uses
        ``nonlin``. Default is ``None``.
    scale_initialisation : bool, optional
        Scale flag forwarded to the residual block. Default is False.
    resample_type : {"strided", "interpolate"}, optional
        Resampling operator forwarded to `pre_conv`. Default is ``"strided"``.
    resample_scale : Sequence of int or None, optional
        Per-axis resampling factor. ``None`` uses ``conv_strides``. Default is
        ``None``.
    """

    def __init__(
        self,
        c_in: int,
        c_out: int,
        conv_strides: Sequence[int],
        dropout: float,
        nonlin: Callable = _DEFAULT_NONLIN,
        downsample: bool = False,
        groups: int = 1,
        gated: bool = False,
        res_block_type: Literal["bacdbacd", "bacbac"] = "bacdbacd",
        gate_nonlin: Callable | None = None,
        scale_initialisation: bool = False,
        resample_type: Literal["strided", "interpolate"] = "strided",
        resample_scale: Sequence[int] | None = None,
    ):
        """
        Constructor.

        Parameters
        ----------
        c_in : int
            The number of input channels.
        c_out : int
            The number of output channels.
        conv_strides : tuple of int
            The convolution strides, used to infer the convolution dimensionality.
        dropout : float
            The dropout probability in dropout layers.
        nonlin : Callable, optional
            The non-linearity function used in the block. Default is `nn.LeakyReLU`.
        downsample : bool, optional
            Whether to downsample in the input convolution. Default is `False`.
        groups : int, optional
            The number of groups to consider in the convolutions. Default is 1.
        gated : bool, optional
            Whether to use a gated residual block. Default is `False`.
        res_block_type : {"bacdbacd", "bacbac"}, optional
            Layout forwarded to the residual block. Default is ``bacdbacd``.
        gate_nonlin : Callable or None, optional
            Gate activation forwarded to the residual block. ``None`` uses
            ``nonlin``. Default is ``None``.
        scale_initialisation : bool, optional
            Scale flag forwarded to the residual block. Default is False.
        resample_type : {"strided", "interpolate"}, optional
            Resampling operator forwarded to `pre_conv`. Default is ``"strided"``.
        resample_scale : Sequence of int or None, optional
            Per-axis resampling factor. ``None`` uses ``conv_strides``. Default is
            ``None``.
        """
        super().__init__()
        self.pre_conv = _make_pre_conv(
            "bottom-up",
            c_in,
            c_out,
            conv_strides,
            downsample,
            groups,
            resample_type,
            resample_scale,
        )
        self.res = ResidualBlock(
            channels=c_out,
            conv_strides=conv_strides,
            nonlin=nonlin,
            groups=groups,
            dropout=dropout,
            gated=gated,
            res_block_type=res_block_type,
            gate_nonlin=gate_nonlin,
            scale_initialisation=scale_initialisation,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (B, C_in, [Z], Y, X).

        Returns
        -------
        torch.Tensor
            Output tensor of shape (B, C_out, [Z'], Y', X').
        """
        if self.pre_conv is not None:
            x = self.pre_conv(x)
        return self.res(x)


class TopDownDeterministicResBlock(nn.Module):
    """
    Resnet block for top-down (upsampling) deterministic layers.

    It is structured as an (optional) upsampling `pre_conv` transposed convolution
    followed by a `ResidualBlock`.

    Parameters
    ----------
    c_in : int
        The number of input channels.
    c_out : int
        The number of output channels.
    conv_strides : Sequence[int]
        The convolution strides, used to infer the convolution dimensionality.
    dropout : float
        The dropout probability in dropout layers.
    nonlin : Callable, optional
        The non-linearity function used in the block. Default is `nn.LeakyReLU`.
    upsample : bool, optional
        Whether to upsample in `pre_conv`. Default is `False`.
    groups : int, optional
        The number of groups to consider in the convolutions. Default is 1.
    gated : bool, optional
        Whether to use a gated residual block. Default is `False`.
    res_block_type : {"bacdbacd", "bacbac"}, optional
        Layout forwarded to the residual block. Default is ``bacdbacd``.
    gate_nonlin : Callable or None, optional
        Gate activation forwarded to the residual block. ``None`` uses
        ``nonlin``. Default is ``None``.
    scale_initialisation : bool, optional
        Scale flag forwarded to the residual block. Default is False.
    resample_type : {"strided", "interpolate"}, optional
        Resampling operator forwarded to `pre_conv`. Default is ``"strided"``.
    resample_scale : Sequence of int or None, optional
        Per-axis resampling factor. ``None`` uses ``conv_strides``. Default is
        ``None``.
    """

    def __init__(
        self,
        c_in: int,
        c_out: int,
        conv_strides: Sequence[int],
        dropout: float,
        nonlin: Callable = _DEFAULT_NONLIN,
        upsample: bool = False,
        groups: int = 1,
        gated: bool = False,
        res_block_type: Literal["bacdbacd", "bacbac"] = "bacdbacd",
        gate_nonlin: Callable | None = None,
        scale_initialisation: bool = False,
        resample_type: Literal["strided", "interpolate"] = "strided",
        resample_scale: Sequence[int] | None = None,
    ):
        """
        Constructor.

        Parameters
        ----------
        c_in : int
            The number of input channels.
        c_out : int
            The number of output channels.
        conv_strides : tuple of int
            The convolution strides, used to infer the convolution dimensionality.
        dropout : float
            The dropout probability in dropout layers.
        nonlin : Callable, optional
            The non-linearity function used in the block. Default is `nn.LeakyReLU`.
        upsample : bool, optional
            Whether to upsample in the input convolution. Default is `False`.
        groups : int, optional
            The number of groups to consider in the convolutions. Default is 1.
        gated : bool, optional
            Whether to use a gated residual block. Default is `False`.
        res_block_type : {"bacdbacd", "bacbac"}, optional
            Layout forwarded to the residual block. Default is ``bacdbacd``.
        gate_nonlin : Callable or None, optional
            Gate activation forwarded to the residual block. ``None`` uses
            ``nonlin``. Default is ``None``.
        scale_initialisation : bool, optional
            Scale flag forwarded to the residual block. Default is False.
        resample_type : {"strided", "interpolate"}, optional
            Resampling operator forwarded to `pre_conv`. Default is ``"strided"``.
        resample_scale : Sequence of int or None, optional
            Per-axis resampling factor. ``None`` uses ``conv_strides``. Default is
            ``None``.
        """
        super().__init__()
        self.pre_conv = _make_pre_conv(
            "top-down",
            c_in,
            c_out,
            conv_strides,
            upsample,
            groups,
            resample_type,
            resample_scale,
        )
        self.res = ResidualBlock(
            channels=c_out,
            conv_strides=conv_strides,
            nonlin=nonlin,
            groups=groups,
            dropout=dropout,
            gated=gated,
            res_block_type=res_block_type,
            gate_nonlin=gate_nonlin,
            scale_initialisation=scale_initialisation,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (B, C_in, [Z], Y, X).

        Returns
        -------
        torch.Tensor
            Output tensor of shape (B, C_out, [Z'], Y', X').
        """
        if self.pre_conv is not None:
            x = self.pre_conv(x)
        return self.res(x)


class BottomUpLayer(nn.Module):
    """
    Bottom-up deterministic layer.

    It consists of one or a stack of `BottomUpDeterministicResBlock`'s.
    The outputs are the so-called `bu_values` that are later used in the Decoder to
    update the
    generative distributions.

    NOTE: When Lateral Contextualization is Enabled (i.e., `enable_multiscale=True`),
    the low-res lateral input is first fed through a BottomUpDeterministicBlock (BUDB)
    (without downsampling), and then merged to the latent tensor produced by the primary
    flow
    of the `BottomUpLayer` through the `MergeLowRes` layer. It is meaningful to remark
    that
    the BUDB that takes care of encoding the low-res input can be either shared with the
    primary flow (and in that case it is the "same_size" BUDB (or stack of BUDBs) -> see
    `self.net`),
    or can be a deep-copy of the primary flow's BUDB.
    This behaviour is controlled by `lowres_separate_branch` parameter.

    Parameters
    ----------
    n_res_blocks : int
        Number of `BottomUpDeterministicResBlock` modules stacked in this layer.
    n_filters : int
        Number of channels present throughout the layers of this block.
    dropout : float
        The dropout probability in dropout layers.
    conv_strides : Sequence[int], optional
        The convolution strides, used to infer the convolution dimensionality.
    downsampling_steps : int, optional
        Number of downsampling steps done in this layer (typically 1). Default is 0.
    nonlin : Callable, optional
        The non-linearity function used in the block. Default is `nn.LeakyReLU`.
    enable_multiscale : bool, optional
        Whether to enable multiscale (Lateral Contextualization). Default is `False`.
    multiscale_lowres_size_factor : int, optional
        Factor expressing the relative size of the primary-flow tensor with respect to
        the lower-resolution lateral input tensor. Default is `None`.
    lowres_separate_branch : bool, optional
        Whether the low-res residual block(s) are shared (`False`) or not (`True`) with
        the primary-flow "same-size" residual block(s). Default is `False`.
    multiscale_retain_spatial_dims : bool, optional
        Whether to pad the primary-flow latent to match the low-res input size.
        Default is `False`.
    decoder_retain_spatial_dims : bool, optional
        Whether the corresponding top-down layer retains the spatial dims. Default
        is `False`.
    output_expected_shape : Iterable[int], optional
        The expected output shape (only used if `enable_multiscale == True`).
        Default is `None`.
    res_block_type : {"bacdbacd", "bacbac"}, optional
        Layout forwarded to each residual block. Default is ``bacdbacd``.
    gate_nonlin : Callable or None, optional
        Gate activation forwarded to each residual block. ``None`` uses
        ``nonlin``. Default is ``None``.
    scale_initialisation : bool, optional
        Scale flag forwarded to each residual block. Default is False.
    resample_type : {"strided", "interpolate"}, optional
        Resampling operator forwarded to each block. Default is ``"strided"``.
    resample_each_block : bool, optional
        When True, every block resamples by ``resample_scale``. When False, only
        the first ``downsampling_steps`` blocks resample. Default is False.
    resample_scale : Sequence of int or None, optional
        Per-axis resampling factor. ``None`` uses ``conv_strides``. Default is
        ``None``.
    """

    def __init__(
        self,
        n_res_blocks: int,
        n_filters: int,
        dropout: float,
        conv_strides: Sequence[int] = (2, 2),
        downsampling_steps: int = 0,
        nonlin: Callable = _DEFAULT_NONLIN,
        enable_multiscale: bool = False,
        multiscale_lowres_size_factor: int | None = None,
        lowres_separate_branch: bool = False,
        multiscale_retain_spatial_dims: bool = False,
        decoder_retain_spatial_dims: bool = False,
        output_expected_shape: Sequence[int] | None = None,
        res_block_type: Literal["bacdbacd", "bacbac"] = "bacdbacd",
        gate_nonlin: Callable | None = None,
        scale_initialisation: bool = False,
        resample_type: Literal["strided", "interpolate"] = "strided",
        resample_each_block: bool = False,
        resample_scale: Sequence[int] | None = None,
    ):
        """
        Constructor.

        Parameters
        ----------
        n_res_blocks : int
            Number of `BottomUpDeterministicResBlock` modules stacked in this layer.
        n_filters : int
            Number of channels present through out the layers of this block.
        dropout : float
            The dropout probability in dropout layers.
        conv_strides : Sequence[int], optional
            The convolution strides, used to infer the convolution dimensionality.
            Default is `(2, 2)`.
        downsampling_steps : int, optional
            Number of downsampling steps that has to be done in this layer (typically
            1).
            Default is 0.
        nonlin : Callable, optional
            The non-linearity function used in the block. Default is `None`.
        enable_multiscale : bool, optional
            Whether to enable multiscale (Lateral Contextualization) or not. Default is
            `False`.
        multiscale_lowres_size_factor : int, optional
            A factor the expresses the relative size of the primary flow tensor with
            respect to the
            lower-resolution lateral input tensor. Default in `None`.
        lowres_separate_branch : bool, optional
            Whether the residual block(s) encoding the low-res input should be shared
            (`False`) or
            not (`True`) with the primary flow "same-size" residual block(s). Default is
            `False`.
        multiscale_retain_spatial_dims : bool, optional
            Whether to pad the latent tensor resulting from the bottom-up layer's
            primary flow
            to match the size of the low-res input. Default is `False`.
        decoder_retain_spatial_dims : bool, optional
            Whether in the corresponding top-down layer the shape of tensor is retained
            between
            input and output. Default is `False`.
        output_expected_shape : Iterable[int], optional
            The expected shape of the layer output (only used if `enable_multiscale ==
            True`).
            Default is `None`.
        res_block_type : {"bacdbacd", "bacbac"}, optional
            Layout forwarded to each residual block. Default is ``bacdbacd``.
        gate_nonlin : Callable or None, optional
            Gate activation forwarded to each residual block. ``None`` uses
            ``nonlin``. Default is ``None``.
        scale_initialisation : bool, optional
            Scale flag forwarded to each residual block. Default is False.
        resample_type : {"strided", "interpolate"}, optional
            Resampling operator forwarded to each block. Default is ``"strided"``.
        resample_each_block : bool, optional
            When True, every block resamples by ``resample_scale``. When False,
            only the first ``downsampling_steps`` blocks resample. Default is
            False.
        resample_scale : Sequence of int or None, optional
            Per-axis resampling factor. ``None`` uses ``conv_strides``. Default
            is ``None``.
        """
        super().__init__()

        # Define attributes for Lateral Contextualization
        self.enable_multiscale = enable_multiscale
        self.lowres_separate_branch = lowres_separate_branch
        self.multiscale_retain_spatial_dims = multiscale_retain_spatial_dims
        self.multiscale_lowres_size_factor = multiscale_lowres_size_factor
        self.decoder_retain_spatial_dims = decoder_retain_spatial_dims
        self.output_expected_shape = output_expected_shape
        assert self.output_expected_shape is None or self.enable_multiscale is True

        bu_blocks_downsized = []
        bu_blocks_samesize = []
        for _ in range(n_res_blocks):
            do_resample = False
            if resample_each_block:
                do_resample = True
            elif downsampling_steps > 0:
                do_resample = True
                downsampling_steps -= 1
            block = BottomUpDeterministicResBlock(
                conv_strides=conv_strides,
                c_in=n_filters,
                c_out=n_filters,
                nonlin=nonlin,
                downsample=do_resample,
                dropout=dropout,
                gated=True,
                res_block_type=res_block_type,
                gate_nonlin=gate_nonlin,
                scale_initialisation=scale_initialisation,
                resample_type=resample_type,
                resample_scale=resample_scale,
            )
            if do_resample:
                bu_blocks_downsized.append(block)
            else:
                bu_blocks_samesize.append(block)

        self.net_downsized = nn.Sequential(*bu_blocks_downsized)
        self.net = nn.Sequential(*bu_blocks_samesize)

        # Using the same net for the low resolution (and larger sized image)
        self.lowres_net: nn.Module | None = None
        self.lowres_merge: nn.Module | None = None
        if self.enable_multiscale:
            self._init_multiscale(
                n_filters=n_filters,
                conv_strides=conv_strides,
                nonlin=nonlin,
                dropout=dropout,
                res_block_type=res_block_type,
                gate_nonlin=gate_nonlin,
                scale_initialisation=scale_initialisation,
            )

    def _init_multiscale(
        self,
        n_filters: int,
        dropout: float,
        nonlin: Callable = _DEFAULT_NONLIN,
        conv_strides: Sequence[int] = (2, 2),
        res_block_type: Literal["bacdbacd", "bacbac"] = "bacdbacd",
        gate_nonlin: Callable | None = None,
        scale_initialisation: bool = False,
    ) -> None:
        """
        Bottom-up layer's method that initializes the LC modules.

        Defines the modules responsible of merging compressed lateral inputs to the
        outputs of the primary flow at different hierarchical levels in the
        multiresolution approach (LC). Specifically, the method initializes `lowres_net`
        , which is a stack of `BottomUpDeterministicBlock`'s (w/out downsampling) that
        takes care of additionally processing the low-res input, and `lowres_merge`,
        which is the module responsible of merging the compressed lateral input to the
        main flow.

        NOTE: The merge performs concatenation on dim=1, followed by 1x1 convolution and
        a gated residual block.

        Parameters
        ----------
        n_filters : int
            Number of channels present through out the layers of this block.
        dropout : float
            The dropout probability in dropout layers.
        nonlin : Callable, optional
            The non-linearity function used in the block. Default is `nn.LeakyReLU`.
        conv_strides : Sequence[int], optional
            The convolution strides, used to infer the convolution dimensionality.
            Default is `(2, 2)`.
        res_block_type : {"bacdbacd", "bacbac"}, optional
            Layout forwarded to the merge residual block. Default is ``bacdbacd``.
        gate_nonlin : Callable or None, optional
            Gate activation forwarded to the merge residual block. ``None`` uses
            ``nonlin``. Default is ``None``.
        scale_initialisation : bool, optional
            Scale flag forwarded to the merge residual block. Default is False.
        """
        self.lowres_net = self.net
        if self.lowres_separate_branch:
            self.lowres_net = deepcopy(self.net)

        self.lowres_merge = MergeLowRes(
            channels=n_filters,
            conv_strides=conv_strides,
            nonlin=nonlin,
            dropout=dropout,
            multiscale_retain_spatial_dims=self.multiscale_retain_spatial_dims,
            multiscale_lowres_size_factor=self.multiscale_lowres_size_factor,
            res_block_type=res_block_type,
            gate_nonlin=gate_nonlin,
            scale_initialisation=scale_initialisation,
        )

    def forward(
        self, x: torch.Tensor, lowres_x: Union[torch.Tensor, None] = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Parameters
        ----------
        x : torch.Tensor
            The input of the `BottomUpLayer`, i.e., the input image or the output of the
            previous layer.
        lowres_x : torch.Tensor, optional
            The low-res input used for Lateral Contextualization (LC). Default is
            `None`.

        Returns
        -------
        tuple of (torch.Tensor, torch.Tensor)
            The first tensor is used as input for the next BU layer, while the second
            is the `bu_value` passed to the top-down layer.
        """
        # The input is fed through the residual downsampling block(s)
        primary_flow = self.net_downsized(x)
        # The downsampling output is fed through additional residual block(s)
        primary_flow = self.net(primary_flow)

        # If LC is not used, simply return output of primary-flow
        if self.enable_multiscale is False:
            assert lowres_x is None
            return primary_flow, primary_flow

        if lowres_x is not None:
            assert self.lowres_net is not None and self.lowres_merge is not None
            # First encode the low-res lateral input
            lowres_flow = self.lowres_net(lowres_x)
            # Then pass the result through the MergeLowRes layer
            merged = self.lowres_merge(primary_flow, lowres_flow)
        else:
            merged = primary_flow

        # NOTE: Explanation of possible cases for the conditionals:
        # - if both are `True` -> `merged` has the same spatial dims as the input (`x`)
        # since
        #   spatial dims are retained by padding `primary_flow` in `MergeLowRes`. This
        # is
        #   OK for the corresp TopDown layer, as it also retains spatial dims.
        # - if both are `False` -> `merged`'s spatial dims are equal to
        # `self.net_downsized(x)`,
        #   since no padding is done in `MergeLowRes` and, instead, the lowres input is
        # cropped.
        #   This is OK for the corresp TopDown layer, as it also halves the spatial
        # dims.
        # - if 1st is `False` and 2nd is `True` -> not a concern, it cannot happen
        #   (see lvae.py, line 111, intialization of
        # `multiscale_decoder_retain_spatial_dims`).
        if (
            self.multiscale_retain_spatial_dims is False
            or self.decoder_retain_spatial_dims is True
        ):
            return merged, merged

        # NOTE: if we reach here, it means that `multiscale_retain_spatial_dims` is
        # `True`,
        # but `decoder_retain_spatial_dims` is `False`, meaning that merging LC
        # preserves
        # the spatial dimensions, but at the same time we don't want to retain the
        # spatial
        # dims in the corresponding top-down layer. Therefore, we need to crop the
        # tensor.
        if self.output_expected_shape is not None:
            expected_shape = self.output_expected_shape
        else:
            fac = self.multiscale_lowres_size_factor
            expected_shape = (merged.shape[-2] // fac, merged.shape[-1] // fac)
            assert merged.shape[-2:] != expected_shape

        # Crop the resulting tensor so that it matches with the Decoder
        value_to_use_in_topdown = crop_img_tensor(merged, expected_shape)
        return merged, value_to_use_in_topdown


class MergeLayer(nn.Module):
    """
    Layer class that merges two or more input tensors.

    Merges two or more (B, C, [Z], Y, X) input tensors along the channel axis and
    passes the result through a 1x1 convolution followed by a gated
    `ResidualBlock`. ``cat`` concatenates the inputs. ``interleave`` alternates
    the channels of two inputs.

    Parameters
    ----------
    channels : Union[int, Iterable[int]]
        The number of channels used in the convolutional blocks of this layer.
    dropout : float
        The dropout probability in dropout layers.
    conv_strides : Sequence[int], optional
        The convolution strides, used to infer the convolution dimensionality.
        Default is `(2, 2)`.
    nonlin : Callable, optional
        The non-linearity function used in the block. Default is `nn.LeakyReLU`.
    res_block_type : {"bacdbacd", "bacbac"}, optional
        Layout forwarded to the residual block. Default is ``bacdbacd``.
    gate_nonlin : Callable or None, optional
        Gate activation forwarded to the residual block. ``None`` uses
        ``nonlin``. Default is ``None``.
    scale_initialisation : bool, optional
        Scale flag forwarded to the residual block. Default is False.
    merge_type : {"cat", "interleave"}, optional
        How the inputs are combined before the 1x1 convolution. Default is
        ``"cat"``.
    """

    def __init__(
        self,
        channels: Union[int, Iterable[int]],
        dropout: float,
        conv_strides: Sequence[int] = (2, 2),
        nonlin: Callable = _DEFAULT_NONLIN,
        res_block_type: Literal["bacdbacd", "bacbac"] = "bacdbacd",
        gate_nonlin: Callable | None = None,
        scale_initialisation: bool = False,
        merge_type: Literal["cat", "interleave"] = "cat",
    ):
        """
        Constructor.

        Parameters
        ----------
        channels : Union[int, Iterable[int]]
            The number of channels used in the convolutional blocks of this layer.
            If it is an `int`:
                - 1st 1x1 Conv2d: in_channels=2*channels, out_channels=channels
                - ResBlock: in_channels=channels, out_channels=channels
            If it is an Iterable (must have `len(channels)==3`):
                - 1st 1x1 Conv2d: in_channels=sum(channels[:-1]),
                out_channels=channels[-1]
                - ResBlock: in_channels=channels[-1], out_channels=channels[-1]
        dropout : float
            The dropout probability in dropout layers.
        conv_strides : tuple, optional
            The strides used in the convolutions. Default is `(2, 2)`.
        nonlin : Callable, optional
            The non-linearity function used in the block. Default is `nn.LeakyReLU`.
        res_block_type : {"bacdbacd", "bacbac"}, optional
            Layout forwarded to the residual block. Default is ``bacdbacd``.
        gate_nonlin : Callable or None, optional
            Gate activation forwarded to the residual block. ``None`` uses
            ``nonlin``. Default is ``None``.
        scale_initialisation : bool, optional
            Scale flag forwarded to the residual block. Default is False.
        merge_type : {"cat", "interleave"}, optional
            How the inputs are combined before the 1x1 convolution. Default is
            ``"cat"``.
        """
        super().__init__()
        self.merge_type = merge_type
        if isinstance(channels, int):
            channels_list = [channels] * 3
        else:
            channels_list = list(channels)
            if len(channels_list) == 1:
                channels_list = [channels_list[0]] * 3

        self.conv_layer: ConvType = getattr(nn, f"Conv{len(conv_strides)}d")

        self.layer = nn.Sequential(
            self.conv_layer(sum(channels_list[:-1]), channels_list[-1], 1, padding=0),
            ResidualBlock(
                conv_strides=conv_strides,
                channels=channels_list[-1],
                nonlin=nonlin,
                dropout=dropout,
                gated=True,
                res_block_type=res_block_type,
                gate_nonlin=gate_nonlin,
                scale_initialisation=scale_initialisation,
            ),
        )

    def forward(self, *args) -> torch.Tensor:
        """Merge the inputs along the channel axis.

        Parameters
        ----------
        *args : torch.Tensor
            Tensors to merge. ``cat`` concatenates them. ``interleave`` alternates
            the channels of two tensors.

        Returns
        -------
        torch.Tensor
            The merged tensor.
        """
        if self.merge_type == "interleave":
            x = interleave(*args)
        else:
            x = torch.cat(args, dim=1)
        return self.layer(x)


class MergeLowRes(MergeLayer):
    """
    Child class of `MergeLayer`.

    Specifically designed to merge the low-resolution patches
    that are used in Lateral Contextualization approach.

    Parameters
    ----------
    *args : Any
        Positional arguments forwarded to `MergeLayer`.
    **kwargs : Any
        Keyword arguments forwarded to `MergeLayer`, plus the LC-specific
        `multiscale_retain_spatial_dims` and `multiscale_lowres_size_factor`.
    """

    def __init__(self, *args, **kwargs):
        """Constructor.

        Parameters
        ----------
        *args : Any
            Positional arguments forwarded to `MergeLayer`.
        **kwargs : Any
            Keyword arguments forwarded to `MergeLayer`, plus the LC-specific
            `multiscale_retain_spatial_dims` and `multiscale_lowres_size_factor`.
        """
        self.retain_spatial_dims = kwargs.pop("multiscale_retain_spatial_dims")
        self.multiscale_lowres_size_factor = kwargs.pop("multiscale_lowres_size_factor")
        super().__init__(*args, **kwargs)

    def forward(self, latent: torch.Tensor, lowres: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        latent : torch.Tensor
            The output latent tensor from previous layer in the LVAE hierarchy.
        lowres : torch.Tensor
            The low-res patch image to be merged to increase the context.

        Returns
        -------
        torch.Tensor
            The merged tensor.
        """
        # TODO: treat (X, Y) and Z differently (e.g., line 762)
        if self.retain_spatial_dims:
            # Pad latent tensor to match lowres tensor's shape
            # Output.shape == Lowres.shape (== Input.shape),
            # where Input is the input to the BU layer
            latent = pad_img_tensor(latent, lowres.shape[2:])
        else:
            # Crop lowres tensor to match latent tensor's shape
            lz, ly, lx = lowres.shape[2:]
            z = lz // self.multiscale_lowres_size_factor
            y = ly // self.multiscale_lowres_size_factor
            x = lx // self.multiscale_lowres_size_factor
            z_pad = (lz - z) // 2
            y_pad = (ly - y) // 2
            x_pad = (lx - x) // 2
            lowres = lowres[:, :, z_pad:-z_pad, y_pad:-y_pad, x_pad:-x_pad]

        return super().forward(latent, lowres)


class TopDownLayer(nn.Module):
    """Top-down inference layer.

    It includes:
        - Stochastic sampling,
        - Computation of KL divergence,
        - A small deterministic ResNet that performs upsampling.

    NOTE 1:
        The algorithm for generative inference approximately works as follows:
            - p_params = output of top-down layer above
            - bu = inferred bottom-up value at this layer
            - q_params = merge(bu, p_params)
            - z = stochastic_layer(q_params)
            - (optional) get and merge skip connection from prev top-down layer
            - top-down deterministic ResNet

    NOTE 2:
        The Top-Down layer can work in two modes: inference and prediction/generative.
        Depending on the particular mode, it follows distinct behaviours:
        - In inference mode, parameters of q(z_i|z_i+1) are obtained from the inference
        path,
        by merging outcomes of bottom-up and top-down passes. The exception is the top
        layer,
        in which the parameters of q(z_L|x) are set as the output of the topmost
        bottom-up layer.
        - On the contrary in predicition/generative mode, parameters of q(z_i|z_i+1) can
        be obtained
        once again by merging bottom-up and top-down outputs (CONDITIONAL GENERATION),
        or it is
        possible to directly sample from the prior p(z_i|z_i+1) (UNCONDITIONAL
        GENERATION).

    NOTE 3:
        When doing unconditional generation, bu_value is not available. Hence the
        merge layer is not used, and z is sampled directly from p_params.

    NOTE 4:
        If this is the top layer, at inference time, the uppermost bottom-up value
        is used directly as q_params, and p_params are defined in this layer
        (while they are usually taken from the previous layer), and can be learned.

    Parameters
    ----------
    z_dim : int
        The size of the latent space.
    n_res_blocks : int
        The number of TopDownDeterministicResBlock blocks.
    n_filters : int
        The number of channels present through out the layers of this block.
    conv_strides : Sequence[int]
        The convolution strides, used to infer the convolution dimensionality.
    input_image_shape : Sequence[int]
        The shape of the input image tensor.
    dropout : float
        The dropout probability in dropout layers.
    is_top_layer : bool, optional
        Whether the current layer is at the top of the Decoder hierarchy.
        Default is `False`.
    upsampling_steps : int, optional
        The number of upsampling steps done in this layer (typically 1). Default is
        `None`.
    nonlin : Callable, optional
        The non-linearity function used in the block. Default is `nn.LeakyReLU`.
    stochastic_skip : bool, optional
        Whether to use a skip connection around the stochastic block. Default `False`.
    learn_top_prior : bool, optional
        Whether the top prior is learnable. Default is `False`.
    top_prior_param_shape : Iterable[int], optional
        The shape of the top-most prior parameter tensor. Default is `None`.
    retain_spatial_dims : bool, optional
        Whether the layer output keeps the input spatial size. Default is `False`.
    vanilla_latent_hw : Iterable[int], optional
        The spatial size of the latent used for prediction. Default is `None`.
    normalize_latent_factor : float, optional
        A factor used to normalize the latent tensors. Default is 1.0.
    stochastic_use_naive_exponential : bool, optional
        Whether to use the naive (non-stable) exponential. Default is `False`.
    analytical_kl : bool, optional
        Whether to compute the KL divergence analytically instead of by a
        single-sample Monte Carlo estimate. Default is `False`.
    res_block_type : {"bacdbacd", "bacbac"}, optional
        Layout forwarded to each residual block. Default is ``bacdbacd``.
    gate_nonlin : Callable or None, optional
        Gate activation forwarded to each residual block. ``None`` uses
        ``nonlin``. Default is ``None``.
    scale_initialisation : bool, optional
        Scale flag forwarded to each residual block. Default is False.
    resample_type : {"strided", "interpolate"}, optional
        Resampling operator forwarded to each block. Default is ``"strided"``.
    resample_each_block : bool, optional
        When True, every block resamples by ``resample_scale``. When False, only
        the first ``upsampling_steps`` blocks resample. Default is False.
    resample_scale : Sequence of int or None, optional
        Per-axis resampling factor. ``None`` uses ``conv_strides``. Default is
        ``None``.
    merge_type : {"cat", "interleave"}, optional
        How the top-down merge and the skip merger combine their inputs.
        Default is ``"cat"``.
    latent_std : {"stable_logvar", "softplus"}, optional
        How the stochastic block turns the second parameter half into a
        standard deviation. Default is ``"stable_logvar"``.
    stochastic_padding_mode : {"zeros", "reflect"}, optional
        Padding mode of the stochastic-block convolutions. Default is
        ``"zeros"``.
    crop_q_to_even : bool, optional
        When True, the stochastic block crops inference parameters to even
        spatial sizes and crops the prior to that size. Default is True.
    """

    def __init__(
        self,
        z_dim: int,
        n_res_blocks: int,
        n_filters: int,
        conv_strides: Sequence[int],
        input_image_shape: Sequence[int],
        dropout: float,
        is_top_layer: bool = False,
        upsampling_steps: Union[int, None] = None,
        nonlin: Callable = _DEFAULT_NONLIN,
        stochastic_skip: bool = False,
        learn_top_prior: bool = False,
        top_prior_param_shape: Union[Iterable[int], None] = None,
        retain_spatial_dims: bool = False,
        vanilla_latent_hw: int | None = None,
        normalize_latent_factor: float = 1.0,
        stochastic_use_naive_exponential: bool = False,
        analytical_kl: bool = False,
        res_block_type: Literal["bacdbacd", "bacbac"] = "bacdbacd",
        gate_nonlin: Callable | None = None,
        scale_initialisation: bool = False,
        resample_type: Literal["strided", "interpolate"] = "strided",
        resample_each_block: bool = False,
        resample_scale: Sequence[int] | None = None,
        merge_type: Literal["cat", "interleave"] = "cat",
        latent_std: Literal["stable_logvar", "softplus"] = "stable_logvar",
        stochastic_padding_mode: Literal["zeros", "reflect"] = "zeros",
        crop_q_to_even: bool = True,
    ):
        """
        Constructor.

        Parameters
        ----------
        z_dim : int
            The size of the latent space.
        n_res_blocks : int
            The number of TopDownDeterministicResBlock blocks.
        n_filters : int
            The number of channels present through out the layers of this block.
        conv_strides : tuple, optional
            The strides used in the convolutions. Default is `(2, 2)`.
        input_image_shape : Sequence[int]
            The shape of the input image tensor.
            When `retain_spatial_dims` is set to `True`, this is used to ensure that the
            shape of this layer output has the same shape as the input.
        dropout : float
            The dropout probability in dropout layers.
        is_top_layer : bool, optional
            Whether the current layer is at the top of the Decoder hierarchy. Default is
            `False`.
        upsampling_steps : int, optional
            The number of upsampling steps that has to be done in this layer (typically
            1).
            Default is `None`.
        nonlin : Callable, optional
            The non-linearity function used in the block (e.g., `nn.ReLU`). Default is
            `None`.
        stochastic_skip : bool, optional
            Whether to use skip connections between previous top-down layer's output and
            this layer's stochastic output.
            Stochastic skip connection allows the previous layer's output has a way to
            directly reach this hierarchical
            level, hence facilitating the gradient flow during backpropagation. Default
            is `False`.
        learn_top_prior : bool
            Whether to set the top prior as learnable.
            If this is set to `False`, in the top-most layer the prior will be N(0,1).
            Otherwise, we will still have a normal distribution whose parameters will be
            learnt.
            Default is `False`.
        top_prior_param_shape : Iterable[int], optional
            The size of the tensor which expresses the mean and the variance
            of the prior for the top most layer. Default is `None`.
        retain_spatial_dims : bool, optional
            If `True`, the size of Encoder's latent space is kept to `input_image_shape`
            within the topdown layer.
            This implies that the oput spatial size equals the input spatial size.
            To achieve this, we centercrop the intermediate representation.
            Default is `False`.
        vanilla_latent_hw : Iterable[int], optional
            The shape of the latent tensor used for prediction (i.e., it influences the
            computation of restricted KL).
            Default is `None`.
        normalize_latent_factor : float, optional
            A factor used to normalize the latent tensors `q_params`.
            Specifically, normalization is done by dividing the latent tensor by this
            factor.
            Default is 1.0.
        stochastic_use_naive_exponential : bool, optional
            If `False`, in the NormalStochasticBlock2d exponentials are computed
            according
            to the alternative definition provided by `StableExponential` class.
            This should improve numerical stability in the training process.
            Default is `False`.
        analytical_kl : bool, optional
            Whether to compute the KL divergence analytically instead of by a
            single-sample Monte Carlo estimate. Default is `False`.
        res_block_type : {"bacdbacd", "bacbac"}, optional
            Layout forwarded to each residual block. Default is ``bacdbacd``.
        gate_nonlin : Callable or None, optional
            Gate activation forwarded to each residual block. ``None`` uses
            ``nonlin``. Default is ``None``.
        scale_initialisation : bool, optional
            Scale flag forwarded to each residual block. Default is False.
        resample_type : {"strided", "interpolate"}, optional
            Resampling operator forwarded to each block. Default is ``"strided"``.
        resample_each_block : bool, optional
            When True, every block resamples by ``resample_scale``. When False,
            only the first ``upsampling_steps`` blocks resample. Default is False.
        resample_scale : Sequence of int or None, optional
            Per-axis resampling factor. ``None`` uses ``conv_strides``. Default
            is ``None``.
        merge_type : {"cat", "interleave"}, optional
            How the top-down merge and the skip merger combine their inputs.
            Default is ``"cat"``.
        latent_std : {"stable_logvar", "softplus"}, optional
            How the stochastic block turns the second parameter half into a
            standard deviation. Default is ``"stable_logvar"``.
        stochastic_padding_mode : {"zeros", "reflect"}, optional
            Padding mode of the stochastic-block convolutions. Default is
            ``"zeros"``.
        crop_q_to_even : bool, optional
            When True, the stochastic block crops inference parameters to even
            spatial sizes and crops the prior to that size. Default is True.
        """
        super().__init__()

        self.is_top_layer = is_top_layer
        self.z_dim = z_dim
        self.stochastic_skip = stochastic_skip
        self.learn_top_prior = learn_top_prior
        self.retain_spatial_dims = retain_spatial_dims
        self.input_image_shape = tuple(input_image_shape[-len(conv_strides) :])
        self.latent_shape = self.input_image_shape if self.retain_spatial_dims else None
        self.normalize_latent_factor = normalize_latent_factor
        self._vanilla_latent_hw = vanilla_latent_hw  # TODO: check this, it is not used

        # Define top layer prior parameters, possibly learnable
        if is_top_layer:
            self.top_prior_params = nn.Parameter(
                torch.zeros(top_prior_param_shape), requires_grad=learn_top_prior
            )

        # Upsampling steps left to do in this layer
        ups_left = upsampling_steps or 0

        # Define deterministic top-down block, which is a sequence of deterministic
        # residual blocks with (optional) upsampling.
        block_list = []
        for _ in range(n_res_blocks):
            do_resample = False
            if resample_each_block:
                do_resample = True
            elif ups_left > 0:
                do_resample = True
                ups_left -= 1
            block_list.append(
                TopDownDeterministicResBlock(
                    c_in=n_filters,
                    c_out=n_filters,
                    conv_strides=conv_strides,
                    nonlin=nonlin,
                    upsample=do_resample,
                    dropout=dropout,
                    gated=True,
                    res_block_type=res_block_type,
                    gate_nonlin=gate_nonlin,
                    scale_initialisation=scale_initialisation,
                    resample_type=resample_type,
                    resample_scale=resample_scale,
                )
            )
        self.deterministic_block = nn.Sequential(*block_list)

        # Define stochastic block with convolutions

        self.stochastic = NormalStochasticBlock(
            c_in=n_filters,
            c_vars=z_dim,
            c_out=n_filters,
            conv_dims=len(conv_strides),
            transform_p_params=(not is_top_layer),
            vanilla_latent_hw=vanilla_latent_hw,
            use_naive_exponential=stochastic_use_naive_exponential,
            analytical_kl=analytical_kl,
            latent_std=latent_std,
            stochastic_padding_mode=stochastic_padding_mode,
            crop_q_to_even=crop_q_to_even,
        )

        if not is_top_layer:
            # Merge layer: it combines bottom-up inference and top-down
            # generative outcomes to give posterior parameters
            self.merge = MergeLayer(
                channels=n_filters,
                conv_strides=conv_strides,
                nonlin=nonlin,
                dropout=dropout,
                res_block_type=res_block_type,
                gate_nonlin=gate_nonlin,
                scale_initialisation=scale_initialisation,
                merge_type=merge_type,
            )

            # Skip connection that goes around the stochastic top-down layer
            if stochastic_skip:
                self.skip_connection_merger = MergeLayer(
                    channels=n_filters,
                    conv_strides=conv_strides,
                    nonlin=nonlin,
                    dropout=dropout,
                    res_block_type=res_block_type,
                    gate_nonlin=gate_nonlin,
                    scale_initialisation=scale_initialisation,
                    merge_type=merge_type,
                )

    def sample_from_q(
        self,
        input_: torch.Tensor,
        bu_value: torch.Tensor,
        var_clip_max: float | None = None,
        mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Method computes the latent inference distribution q(z_i|z_{i+1}).

        Used for sampling a latent tensor from it.

        Parameters
        ----------
        input_ : torch.Tensor
            The input tensor to the layer, which is the output of the top-down layer.
        bu_value : torch.Tensor
            The tensor defining the parameters /mu_q and /sigma_q computed during the
            bottom-up deterministic pass at the correspondent hierarchical layer.
        var_clip_max : float, optional
            Upper clip on the log-variance, or on the softplus input when
            ``latent_std`` is ``softplus``. Default is `None`.
        mask : Union[None, torch.Tensor], optional
            A tensor that is used to mask the sampled latent tensor. Default is `None`.

        Returns
        -------
        torch.Tensor
            The latent tensor sampled from q(z_i|z_{i+1}).
        """
        if self.is_top_layer:  # In top layer, we don't merge bu_value with p_params
            q_params = bu_value
        else:
            # NOTE: Here the assumption is that the vampprior is only applied on the top
            # layer.
            n_img_prior = None
            p_params = self.get_p_params(input_, n_img_prior)
            q_params = self.merge(bu_value, p_params)

        sample = self.stochastic.sample_from_q(q_params, var_clip_max)

        if mask:
            return sample[mask]

        return sample

    def get_p_params(
        self,
        input_: torch.Tensor | None,
        n_img_prior: int | None,
    ) -> torch.Tensor:
        """Return the parameters of the prior distribution p(z_i|z_{i+1}).

        The parameters depend on the hierarchical level of the layer:
        - if it is the topmost level, parameters are the ones of the prior.
        - else, the input from the layer above is the parameters itself.

        Parameters
        ----------
        input_ : torch.Tensor or None
            The input tensor to the layer, which is the output of the top-down layer
            above.
        n_img_prior : int or None
            The number of images to be generated from the unconditional prior
            distribution p(z_L). A 4D prior is expanded along the batch. Any
            other rank is repeated along the batch.

        Returns
        -------
        torch.Tensor
            The parameters of the prior distribution p(z_i|z_{i+1}).
        """
        # If top layer, define p_params as the ones of the prior p(z_L)
        if self.is_top_layer:
            p_params = self.top_prior_params

            if n_img_prior is not None and p_params.ndim == 4:
                p_params = p_params.expand(n_img_prior, -1, -1, -1)
            elif n_img_prior is not None:
                p_params = p_params.repeat_interleave(n_img_prior, dim=0)

        # Else the input from the layer above is p_params itself
        else:
            assert input_ is not None
            p_params = input_

        return p_params

    def forward(
        self,
        input_: Union[torch.Tensor, None] = None,
        skip_connection_input: Union[torch.Tensor, None] = None,
        inference_mode: bool = False,
        bu_value: Union[torch.Tensor, None] = None,
        n_img_prior: Union[int, None] = None,
        forced_latent: Union[torch.Tensor, None] = None,
        force_constant_output: bool = False,
        mode_pred: bool = False,
        use_uncond_mode: bool = False,
        var_clip_max: Union[float, None] = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Forward pass.

        Parameters
        ----------
        input_ : torch.Tensor, optional
            The input tensor to the layer, which is the output of the top-down layer.
            Default is `None`.
        skip_connection_input : torch.Tensor, optional
            The tensor brought by the skip connection between the current and the
            previous top-down layer.
            Default is `None`.
        inference_mode : bool, optional
            Whether the layer is in inference mode. See NOTE 2 in class description
            for more info.
            Default is `False`.
        bu_value : torch.Tensor, optional
            The tensor defining the parameters /mu_q and /sigma_q computed during the
            bottom-up deterministic pass
            at the correspondent hierarchical layer. Default is `None`.
        n_img_prior : int, optional
            The number of images to be generated from the unconditional prior
            distribution p(z_L).
            Default is `None`.
        forced_latent : torch.Tensor, optional
            A pre-defined latent tensor. If it is not `None`, than it is used as the
            actual latent tensor and,
            hence, sampling does not happen. Default is `None`.
        force_constant_output : bool, optional
            Whether to copy the first sample (and rel. distrib parameters) over the
            whole batch.
            This is used when doing experiment from the prior - q is not used.
            Default is `False`.
        mode_pred : bool, optional
            Whether the model is in prediction mode. Default is `False`.
        use_uncond_mode : bool, optional
            Whether to use the uncoditional distribution p(z) to sample latents in
            prediction mode.
        var_clip_max : float
            Upper clip on the log-variance, or on the softplus input when
            ``latent_std`` is ``softplus``.

        Returns
        -------
        tuple of (torch.Tensor, dict[str, torch.Tensor])
            The output tensor of the top-down layer and a dictionary of auxiliary
            quantities returned by the stochastic block.
        """
        # Check consistency of arguments
        inputs_none = input_ is None and skip_connection_input is None
        if self.is_top_layer and not inputs_none:
            raise ValueError("In top layer, inputs should be None")

        p_params = self.get_p_params(input_, n_img_prior)

        # Get the parameters for the latent distribution to sample from
        if inference_mode:  # TODO What's this ? reuse Fede's code?
            assert bu_value is not None
            if self.is_top_layer:
                q_params = bu_value
                if mode_pred is False:
                    assert p_params.shape[2:] == bu_value.shape[2:], (
                        "Spatial dimensions of p_params and bu_value should match. "
                        f"Instead, we got p_params={p_params.shape[2:]} and "
                        f"bu_value={bu_value.shape[2:]}."
                    )
            else:
                if use_uncond_mode:
                    q_params = p_params
                else:
                    assert p_params.shape[2:] == bu_value.shape[2:], (
                        "Spatial dimensions of p_params and bu_value should match. "
                        f"Instead, we got p_params={p_params.shape[2:]} and "
                        f"bu_value={bu_value.shape[2:]}."
                    )
                    q_params = self.merge(bu_value, p_params)
        else:  # generative mode, q is not used, we sample from p(z_i | z_{i+1})
            q_params = None

        # NOTE: Sampling is done either from q(z_i | z_{i+1}, x) or p(z_i | z_{i+1})
        # depending on the mode (hence, in practice, by checking whether q_params is
        # None).

        # Normalization of latent space parameters for stablity.
        # See Very deep VAEs generalize autoregressive models.
        if self.normalize_latent_factor and q_params is not None:
            q_params = q_params / self.normalize_latent_factor

        # Sample (and process) a latent tensor in the stochastic layer
        x, data_stoch = self.stochastic(
            p_params=p_params,
            q_params=q_params,
            forced_latent=forced_latent,
            force_constant_output=force_constant_output,
            mode_pred=mode_pred,
            use_uncond_mode=use_uncond_mode,
            var_clip_max=var_clip_max,
        )
        # Merge skip connection from previous layer
        if self.stochastic_skip and not self.is_top_layer:
            x = self.skip_connection_merger(x, skip_connection_input)
        if self.retain_spatial_dims:
            # NOTE: we assume that one topdown layer will have exactly one upscaling
            # layer.

            # NOTE: in case, in the Bottom-Up layer, LC retains spatial dimensions,
            # we have the following (see `MergeLowRes`):
            # - the "primary-flow" tensor is padded to match the low-res patch size
            #   (e.g., from 32x32 to 64x64)
            # - padded tensor is then merged with the low-res patch (concatenation
            #   along dim=1 + convolution)
            # Therefore, we need to do the symmetric operation here, that is to
            # crop `x` for the same amount we padded it in the correspondent BU layer.

            # NOTE: cropping is done to retain the shape of the input in the output.
            # Therefore we need it only in the case `x` is the same shape of the input,
            # because that's the only case in which we need to retain the shape.
            # Here, it must be strictly greater than half the input shape, which is
            # the case if and only if `x.shape == self.latent_shape`.
            assert self.latent_shape is not None
            rescale = (
                np.array((1, 2, 2)) if len(self.latent_shape) == 3 else np.array((2, 2))
            )  # TODO better way?
            new_latent_shape = tuple(np.array(self.latent_shape) // rescale)
            if x.shape[-1] > new_latent_shape[-1]:
                x = crop_img_tensor(x, new_latent_shape)
        # TODO: `retain_spatial_dims` is the same for all the TD layers.
        # How to handle the case in which we do not have LC for all layers?
        # The answer is in `self.latent_shape`, which is equal to `input_image_shape`
        # (e.g., (64, 64)) if `retain_spatial_dims` is `True`, else it is `None`.
        # Last top-down block (sequence of residual blocks w\ upsampling)
        x = self.deterministic_block(x)
        # Save some metrics that will be used in the loss computation
        keys = [
            "z",
            "kl_samplewise",
            "kl_samplewise_restricted",
            "kl_spatial",
            "kl_channelwise",
            "logprob_q",
            "qvar_max",
        ]
        data = {k: data_stoch.get(k, None) for k in keys}
        data["q_mu"] = None
        data["q_lv"] = None
        if data_stoch["q_params"] is not None:
            q_mu, q_lv = data_stoch["q_params"]
            data["q_mu"] = q_mu
            data["q_lv"] = q_lv
        return x, data
