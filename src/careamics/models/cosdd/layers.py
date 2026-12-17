"""COSDD autoregressive decoder building blocks.

Ported from (https://github.com/krulllab/COSDD, `models/nn.py`), MIT License,
Copyright (c) 2023 krulllab.
"""

from collections.abc import Callable, Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from .utils import Rotate90


class Conv(nn.Module):
    """Convolutional layer for 1, 2, or 3D data.

    Same arguments as `nn.ConvXd`, but the dimensionality of the data is passed as an
    argument.

    Parameters
    ----------
    in_channels : int
        Number of input channels.
    out_channels : int
        Number of output channels.
    kernel_size : int or Sequence of int
        Size of the convolutional kernel.
    stride : int or Sequence of int, default=1
        Stride of the convolution.
    padding : int or Sequence of int, default=0
        Padding added to the input.
    dilation : int or Sequence of int, default=1
        Spacing between kernel elements.
    groups : int, default=1
        Number of blocked connections from input to output channels.
    bias : bool, default=True
        Whether to add a learnable bias.
    padding_mode : str, default="zeros"
        Padding mode.
    dimensions : int, default=2
        Dimensionality of the data (1, 2 or 3).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | Sequence[int],
        stride: int | Sequence[int] = 1,
        padding: int | Sequence[int] = 0,
        dilation: int | Sequence[int] = 1,
        groups: int = 1,
        bias: bool = True,
        padding_mode: str = "zeros",
        dimensions: int = 2,
    ) -> None:
        """Constructor.

        Parameters
        ----------
        in_channels : int
            Number of input channels.
        out_channels : int
            Number of output channels.
        kernel_size : int or Sequence of int
            Size of the convolutional kernel.
        stride : int or Sequence of int, default=1
            Stride of the convolution.
        padding : int or Sequence of int, default=0
            Padding added to the input.
        dilation : int or Sequence of int, default=1
            Spacing between kernel elements.
        groups : int, default=1
            Number of blocked connections from input to output channels.
        bias : bool, default=True
            Whether to add a learnable bias.
        padding_mode : str, default="zeros"
            Padding mode.
        dimensions : int, default=2
            Dimensionality of the data (1, 2 or 3).
        """
        super().__init__()
        self.args: dict[str, Any] = {
            "in_channels": in_channels,
            "out_channels": out_channels,
            "kernel_size": kernel_size,
            "stride": stride,
            "padding": padding,
            "dilation": dilation,
            "groups": groups,
            "bias": bias,
            "padding_mode": padding_mode,
        }
        conv = getattr(nn, f"Conv{dimensions}d")
        self.conv: nn.Module = conv(**self.args)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the convolution.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor.

        Returns
        -------
        torch.Tensor
            Output tensor.
        """
        return self.conv(x)


class ShiftedConv(nn.Module):
    """Convolutional layer with receptive field shifted left on the last dimension.

    The kernel spans only the last dimension.

    Parameters
    ----------
    in_channels : int
        Number of input channels.
    out_channels : int
        Number of output channels.
    kernel_size : int
        Size of the convolutional kernel.
    dilation : int, default=1
        Dilation rate of the convolutional kernel.
    groups : int, default=1
        Number of groups for grouped convolution.
    first : bool, default=False
        Whether this is the first layer in the network, in which case the centre
        pixel is masked.
    dimensions : int, default=2
        Dimensionality of the data (1, 2 or 3).
    """

    kernel_mask: torch.Tensor

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int = 1,
        groups: int = 1,
        first: bool = False,
        dimensions: int = 2,
    ) -> None:
        """Constructor.

        Parameters
        ----------
        in_channels : int
            Number of input channels.
        out_channels : int
            Number of output channels.
        kernel_size : int
            Size of the convolutional kernel.
        dilation : int, default=1
            Dilation rate of the convolutional kernel.
        groups : int, default=1
            Number of groups for grouped convolution.
        first : bool, default=False
            Whether this is the first layer in the network, in which case the centre
            pixel is masked.
        dimensions : int, default=2
            Dimensionality of the data (1, 2 or 3).
        """
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.groups = groups
        self.first = first

        shift = dilation * (kernel_size - 1)
        self.padding = (shift, 0)

        kernel_shape = [1] * (dimensions - 1) + [self.kernel_size]
        self.conv = Conv(
            self.in_channels,
            self.out_channels,
            kernel_shape,
            dilation=self.dilation,
            groups=self.groups,
            dimensions=dimensions,
        )

        kernel_mask = torch.ones((1, 1, *kernel_shape))
        if self.first:
            kernel_mask[..., -1] = 0
        self.register_buffer("kernel_mask", kernel_mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the shifted convolution.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor.

        Returns
        -------
        torch.Tensor
            Output tensor.
        """
        x = F.pad(x, self.padding)
        self.conv.conv.weight.data *= self.kernel_mask
        x = self.conv(x)
        return x


class PixelCNNBlock(nn.Module):
    """Residual block for the autoregressive CNN.

    Uses `ShiftedConv` layers for the main convolutional layers and conditions on a
    tensor with the same spatial shape as the input.

    Parameters
    ----------
    in_channels : int
        Number of input channels.
    out_channels : int
        Number of output channels.
    s_code_channels : int
        Number of channels in the conditioning signal code.
    kernel_size : int
        Size of the convolutional kernel.
    dilation : int, default=1
        Dilation rate of the convolutional kernel.
    groups : int, default=1
        Number of groups for grouped convolution.
    gated : bool, default=False
        Whether to use gated activations.
    first : bool, default=False
        Whether this is the first layer in the network, in which case the centre
        pixel is masked.
    dimensions : int, default=2
        Dimensionality of the data (1, 2 or 3).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        s_code_channels: int,
        kernel_size: int,
        dilation: int = 1,
        groups: int = 1,
        gated: bool = False,
        first: bool = False,
        dimensions: int = 2,
    ) -> None:
        """Constructor.

        Parameters
        ----------
        in_channels : int
            Number of input channels.
        out_channels : int
            Number of output channels.
        s_code_channels : int
            Number of channels in the conditioning signal code.
        kernel_size : int
            Size of the convolutional kernel.
        dilation : int, default=1
            Dilation rate of the convolutional kernel.
        groups : int, default=1
            Number of groups for grouped convolution.
        gated : bool, default=False
            Whether to use gated activations.
        first : bool, default=False
            Whether this is the first layer in the network, in which case the centre
            pixel is masked.
        dimensions : int, default=2
            Dimensionality of the data (1, 2 or 3).
        """
        super().__init__()
        mid_channels = out_channels * 2 if gated else out_channels

        self.in_conv = ShiftedConv(
            in_channels,
            mid_channels,
            kernel_size,
            dilation=dilation,
            groups=groups,
            first=first,
            dimensions=dimensions,
        )
        self.s_conv = Conv(s_code_channels, mid_channels, 1, dimensions=dimensions)
        self.act_fn: Callable[[torch.Tensor], torch.Tensor]
        if gated:
            self.act_fn = _gated_activation
        else:
            self.act_fn = nn.ReLU()
        self.out_conv = Conv(
            out_channels, out_channels, 1, groups=groups, dimensions=dimensions
        )

        self.do_skip = out_channels == in_channels and not first

    def forward(
        self, x: torch.Tensor, s_code: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply the PixelCNN block.

        The conditioning tensor is returned unchanged to match the signature of the
        other layers used in the PixelCNN.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor.
        s_code : torch.Tensor
            Conditioning tensor.

        Returns
        -------
        torch.Tensor
            Output tensor.
        torch.Tensor
            Conditioning tensor.
        """
        feat = self.in_conv(x) + self.s_conv(s_code)
        feat = self.act_fn(feat)
        out = self.out_conv(feat)

        if self.do_skip:
            out = out + x

        return out, s_code


def _gated_activation(x: torch.Tensor) -> torch.Tensor:
    """Gated activation (A. Oord 2016).

    Parameters
    ----------
    x : torch.Tensor
        Input tensor with an even number of channels.

    Returns
    -------
    torch.Tensor
        Output tensor with half the number of channels.
    """
    return torch.tanh(x[:, 0::2]) * torch.sigmoid(x[:, 1::2])


class PixelCNNLayers(nn.Module):
    """Layers of the autoregressive CNN.

    Used to model spatially correlated noise in the input tensor. Noise can be
    correlated along either the x, y or z axis. The input tensor is rotated to align
    the noise with the x axis. Noise is assumed not to be correlated along the
    channel axis, which is enforced by grouped convolutions.

    Parameters
    ----------
    colour_channels : int
        Number of input channels.
    s_code_channels : int
        Number of channels in the conditioning tensor.
    kernel_size : int
        Size of the convolutional kernel.
    n_filters : int
        Number of filters in the convolutional layers.
    n_layers : int
        Number of layers in the PixelCNN.
    direction : {"x", "y", "z", "none"}, default="x"
        Axis along which noise is correlated.
    gated : bool, default=False
        Whether to use gated activations.
    checkpointed : bool, default=False
        Whether to use activation checkpointing in the forward pass.
    dimensions : int, default=2
        Dimensionality of the data (1, 2 or 3).
    """

    def __init__(
        self,
        colour_channels: int,
        s_code_channels: int,
        kernel_size: int,
        n_filters: int,
        n_layers: int,
        direction: str = "x",
        gated: bool = False,
        checkpointed: bool = False,
        dimensions: int = 2,
    ) -> None:
        """Constructor.

        Parameters
        ----------
        colour_channels : int
            Number of input channels.
        s_code_channels : int
            Number of channels in the conditioning tensor.
        kernel_size : int
            Size of the convolutional kernel.
        n_filters : int
            Number of filters in the convolutional layers.
        n_layers : int
            Number of layers in the PixelCNN.
        direction : {"x", "y", "z", "none"}, default="x"
            Axis along which noise is correlated.
        gated : bool, default=False
            Whether to use gated activations.
        checkpointed : bool, default=False
            Whether to use activation checkpointing in the forward pass.
        dimensions : int, default=2
            Dimensionality of the data (1, 2 or 3).
        """
        super().__init__()
        self.checkpointed = checkpointed

        middle_layer = n_layers // 2 + n_layers % 2

        self.layers = nn.ModuleList()
        if direction == "y":
            self.layers.append(Rotate90(k=1, dims=[-2, -1]))
        elif direction == "z":
            self.layers.append(Rotate90(k=1, dims=[-3, -1]))
        elif direction not in ("x", "none"):
            raise ValueError(
                f"Direction {direction} not supported. Use 'x', 'y', 'z' or 'none'"
            )

        groups = colour_channels
        for i in range(n_layers):
            c_in = colour_channels if i == 0 else n_filters
            first = i == 0
            dilation = 2**i if i < middle_layer else 2 ** (n_layers - i - 1)

            self.layers.append(
                PixelCNNBlock(
                    in_channels=c_in,
                    out_channels=n_filters,
                    s_code_channels=s_code_channels,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    groups=groups,
                    gated=gated,
                    first=first,
                    dimensions=dimensions,
                )
            )
            self.layers.append(
                PixelCNNBlock(
                    in_channels=n_filters,
                    out_channels=n_filters,
                    s_code_channels=s_code_channels,
                    kernel_size=kernel_size,
                    groups=groups,
                    gated=gated,
                    dimensions=dimensions,
                )
            )

        if direction == "y":
            self.layers.append(Rotate90(k=-1, dims=[-2, -1]))
        elif direction == "z":
            self.layers.append(Rotate90(k=-1, dims=[-3, -1]))

    def forward(self, x: torch.Tensor, s_code: torch.Tensor) -> torch.Tensor:
        """Apply the PixelCNN layers.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor.
        s_code : torch.Tensor
            Conditioning tensor.

        Returns
        -------
        torch.Tensor
            Output tensor.
        """
        for i, layer in enumerate(self.layers):
            if i % 2 == 0 and self.checkpointed:
                x, s_code = checkpoint(  # type: ignore[misc]
                    layer,
                    x,
                    s_code,
                    use_reentrant=False,
                )
            else:
                x, s_code = layer(x, s_code)
        return x
