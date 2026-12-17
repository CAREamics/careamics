"""COSDD direct denoiser.

The network layout is adapted from (https://github.com/krulllab/COSDD,
`models/unet.py`), MIT License, Copyright (c) 2019 Andrea Dittadi.
"""

from collections.abc import Sequence

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from careamics.models.lvae.layers import (
    BottomUpDeterministicResBlock,
    MergeLayer,
    TopDownDeterministicResBlock,
)
from careamics.models.lvae.utils import spatial_pad_crop


class DirectDenoiser(nn.Module):
    """Deterministic Ladder VAE that predicts a denoised image.

    The input is padded so that every spatial axis is divisible by that axis's
    total downsampling factor, and the output is cropped back to the input size.
    Each layer holds one residual block. Top-down skip connections are always
    used. The number of spatial dimensions is the length of a downsampling row.

    Parameters
    ----------
    in_channels : int
        Number of colour channels. The output has the same number.
    n_filters : int
        Number of channels in the hidden layers.
    n_layers : int
        Number of bottom-up and top-down layers.
    downsampling : Sequence of Sequence of int
        Binary downsampling per layer and spatial axis, of shape
        ``(n_layers, dimensions)``. ``1`` halves that axis.
    checkpointed : bool, default=False
        Whether even-indexed bottom-up and top-down layers are activation
        checkpointed. In training, their batch normalization statistics are then
        updated twice per step.
    """

    def __init__(
        self,
        in_channels: int,
        n_filters: int,
        n_layers: int,
        downsampling: Sequence[Sequence[int]],
        checkpointed: bool = False,
    ) -> None:
        """Constructor.

        Parameters
        ----------
        in_channels : int
            Number of colour channels. The output has the same number.
        n_filters : int
            Number of channels in the hidden layers.
        n_layers : int
            Number of bottom-up and top-down layers.
        downsampling : Sequence of Sequence of int
            Binary downsampling per layer and spatial axis, of shape
            ``(n_layers, dimensions)``. ``1`` halves that axis.
        checkpointed : bool, default=False
            Whether even-indexed bottom-up and top-down layers are activation
            checkpointed.
        """
        super().__init__()
        self.n_layers = n_layers
        self.checkpointed = checkpointed

        dimensions = len(downsampling[0])
        self.n_downsample = [0 for _ in range(dimensions)]
        for steps in downsampling:
            for axis, step in enumerate(steps):
                self.n_downsample[axis] += step

        conv = getattr(nn, f"Conv{dimensions}d")
        self.first_bottom_up = nn.Sequential(
            conv(in_channels, n_filters, 5, padding=2, padding_mode="replicate"),
            nn.Mish(),
            _bottom_up_block(n_filters, dimensions, gated=False),
        )

        self.bottom_up_layers = nn.ModuleList()
        self.top_down_layers = nn.ModuleList()
        for i in range(n_layers):
            scale = [2**step for step in downsampling[i]]
            self.bottom_up_layers.append(
                _bottom_up_block(n_filters, dimensions, scale, gated=True)
            )
            self.top_down_layers.append(
                _DirectTopDown(
                    n_filters=n_filters,
                    resample_scale=scale,
                    is_top_layer=i == n_layers - 1,
                    dimensions=dimensions,
                )
            )

        self.final_top_down = conv(n_filters, in_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict the denoised image.

        Parameters
        ----------
        x : torch.Tensor
            Noisy image, shape ``(N, C, *spatial)``.

        Returns
        -------
        torch.Tensor
            Denoised image, shape ``(N, C, *spatial)``.
        """
        x_size = x.size()[2:]
        x = spatial_pad_crop(x, _padded_size(x_size, self.n_downsample))
        output = self.topdown_pass(self.bottomup_pass(x))
        return spatial_pad_crop(output, x_size)

    def bottomup_pass(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Compute the bottom-up value of each layer.

        Parameters
        ----------
        x : torch.Tensor
            Padded input, shape ``(N, C, *spatial)``.

        Returns
        -------
        list of torch.Tensor
            Bottom-up values, from the first layer to the top layer.
        """
        x = self.first_bottom_up(x)
        bu_values: list[torch.Tensor] = []
        for i in range(self.n_layers):
            layer = self.bottom_up_layers[i]
            if i % 2 == 0 and self.checkpointed:
                x = checkpoint(layer, x, use_reentrant=False)
            else:
                x = layer(x)
            bu_values.append(x)
        return bu_values

    def topdown_pass(self, bu_values: Sequence[torch.Tensor]) -> torch.Tensor:
        """Compute the top-down pass and the pointwise output convolution.

        Parameters
        ----------
        bu_values : Sequence of torch.Tensor
            Bottom-up value of each layer.

        Returns
        -------
        torch.Tensor
            Network output at the padded spatial size.
        """
        out: torch.Tensor | None = None
        for i in reversed(range(self.n_layers)):
            skip_input = out
            layer = self.top_down_layers[i]
            if i % 2 == 0 and self.checkpointed:
                out = checkpoint(
                    layer,
                    out,
                    skip_input,
                    bu_values[i],
                    use_reentrant=False,
                )
            else:
                out = layer(out, skip_input, bu_values[i])
        assert out is not None
        return self.final_top_down(out)


class _DirectTopDown(nn.Module):
    """One deterministic top-down layer.

    The top layer upsamples its bottom-up value. Every other layer merges that
    value with the output of the layer above, merges the skip connection, then
    upsamples.

    Parameters
    ----------
    n_filters : int
        Number of channels.
    resample_scale : Sequence of int
        Upsampling factor along each spatial axis.
    is_top_layer : bool
        Whether this is the top layer.
    dimensions : int
        Number of spatial dimensions.
    """

    def __init__(
        self,
        n_filters: int,
        resample_scale: Sequence[int],
        is_top_layer: bool,
        dimensions: int,
    ) -> None:
        """Constructor.

        Parameters
        ----------
        n_filters : int
            Number of channels.
        resample_scale : Sequence of int
            Upsampling factor along each spatial axis.
        is_top_layer : bool
            Whether this is the top layer.
        dimensions : int
            Number of spatial dimensions.
        """
        super().__init__()
        self.is_top_layer = is_top_layer
        conv_strides = (1,) * dimensions
        self.blocks = nn.Sequential(
            TopDownDeterministicResBlock(
                c_in=n_filters,
                c_out=n_filters,
                conv_strides=conv_strides,
                dropout=0.0,
                nonlin=nn.Mish(),
                upsample=True,
                gated=True,
                res_block_type="bacbac",
                gate_nonlin=nn.Tanh(),
                scale_initialisation=False,
                resample_type="interpolate",
                resample_scale=resample_scale,
            )
        )
        if not is_top_layer:
            self.merge = _merge(n_filters, conv_strides)
            self.skip_connection_merger = _merge(n_filters, conv_strides)

    def forward(
        self,
        input_: torch.Tensor | None,
        skip_connection_input: torch.Tensor | None,
        bu_value: torch.Tensor,
    ) -> torch.Tensor:
        """Apply the layer.

        Parameters
        ----------
        input_ : torch.Tensor or None
            Output of the layer above. ``None`` on the top layer.
        skip_connection_input : torch.Tensor or None
            Skip connection from the layer above. ``None`` on the top layer.
        bu_value : torch.Tensor
            Bottom-up value at this layer.

        Returns
        -------
        torch.Tensor
            Output of the layer.
        """
        if self.is_top_layer:
            output = bu_value
        else:
            output = self.merge(bu_value, input_)
            output = self.skip_connection_merger(output, skip_connection_input)
        return self.blocks(output)


def _bottom_up_block(
    n_filters: int,
    dimensions: int,
    resample_scale: Sequence[int] | None = None,
    *,
    gated: bool,
) -> BottomUpDeterministicResBlock:
    """Build one bottom-up residual block.

    Parameters
    ----------
    n_filters : int
        Number of input and output channels.
    dimensions : int
        Number of spatial dimensions.
    resample_scale : Sequence of int or None, optional
        Per-axis stride of the downsampling convolution. ``None`` keeps the
        spatial size. Default is ``None``.
    gated : bool
        Whether the residual block ends with a gate.

    Returns
    -------
    BottomUpDeterministicResBlock
        The residual block.
    """
    return BottomUpDeterministicResBlock(
        c_in=n_filters,
        c_out=n_filters,
        conv_strides=(1,) * dimensions,
        dropout=0.0,
        nonlin=nn.Mish(),
        downsample=resample_scale is not None,
        gated=gated,
        res_block_type="bacbac",
        gate_nonlin=nn.Tanh(),
        scale_initialisation=False,
        resample_scale=resample_scale,
    )


def _merge(n_filters: int, conv_strides: Sequence[int]) -> MergeLayer:
    """Return a merge that interleaves two tensors along the channel axis.

    Parameters
    ----------
    n_filters : int
        Number of channels of each input and of the output.
    conv_strides : Sequence of int
        Strides that select the convolution dimensionality.

    Returns
    -------
    MergeLayer
        The merge layer.
    """
    return MergeLayer(
        channels=n_filters,
        dropout=0.0,
        conv_strides=conv_strides,
        nonlin=nn.Mish(),
        res_block_type="bacbac",
        gate_nonlin=nn.Tanh(),
        scale_initialisation=False,
        merge_type="interleave",
    )


def _padded_size(size: Sequence[int], n_downsample: Sequence[int]) -> list[int]:
    """Return the spatial size padded up to the total downsampling factor.

    Parameters
    ----------
    size : Sequence of int
        Spatial size.
    n_downsample : Sequence of int
        Number of halvings along each spatial axis.

    Returns
    -------
    list of int
        Size divisible by ``2**n_downsample`` on each axis.
    """
    factors = [2**step for step in n_downsample]
    return [
        ((length - 1) // factor + 1) * factor
        for length, factor in zip(size, factors, strict=True)
    ]
