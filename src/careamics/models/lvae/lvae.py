"""
Ladder VAE (LVAE) Model.

The current implementation is based on "Interpretable Unsupervised Diversity Denoising
and Artefact Removal, Prakash et al."
"""

from collections.abc import Sequence
from typing import Literal, Union

import numpy as np
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from careamics.models.model_utils import get_activation

from .layers import (
    BottomUpDeterministicResBlock,
    BottomUpLayer,
    GateLayer,
    TopDownDeterministicResBlock,
    TopDownLayer,
)
from .utils import Interpolate, crop_img_tensor, spatial_pad_crop


class LVAE(nn.Module):
    """
    Constructor.

    Parameters
    ----------
    input_shape : Sequence[int]
        The spatial shape of the input patch, (Z, Y, X) for 3D data or (Y, X) for 2D.
    output_channels : int
        The number of output channels.
    multiscale_count : int
        The number of scales for multiscale processing.
    z_dims : list[int]
        The dimensions of the latent space for each layer.
    n_filters : int
        The number of filters in the encoder and decoder.
    encoder_conv_strides : list[int]
        The strides for the conv layers encoder.
    decoder_conv_strides : list[int]
        The strides for the conv layers decoder.
    encoder_dropout : float
        The dropout rate for the encoder.
    decoder_dropout : float
        The dropout rate for the decoder.
    nonlinearity : str
        The nonlinearity function to use.
    predict_logvar : bool
        Whether to predict the log variance.
    encoder_blocks_per_layer : int, default=1
        The number of residual blocks per encoder layer.
    decoder_blocks_per_layer : int, default=1
        The number of residual blocks per decoder layer.
    encoder_first_conv_kernel : int, default=3
        The kernel size of the first bottom-up convolution.
    analytical_kl : bool, default=False
        Whether to compute the KL divergence analytically instead of by a single-sample
        Monte Carlo estimate.
    enable_topdown_normalize_factor : bool, default=True
        Whether to scale the inference parameters of the i-th top-down layer for depth
        stabilization. Only applied when `z_dims` holds more than 4 entries.
    gate_nonlinearity : str or None, default=None
        Name of the gate activation. ``None`` uses ``nonlinearity``.
    res_block_type : {"bacdbacd", "bacbac"}, default="bacdbacd"
        Layout of each residual block.
    scale_initialisation : bool, default=False
        For ``bacbac``, divide the residual output by the square root of the
        channel count when True.
    merge_type : {"cat", "interleave"}, default="cat"
        How a top-down merge combines its inputs. ``interleave`` alternates
        their channels.
    resample_type : {"strided", "interpolate"}, default="strided"
        Resampling operator. ``interpolate`` upsamples by interpolation and a
        1x1 convolution.
    resample_each_block : bool, default=False
        When True, every residual block in a layer resamples by the layer's
        ``downsampling``. When False, only the first blocks resample, counted
        down.
    downsampling : list of list of int or None, default=None
        Per-layer, per-axis number of halvings of one resampling. ``None``
        resamples each layer once with the convolution strides.
    latent_std : {"stable_logvar", "softplus"}, default="stable_logvar"
        How the second half of a latent parameter tensor becomes a standard
        deviation. ``softplus`` applies softplus and uses the result directly.
    stochastic_padding_mode : {"zeros", "reflect"}, default="zeros"
        Padding mode of the stochastic-block convolutions.
    crop_q_to_even : bool, default=True
        When True, crop inference parameters to even spatial sizes and crop the
        prior parameters to that size.
    var_clip_max : float or None, default=20.0
        Upper clip on the log-variance, or on the softplus input when
        ``latent_std`` is ``softplus``. ``None`` disables the clip.
    in_channels : int, default=1
        Number of input channels.
    encoder_conv_padding_mode : {"zeros", "replicate"}, default="zeros"
        ``padding_mode`` of the first bottom-up convolution.
    decoder_head : {"res_k3", "conv1x1"}, default="res_k3"
        Output head. ``res_k3`` keeps the residual stack and the kernel-3
        projection. ``conv1x1`` uses one kernel-1 convolution from
        ``n_filters`` to ``output_channels`` and does not add channels for
        ``predict_logvar``.
    spatial_pad : {"none", "multiple_of_downsample"}, default="none"
        ``multiple_of_downsample`` pads each spatial axis with zeros to a
        multiple of that axis's total downsampling factor, then crops the
        output back to the input size. The top latent keeps at least 2
        pixels with reflect stochastic padding, and an even YX size with
        ``crop_q_to_even``. The extra pixel of an odd pad or crop is on the
        high side. ``none`` does not pad.
    checkpointed : bool, default=False
        When True, bottom-up and top-down layers with an even index run under
        activation checkpointing. In training, their batch normalization
        statistics are then updated twice per step.

    Raises
    ------
    NotImplementedError
        If only 2D convolutions are supported.
    """

    def __init__(
        self,
        input_shape: Sequence[int],
        output_channels: int,
        multiscale_count: int,
        z_dims: list[int],
        n_filters: int,
        encoder_conv_strides: list[int],
        decoder_conv_strides: list[int],
        encoder_dropout: float,
        decoder_dropout: float,
        nonlinearity: str,
        predict_logvar: bool,
        encoder_blocks_per_layer: int = 1,
        decoder_blocks_per_layer: int = 1,
        encoder_first_conv_kernel: int = 3,
        analytical_kl: bool = False,
        enable_topdown_normalize_factor: bool = True,
        gate_nonlinearity: str | None = None,
        res_block_type: Literal["bacdbacd", "bacbac"] = "bacdbacd",
        scale_initialisation: bool = False,
        merge_type: Literal["cat", "interleave"] = "cat",
        resample_type: Literal["strided", "interpolate"] = "strided",
        resample_each_block: bool = False,
        downsampling: list[list[int]] | None = None,
        latent_std: Literal["stable_logvar", "softplus"] = "stable_logvar",
        stochastic_padding_mode: Literal["zeros", "reflect"] = "zeros",
        crop_q_to_even: bool = True,
        var_clip_max: float | None = 20.0,
        in_channels: int = 1,
        encoder_conv_padding_mode: Literal["zeros", "replicate"] = "zeros",
        decoder_head: Literal["res_k3", "conv1x1"] = "res_k3",
        spatial_pad: Literal["none", "multiple_of_downsample"] = "none",
        checkpointed: bool = False,
    ):
        """Constructor.

        Parameters
        ----------
        input_shape : Sequence[int]
            The spatial shape of the input patch, (Z, Y, X) for 3D or (Y, X) for 2D.
        output_channels : int
            The number of output channels.
        multiscale_count : int
            The number of scales for multiscale processing.
        z_dims : list[int]
            The dimensions of the latent space for each layer.
        n_filters : int
            The number of filters in the encoder and decoder.
        encoder_conv_strides : list[int]
            The strides for the conv layers encoder.
        decoder_conv_strides : list[int]
            The strides for the conv layers decoder.
        encoder_dropout : float
            The dropout rate for the encoder.
        decoder_dropout : float
            The dropout rate for the decoder.
        nonlinearity : str
            The nonlinearity function to use.
        predict_logvar : bool
            Whether to predict the log variance.
        encoder_blocks_per_layer : int, default=1
            The number of residual blocks per encoder layer.
        decoder_blocks_per_layer : int, default=1
            The number of residual blocks per decoder layer.
        encoder_first_conv_kernel : int, default=3
            The kernel size of the first bottom-up convolution.
        analytical_kl : bool, default=False
            Whether to compute the KL divergence analytically instead of by a
            single-sample Monte Carlo estimate.
        enable_topdown_normalize_factor : bool, default=True
            Whether to scale the inference parameters of the i-th top-down layer
            for depth stabilization. Only applied when `z_dims` holds more than
            4 entries.
        gate_nonlinearity : str or None, default=None
            Name of the gate activation. ``None`` uses ``nonlinearity``.
        res_block_type : {"bacdbacd", "bacbac"}, default="bacdbacd"
            Layout of each residual block.
        scale_initialisation : bool, default=False
            For ``bacbac``, divide the residual output by the square root of the
            channel count when True.
        merge_type : {"cat", "interleave"}, default="cat"
            How a top-down merge combines its inputs. ``interleave`` alternates
            their channels.
        resample_type : {"strided", "interpolate"}, default="strided"
            Resampling operator. ``interpolate`` upsamples by interpolation and a
            1x1 convolution.
        resample_each_block : bool, default=False
            When True, every residual block in a layer resamples by the layer's
            ``downsampling``. When False, only the first blocks resample,
            counted down.
        downsampling : list of list of int or None, default=None
            Per-layer, per-axis number of halvings of one resampling. ``None``
            resamples each layer once with the convolution strides.
        latent_std : {"stable_logvar", "softplus"}
            How the second half of a latent parameter tensor becomes a
            standard deviation. Default is ``stable_logvar``. ``softplus``
            applies softplus and uses the result directly.
        stochastic_padding_mode : {"zeros", "reflect"}, default="zeros"
            Padding mode of the stochastic-block convolutions.
        crop_q_to_even : bool, default=True
            When True, crop inference parameters to even spatial sizes and crop
            the prior parameters to that size.
        var_clip_max : float or None, default=20.0
            Upper clip on the log-variance, or on the softplus input when
            ``latent_std`` is ``softplus``. ``None`` disables the clip.
        in_channels : int, default=1
            Number of input channels.
        encoder_conv_padding_mode : {"zeros", "replicate"}, default="zeros"
            ``padding_mode`` of the first bottom-up convolution.
        decoder_head : {"res_k3", "conv1x1"}, default="res_k3"
            Output head. ``res_k3`` keeps the residual stack and the kernel-3
            projection. ``conv1x1`` uses one kernel-1 convolution from
            ``n_filters`` to ``output_channels`` and does not add channels for
            ``predict_logvar``.
        spatial_pad : {"none", "multiple_of_downsample"}, default="none"
            ``multiple_of_downsample`` pads each spatial axis with zeros to a
            multiple of that axis's total downsampling factor, then crops the
            output back to the input size. The top latent keeps at least 2
            pixels with reflect stochastic padding, and an even YX size with
            ``crop_q_to_even``. The extra pixel of an odd pad or crop is on the
            high side. ``none`` does not pad.
        checkpointed : bool, default=False
            When True, bottom-up and top-down layers with an even index run
            under activation checkpointing. In training, their batch
            normalization statistics are then updated twice per step.
        """
        super().__init__()

        # -------------------------------------------------------
        # Customizable attributes
        self.image_size = input_shape
        """Input image size. (Z, Y, X) or (Y, X) if the data is 2D."""
        self.target_ch = output_channels
        self.encoder_conv_strides = encoder_conv_strides
        self.decoder_conv_strides = decoder_conv_strides
        self._multiscale_count = multiscale_count
        self.z_dims = z_dims
        self.n_filters = n_filters
        self.encoder_dropout = encoder_dropout
        self.decoder_dropout = decoder_dropout
        self.nonlin = nonlinearity
        self.gate_nonlinearity = gate_nonlinearity
        self.res_block_type = res_block_type
        self.scale_initialisation = scale_initialisation
        self.merge_type = merge_type
        self.resample_type = resample_type
        self.resample_each_block = resample_each_block
        self.downsampling = downsampling
        self.predict_logvar = predict_logvar
        self.analytical_kl = analytical_kl
        self.latent_std = latent_std
        self.stochastic_padding_mode = stochastic_padding_mode
        self.crop_q_to_even = crop_q_to_even
        self.encoder_conv_padding_mode = encoder_conv_padding_mode
        self.decoder_head = decoder_head
        self.spatial_pad = spatial_pad
        self.checkpointed = checkpointed
        self.enable_topdown_normalize_factor = enable_topdown_normalize_factor
        self.encoder_first_conv_kernel = encoder_first_conv_kernel
        # -------------------------------------------------------

        # -------------------------------------------------------
        # Model attributes -> Hardcoded
        self.encoder_blocks_per_layer = encoder_blocks_per_layer
        self.decoder_blocks_per_layer = decoder_blocks_per_layer
        self.encoder_res_block_kernel = 3
        self.no_initial_downscaling = True
        self.stochastic_skip = True
        self.learn_top_prior = True
        self.mode_pred = False
        self._var_clip_max = var_clip_max
        self._stochastic_use_naive_exponential = False

        # Attributes that handle LC -> Hardcoded
        self.enable_multiscale = self._multiscale_count > 1
        self.multiscale_retain_spatial_dims = True
        self.multiscale_lowres_separate_branch = False
        self.multiscale_decoder_retain_spatial_dims = (
            self.multiscale_retain_spatial_dims and self.enable_multiscale
        )

        # Derived attributes
        self.n_layers = len(self.z_dims)

        # -------------------------------------------------------
        # Data attributes
        self.color_ch = in_channels
        self.normalized_input = True
        # -------------------------------------------------------

        # 3D related stuff
        self._mode_3D = len(self.image_size) == 3  # TODO refac
        self._model_3D_depth = self.image_size[0] if self._mode_3D else 1
        self._decoder_mode_3D = len(self.decoder_conv_strides) == 3
        if self._mode_3D and not self._decoder_mode_3D:
            assert self._model_3D_depth % 2 == 1, "3D model depth should be odd"
        assert (
            self._mode_3D is True or self._decoder_mode_3D is False
        ), "Decoder cannot be 3D when encoder is 2D"
        self._squish3d = self._mode_3D and not self._decoder_mode_3D
        self._3D_squisher = (
            None
            if not self._squish3d
            else nn.ModuleList(
                [
                    GateLayer(
                        channels=self.n_filters,
                        conv_strides=self.encoder_conv_strides,
                    )
                    for k in range(len(self.z_dims))
                ]
            )
        )
        # TODO: this bit is in the Ashesh's confusing-hacky style... Can we do better?

        # -------------------------------------------------------
        # Calculate the downsampling happening in the network
        if self.downsampling is None:
            self.downsample = [1] * self.n_layers
        else:
            self.downsample = [
                1 if self.resample_each_block or any(step > 0 for step in layer) else 0
                for layer in self.downsampling
            ]
        self.overall_downscale_factor = np.power(2, sum(self.downsample))
        if not self.no_initial_downscaling:  # by default do another downscaling
            self.overall_downscale_factor *= 2

        assert max(self.downsample) <= self.encoder_blocks_per_layer
        assert len(self.downsample) == self.n_layers
        # -------------------------------------------------------

        # -------------------------------------------------------
        ### CREATE MODEL BLOCKS
        # First bottom-up layer: change num channels + downsample by factor 2
        # unless we want to prevent this
        self.encoder_conv_op = getattr(nn, f"Conv{len(self.encoder_conv_strides)}d")
        # TODO these should be defined for all layers here ?
        self.decoder_conv_op = getattr(nn, f"Conv{len(self.decoder_conv_strides)}d")
        # TODO: would be more readable to have a derived parameters to use like
        # `conv_dims = len(self.encoder_conv_strides)` and then use `Conv{conv_dims}d`
        stride = 1 if self.no_initial_downscaling else 2
        self.first_bottom_up = self.create_first_bottom_up(stride)

        # Input Branches for Lateral Contextualization
        self.lowres_first_bottom_ups = None
        self._init_multires()

        # Other bottom-up layers
        self.bottom_up_layers = self.create_bottom_up_layers(
            self.multiscale_lowres_separate_branch
        )

        # Top-down layers
        self.top_down_layers = self.create_top_down_layers()
        if self.decoder_head == "res_k3":
            self.final_top_down = self.create_final_topdown_layer(
                not self.no_initial_downscaling
            )
            # Output layer --> Project to target_ch many channels
            logvar_ch_needed = self.predict_logvar
            self.output_layer = self.parameter_net = self.decoder_conv_op(
                self.n_filters,
                self.target_ch * (1 + logvar_ch_needed),
                kernel_size=3,
                padding=1,
            )
        else:
            self.final_top_down = self.decoder_conv_op(
                self.n_filters,
                self.target_ch,
                kernel_size=1,
            )

    ### SET OF METHODS TO CREATE MODEL BLOCKS
    def create_first_bottom_up(
        self,
        init_stride: int,
        num_res_blocks: int = 1,
    ) -> nn.Sequential:
        """
        Method creates the first bottom-up block of the Encoder.

        Its role is to perform a first image compression step.
        It is composed by a sequence of nn.Conv2d + non-linearity +
        BottomUpDeterministicResBlock (1 or more, default is 1).

        Parameters
        ----------
        init_stride : int
            The stride used by the intial Conv2d block.
        num_res_blocks : int, optional
            The number of BottomUpDeterministicResBlocks, default is 1.

        Returns
        -------
        nn.Sequential
            The first bottom-up block of the Encoder.
        """
        # From what I got from Ashesh, Z should not be touched in any case.
        nonlin = get_activation(self.nonlin)
        gate_nonlin = (
            None
            if self.gate_nonlinearity is None
            else get_activation(self.gate_nonlinearity)
        )
        conv_block = self.encoder_conv_op(
            in_channels=self.color_ch,
            out_channels=self.n_filters,
            kernel_size=self.encoder_first_conv_kernel,
            padding=self.encoder_first_conv_kernel // 2,
            stride=init_stride,
            padding_mode=self.encoder_conv_padding_mode,
        )

        modules = [conv_block, nonlin]

        for _ in range(num_res_blocks):
            modules.append(
                BottomUpDeterministicResBlock(
                    conv_strides=self.encoder_conv_strides,
                    c_in=self.n_filters,
                    c_out=self.n_filters,
                    nonlin=nonlin,
                    downsample=False,
                    dropout=self.encoder_dropout,
                    res_block_type=self.res_block_type,
                    gate_nonlin=gate_nonlin,
                    scale_initialisation=self.scale_initialisation,
                )
            )

        return nn.Sequential(*modules)

    def create_bottom_up_layers(self, lowres_separate_branch: bool) -> nn.ModuleList:
        """
        Method creates the stack of bottom-up layers of the Encoder.

        that are used to generate the so-called `bu_values`.

        NOTE:
            If `self._multiscale_count < self.n_layers`, then LC is done only in the
            first
            `self._multiscale_count` bottom-up layers (starting from the bottom).

        Parameters
        ----------
        lowres_separate_branch : bool
            Whether the residual block(s) used for encoding the low-res input are shared
            (`False`) or not (`True`) with the "same-size" residual block(s) in the
            `BottomUpLayer`'s primary flow.

        Returns
        -------
        nn.ModuleList
            The stack of bottom-up layers of the Encoder.
        """
        multiscale_lowres_size_factor = 1
        nonlin = get_activation(self.nonlin)
        gate_nonlin = (
            None
            if self.gate_nonlinearity is None
            else get_activation(self.gate_nonlinearity)
        )

        bottom_up_layers = nn.ModuleList([])
        for i in range(self.n_layers):
            # LC is applied only to the first (_multiscale_count - 1) bottom-up layers
            layer_enable_multiscale = (
                self.enable_multiscale and self._multiscale_count > i + 1
            )

            # This factor determines the factor by which the low-resolution tensor is
            # larger
            # N.B. Only used if layer_enable_multiscale == True, so we updated it only
            # in that case
            multiscale_lowres_size_factor *= 1 + int(layer_enable_multiscale)

            # TODO: check correctness of this
            if self._multiscale_count > 1:
                output_expected_shape = tuple(
                    dim // 2 ** (i + 1) for dim in self.image_size
                )
            else:
                output_expected_shape = None

            # Add bottom-up deterministic layer at level i.
            # It's a sequence of residual blocks (BottomUpDeterministicResBlock),
            # possibly with downsampling between them.
            bottom_up_layers.append(
                BottomUpLayer(
                    n_res_blocks=self.encoder_blocks_per_layer,
                    n_filters=self.n_filters,
                    downsampling_steps=self.downsample[i],
                    nonlin=nonlin,
                    conv_strides=self.encoder_conv_strides,
                    dropout=self.encoder_dropout,
                    lowres_separate_branch=lowres_separate_branch,
                    # NOTE: the global `enable_multiscale` flag is passed to every layer
                    # (not the per-layer `layer_enable_multiscale`). As a result, layers
                    # above index `_multiscale_count - 1` build
                    # `lowres_net`/`lowres_merge` modules that are never exercised
                    # (they only ever receive `lowres_x=None` and return the primary
                    # flow unchanged, so the output is identical either way). Passing
                    # `layer_enable_multiscale` would drop those unused parameters but
                    # change the `state_dict` and thus break existing checkpoints, so it
                    # is left as-is intentionally.
                    enable_multiscale=self.enable_multiscale,
                    multiscale_retain_spatial_dims=self.multiscale_retain_spatial_dims,
                    multiscale_lowres_size_factor=multiscale_lowres_size_factor,
                    decoder_retain_spatial_dims=self.multiscale_decoder_retain_spatial_dims,
                    output_expected_shape=output_expected_shape,
                    res_block_type=self.res_block_type,
                    gate_nonlin=gate_nonlin,
                    scale_initialisation=self.scale_initialisation,
                    resample_type=self.resample_type,
                    resample_each_block=self.resample_each_block,
                    resample_scale=self._layer_resample_scale(i),
                )
            )

        return bottom_up_layers

    def create_top_down_layers(self) -> nn.ModuleList:
        """
        Method creates the stack of top-down layers of the Decoder.

        In these layer the `bu`_values` from the Encoder are merged with the `p_params`
        from the previous layer
        of the Decoder to get `q_params`. Then, a stochastic layer generates a sample
        from the latent distribution
        with parameters `q_params`. Finally, this sample is fed through a
        TopDownDeterministicResBlock to
        compute the `p_params` for the layer below.

        NOTE 1:
            The algorithm for generative inference approximately works as follows:
                - p_params = output of top-down layer above
                - bu = inferred bottom-up value at this layer
                - q_params = merge(bu, p_params)
                - z = stochastic_layer(q_params)
                - (optional) get and merge skip connection from prev top-down layer
                - top-down deterministic ResNet

        NOTE 2:
            When doing unconditional generation, bu_value is not available. Hence the
            merge layer is not used, and z is sampled directly from p_params.

        Returns
        -------
        nn.ModuleList
            The stack of top-down layers of the Decoder.
        """
        top_down_layers = nn.ModuleList([])
        nonlin = get_activation(self.nonlin)
        gate_nonlin = (
            None
            if self.gate_nonlinearity is None
            else get_activation(self.gate_nonlinearity)
        )
        # NOTE: top-down layers are created starting from the bottom-most
        for i in range(self.n_layers):
            # Check if this is the top layer
            is_top = i == self.n_layers - 1

            if self.enable_topdown_normalize_factor:
                normalize_latent_factor = (
                    1 / np.sqrt(2 * (1 + i)) if len(self.z_dims) > 4 else 1.0
                )
            else:
                normalize_latent_factor = 1.0

            top_down_layers.append(
                TopDownLayer(
                    z_dim=self.z_dims[i],
                    n_res_blocks=self.decoder_blocks_per_layer,
                    n_filters=self.n_filters,
                    is_top_layer=is_top,
                    conv_strides=self.decoder_conv_strides,
                    upsampling_steps=self.downsample[i],
                    nonlin=nonlin,
                    dropout=self.decoder_dropout,
                    stochastic_skip=self.stochastic_skip,
                    learn_top_prior=self.learn_top_prior,
                    top_prior_param_shape=self.get_top_prior_param_shape(),
                    vanilla_latent_hw=self.get_latent_spatial_size(i),
                    retain_spatial_dims=self.multiscale_decoder_retain_spatial_dims,
                    input_image_shape=self.image_size,
                    normalize_latent_factor=normalize_latent_factor,
                    stochastic_use_naive_exponential=self._stochastic_use_naive_exponential,
                    analytical_kl=self.analytical_kl,
                    latent_std=self.latent_std,
                    stochastic_padding_mode=self.stochastic_padding_mode,
                    crop_q_to_even=self.crop_q_to_even,
                    res_block_type=self.res_block_type,
                    gate_nonlin=gate_nonlin,
                    scale_initialisation=self.scale_initialisation,
                    resample_type=self.resample_type,
                    resample_each_block=self.resample_each_block,
                    resample_scale=self._layer_resample_scale(i),
                    merge_type=self.merge_type,
                )
            )
        return top_down_layers

    def create_final_topdown_layer(self, upsample: bool) -> nn.Sequential:
        """Create the final top-down layer of the Decoder.

        NOTE: In this layer, (optional) upsampling is performed by bilinear
        interpolation
        instead of transposed convolution (like in other TD layers).

        Parameters
        ----------
        upsample : bool
            Whether to upsample the input of the final top-down layer
            by bilinear interpolation with `scale_factor=2`.

        Returns
        -------
        nn.Sequential
            The final top-down layer of the Decoder.
        """
        # Final top-down layer
        modules = []

        if upsample:
            modules.append(Interpolate(scale=2))

        for _i in range(self.decoder_blocks_per_layer):
            modules.append(
                TopDownDeterministicResBlock(
                    c_in=self.n_filters,
                    c_out=self.n_filters,
                    nonlin=get_activation(self.nonlin),
                    conv_strides=self.decoder_conv_strides,
                    dropout=self.decoder_dropout,
                    gated=True,
                    res_block_type=self.res_block_type,
                    gate_nonlin=(
                        None
                        if self.gate_nonlinearity is None
                        else get_activation(self.gate_nonlinearity)
                    ),
                    scale_initialisation=self.scale_initialisation,
                )
            )
        return nn.Sequential(*modules)

    def _init_multires(self) -> None:
        """
        Method defines the input block/branch to encode/compress low-res lateral inputs.

        at different hierarchical levels
        in the multiresolution approach (LC). The role of the input branches is similar
        to the one of the first bottom-up layer in the primary flow of the Encoder,
        namely to compress the lateral input image to a degree that is compatible with
        the one of the primary flow.

        NOTE 1: Each input branch consists of a sequence of Conv2d + non-linearity
        + BottomUpDeterministicResBlock. It is meaningful to observe that the
        `BottomUpDeterministicResBlock` shares the same model attributes with the blocks
        in the primary flow of the Encoder (e.g., c_in, c_out, dropout, etc. etc.).
        Moreover, it does not perform downsampling.

        NOTE 2: `_multiscale_count` attribute defines the total number of inputs to the
        bottom-up pass. In other terms if we have the input patch and n_LC additional
        lateral inputs, we will have a total of (n_LC + 1) inputs.
        """
        stride = 1 if self.no_initial_downscaling else 2
        nonlin = get_activation(self.nonlin)
        gate_nonlin = (
            None
            if self.gate_nonlinearity is None
            else get_activation(self.gate_nonlinearity)
        )

        msg = (
            f"Multiscale count ({self._multiscale_count}) should not exceed the number"
            f"of bottom up layers ({self.n_layers}) by more than 1.\n"
        )
        assert (
            self._multiscale_count <= 1 or self._multiscale_count <= 1 + self.n_layers
        ), msg  # TODO how ?

        lowres_first_bottom_ups = []
        for _ in range(1, self._multiscale_count):
            first_bottom_up = nn.Sequential(
                self.encoder_conv_op(
                    in_channels=self.color_ch,
                    out_channels=self.n_filters,
                    kernel_size=5,
                    padding="same",
                    stride=stride,
                ),
                nonlin,
                BottomUpDeterministicResBlock(
                    c_in=self.n_filters,
                    c_out=self.n_filters,
                    conv_strides=self.encoder_conv_strides,
                    nonlin=nonlin,
                    downsample=False,
                    dropout=self.encoder_dropout,
                    res_block_type=self.res_block_type,
                    gate_nonlin=gate_nonlin,
                    scale_initialisation=self.scale_initialisation,
                ),
            )
            lowres_first_bottom_ups.append(first_bottom_up)

        self.lowres_first_bottom_ups = (
            nn.ModuleList(lowres_first_bottom_ups)
            if len(lowres_first_bottom_ups)
            else None
        )

    ### SET OF FORWARD-LIKE METHODS
    def bottomup_pass(self, inp: torch.Tensor) -> list[torch.Tensor]:
        """
        Method defines the forward pass through the LVAE Encoder, the so-called.

        Bottom-Up pass.

        Parameters
        ----------
        inp : torch.Tensor
            The input tensor to the bottom-up pass of shape (B, 1+n_LC, H, W), where
            n_LC
            is the number of lateral low-res inputs used in the LC approach.
            In particular, the first channel corresponds to the input patch, while the
            remaining ones are associated to the lateral low-res inputs.

        Returns
        -------
        list[torch.Tensor]
            The `bu_values`, one deterministic tensor per bottom-up layer.
        """
        if self._multiscale_count > 1:
            x = self.first_bottom_up(inp[:, :1])
        else:
            x = self.first_bottom_up(inp)

        # Loop from bottom to top layer, store all deterministic nodes we
        # need for the top-down pass in bu_values list
        bu_values = []
        for i in range(self.n_layers):
            lowres_x = None
            if self._multiscale_count > 1 and i + 1 < inp.shape[1]:
                assert self.lowres_first_bottom_ups is not None
                lowres_x = self.lowres_first_bottom_ups[i](inp[:, i + 1 : i + 2])
            if self.checkpointed and i % 2 == 0:
                x, bu_value = checkpoint(
                    self.bottom_up_layers[i],
                    x,
                    lowres_x,
                    use_reentrant=False,
                )
            else:
                x, bu_value = self.bottom_up_layers[i](x, lowres_x=lowres_x)
            bu_values.append(bu_value)

        return bu_values

    def topdown_pass(
        self,
        bu_values: Union[torch.Tensor, None] = None,
        n_img_prior: Union[torch.Tensor, None] = None,
        constant_layers: Union[Sequence[int], None] = None,
        forced_latent: Union[list[torch.Tensor], None] = None,
        top_down_layers: Union[nn.ModuleList, None] = None,
        final_top_down_layer: Union[nn.Module, None] = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """
        Method defines the forward pass through the LVAE Decoder, the so-called.

        Top-Down pass.

        Parameters
        ----------
        bu_values : torch.Tensor, optional
            Output of the bottom-up pass. It will have values from multiple layers of
            the ladder.
        n_img_prior : optional
            When `bu_values` is `None`, `n_img_prior` indicates the number of images to
            generate
            from the prior (so bottom-up pass is not used at all here).
        constant_layers : Iterable[int], optional
            A sequence of indexes associated to the layers in which a single instance's
            z is copied over the entire batch (bottom-up path is not used, so only prior
            is used here). Set to `None` to avoid this behaviour.
        forced_latent : list[torch.Tensor], optional
            A list of tensors that are used as fixed latent variables (hence, sampling
            doesn't take place in this case).
        top_down_layers : nn.ModuleList, optional
            A list of top-down layers to use in the top-down pass. If `None`, the method
            uses the default layers defined in the constructor.
        final_top_down_layer : torch.nn.Module, optional
            The last top-down layer of the top-down pass. If `None`, the method uses the
            default layers defined in the constructor.

        Returns
        -------
        tuple of (torch.Tensor, dict[str, torch.Tensor])
            The output tensor of the top-down pass and a dictionary of auxiliary
            quantities (sampled latents, KL terms, distribution parameters, etc.).
        """
        if top_down_layers is None:
            top_down_layers = self.top_down_layers
        if final_top_down_layer is None:
            final_top_down_layer = self.final_top_down

        # Default: no layer is sampled from the distribution's mode
        if constant_layers is None:
            constant_layers = []
        prior_experiment = len(constant_layers) > 0

        # If the bottom-up inference values are not given, don't do
        # inference, sample from prior instead
        inference_mode = bu_values is not None

        # Check consistency of arguments
        if inference_mode != (n_img_prior is None):
            msg = (
                "Number of images for top-down generation has to be given "
                "if and only if we're not doing inference"
            )
            raise RuntimeError(msg)
        if inference_mode and prior_experiment:
            msg = (
                "Prior experiments (e.g. sampling from mode) are not"
                " compatible with inference mode"
            )
            raise RuntimeError(msg)

        # Sampled latent variables at each layer
        z = [None] * self.n_layers
        # KL divergence of each layer
        kl = [None] * self.n_layers
        # Kl divergence restricted, only for the LC enabled setup denoiSplit.
        kl_restricted = [None] * self.n_layers
        # mean from which z is sampled.
        q_mu = [None] * self.n_layers
        # log(var) from which z is sampled.
        q_lv = [None] * self.n_layers
        # Spatial map of KL divergence for each layer
        kl_spatial = [None] * self.n_layers
        debug_qvar_max = [None] * self.n_layers
        kl_channelwise = [None] * self.n_layers
        if forced_latent is None:
            forced_latent = [None] * self.n_layers

        # Top-down inference/generation loop
        out = None
        for i in reversed(range(self.n_layers)):
            # If available, get deterministic node from bottom-up inference
            try:
                bu_value = bu_values[i]  # type: ignore[index]
            except TypeError:
                bu_value = None

            # Whether the current layer should be sampled from the mode
            constant_out = i in constant_layers

            # Input for skip connection
            skip_input = out

            # Full top-down layer, including sampling and deterministic part
            if self.checkpointed and i % 2 == 0:
                out, aux = checkpoint(
                    top_down_layers[i],
                    out,
                    skip_input,
                    inference_mode,
                    bu_value,
                    n_img_prior,
                    forced_latent[i],
                    constant_out,
                    self.mode_pred,
                    var_clip_max=self._var_clip_max,
                    use_reentrant=False,
                )
            else:
                out, aux = top_down_layers[i](
                    input_=out,
                    skip_connection_input=skip_input,
                    inference_mode=inference_mode,
                    bu_value=bu_value,
                    n_img_prior=n_img_prior,
                    force_constant_output=constant_out,
                    forced_latent=forced_latent[i],
                    mode_pred=self.mode_pred,
                    var_clip_max=self._var_clip_max,
                )
            # Save useful variables
            z[i] = aux["z"]  # sampled variable at this layer (batch, ch, h, w)
            kl[i] = aux["kl_samplewise"]  # (batch, )
            kl_restricted[i] = aux["kl_samplewise_restricted"]
            kl_spatial[i] = aux["kl_spatial"]  # (batch, h, w)
            q_mu[i] = aux["q_mu"]
            q_lv[i] = aux["q_lv"]

            kl_channelwise[i] = aux["kl_channelwise"]
            debug_qvar_max[i] = aux["qvar_max"]

        # Final top-down layer
        out = final_top_down_layer(out)

        # Store useful variables in a dict to return them
        data = {
            "z": z,  # list of tensors with shape (batch, ch[i], h[i], w[i])
            "kl": kl,  # list of tensors with shape (batch, )
            "kl_restricted": kl_restricted,  # list of tensors with shape (batch, )
            "kl_spatial": kl_spatial,  # list of tensors w shape (batch, h[i], w[i])
            "kl_channelwise": kl_channelwise,  # list of tensors, shape (batch, ch[i])
            "q_mu": q_mu,
            "q_lv": q_lv,
            "debug_qvar_max": debug_qvar_max,
        }
        return out, data

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """
        Forward pass through the LVAE model.

        Parameters
        ----------
        x : torch.Tensor
            The input tensor of shape (B, C, [Z], Y, X). When ``spatial_pad`` is
            ``multiple_of_downsample``, each spatial axis is padded to a multiple
            of its total downsampling factor and the output is cropped back to
            this tensor's spatial size.

        Returns
        -------
        tuple of (torch.Tensor, dict[str, torch.Tensor])
            The output tensor and a dictionary of auxiliary top-down quantities.
        """
        original_size = x.size()[2:]
        if self.spatial_pad == "multiple_of_downsample":
            x = spatial_pad_crop(x, self._padded_spatial_size(original_size))
        img_size = x.size()[2:]

        # Bottom-up inference: return list of length n_layers (bottom to top)
        bu_values = self.bottomup_pass(x)

        if self._squish3d:
            assert self._3D_squisher is not None
            bu_values = [
                torch.mean(self._3D_squisher[k](bu_value), dim=2)
                for k, bu_value in enumerate(bu_values)
            ]

        # Top-down inference/generation
        out, td_data = self.topdown_pass(bu_values)

        if out.shape[-1] > img_size[-1]:
            # Restore original image size
            out = crop_img_tensor(out, img_size)

        if self.decoder_head == "res_k3":
            out = self.output_layer(out)
        if self.spatial_pad == "multiple_of_downsample":
            out = spatial_pad_crop(out, original_size[-out.ndim + 2 :])

        return out, td_data

    ### SET OF GETTERS
    def get_padded_size(self, size):
        """Return the smallest (H, W) padded size that are powers of 2.

        Parameters
        ----------
        size : Sequence[int]
            The input size, either (N, C, H, W) or (H, W).

        Returns
        -------
        list[int]
            The padded (H, W) size.
        """
        # Make size argument into (heigth, width)
        # We're only interested in the Y,X dimensions
        size = size[-2:]

        if self.multiscale_decoder_retain_spatial_dims is True:
            # In this case, we can go much more deeper and so this is not required
            # (in the way it is. ;). More work would be needed if this was to be
            # correctly implemented )
            return list(size)

        # Overall downscale factor from input to top layer (power of 2)
        dwnsc = self.overall_downscale_factor

        # Output smallest powers of 2 that are larger than current sizes
        padded_size = [((s - 1) // dwnsc + 1) * dwnsc for s in size]
        # TODO Needed for pad/crop odd sizes. Move to dataset?
        return padded_size

    def get_latent_spatial_size(self, level_idx: int):
        """Return the spatial size of the latent tensor at the given level.

        Parameters
        ----------
        level_idx : int
            The hierarchy level; 0 is the bottommost (highest-resolution) layer.

        Returns
        -------
        int
            The spatial size of the latent at that level, along the last axis when
            ``downsampling`` is set, otherwise the height (equal to the width).
        """
        if self.downsampling is not None:
            size = int(self.image_size[-1])
            repeats = self.encoder_blocks_per_layer if self.resample_each_block else 1
            for layer in self.downsampling[: level_idx + 1]:
                size //= 2 ** (layer[-1] * repeats)
            return size
        actual_downsampling = level_idx + 1
        dwnsc = 2**actual_downsampling
        sz = self.get_padded_size(self.image_size)
        h = sz[0] // dwnsc
        w = sz[1] // dwnsc
        assert h == w
        return h

    def _layer_resample_scale(self, index: int) -> list[int] | None:
        """Return the per-axis resampling factor of one layer.

        Parameters
        ----------
        index : int
            Layer index. 0 is the bottom layer.

        Returns
        -------
        list of int or None
            ``2**n`` on each spatial axis, or ``None`` when ``downsampling`` is
            unset.
        """
        if self.downsampling is None:
            return None
        return [2**step for step in self.downsampling[index]]

    def _encoder_top_spatial_size(self) -> tuple[int, ...]:
        """Return the spatial size of the top bottom-up tensor.

        Returns
        -------
        tuple of int
            Spatial size after every encoder layer's resampling.
        """
        spatial = [int(size) for size in self.image_size]
        for index in range(self.n_layers):
            scale = self._layer_resample_scale(index)
            if scale is None:
                continue
            if self.resample_each_block:
                times = self.encoder_blocks_per_layer
            else:
                times = self.downsample[index]
            for _ in range(times):
                for axis, factor in enumerate(scale):
                    spatial[axis] //= factor
        return tuple(spatial)

    def _downsampling_factors(self) -> list[int]:
        """Return the total encoder resampling factor on each spatial axis.

        ``downsampling is None`` uses one application of ``encoder_conv_strides``
        per layer. ``resample_each_block`` applies that stride once per residual
        block instead.

        Returns
        -------
        list of int
            Product of the resampling scales on each axis. Each entry is a
            power of two when every scale is a power of two.
        """
        factors = [1] * len(self.image_size)
        if self.downsampling is None:
            repeats = self.encoder_blocks_per_layer if self.resample_each_block else 1
            for axis, stride in enumerate(self.encoder_conv_strides):
                factors[axis] = int(stride) ** (self.n_layers * repeats)
            return factors

        for index, steps in enumerate(self.downsampling):
            if self.resample_each_block:
                times = self.encoder_blocks_per_layer
            else:
                times = self.downsample[index]
            for axis, step in enumerate(steps):
                factors[axis] *= 2 ** (step * times)
        return factors

    def _padded_spatial_size(self, size: Sequence[int]) -> list[int]:
        """Return the spatial size rounded up to the total downsampling factor.

        Parameters
        ----------
        size : Sequence of int
            Spatial size, one entry per axis.

        Returns
        -------
        list of int
            Size on each axis, divisible by that axis's total downsampling
            factor. The top latent has at least 2 pixels with reflect padding,
            and an even YX size when inference parameters are cropped to even
            sizes.
        """
        min_latent = 2 if self.stochastic_padding_mode == "reflect" else 1
        factors = self._downsampling_factors()
        padded = []
        for axis, (length, factor) in enumerate(zip(size, factors, strict=True)):
            n_latent = max((int(length) - 1) // factor + 1, min_latent)
            # inference parameters are cropped to even sizes in YX
            if self.crop_q_to_even and axis >= len(size) - 2 and n_latent > 1:
                n_latent += n_latent % 2
            padded.append(n_latent * factor)
        return padded

    def get_top_prior_param_shape(self, n_imgs: int = 1) -> tuple[int, ...]:
        """Compute the shape of the top-layer prior parameter tensor.

        When ``spatial_pad`` is ``multiple_of_downsample``, each spatial axis
        is the padded image size divided by that axis's total downsampling
        factor.

        Parameters
        ----------
        n_imgs : int, optional
            The number of images (batch dimension) in the prior tensor. Default is 1.

        Returns
        -------
        tuple[int, ...]
            The shape of the top prior parameter tensor (mean and log-variance stacked).
        """
        if self.spatial_pad == "multiple_of_downsample":
            factors = self._downsampling_factors()
            padded = self._padded_spatial_size(self.image_size)
            spatial = [
                size // factor for size, factor in zip(padded, factors, strict=True)
            ]
            if self.downsampling is None and not (
                self._model_3D_depth > 1 and self._decoder_mode_3D
            ):
                spatial = spatial[-2:]
            return (n_imgs, self.z_dims[-1] * 2, *spatial)
        if self.downsampling is not None:
            mu_logvar = self.z_dims[-1] * 2
            return (n_imgs, mu_logvar, *self._encoder_top_spatial_size())
        # Compute the total downscaling performed in the Encoder
        if self.multiscale_decoder_retain_spatial_dims is False:
            dwnsc = self.overall_downscale_factor
        else:
            # LC allow the encoder latents to keep the same (H, W) size at different
            # levels
            actual_downsampling = self.n_layers + 1 - self._multiscale_count
            dwnsc = 2**actual_downsampling

        h = self.image_size[-2] // dwnsc
        w = self.image_size[-1] // dwnsc
        mu_logvar = self.z_dims[-1] * 2  # mu and logvar
        top_layer_shape: tuple[int, ...] = (n_imgs, mu_logvar, h, w)
        # TODO refactor!
        if self._model_3D_depth > 1 and self._decoder_mode_3D is True:
            # TODO check if model_3D_depth is needed ?
            top_layer_shape = (n_imgs, mu_logvar, self._model_3D_depth, h, w)
        return top_layer_shape

    def reset_for_inference(self, tile_size: Sequence[int] | None = None):
        """Reconfigure the model to predict for a different input/output size.

        Parameters
        ----------
        tile_size : Sequence[int], optional
            The new spatial tile size. If `None`, the training `image_size` is kept.
        """
        self.mode_pred = True
        if tile_size is None:
            tile_size = self.image_size
        self.image_size = tile_size
        for i in range(self.n_layers):
            self.bottom_up_layers[i].output_expected_shape = tuple(
                ts // 2 ** (i + 1) for ts in tile_size
            )
            self.top_down_layers[i].latent_shape = tuple(
                tile_size[-len(self.decoder_conv_strides) :]
            )
