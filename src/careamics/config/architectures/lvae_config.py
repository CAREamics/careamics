"""LVAE Pydantic model."""

from typing import Literal, Self

from pydantic import ConfigDict, Field, field_validator, model_validator

from .architecture_config import ArchitectureConfig

NonLinearity = Literal[
    "None",
    "Sigmoid",
    "Softmax",
    "Tanh",
    "ReLU",
    "LeakyReLU",
    "ELU",
    "Mish",
]


# TODO: it is quite confusing to call this LVAEModel, as it is basically a config
class LVAEConfig(ArchitectureConfig):
    """LVAE model."""

    model_config = ConfigDict(
        validate_assignment=True, validate_default=True, extra="forbid"
    )

    architecture: Literal["LVAE"]

    input_shape: tuple[int, ...] = Field(default=(64, 64), validate_default=True)
    """Shape of the input patch (Z, Y, X) or (Y, X) if the data is 2D."""
    encoder_conv_strides: list = Field(default=[2, 2], validate_default=True)

    # TODO make this per hierarchy step ?
    decoder_conv_strides: list = Field(default=[2, 2], validate_default=True)
    """Dimensions (2D or 3D) of the convolutional layers."""

    multiscale_count: int = Field(default=1)

    # 1 - off, len(z_dims) + 1 # TODO Consider starting from 0
    z_dims: list = Field(default=[128, 128, 128, 128])
    output_channels: int = Field(default=1, ge=1)
    n_filters: int = Field(default=64, ge=8, le=1024)
    encoder_dropout: float = Field(default=0.1, ge=0.0, le=0.9)
    decoder_dropout: float = Field(default=0.1, ge=0.0, le=0.9)
    encoder_blocks_per_layer: int = Field(default=1, ge=1)
    """Number of residual blocks per encoder layer."""
    encoder_first_conv_kernel: int = Field(default=3, ge=1)
    """Kernel size of the first bottom-up convolution."""
    decoder_blocks_per_layer: int = Field(default=1, ge=1)
    """Number of residual blocks per decoder layer."""
    nonlinearity: NonLinearity = Field(
        default="ELU",
    )

    gate_nonlinearity: NonLinearity | None = None
    """Gate activation. ``None`` uses ``nonlinearity``."""

    res_block_type: Literal["bacdbacd", "bacbac"] = "bacdbacd"
    """Residual block layout. ``bacdbacd`` repeats batch norm, activation,
    convolution and dropout."""

    scale_initialisation: bool = False
    """For ``bacbac``, divide the residual output by the square root of the
    channel count when True."""

    merge_type: Literal["cat", "interleave"] = "cat"
    """How a top-down merge combines its inputs. ``cat`` concatenates channels.
    ``interleave`` alternates them."""

    resample_type: Literal["strided", "interpolate"] = "strided"
    """Resampling operator. ``strided`` uses a strided or transposed convolution.
    ``interpolate`` uses interpolation when upsampling."""

    resample_each_block: bool = False
    """When True, every residual block in a layer resamples by the layer's
    ``downsampling``, which must be set. When False, only the first blocks
    resample, counted down."""

    downsampling: list[list[int]] | None = None
    """Per-layer, per-axis number of halvings of one resampling. ``None``
    resamples each layer once with the convolution strides."""

    predict_logvar: bool = True
    """Whether to predict log-variance (pixelwise uncertainty)."""

    analytical_kl: bool = False
    """Whether to compute the KL divergence analytically instead of by a single-sample
    Monte Carlo estimate."""

    enable_topdown_normalize_factor: bool = True
    """Whether to scale the inference parameters of the i-th top-down layer for depth
    stabilization. Only applied when `z_dims` holds more than 4 entries."""

    latent_std: Literal["stable_logvar", "softplus"] = "stable_logvar"
    """How the second half of a latent parameter tensor becomes a standard
    deviation. ``stable_logvar`` uses a stable exponential of the log-variance.
    ``softplus`` applies softplus and uses the
    result as the standard deviation."""

    stochastic_padding_mode: Literal["zeros", "reflect"] = "zeros"
    """``padding_mode`` of the stochastic-block convolutions."""

    crop_q_to_even: bool = True
    """When True, crop inference parameters to even spatial sizes and crop the
    prior parameters to that size."""

    var_clip_max: float | None = 20.0
    """Upper clip on the log-variance, or on the softplus input when ``latent_std``
    is ``softplus``. ``None`` disables the clip."""

    in_channels: int = Field(default=1, ge=1)
    """Number of input channels."""

    encoder_conv_padding_mode: Literal["zeros", "replicate"] = "zeros"
    """``padding_mode`` of the first bottom-up convolution."""

    decoder_head: Literal["res_k3", "conv1x1"] = "res_k3"
    """Output head. ``res_k3`` is the residual stack and a kernel-3 projection.
    ``conv1x1`` is one kernel-1 convolution to ``output_channels``."""

    spatial_pad: Literal["none", "multiple_of_downsample"] = "none"
    """Input padding. ``multiple_of_downsample`` pads each spatial axis to a
    multiple of that axis's total downsampling factor, then crops the output back
    to the input size. The top latent keeps at least 2 pixels with reflect
    stochastic padding, and an even YX size with ``crop_q_to_even``."""

    checkpointed: bool = False
    """When True, even-indexed bottom-up and top-down layers are activation
    checkpointed. In training, their batch normalization statistics are then
    updated twice per step."""

    @field_validator("input_shape")
    @classmethod
    def validate_input_shape(cls, input_shape: list) -> list:
        """
        Validate the input shape.

        Parameters
        ----------
        input_shape : list
            Shape of the input patch.

        Returns
        -------
        list
            Validated input shape.

        Raises
        ------
        ValueError
            If the number of dimensions is not 3 or 4.
        """
        if len(input_shape) < 2 or len(input_shape) > 3:
            raise ValueError(
                f"Number of input dimensions must be 2 for 2D data 3 for 3D"
                f"(got {len(input_shape)})."
            )

        if any(s < 1 for s in input_shape):
            raise ValueError(
                f"Input shape must be greater than 1 in all dimensions"
                f"(got {input_shape})."
            )

        return input_shape

    @field_validator("n_filters")
    @classmethod
    def validate_n_filters_even(cls, n_filters: int) -> int:
        """
        Validate that num_channels_init is even.

        Parameters
        ----------
        n_filters : int
            Number of channels.

        Returns
        -------
        int
            Validated number of channels.

        Raises
        ------
        ValueError
            If the number of channels is odd.
        """
        # if odd
        if n_filters % 2 != 0:
            raise ValueError(
                f"Number of channels for the bottom layer must be even"
                f" (got {n_filters})."
            )

        return n_filters

    @field_validator("z_dims")
    def validate_z_dims(cls, z_dims: tuple) -> tuple:
        """
        Validate the z_dims.

        Parameters
        ----------
        z_dims : tuple
            Tuple of z dimensions.

        Returns
        -------
        tuple
            Validated z dimensions.

        Raises
        ------
        ValueError
            If the number of z dimensions is not 4.
        """
        if len(z_dims) < 2:
            raise ValueError(
                f"Number of z dimensions must be at least 2 (got {len(z_dims)})."
            )

        return z_dims

    @model_validator(mode="after")
    def validate_downsampling(self: Self) -> Self:
        """Validate ``downsampling`` against the number of layers.

        Returns
        -------
        Self
            The validated configuration.

        Raises
        ------
        ValueError
            If ``downsampling`` is unset and an XY size is below 64 or
            ``resample_each_block`` is True. If ``downsampling`` is set and its
            length is not the number of layers, an entry does not have one value
            per spatial axis, a value is negative, ``multiscale_count`` is above 1,
            the encoder and decoder have a different number of spatial axes, or
            ``resample_each_block`` is used with different encoder and decoder
            block counts. Without ``spatial_pad``, also if the input shape is not
            divisible by the total downsampling or, with ``crop_q_to_even``, the top
            latent has an odd YX size above 1.
        """
        if self.downsampling is None:
            if any(s < 64 for s in self.input_shape[-2:]):
                raise ValueError(
                    f"Input shape must be greater or equal to 64 in XY dimensions"
                    f"(got {self.input_shape})."
                )
            if self.resample_each_block:
                raise ValueError("`resample_each_block` requires `downsampling`.")
            return self
        if len(self.downsampling) != len(self.z_dims):
            raise ValueError(
                "downsampling must have one entry per layer "
                f"(got {len(self.downsampling)} for {len(self.z_dims)} layers)."
            )
        n_dims = len(self.input_shape)
        if any(len(layer) != n_dims for layer in self.downsampling):
            raise ValueError(
                f"Each `downsampling` entry must have {n_dims} values, one per "
                f"spatial axis (got {self.downsampling})."
            )
        if self.multiscale_count > 1:
            raise ValueError("`downsampling` requires `multiscale_count=1`.")
        if any(step < 0 for layer in self.downsampling for step in layer):
            raise ValueError(
                f"downsampling entries must be non-negative (got {self.downsampling})."
            )
        if len(self.encoder_conv_strides) != len(self.decoder_conv_strides):
            raise ValueError(
                "`downsampling` requires the encoder and decoder to have the same "
                "number of spatial axes."
            )
        if (
            self.resample_each_block
            and self.encoder_blocks_per_layer != self.decoder_blocks_per_layer
        ):
            raise ValueError(
                "`resample_each_block` requires the same number of encoder and "
                "decoder blocks per layer."
            )
        repeats = self.encoder_blocks_per_layer if self.resample_each_block else 1
        factors = [
            2 ** (repeats * sum(layer[axis] for layer in self.downsampling))
            for axis in range(n_dims)
        ]
        if self.spatial_pad != "none":
            return self
        if any(
            size % factor
            for size, factor in zip(self.input_shape, factors, strict=True)
        ):
            raise ValueError(
                f"Input shape {self.input_shape} must be divisible by the total "
                f"downsampling {factors} on each axis."
            )
        top = [
            size // factor
            for size, factor in zip(self.input_shape, factors, strict=True)
        ]
        # inference parameters are cropped to even sizes in YX
        if self.crop_q_to_even and any(size > 1 and size % 2 for size in top[-2:]):
            raise ValueError(
                f"Input shape {self.input_shape} gives a top latent of size {top}, "
                f"whose YX sizes must be 1 or even."
            )
        return self

    @model_validator(mode="after")
    def validate_head_and_channels(self: Self) -> Self:
        """Validate the decoder head, the input channels and the padding.

        Returns
        -------
        Self
            The validated configuration.

        Raises
        ------
        ValueError
            If ``decoder_head`` is ``conv1x1`` and ``predict_logvar`` is True, if
            ``in_channels`` and ``multiscale_count`` are both above 1, or if
            ``spatial_pad`` is set with ``multiscale_count`` above 1.
        """
        if self.decoder_head == "conv1x1" and self.predict_logvar:
            raise ValueError(
                "`decoder_head='conv1x1'` requires `predict_logvar=False`."
            )
        if self.in_channels > 1 and self.multiscale_count > 1:
            raise ValueError("Lateral context requires `in_channels=1`.")
        if self.spatial_pad != "none" and self.multiscale_count > 1:
            raise ValueError("`spatial_pad` requires `multiscale_count=1`.")
        return self

    def set_3D(self, is_3D: bool) -> None:
        """
        Set 3D model by setting the `conv_dims` parameters.

        Parameters
        ----------
        is_3D : bool
            Whether the algorithm is 3D or not.
        """
        if is_3D:
            self.conv_dims = 3
        else:
            self.conv_dims = 2

    def is_3D(self) -> bool:
        """
        Return whether the model is 3D or not.

        Returns
        -------
        bool
            Whether the model is 3D or not.
        """
        return len(self.input_shape) == 3

    def get_num_input_channels(self) -> int:
        """
        Get the number of input channels.

        Returns
        -------
        int
            Number of input channels.
        """
        return self.in_channels

    def get_num_output_channels(self) -> int:
        """
        Get the number of output channels.

        Returns
        -------
        int
            Number of output channels.
        """
        return self.output_channels

    def uses_batch_norm(self) -> bool:
        """
        Return whether the model uses batch normalization.

        LVAE models do not use batch normalization.

        Returns
        -------
        bool
            Always ``False``.
        """
        return False
