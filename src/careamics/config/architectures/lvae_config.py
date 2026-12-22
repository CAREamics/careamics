"""LVAE Pydantic model."""

from typing import Literal, Self

from pydantic import ConfigDict, Field, field_validator, model_validator

from .architecture_config import ArchitectureConfig


class LVAEConfig(ArchitectureConfig):
    """LVAE model."""

    model_config = ConfigDict(
        validate_assignment=True, validate_default=True, extra="forbid"
    )

    architecture: Literal["LVAE"]
    """Name of the architecture."""

    input_shape: tuple[int, ...] = Field(default=(64, 64), validate_default=True)
    """Shape of the input patch (Z, Y, X) or (Y, X) if the data is 2D."""

    encoder_conv_strides: list = Field(default=[2, 2], validate_default=True)
    """Strides of the encoder convolutions, its length (2 or 3) sets the
    dimensionality of the encoder convolutions."""

    # TODO make this per hierarchy step ?
    decoder_conv_strides: list = Field(default=[2, 2], validate_default=True)
    """Strides of the decoder convolutions, its length (2 or 3) sets the
    dimensionality of the decoder convolutions."""

    multiscale_count: int = Field(default=1)
    """Number of input scales used as lateral contextual inputs, `1` disables
    multiscale processing and the maximum is `len(z_dims) + 1`."""

    # TODO Consider starting multiscale_count from 0
    z_dims: list = Field(default=[128, 128, 128, 128])
    """Latent space dimension of each hierarchical level, its length sets the number
    of levels."""

    in_channels: int = Field(default=1, ge=1)
    """Number of input channels. Must be 1 when `multiscale_count` is greater than
    1."""

    output_channels: int = Field(default=1, ge=1)
    """Number of output channels."""

    n_filters: int = Field(default=64, ge=8, le=1024)
    """Number of filters in the encoder and decoder convolutions."""

    encoder_dropout: float = Field(default=0.1, ge=0.0, le=0.9)
    """Dropout rate in the encoder."""

    decoder_dropout: float = Field(default=0.1, ge=0.0, le=0.9)
    """Dropout rate in the decoder."""

    encoder_blocks_per_layer: int = Field(default=1, ge=1)
    """Number of residual blocks per encoder layer."""

    encoder_first_conv_kernel: int = Field(default=3, ge=1)
    """Kernel size of the first bottom-up convolution."""

    decoder_blocks_per_layer: int = Field(default=1, ge=1)
    """Number of residual blocks per decoder layer."""

    nonlinearity: Literal[
        "None", "Sigmoid", "Softmax", "Tanh", "ReLU", "LeakyReLU", "ELU"
    ] = Field(
        default="ELU",
    )
    """Activation function used throughout the network."""

    predict_logvar: bool = True
    """Whether to predict log-variance (pixelwise uncertainty)."""

    analytical_kl: bool = False
    """Whether to compute the KL divergence analytically instead of by a single-sample
    Monte Carlo estimate."""

    enable_topdown_normalize_factor: bool = True
    """Whether to scale the inference parameters of the i-th top-down layer for depth
    stabilization. Only applied when `z_dims` holds more than 4 entries."""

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

        if any(s < 64 for s in input_shape[-2:]):
            raise ValueError(
                f"Input shape must be greater or equal to 64 in XY dimensions"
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
    def single_input_channel_with_multiscale(self: Self) -> Self:
        """
        Validate that multiscale processing is only used with a single input channel.

        Lateral context inputs (multiscale parameter) are stacked along the channel
        dimension.

        Returns
        -------
        Self
            Validated model.

        Raises
        ------
        ValueError
            If `in_channels` is greater than 1 and `multiscale_count` is greater than 1.
        """
        if self.in_channels > 1 and self.multiscale_count > 1:
            raise ValueError(
                f"Multiscale processing (`multiscale_count={self.multiscale_count}`) "
                f"requires a single input channel (got `in_channels="
                f"{self.in_channels}`)."
            )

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
