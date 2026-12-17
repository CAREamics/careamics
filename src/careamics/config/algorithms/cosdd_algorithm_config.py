"""COSDD algorithm configuration."""

import math
from collections.abc import Sequence
from pprint import pformat
from typing import Literal, Self

from bioimageio.spec.generic.v0_3 import CiteEntry
from pydantic import BaseModel, ConfigDict, Field, model_validator

from careamics.config.architectures import DirectDenoiserConfig, LVAEConfig
from careamics.config.lightning.optimizer_configs import (
    LrSchedulerConfig,
    OptimizerConfig,
)
from careamics.references.cosdd import COSDD, COSDD_DESCRIPTION, COSDD_REF


class COSDDAlgorithm(BaseModel):
    """COSDD algorithm configuration.

    COSDD trains three sets of networks jointly, each with its own optimizer and
    learning rate scheduler built from `optimizer` and `lr_scheduler`: the Ladder VAE
    with the autoregressive noise decoder, the signal decoder and, optionally, the
    direct denoiser.

    COSDD uses manual optimization, and Lightning counts the step of each optimizer
    in `global_step`: it advances by 2 (3 with the direct denoiser) every
    `n_grad_batches` batches and on the last batch of each epoch. This applies to the
    Lightning Trainer `max_steps` and to the checkpoint `every_n_train_steps`
    parameters.
    """

    model_config = ConfigDict(
        protected_namespaces=(),  # allows to use model_* as a field name
        validate_assignment=True,
    )

    algorithm: Literal["cosdd"] = "cosdd"
    """COSDD algorithm name."""

    model: LVAEConfig
    """Ladder VAE encoding the clean signal into a latent code."""

    direct_denoiser: DirectDenoiserConfig | None = None
    """Direct denoiser predicting the average of the signal samples. `None` trains
    no direct denoiser."""

    noise_direction: Literal["x", "y", "z", "none"] = "x"
    """Axis along which the noise is correlated. `none` assumes pixel-independent
    noise."""

    n_gaussians: int = Field(default=3, ge=1)
    """Number of components of the Gaussian mixture model describing the noise. If
    noise is reproduced in the output, increase this value. If training fails,
    reduce it."""

    direct_denoiser_loss: Literal["MSE", "L1"] = "MSE"
    """Loss of the direct denoiser. `MSE` makes it predict the mean of the signal
    samples (MMSE), `L1` their coordinate-wise median."""

    optimizer: OptimizerConfig = OptimizerConfig(name="Adamax")
    """Optimizer used for each of the COSDD networks."""

    lr_scheduler: LrSchedulerConfig = LrSchedulerConfig(
        name="ReduceLROnPlateau", parameters={"factor": 0.1, "patience": 25}
    )
    """Learning rate scheduler used for each of the COSDD networks. A
    `ReduceLROnPlateau` scheduler monitors the validation loss of the network it
    schedules."""

    n_grad_batches: int = Field(default=4, ge=1)
    """Number of batches over which gradients are accumulated before updating the
    weights. The weights are also updated on the last batch of each epoch. COSDD uses
    manual optimization, so the Lightning Trainer `accumulate_grad_batches` parameter
    is not supported. Each update advances the Lightning `global_step` by 2 (3 with
    the direct denoiser)."""

    direct_prediction: bool | None = None
    """Whether a single prediction (without `n_predictions`) uses the direct
    denoiser. If `None`, the direct denoiser is used if one was trained, otherwise a
    signal sample is drawn. `True` requires a direct denoiser. If `False`, a signal
    sample is always drawn. Several predictions
    (`n_predictions`) always average signal samples."""

    @model_validator(mode="after")
    def validate_networks(self: Self) -> Self:
        """Validate the Ladder VAE, the noise direction and the direct denoiser.

        Returns
        -------
        Self
            The validated model.

        Raises
        ------
        ValueError
            If the Ladder VAE does not output the signal code, if `noise_direction`
            is `z` on a 2D model, if `direct_prediction` is `True` without a direct
            denoiser, or if the direct denoiser does not match the Ladder VAE.
        """
        model = self.model
        if (
            model.decoder_head != "conv1x1"
            or model.predict_logvar
            or model.multiscale_count != 1
        ):
            raise ValueError(
                "COSDD requires a Ladder VAE with `decoder_head='conv1x1'`, "
                "`predict_logvar=False` and `multiscale_count=1`, see "
                "`create_cosdd_lvae_config`."
            )
        if self.noise_direction == "z" and not model.is_3D():
            raise ValueError("Noise direction `z` requires a 3D model (ZYX input).")

        denoiser = self.direct_denoiser
        if denoiser is None:
            if self.direct_prediction:
                raise ValueError("`direct_prediction=True` requires a direct denoiser.")
            return self

        if (
            denoiser.in_channels != self.model.in_channels
            or denoiser.n_layers != len(self.model.z_dims)
            or len(denoiser.downsampling[0]) != len(self.model.input_shape)
        ):
            raise ValueError(
                "The direct denoiser must have the same input channels, number of "
                "layers and spatial dimensions as the Ladder VAE (got "
                f"in_channels={denoiser.in_channels}, n_layers={denoiser.n_layers}, "
                f"downsampling={denoiser.downsampling})."
            )
        return self

    def __str__(self) -> str:
        """Pretty string representing the configuration.

        Returns
        -------
        str
            Pretty string.
        """
        return pformat(self.model_dump())

    def get_algorithm_friendly_name(self) -> str:
        """
        Get the algorithm friendly name.

        Returns
        -------
        str
            Friendly name of the algorithm.
        """
        return COSDD

    def get_algorithm_keywords(self) -> list[str]:
        """
        Get algorithm keywords.

        Returns
        -------
        list[str]
            List of keywords.
        """
        return [
            "denoising",
            "restoration",
            "VAE",
            "3D" if self.model.is_3D() else "2D",
            "CAREamics",
            "pytorch",
            COSDD,
        ]

    def get_algorithm_references(self) -> str:
        """
        Get the algorithm references.

        This is used to generate the README of the BioImage Model Zoo export.

        Returns
        -------
        str
            Algorithm references.
        """
        return COSDD_REF.text + " doi: " + str(COSDD_REF.doi)

    def get_algorithm_citations(self) -> list[CiteEntry]:
        """
        Return a list of citation entries of the current algorithm.

        This is used to generate the model description for the BioImage Model Zoo.

        Returns
        -------
        List[CiteEntry]
            List of citation entries.
        """
        return [COSDD_REF]

    def get_algorithm_description(self) -> str:
        """
        Get the algorithm description.

        Returns
        -------
        str
            Algorithm description.
        """
        return COSDD_DESCRIPTION

    @classmethod
    def is_supervised(cls) -> bool:
        """
        Return whether the algorithm is supervised.

        Returns
        -------
        bool
            Whether the algorithm is supervised.
        """
        return False


def get_cosdd_downsampling(
    input_shape: Sequence[int], n_layers: int
) -> list[list[int]]:
    """Compute the binary downsampling of each layer along each spatial axis.

    Each axis is halved at most `floor(log2(size)) - 1` times. Layers that do not
    downsample are spread out by removing downsampling from every other layer first,
    then from the remaining layers.

    Parameters
    ----------
    input_shape : Sequence of int
        Spatial shape of the training patches.
    n_layers : int
        Number of layers.

    Returns
    -------
    list of list of int
        Binary downsampling, of shape (n_layers, len(input_shape)).
    """
    # order in which downsampling is removed: even layers, odd layers, then the last
    # layer if `n_layers` is odd
    half = n_layers // 2
    order = [2 * k for k in range(half)] + [2 * k + 1 for k in range(half)]
    order += list(range(2 * half, n_layers))

    downsampling = [[1] * len(input_shape) for _ in range(n_layers)]
    for i, size in enumerate(input_shape):
        num_halves = math.floor(math.log2(size)) - 1
        for j in order[: max(n_layers - num_halves, 0)]:
            downsampling[j][i] = 0

    return downsampling


def create_cosdd_lvae_config(
    input_shape: tuple[int, ...],
    in_channels: int,
    s_code_channels: int,
    n_layers: int,
    checkpointed: bool,
) -> LVAEConfig:
    """Build the Ladder VAE configuration used by COSDD.

    Parameters
    ----------
    input_shape : tuple of int
        Spatial shape of the training patches, (Z)YX.
    in_channels : int
        Number of image channels.
    s_code_channels : int
        Number of feature channels in the signal code. Half of this value is the
        number of latent channels in each layer.
    n_layers : int
        Number of Ladder VAE layers.
    checkpointed : bool
        Whether to use activation checkpointing.

    Returns
    -------
    LVAEConfig
        Ladder VAE configuration.
    """
    dims = len(input_shape)
    return LVAEConfig(
        architecture="LVAE",
        input_shape=input_shape,
        in_channels=in_channels,
        output_channels=s_code_channels,
        multiscale_count=1,
        z_dims=[s_code_channels // 2] * n_layers,
        n_filters=s_code_channels,
        encoder_conv_strides=[2] * dims,
        decoder_conv_strides=[2] * dims,
        encoder_dropout=0.0,
        decoder_dropout=0.0,
        nonlinearity="Mish",
        predict_logvar=False,
        encoder_blocks_per_layer=1,
        decoder_blocks_per_layer=1,
        encoder_first_conv_kernel=5,
        analytical_kl=True,
        enable_topdown_normalize_factor=False,
        gate_nonlinearity="Tanh",
        res_block_type="bacbac",
        merge_type="interleave",
        resample_type="interpolate",
        resample_each_block=True,
        downsampling=get_cosdd_downsampling(input_shape, n_layers),
        latent_std="softplus",
        stochastic_padding_mode="reflect",
        crop_q_to_even=False,
        var_clip_max=None,
        encoder_conv_padding_mode="replicate",
        decoder_head="conv1x1",
        spatial_pad="multiple_of_downsample",
        checkpointed=checkpointed,
    )


def create_cosdd_direct_denoiser_config(
    input_shape: tuple[int, ...],
    in_channels: int,
    s_code_channels: int,
    n_layers: int,
    checkpointed: bool,
) -> DirectDenoiserConfig:
    """Build the direct denoiser configuration used by COSDD.

    Parameters
    ----------
    input_shape : tuple of int
        Spatial shape of the training patches, (Z)YX.
    in_channels : int
        Number of image channels.
    s_code_channels : int
        Number of feature channels.
    n_layers : int
        Number of layers.
    checkpointed : bool
        Whether to use activation checkpointing.

    Returns
    -------
    DirectDenoiserConfig
        Direct denoiser configuration.
    """
    return DirectDenoiserConfig(
        in_channels=in_channels,
        n_filters=s_code_channels,
        n_layers=n_layers,
        downsampling=get_cosdd_downsampling(input_shape, n_layers),
        checkpointed=checkpointed,
    )
