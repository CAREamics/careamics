"""Configuration for COSDD."""

import warnings
from typing import Self

from pydantic import ValidationInfo, field_validator, model_validator

from careamics.config.algorithms.cosdd_algorithm_config import (
    COSDDAlgorithm,
    create_cosdd_direct_denoiser_config,
    get_cosdd_downsampling,
)
from careamics.config.architectures import LVAEConfig
from careamics.config.augmentations import XYRandomRotate90Config
from careamics.config.data.data_config import Mode
from careamics.config.lightning.training_configuration import TrainingConfig
from careamics.config.validators.training_validators import (
    warn_supervised_checkpointing_params,
)

from .configuration import Configuration


class COSDDConfiguration(Configuration):
    """COSDD-specific configuration."""

    algorithm_config: COSDDAlgorithm

    @model_validator(mode="after")
    def target_axes_must_be_none(self: Self) -> Self:
        """Ensure that `target_axes` is `None`.

        Returns
        -------
        Self
            Validated configuration.

        Raises
        ------
        ValueError
            If `target_axes` is not `None`.
        """
        if self.data_config.target_axes is not None:
            raise ValueError("COSDD does not support non-None `target_axes`.")
        return self

    @model_validator(mode="after")
    def validate_patch_against_model(self: Self) -> Self:
        """Validate that the patch size matches the model input shape.

        The top prior of the Ladder VAE uses the training patch size. Prediction
        accepts any spatial size.

        Returns
        -------
        Self
            Validated configuration.

        Raises
        ------
        ValueError
            If the training patch size differs from the model input shape.
        """
        if self.data_config.mode != Mode.TRAINING:
            return self

        patch_size = tuple(self.data_config.patching.patch_size)  # type: ignore[union-attr]
        if patch_size != tuple(self.algorithm_config.model.input_shape):
            raise ValueError(
                f"The training patch size ({patch_size}) must be equal to the COSDD "
                f"model input shape ({self.algorithm_config.model.input_shape})."
            )
        return self

    @model_validator(mode="after")
    def validate_rotation_against_noise_direction(self: Self) -> Self:
        """Validate that 90 degree rotations keep the noise direction.

        Returns
        -------
        Self
            Validated configuration.

        Raises
        ------
        ValueError
            If random 90 degree rotations are used with noise correlated along X or Y.
        """
        noise_direction = self.algorithm_config.noise_direction
        if noise_direction in ("x", "y") and any(
            isinstance(aug, XYRandomRotate90Config)
            for aug in self.data_config.augmentations
        ):
            raise ValueError(
                f"Random 90 degree rotations swap the X and Y axes and are not "
                f"compatible with noise correlated along {noise_direction}. Remove "
                f"the rotation augmentation."
            )
        return self

    @model_validator(mode="after")
    def validate_trainer_params(self: Self) -> Self:
        """Validate the Lightning Trainer parameters for manual optimization.

        A warning is raised if `max_steps` is set. Lightning counts the step of
        each COSDD optimizer.

        Returns
        -------
        Self
            Validated configuration.

        Raises
        ------
        ValueError
            If the Trainer `accumulate_grad_batches` is not 1.
        ValueError
            If the Trainer `gradient_clip_val` is set.
        """
        params = self.training_config.trainer_params
        if params.get("accumulate_grad_batches", 1) != 1:
            raise ValueError(
                "COSDD uses manual optimization: set `n_grad_batches` in the "
                "algorithm configuration instead of the Trainer "
                "`accumulate_grad_batches`."
            )
        if params.get("gradient_clip_val"):
            raise ValueError(
                "COSDD uses manual optimization and does not support the Trainer "
                "`gradient_clip_val`."
            )
        if params.get("max_steps", -1) not in (-1, None):
            n_optimizers = 3 if self.algorithm_config.direct_denoiser is not None else 2
            warnings.warn(
                f"The Trainer `max_steps` counts each of the {n_optimizers} COSDD "
                f"optimizer steps of a weight update: training stops after "
                f"`max_steps / {n_optimizers}` updates, made every "
                f"`n_grad_batches` batches and on the last batch of each epoch.",
                stacklevel=2,
            )
        return self

    @model_validator(mode="after")
    def validate_norm_against_channels(self: Self) -> Self:
        """Validate that normalization sizes match the image channels.

        COSDD denoises the input, so the output has the same number of channels.

        Returns
        -------
        Self
            Validated configuration.
        """
        n_channels = self.algorithm_config.model.in_channels
        self.data_config.normalization.validate_size(n_channels, n_channels)
        return self

    @field_validator("training_config", mode="after")
    @classmethod
    def warn_checkpointing_params(
        cls, training_config: TrainingConfig, info: ValidationInfo
    ) -> TrainingConfig:
        """Warn about checkpoint parameters that do not suit COSDD.

        COSDD ranks checkpoints by the validation loss.

        Parameters
        ----------
        training_config : TrainingConfig
            Training configuration to validate.
        info : pydantic.ValidationInfo
            Validation context for the field.

        Returns
        -------
        TrainingConfig
            Validated training configuration.
        """
        warn_supervised_checkpointing_params(training_config)
        return training_config

    def set_3D(self, is_3D: bool, axes: str, patch_size: list[int]) -> None:
        """
        Set 3D flag and axes.

        This method rebuilds the shape-dependent fields of the Ladder VAE for
        `patch_size`, and the direct denoiser when one is set. Other fields are
        kept.

        Parameters
        ----------
        is_3D : bool
            Whether the algorithm is 3D or not.
        axes : str
            Axes of the data.
        patch_size : list[int]
            Patch size.

        Raises
        ------
        ValueError
            If `is_3D` does not match the length of `patch_size`.
        """
        if is_3D != (len(patch_size) == 3):
            raise ValueError(
                f"`is_3D={is_3D}` does not match the patch size {patch_size}."
            )

        model = self.algorithm_config.model
        denoiser = self.algorithm_config.direct_denoiser
        shape = tuple(patch_size)
        n_layers = len(model.z_dims)
        new_model = LVAEConfig(
            **{
                **model.model_dump(),
                "architecture": model.architecture,
                "input_shape": shape,
                "encoder_conv_strides": [2] * len(shape),
                "decoder_conv_strides": [2] * len(shape),
                "downsampling": get_cosdd_downsampling(shape, n_layers),
            }
        )
        new_denoiser = (
            create_cosdd_direct_denoiser_config(
                shape,
                model.in_channels,
                denoiser.n_filters,
                n_layers,
                denoiser.checkpointed,
            )
            if denoiser is not None
            else None
        )
        # Install both networks together. A field assignment checks the algorithm
        # after each field, and the new Ladder VAE does not match the old denoiser.
        new_algorithm = COSDDAlgorithm.model_validate(
            self.algorithm_config.model_copy(
                update={"model": new_model, "direct_denoiser": new_denoiser}
            )
        )
        object.__setattr__(self, "algorithm_config", new_algorithm)
        self.data_config.set_3D(axes, patch_size)
        COSDDConfiguration.model_validate(self)
