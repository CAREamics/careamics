"""Convenience functions to create HDN configurations."""

from collections.abc import Sequence
from typing import Any, Literal

from careamics.config.algorithms import HDNAlgorithm
from careamics.config.architectures import LVAEConfig
from careamics.config.augmentations import XYFlipConfig, XYRandomRotate90Config
from careamics.config.data import DataInputFormat
from careamics.config.data.normalization_config import (
    NormalizationConfig,
    NormalizationStr,
)
from careamics.config.hdn_configuration import HDNConfiguration
from careamics.config.lightning.optimizer_configs import (
    LrSchedulerConfig,
    OptimizerConfig,
)
from careamics.config.losses import HDNLossConfig

from .config_discriminators import instantiate_norm_config
from .data_factory import create_data_configuration, list_spatial_augmentations
from .factory_utils import resolve_n_channels
from .training_factory import create_training_configuration, update_trainer_params


def create_hdn_config(
    *,
    experiment_name: str,
    data_type: DataInputFormat,
    axes: str,
    patch_size: Sequence[int],
    batch_size: int,
    num_epochs: int = 100,
    num_steps: int | None = None,
    augmentations: Sequence[Literal["x_flip", "y_flip", "rotate_90"]] | None = None,
    n_val_patches: int = 8,
    use_noise_model: bool = False,
    supervised: bool = False,
    n_channels: int | None = None,
    seed: int | None = None,
) -> HDNConfiguration:
    """Create a configuration for training HDN.

    The reconstruction likelihood is selected by `use_noise_model`: set it to use the
    noise model likelihood, leave it `False` to learn a Gaussian likelihood
    (DivNoising). The noise model itself is supplied at training time via
    `CAREamist.train(noise_model=...)` / `HDNModule.set_noise_model`.

    See `create_advanced_hdn_config` for more parameters.

    Parameters
    ----------
    experiment_name : str
        Name of the experiment.
    data_type : DataInputFormat
        Type of the data.
    axes : str
        Axes of the data (e.g. SYX).
    patch_size : sequence of int
        Size of the patches along the spatial dimensions (e.g. [64, 64]).
    batch_size : int
        Batch size.
    num_epochs : int, default=100
        Number of epochs to train for.
    num_steps : int or None, default=None
        Number of batches in 1 epoch.
    augmentations : sequence of {"x_flip", "y_flip", "rotate_90"} or None, default=None
        List of augmentations to apply. If `None`, all augmentations are applied.
    n_val_patches : int, default=8
        Number of patches to set aside for validation during training.
    use_noise_model : bool, default=False
        Whether to use a noise model during training. If `True`, supply a noise model at
        training time. If `False`, HDN will train without a noise model.
        `use_noise_model=True` is not compatible with `supervised=True`.
    supervised : bool, default=False
        Whether to train against target data. If `True`, `train_data_target` must
        be provided at training time, and `use_noise_model` must be `False`.
    n_channels : int or None, default=None
        Number of channels (in and out). Required if "C" is in `axes`.
    seed : int or None, default=None
        Random seed for reproducibility.

    Returns
    -------
    HDNConfiguration
        Configuration for training HDN.
    """
    return create_advanced_hdn_config(**locals())


def create_advanced_hdn_config(
    *,
    experiment_name: str,
    data_type: DataInputFormat,
    axes: str,
    patch_size: Sequence[int],
    batch_size: int,
    num_epochs: int = 100,
    num_steps: int | None = None,
    augmentations: Sequence[Literal["x_flip", "y_flip", "rotate_90"]] | None = None,
    n_val_patches: int = 8,
    use_noise_model: bool | None = None,
    supervised: bool = False,
    n_channels: int | None = None,
    # advanced data parameters
    channels: Sequence[int] | None = None,
    normalization: NormalizationStr | NormalizationConfig = "mean_std",
    in_memory: bool | None = None,
    # model parameters
    model_params: dict[str, Any] | None = None,
    # loss parameters
    loss: HDNLossConfig | None = None,
    # lightning parameters
    num_workers: int = -1,
    trainer_params: dict | None = None,
    optimizer: Literal["Adam", "Adamax", "SGD"] = "Adamax",
    optimizer_params: dict[str, Any] | None = None,
    lr_scheduler: Literal["ReduceLROnPlateau", "StepLR"] = "ReduceLROnPlateau",
    lr_scheduler_params: dict[str, Any] | None = None,
    train_dataloader_params: dict[str, Any] | None = None,
    val_dataloader_params: dict[str, Any] | None = None,
    checkpoint_params: dict[str, Any] | None = None,
    early_stopping_params: dict[str, Any] | None = None,
    logger: Literal["wandb", "tensorboard", "none"] = "none",
    seed: int | None = None,
) -> HDNConfiguration:
    """Create an advanced configuration for training HDN.

    Parameters
    ----------
    experiment_name : str
        Name of the experiment.
    data_type : DataInputFormat
        Type of the data.
    axes : str
        Axes of the data (e.g. SYX).
    patch_size : sequence of int
        Size of the patches along the spatial dimensions (e.g. [64, 64]).
    batch_size : int
        Batch size.
    num_epochs : int, default=100
        Number of epochs to train for.
    num_steps : int or None, default=None
        Number of batches in 1 epoch.
    augmentations : sequence of {"x_flip", "y_flip", "rotate_90"} or None, default=None
        List of augmentations to apply. If `None`, all augmentations are applied.
    n_val_patches : int, default=8
        Number of patches to set aside for validation during training.
    use_noise_model : bool | None, default=None
        Whether to use a noise model during training. If left `None`, the default
        `False` will be applied. If `True`, supply a noise model at training time. If
        `False`, HDN will train without a noise model. `use_noise_model=True` is not
        compatible with `supervised=True`. `use_noise_model` and `loss` cannot be
        jointly specified.
    supervised : bool, default=False
        Whether to train against target data. If `True`, `train_data_target` must
        be provided at training time, and `use_noise_model` must be `False`.
    n_channels : int or None, default=None
        Number of channels (in and out). Required if "C" is in `axes` and `channels`
        is `None`. If `channels` is specified, the number of channels is inferred
        from its length.
    channels : sequence of int or None, default=None
        List of channels to use. If `None`, all channels are used.
    normalization : NormalizationStr or NormalizationConfig, default="mean_std"
        Normalization strategy or complete normalization configuration.
    in_memory : bool or None, default=None
        Whether to load all data into memory.
    model_params : dict or None, default=None
        LVAE model parameters overriding the HDN defaults (`z_dims=[128, 128]`,
        `n_filters=32`, `encoder_dropout=0.0`,
        `decoder_dropout=0.0`, `nonlinearity="ReLU"`). Structural
        parameters (`architecture`, `input_shape`, `in_channels`, `output_channels`,
        `multiscale_count`, `encoder_conv_strides`, `decoder_conv_strides`,
        `predict_logvar`, `analytical_kl`, `enable_topdown_normalize_factor`,
        `encoder_first_conv_kernel`) are set by the algorithm and cannot be overridden
        here.
    loss : HDNLossConfig or None, default=None
        HDN loss configuration. `loss` and `use_noise_model` cannot be jointly
        specified.
    num_workers : int, default=-1
        Number of workers for data loading.
    trainer_params : dict or None, default=None
        Parameters for the PyTorch Lightning Trainer.
    optimizer : {"Adam", "Adamax", "SGD"}, default="Adamax"
        Optimizer name.
    optimizer_params : dict or None, default=None
        Optimizer parameters. If `None`, `{"lr": 3e-4}` is used.
    lr_scheduler : {"ReduceLROnPlateau", "StepLR"}, default="ReduceLROnPlateau"
        Learning rate scheduler.
    lr_scheduler_params : dict or None, default=None
        Learning rate scheduler parameters.
    train_dataloader_params : dict or None, default=None
        Parameters for the training dataloader.
    val_dataloader_params : dict or None, default=None
        Parameters for the validation dataloader.
    checkpoint_params : dict or None, default=None
        Parameters for the checkpoint callback.
    early_stopping_params : dict or None, default=None
        Parameters for the early stopping callback.
    logger : {"wandb", "tensorboard", "none"}, default="none"
        Logger to use.
    seed : int or None, default=None
        Random seed for reproducibility.

    Returns
    -------
    HDNConfiguration
        Configuration for training HDN.
    """
    n_channels = resolve_n_channels(axes, channels, n_channels)
    conv_strides = [1, 2, 2] if len(patch_size) == 3 else [2, 2]

    if loss is None:
        use_noise_model = bool(use_noise_model)  # defaults to False when None
        predict_logvar = not use_noise_model
        loss = HDNLossConfig(
            reconstruction_weight=1.0,
            kl_weight=1.0,
            predict_logvar=predict_logvar,
            logvar_lowerbound=-5.0,
        )
    else:
        if use_noise_model is not None:
            raise ValueError(
                "Cannot jointly set `loss` and `use_noise_model` as they may be "
                "incompatible. Only set `loss`."
            )
        use_noise_model = not loss.predict_logvar
        predict_logvar = loss.predict_logvar

    # HDN-specific LVAE defaults; user-supplied `model_params` override these, while
    # structural parameters (set below) always take precedence.
    lvae_params: dict[str, Any] = {
        "z_dims": [128, 128],
        "n_filters": 32,
        "encoder_dropout": 0.0,
        "decoder_dropout": 0.0,
        "nonlinearity": "ReLU",
        **(model_params or {}),
        "architecture": "LVAE",
        "input_shape": tuple(patch_size),
        "in_channels": n_channels,
        "output_channels": n_channels,
        "multiscale_count": 1,
        "encoder_conv_strides": conv_strides,
        "decoder_conv_strides": conv_strides,
        "predict_logvar": predict_logvar,
        "analytical_kl": True,
        "enable_topdown_normalize_factor": False,
        "encoder_first_conv_kernel": 5,
    }
    model = LVAEConfig(**lvae_params)

    algorithm_config = HDNAlgorithm(
        algorithm="hdn",
        loss=loss,
        model=model,
        supervised=supervised,
        optimizer=OptimizerConfig(
            name=optimizer,
            parameters=optimizer_params or {"lr": 3e-4},
        ),
        lr_scheduler=LrSchedulerConfig(
            name=lr_scheduler,
            parameters=lr_scheduler_params or {},
        ),
    )

    norm_config = (
        instantiate_norm_config({"name": normalization})
        if isinstance(normalization, str)
        else normalization
    )

    # TODO refactor when #1005 will be merged
    augs: list[XYFlipConfig | XYRandomRotate90Config] | None = None
    if augmentations is not None:
        augs = []
        if "x_flip" in augmentations or "y_flip" in augmentations:
            augs.append(
                XYFlipConfig(
                    flip_x="x_flip" in augmentations,
                    flip_y="y_flip" in augmentations,
                    seed=seed,
                )
            )
        if "rotate_90" in augmentations:
            augs.append(XYRandomRotate90Config(seed=seed))

    data_config = create_data_configuration(
        data_type=data_type,
        axes=axes,
        patch_size=patch_size,
        batch_size=batch_size,
        augmentations=list_spatial_augmentations(augs),
        normalization=norm_config,
        channels=channels,
        in_memory=in_memory,
        n_val_patches=n_val_patches,
        num_workers=num_workers,
        train_dataloader_params=train_dataloader_params,
        val_dataloader_params=val_dataloader_params,
        seed=seed,
    )

    training_config = create_training_configuration(
        algorithm="hdn",
        trainer_params=update_trainer_params(
            trainer_params=trainer_params,
            num_epochs=num_epochs,
            num_steps=num_steps,
        ),
        logger=logger,
        checkpoint_params=checkpoint_params,
        early_stopping_params=early_stopping_params,
    )

    return HDNConfiguration(
        experiment_name=experiment_name,
        algorithm_config=algorithm_config,
        data_config=data_config,
        training_config=training_config,
    )
