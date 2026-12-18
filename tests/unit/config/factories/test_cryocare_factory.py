"""Tests for the CryoCARE configuration factory."""

import pytest

from careamics.config.algorithms import CryoCAREAlgorithm
from careamics.config.algorithms.cryocare_algorithm_config import (
    CRYOCARE_LEARNING_RATE,
)
from careamics.config.cryocare_configuration import CryoCAREConfiguration
from careamics.config.data import (
    CryoCAREDataConfig,
    MeanStdConfig,
    MinMaxConfig,
    NoNormConfig,
    QuantileConfig,
)
from careamics.config.factories import (
    create_advanced_cryocare_config,
)


def _create_config(**kwargs):
    parameters = {
        "experiment_name": "test",
        "data_type": "array",
        "axes": "ZYX",
        "patch_size": (32, 32, 32),
        "batch_size": 8,
        "tilt_axis": "Y",
    }
    parameters.update(kwargs)
    return create_advanced_cryocare_config(**parameters)


def test_create_standard_config() -> None:
    """Create a CryoCARE configuration with the standard factory."""
    config = _create_config()

    assert isinstance(config, CryoCAREConfiguration)
    assert isinstance(config.algorithm_config, CryoCAREAlgorithm)
    assert isinstance(config.data_config, CryoCAREDataConfig)


def test_cryo_care_specific_parameters_are_propagated() -> None:
    """Propagate the tilt-axis split parameters to the data configuration."""
    config = _create_config(validation_fraction=0.2, n_val_patches=120)

    assert config.data_config.tilt_axis == "Y"
    assert config.data_config.validation_fraction == 0.2
    assert config.data_config.n_val_patches == 120


def test_augmentations_and_channels_are_not_factory_parameters() -> None:
    """Generate augmentations and disable channel selection automatically."""
    config = create_advanced_cryocare_config(
        experiment_name="test",
        data_type="array",
        axes="ZYX",
        patch_size=(32, 32, 32),
        batch_size=8,
        tilt_axis="Y",
    )

    assert config.data_config.channels is None
    assert [augmentation.name for augmentation in config.data_config.augmentations] == [
        "TiltAxisRandomRotate90",
        "SwapInputTarget",
    ]


@pytest.mark.parametrize(
    "data_type, expected", [("array", True), ("tiff", True), ("mrc", False)]
)
def test_in_memory_default(data_type: str, expected: bool) -> None:
    """Default `in_memory` depends on the data type."""
    config = _create_config(data_type=data_type)

    assert config.data_config.in_memory == expected


def test_mrc_cannot_be_in_memory() -> None:
    """Reject in-memory loading for MRC data."""
    with pytest.raises(ValueError, match="`in_memory` not supported"):
        create_advanced_cryocare_config(
            experiment_name="test",
            data_type="mrc",
            axes="ZYX",
            patch_size=(32, 32, 32),
            batch_size=8,
            tilt_axis="Y",
            in_memory=True,
        )


def test_default_normalization() -> None:
    """Default to mean-std normalization with targets using input statistics."""
    config = _create_config()

    assert isinstance(config.data_config.normalization, MeanStdConfig)
    assert config.data_config.normalization.target_mode == "same_as_input"


@pytest.mark.parametrize(
    "name, norm_class",
    [
        ("mean_std", MeanStdConfig),
        ("min_max", MinMaxConfig),
        ("quantile", QuantileConfig),
    ],
)
def test_normalization_from_name(name: str, norm_class: type) -> None:
    """Normalize targets with input statistics when a strategy name is given."""
    config = _create_config(normalization=name)

    assert isinstance(config.data_config.normalization, norm_class)
    assert config.data_config.normalization.target_mode == "same_as_input"


def test_no_normalization_from_name() -> None:
    """Disable normalization when "none" is given."""
    config = _create_config(normalization="none")

    assert isinstance(config.data_config.normalization, NoNormConfig)


@pytest.mark.parametrize("target_mode", ["independent", "none"])
def test_warn_target_mode_not_same_as_input(target_mode: str) -> None:
    """Warn when targets are not normalized with the input statistics."""
    with pytest.warns(UserWarning, match="same_as_input"):
        _create_config(normalization=MeanStdConfig(target_mode=target_mode))


def test_train_dataloader_shuffle_default() -> None:
    """Default `shuffle` to `True` when not in the training dataloader parameters."""
    train_params = {"num_workers": 0}
    config = _create_config(train_dataloader_params=train_params)

    assert config.data_config.train_dataloader_params["shuffle"] is True
    assert "shuffle" not in train_params


def test_early_stopping_params_are_propagated() -> None:
    """Propagate early stopping parameters to the training configuration."""
    config = _create_config(early_stopping_params={"patience": 7})

    assert config.training_config.early_stopping_params["patience"] == 7


def test_default_optimizer() -> None:
    """Default to Adam with the reference learning rate."""
    config = _create_config()

    assert config.algorithm_config.optimizer.name == "Adam"
    assert config.algorithm_config.optimizer.parameters == {
        "lr": CRYOCARE_LEARNING_RATE
    }


def test_optimizer_params_keep_learning_rate() -> None:
    """Keep the reference learning rate when other optimizer parameters are passed."""
    config = _create_config(optimizer_params={"weight_decay": 1e-5})

    assert config.algorithm_config.optimizer.parameters == {
        "lr": CRYOCARE_LEARNING_RATE,
        "weight_decay": 1e-5,
    }


def test_optimizer_params_learning_rate() -> None:
    """Use the learning rate passed in the optimizer parameters."""
    config = _create_config(optimizer="Adamax", optimizer_params={"lr": 1e-3})

    assert config.algorithm_config.optimizer.name == "Adamax"
    assert config.algorithm_config.optimizer.parameters == {"lr": 1e-3}


def test_default_model() -> None:
    """Use the CryoCARE default model when no model parameters are passed."""
    config = _create_config()

    assert config.algorithm_config.model == CryoCAREAlgorithm().model


def test_model_params_update_default_model() -> None:
    """Apply model parameters on top of the CryoCARE default model."""
    default_model = CryoCAREAlgorithm().model
    config = _create_config(model_params={"depth": 2, "num_channels_init": 32})

    model = config.algorithm_config.model
    assert model.depth == 2
    assert model.num_channels_init == 32
    assert model.conv_dims == default_model.conv_dims
    assert model.residual == default_model.residual
    assert model.use_batch_norm == default_model.use_batch_norm


@pytest.mark.parametrize(
    "model_params", [{"conv_dims": 2}, {"in_channels": 2}, {"n2v2": True}]
)
def test_model_params_respect_cryocare_constraints(model_params: dict) -> None:
    """Reject model parameters incompatible with CryoCARE."""
    with pytest.raises(ValueError, match="Invalid cryoCARE UNet configuration"):
        _create_config(model_params=model_params)
