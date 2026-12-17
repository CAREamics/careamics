"""Tests for the CryoCARE configuration factory."""

import pytest

from careamics.config.algorithms import CryoCAREAlgorithm
from careamics.config.cryocare_configuration import CryoCAREConfiguration
from careamics.config.data import CryoCAREDataConfig, MinMaxConfig, QuantileConfig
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


def test_normalization_from_name() -> None:
    """Instantiate the normalization configuration from its name."""
    config = _create_config(normalization="min_max")

    assert isinstance(config.data_config.normalization, MinMaxConfig)


def test_normalization_from_config() -> None:
    """Pass a normalization configuration to the data configuration."""
    norm = QuantileConfig(lower_quantiles=[0.05], upper_quantiles=[0.95])
    config = _create_config(normalization=norm)

    assert config.data_config.normalization == norm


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
