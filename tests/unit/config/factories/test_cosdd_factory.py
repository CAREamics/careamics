"""Tests for the COSDD configuration factory."""

import pytest

from careamics.config import (
    COSDDConfiguration,
    create_advanced_cosdd_config,
    create_cosdd_config,
)


def _create(**kwargs) -> COSDDConfiguration:
    """Create a small COSDD configuration."""
    params = {
        "experiment_name": "test",
        "data_type": "array",
        "axes": "SYX",
        "patch_size": [64, 64],
    }
    params.update(kwargs)
    return create_advanced_cosdd_config(**params)


def test_create_cosdd_config():
    """Test the default COSDD configuration."""
    config = create_cosdd_config(
        experiment_name="test", data_type="array", axes="SYX", patch_size=[64, 64]
    )

    assert isinstance(config, COSDDConfiguration)
    model = config.algorithm_config.model
    denoiser = config.algorithm_config.direct_denoiser
    assert model.architecture == "LVAE"
    assert model.input_shape == (64, 64)
    assert model.in_channels == 1
    assert denoiser is not None
    assert denoiser.n_layers == 8
    assert config.algorithm_config.noise_direction == "x"
    assert config.data_config.batch_size == 4
    assert len(config.data_config.augmentations) == 0
    assert not config.data_config.normalization.per_channel
    assert not config.is_supervised()

    training_config = config.training_config
    assert training_config.checkpoint_params["monitor"] == "val_loss"
    assert training_config.early_stopping_params == {
        "monitor": "val_loss",
        "mode": "min",
        "patience": 50,
    }
    assert training_config.trainer_params["max_epochs"] == 1000
    assert training_config.trainer_params["precision"] == "bf16-mixed"


def test_precision_override():
    """Test that a precision in `trainer_params` replaces the default."""
    config = _create(trainer_params={"precision": "32"})

    assert config.training_config.trainer_params["precision"] == "32"


def test_3D_config():
    """Test a 3D configuration with noise correlated along Z."""
    config = _create(axes="ZYX", patch_size=[8, 64, 64], noise_direction="z")

    assert config.algorithm_config.model.is_3D()
    assert config.algorithm_config.direct_denoiser is not None
    assert len(config.algorithm_config.direct_denoiser.downsampling[0]) == 3
    assert config.data_config.is_3D()


@pytest.mark.parametrize(
    "axes, n_channels, channels, expected",
    [("SCYX", 3, None, 3), ("SCYX", None, [0, 2], 2), ("SYX", None, None, 1)],
)
def test_channels(axes, n_channels, channels, expected):
    """Test that the number of channels is propagated to the model."""
    config = _create(axes=axes, n_channels=n_channels, channels=channels)

    assert config.algorithm_config.model.in_channels == expected


def test_channels_required_with_C_axis():
    """Test that the number of channels is required with a channel axis."""
    with pytest.raises(ValueError):
        _create(axes="SCYX")


def test_model_params_precedence():
    """Test that explicit parameters take precedence over `model_params`."""
    config = _create(
        noise_direction="y",
        use_direct_denoiser=False,
        model_params={
            "noise_direction": "x",
            "use_direct_denoiser": True,
            "in_channels": 4,
            "n_gaussians": 5,
            "input_shape": (32, 32),
            "s_code_channels": 16,
            "scale_initialisation": True,
            "direct_denoiser_loss": "L1",
            "checkpointed": False,
        },
    )
    algorithm = config.algorithm_config
    model = algorithm.model

    assert algorithm.noise_direction == "y"
    assert algorithm.direct_denoiser is None
    assert algorithm.n_gaussians == 5
    assert algorithm.direct_denoiser_loss == "L1"
    assert model.input_shape == (64, 64)
    assert model.in_channels == 1
    assert model.n_filters == 16
    assert model.scale_initialisation
    assert model.checkpointed is False


def test_unknown_model_param():
    """Test that an unknown network parameter is rejected."""
    with pytest.raises(ValueError, match="not_a_parameter"):
        _create(model_params={"not_a_parameter": 1})


@pytest.mark.parametrize(
    "trainer_params, match",
    [
        ({"accumulate_grad_batches": 2}, "n_grad_batches"),
        ({"gradient_clip_val": 1.0}, "gradient_clip_val"),
    ],
)
def test_unsupported_trainer_params(trainer_params, match):
    """Test that Trainer parameters of automatic optimization are rejected."""
    with pytest.raises(ValueError, match=match):
        _create(trainer_params=trainer_params)


def test_patch_size_must_match_input_shape():
    """Test that the training patch size must match the model input shape."""
    config = _create()
    config_dict = config.model_dump()
    config_dict["algorithm_config"]["model"]["input_shape"] = (128, 128)

    with pytest.raises(ValueError, match="input shape"):
        COSDDConfiguration(**config_dict)
