"""Tests for the COSDD configuration."""

import pytest

from careamics.config.algorithms import COSDDAlgorithm
from careamics.config.algorithms.cosdd_algorithm_config import (
    create_cosdd_direct_denoiser_config,
    create_cosdd_lvae_config,
)
from careamics.config.augmentations import XYRandomRotate90Config
from careamics.config.cosdd_configuration import COSDDConfiguration
from careamics.config.data import DataConfig, NoNormConfig, RandomPatchingConfig
from careamics.config.lightning.training_configuration import (
    TrainingConfig,
    default_training_dict,
)


def _configuration(**kwargs) -> COSDDConfiguration:
    """Build a COSDD configuration from algorithm, data and training configs."""
    patch_size = kwargs.pop("patch_size", (64, 64))
    input_shape = kwargs.pop("input_shape", patch_size)
    direct_denoiser = kwargs.pop("direct_denoiser", False)
    trainer_params = kwargs.pop("trainer_params", None)
    model = create_cosdd_lvae_config(input_shape, 1, 8, 2, False)
    denoiser = (
        create_cosdd_direct_denoiser_config(input_shape, 1, 8, 2, False)
        if direct_denoiser
        else None
    )
    axes = "ZYX" if len(patch_size) == 3 else "YX"
    data_config = DataConfig(
        mode="training",
        data_type="array",
        axes=axes,
        target_axes=kwargs.pop("target_axes", None),
        patching=RandomPatchingConfig(patch_size=list(patch_size)),
        normalization=NoNormConfig(),
        augmentations=kwargs.pop("augmentations", ()),
    )
    training_config = (
        TrainingConfig(**default_training_dict("cosdd", trainer_params=trainer_params))
        if trainer_params is not None
        else None
    )
    config_kwargs = {
        "experiment_name": "test",
        "algorithm_config": COSDDAlgorithm(
            model=model,
            direct_denoiser=denoiser,
            noise_direction=kwargs.pop("noise_direction", "x"),
        ),
        "data_config": data_config,
    }
    if training_config is not None:
        config_kwargs["training_config"] = training_config
    if kwargs:
        raise TypeError(f"Unexpected arguments: {sorted(kwargs)}")
    return COSDDConfiguration(**config_kwargs)


def test_valid_configuration():
    """Test that a configuration with matching patch size and model shape builds."""
    config = _configuration()

    assert isinstance(config, COSDDConfiguration)
    assert config.algorithm_config.model.input_shape == (64, 64)
    assert tuple(config.data_config.patching.patch_size) == (64, 64)


def test_patch_size_must_match_input_shape():
    """Test that the training patch size must match the model input shape."""
    with pytest.raises(ValueError, match="input shape"):
        _configuration(patch_size=(64, 64), input_shape=(128, 128))


def test_rotation_with_directional_noise_fails():
    """Test that random 90 degree rotations fail for noise along X."""
    with pytest.raises(ValueError, match="rotation"):
        _configuration(
            augmentations=[XYRandomRotate90Config()],
            noise_direction="x",
        )


def test_accumulate_grad_batches_rejected():
    """Test that Trainer gradient accumulation is rejected."""
    with pytest.raises(ValueError, match="n_grad_batches"):
        _configuration(trainer_params={"accumulate_grad_batches": 2})


def test_gradient_clip_val_rejected():
    """Test that Trainer gradient clipping is rejected."""
    with pytest.raises(ValueError, match="gradient_clip_val"):
        _configuration(trainer_params={"gradient_clip_val": 1.0})


def test_max_steps_warns():
    """Test that `max_steps` warns about the optimizer step count."""
    with pytest.warns(UserWarning, match="max_steps"):
        _configuration(trainer_params={"max_steps": 100})


def test_target_axes_rejected():
    """Test that COSDD rejects target axes."""
    with pytest.raises(ValueError, match="target_axes"):
        _configuration(target_axes="YX")


def test_set_3d_rebuilds_model_input_shape():
    """Test that `set_3D` builds the model again for the new patch size."""
    config = _configuration(direct_denoiser=True)
    config.set_3D(True, "ZYX", [8, 64, 64])

    model = config.algorithm_config.model
    denoiser = config.algorithm_config.direct_denoiser
    assert model.input_shape == (8, 64, 64)
    assert len(model.downsampling[0]) == 3
    assert denoiser is not None
    assert len(denoiser.downsampling[0]) == 3
    assert config.data_config.is_3D()

    with pytest.raises(ValueError, match="does not match the patch size"):
        config.set_3D(False, "YX", [8, 64, 64])


def test_set_3d_keeps_other_fields():
    """Test that `set_3D` keeps the fields that do not depend on the shape."""
    config = _configuration(direct_denoiser=True)
    config.algorithm_config.model.encoder_dropout = 0.1
    denoiser = config.algorithm_config.direct_denoiser
    assert denoiser is not None
    denoiser.n_filters = 4
    config.set_3D(True, "ZYX", [8, 64, 64])

    assert config.algorithm_config.model.encoder_dropout == 0.1
    assert config.algorithm_config.direct_denoiser is not None
    assert config.algorithm_config.direct_denoiser.n_filters == 4
