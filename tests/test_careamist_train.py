"""Tests for CAREamist."""

import json
import warnings
from pathlib import Path

import numpy as np
import pytest
import tifffile

from careamics.careamist import CAREamist
from careamics.config.factories.care_n2n_factory import create_advanced_care_config
from careamics.config.factories.hdn_factory import create_hdn_config
from careamics.config.factories.microsplit_factory import (
    create_advanced_microsplit_config,
)
from careamics.config.factories.n2v_factory import create_advanced_n2v_config
from careamics.dataset.factory import IndependentTargets


def random_array(shape: tuple[int, ...], seed: int = 42):
    """Return a random array with values between 0 and 255."""
    rng = np.random.default_rng(seed)
    return (rng.integers(0, 255, shape)).astype(np.float32)


def _microsplit_config():
    return create_advanced_microsplit_config(
        experiment_name="test",
        data_type="array",
        axes="SCYX",
        n_channels_out=2,
        patch_size=(64, 64),
        batch_size=2,
        num_epochs=1,
        multiscale_count=1,
        use_noise_model=False,
    )


@pytest.mark.mps_gh_fail
def test_train_microsplit_multichannel_target_mode(tmp_path: Path) -> None:
    """Test MicroSplit training from multiplexed targets only."""
    target = random_array((2, 2, 80, 80))
    careamist = CAREamist(config=_microsplit_config(), work_dir=tmp_path)

    careamist.train(train_data_target=target, val_data_target=target)


@pytest.mark.mps_gh_fail
def test_train_microsplit_independent_targets_mode(tmp_path: Path) -> None:
    """Test MicroSplit training from independent target channel sources."""
    targets = IndependentTargets(
        [random_array((2, 1, 80, 80)), random_array((2, 1, 72, 88))]
    )
    careamist = CAREamist(config=_microsplit_config(), work_dir=tmp_path)

    careamist.train(train_data_target=targets, val_data_target=targets)


def test_train_error_no_data(tmp_path: Path):
    """Test that a ValueError is raised when no training data is provided."""
    config = create_advanced_n2v_config(
        experiment_name="test",
        data_type="array",
        axes="YX",
        patch_size=(8, 8),
        batch_size=2,
        num_epochs=1,
        roi_size=5,
        masked_pixel_percentage=5,
    )
    careamist = CAREamist(config=config, work_dir=tmp_path)

    with pytest.raises(ValueError, match="Training data must be provided"):
        careamist.train()


def test_train_error_no_target_data(tmp_path: Path):
    """Test that a ValueError is raised when no training data is provided."""
    train_array = np.ones((32, 32))
    train_target_array = np.ones((32, 32))
    val_array = np.ones((32, 32))

    config = create_advanced_care_config(
        experiment_name="test",
        data_type="array",
        axes="YX",
        patch_size=(8, 8),
        batch_size=2,
        num_epochs=1,
    )
    careamist = CAREamist(config=config, work_dir=tmp_path)

    with pytest.raises(ValueError, match="Training target data must be provided"):
        careamist.train(train_data=train_array, val_data=val_array)
    with pytest.raises(ValueError, match="Validation target data must be provided"):
        careamist.train(
            train_data=train_array,
            train_data_target=train_target_array,
            val_data=val_array,
        )


@pytest.mark.mps_gh_fail
def test_train_hdn_supervised(tmp_path: Path):
    """Test that a supervised HDN trains against target data."""
    train_array = random_array((2, 64, 64), seed=0)
    target_array = random_array((2, 64, 64), seed=1)
    config = create_hdn_config(
        experiment_name="test",
        data_type="array",
        axes="SYX",
        patch_size=(64, 64),
        batch_size=2,
        num_epochs=1,
        supervised=True,
    )
    careamist = CAREamist(config=config, work_dir=tmp_path)

    careamist.train(
        train_data=train_array,
        train_data_target=target_array,
        val_data=train_array,
        val_data_target=target_array,
    )

    predicted, _ = careamist.predict(train_array)
    assert predicted[0].shape == (2, 64, 64)


def test_train_hdn_unsupervised_rejects_target(tmp_path: Path):
    """Test that an unsupervised HDN rejects target data."""
    train_array = random_array((2, 64, 64))
    config = create_hdn_config(
        experiment_name="test",
        data_type="array",
        axes="SYX",
        patch_size=(64, 64),
        batch_size=2,
        num_epochs=1,
    )
    careamist = CAREamist(config=config, work_dir=tmp_path)

    with pytest.raises(ValueError, match="supervised=True"):
        careamist.train(
            train_data=train_array,
            train_data_target=train_array,
            val_data=train_array,
            val_data_target=train_array,
        )


def test_v2_train_array(tmp_path: Path):
    """Test that CAREamist can be trained on arrays."""
    train_array = random_array((32, 32), seed=42)
    val_array = random_array((32, 32), seed=43)

    config = create_advanced_n2v_config(
        experiment_name="test",
        data_type="array",
        axes="YX",
        patch_size=(8, 8),
        batch_size=2,
        num_epochs=1,
        roi_size=5,
        masked_pixel_percentage=5,
    )

    careamist = CAREamist(config=config, work_dir=tmp_path)
    careamist.train(train_data=train_array, val_data=val_array)
    assert len(careamist.get_checkpoints()) > 0
    checkpoint_record_path = careamist.get_checkpoint_root() / "checkpoint_record.json"
    assert checkpoint_record_path.is_file()
    with open(checkpoint_record_path) as f:
        data = json.load(f)
    # For default N2V set up selected should be last
    assert data["selected"] == data["last"]


def test_v2_train_array_auto_val_split_small_data(tmp_path: Path):
    """Test that a clear ValueError is raised when auto val split has too few patches.

    With a 16x16 image and 8x8 patches only 4 patches are available, but the default
    n_val_patches is 8. This should raise a descriptive ValueError instead of a cryptic
    NaN probabilities error from numpy.
    """
    train_array = random_array((32, 32), seed=42)

    config = create_advanced_n2v_config(
        experiment_name="test",
        data_type="array",
        axes="YX",
        patch_size=(16, 16),
        batch_size=1,
        num_epochs=1,
        roi_size=5,
        masked_pixel_percentage=5,
    )

    careamist = CAREamist(config=config, work_dir=tmp_path)
    with pytest.raises(ValueError, match="n_val_patches"):
        careamist.train(train_data=train_array)


@pytest.mark.parametrize("independent_channels", [False, True])
def test_v2_train_array_channel(tmp_path: Path, independent_channels: bool):
    """Test that CAREamist can be trained on arrays with channels."""
    train_array = random_array((32, 32, 3), seed=42)
    val_array = random_array((32, 32, 3), seed=43)

    config = create_advanced_n2v_config(
        experiment_name="test",
        data_type="array",
        axes="YXC",
        patch_size=(8, 8),
        batch_size=2,
        num_epochs=1,
        n_channels=3,
        roi_size=5,
        masked_pixel_percentage=5,
    )
    config.algorithm_config.model.in_channels = 3
    config.algorithm_config.model.num_classes = 3
    config.algorithm_config.model.independent_channels = independent_channels

    careamist = CAREamist(config=config, work_dir=tmp_path)
    careamist.train(train_data=train_array, val_data=val_array)

    assert len(careamist.get_checkpoints()) > 0


def test_v2_train_array_3d(tmp_path: Path):
    """Test that CAREamist can be trained on 3D arrays."""
    train_array = random_array((8, 32, 32), seed=42)
    val_array = random_array((8, 32, 32), seed=43)

    config = create_advanced_n2v_config(
        experiment_name="test",
        data_type="array",
        axes="ZYX",
        patch_size=(8, 16, 16),
        batch_size=2,
        num_epochs=1,
        roi_size=5,
        masked_pixel_percentage=5,
    )

    careamist = CAREamist(config=config, work_dir=tmp_path)
    careamist.train(train_data=train_array, val_data=val_array)

    assert len(careamist.get_checkpoints()) > 0


def test_v2_train_tiff_in_memory(tmp_path: Path):
    """Test that CAREamist can be trained with tiff files in memory."""
    train_array = random_array((32, 32), seed=42)
    val_array = random_array((32, 32), seed=43)

    train_file = tmp_path / "train.tiff"
    tifffile.imwrite(train_file, train_array)

    val_file = tmp_path / "val.tiff"
    tifffile.imwrite(val_file, val_array)

    config = create_advanced_n2v_config(
        experiment_name="test",
        data_type="tiff",
        axes="YX",
        patch_size=(8, 8),
        batch_size=2,
        num_epochs=1,
        roi_size=5,
        masked_pixel_percentage=5,
    )

    careamist = CAREamist(config=config, work_dir=tmp_path)
    careamist.train(train_data=train_file, val_data=val_file)

    assert len(careamist.get_checkpoints()) > 0


def test_v2_train_tiff_not_in_memory(tmp_path: Path):
    """Test N2V training from tiff files with in_memory=False (on-disk reading)."""
    train_array = random_array((32, 32), seed=42)
    val_array = random_array((32, 32), seed=43)

    train_file = tmp_path / "train.tiff"
    tifffile.imwrite(train_file, train_array)

    val_file = tmp_path / "val.tiff"
    tifffile.imwrite(val_file, val_array)

    config = create_advanced_n2v_config(
        experiment_name="test",
        data_type="tiff",
        axes="YX",
        patch_size=(8, 8),
        batch_size=2,
        num_epochs=1,
        roi_size=5,
        masked_pixel_percentage=5,
        in_memory=False,
    )

    careamist = CAREamist(config=config, work_dir=tmp_path)
    careamist.train(train_data=train_file, val_data=val_file)

    assert len(careamist.get_checkpoints()) > 0


def test_init_from_checkpoint(tmp_path: Path, checkpoint):
    """Ensure CAREamist can be initialised from a checkpoint."""
    checkpoint_path, expected_module_type, expected_config = checkpoint

    careamist = CAREamist(checkpoint_path=checkpoint_path, work_dir=tmp_path)

    assert isinstance(careamist.model, expected_module_type)

    # careamist by default enables progress bar during initialization
    expected_config.training_config.trainer_params["enable_progress_bar"] = True
    assert careamist.config == expected_config


def test_train_log_every_n_steps_capped_to_n_batches(tmp_path: Path):
    """Test that the default log interval is capped and does not warn."""
    train_array = random_array((16, 16), seed=42)
    val_array = random_array((16, 16), seed=43)

    config = create_advanced_n2v_config(
        experiment_name="test",
        data_type="array",
        axes="YX",
        patch_size=(16, 16),
        batch_size=1024,
        num_epochs=1,
        n_val_patches=1,
        roi_size=5,
        masked_pixel_percentage=5,
    )

    careamist = CAREamist(config=config, work_dir=tmp_path, enable_progress_bar=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        careamist.train(train_data=train_array, val_data=val_array)

    assert careamist.trainer.log_every_n_steps == 1
    assert not any(
        "smaller than the logging interval" in str(warning.message)
        for warning in caught
    )


def test_train_log_every_n_steps_user_value_kept(tmp_path: Path):
    """Test that a user log interval is kept and the epoch training loss is logged."""
    train_array = random_array((16, 16), seed=42)
    val_array = random_array((16, 16), seed=43)

    config = create_advanced_n2v_config(
        experiment_name="test",
        data_type="array",
        axes="YX",
        patch_size=(16, 16),
        batch_size=1024,
        num_epochs=1,
        n_val_patches=1,
        roi_size=5,
        masked_pixel_percentage=5,
        trainer_params={"log_every_n_steps": 50},
    )

    careamist = CAREamist(config=config, work_dir=tmp_path, enable_progress_bar=False)
    careamist.train(train_data=train_array, val_data=val_array)

    assert careamist.trainer.log_every_n_steps == 50
    assert len(careamist.get_losses().train_loss.epoch) == 1
