"""Tests for the tilt-axis validation split in the data module."""

from collections.abc import Sequence

import numpy as np
import pytest
import torch
from lightning.pytorch import Callback, Trainer

from careamics.config.factories import create_advanced_cryocare_config
from careamics.lightning.data import CareamicsDataModule
from careamics.lightning.modules import CryoCAREModule

PATCH_SIZE = (16, 16, 16)
DATA_SHAPE = (1, 32, 64, 32)


class _PatchTrackerCallback(Callback):
    """Track the location of training and validation patches."""

    def __init__(self, data_shape: Sequence[int]):
        super().__init__()
        self.train_tracking = np.zeros(data_shape, dtype=bool)
        self.val_tracking = np.zeros(data_shape, dtype=bool)

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx) -> None:
        self._track(batch, self.train_tracking)

    def on_validation_batch_start(
        self, trainer, pl_module, batch, batch_idx, dataloader_idx=0
    ) -> None:
        self._track(batch, self.val_tracking)

    @staticmethod
    def _track(batch, tracking: np.ndarray) -> None:
        region = batch[0]
        specs = region.region_spec
        # collated specs hold one tensor per spatial axis, indexed by batch
        for i in range(region.data.shape[0]):
            coords = [int(c[i]) for c in specs["coords"]]
            patch_size = [int(ps[i]) for ps in specs["patch_size"]]
            patch_slice = (
                int(specs["sample_idx"][i]),
                ...,
                *(slice(c, c + ps) for c, ps in zip(coords, patch_size, strict=True)),
            )
            tracking[patch_slice] = True


def _data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(42)
    even = rng.normal(size=DATA_SHAPE).astype(np.float32)
    odd = rng.normal(size=DATA_SHAPE).astype(np.float32)
    return even, odd


def _config(tilt_axis: str = "Y", validation_fraction: float = 0.25):
    config = create_advanced_cryocare_config(
        experiment_name="test",
        data_type="array",
        axes="SZYX",
        patch_size=PATCH_SIZE,
        batch_size=2,
        num_epochs=1,
        tilt_axis=tilt_axis,
        validation_fraction=validation_fraction,
        model_params={"depth": 2, "num_channels_init": 8},
        seed=42,
    )
    return config


@pytest.mark.parametrize("tilt_axis", ["Z", "Y", "X"])
def test_tilt_axis_split(tilt_axis: str):
    """Reserve a slab along the tilt axis for validation."""
    even, odd = _data()
    config = _config(tilt_axis=tilt_axis)
    datamodule = CareamicsDataModule(
        data_config=config.data_config, train_data=even, train_data_target=odd
    )
    datamodule.setup("fit")

    axis_idx = "ZYX".index(tilt_axis)
    cutoff = PATCH_SIZE[axis_idx]  # 25% of the axis rounds to one patch
    train_patching = datamodule.train_dataset.patch_constructor.patching_strategy
    val_patching = datamodule.val_dataset.patch_constructor.patching_strategy

    assert val_patching.n_patches > 0
    assert all(
        train_patching.get_patch_spec(i)["coords"][axis_idx] >= cutoff
        for i in range(train_patching.n_patches)
    )
    assert all(
        val_patching.get_patch_spec(i)["coords"][axis_idx] + PATCH_SIZE[axis_idx]
        <= cutoff
        for i in range(val_patching.n_patches)
    )
    assert datamodule.val_patch_specs is not None
    assert len(datamodule.val_patch_specs) == val_patching.n_patches


def test_validation_fraction(tmp_path):
    """Size the validation slab according to the validation fraction."""
    even, odd = _data()
    config = _config(tilt_axis="Y", validation_fraction=0.5)
    datamodule = CareamicsDataModule(
        data_config=config.data_config, train_data=even, train_data_target=odd
    )
    datamodule.setup("fit")

    val_patching = datamodule.val_dataset.patch_constructor.patching_strategy
    assert (
        max(
            val_patching.get_patch_spec(i)["coords"][1] + PATCH_SIZE[1]
            for i in range(val_patching.n_patches)
        )
        == 32
    )


def test_fit_with_tilt_axis_split(tmp_path):
    """Train CryoCARE without overlap between training and validation patches."""
    even, odd = _data()
    config = _config()
    datamodule = CareamicsDataModule(
        data_config=config.data_config, train_data=even, train_data_target=odd
    )
    tracker = _PatchTrackerCallback(DATA_SHAPE)
    trainer = Trainer(
        max_epochs=1,
        default_root_dir=tmp_path,
        callbacks=[tracker],
        logger=False,
        enable_progress_bar=False,
    )
    trainer.fit(CryoCAREModule(config.algorithm_config), datamodule=datamodule)

    assert tracker.train_tracking.any()
    assert tracker.val_tracking.any()
    assert not np.logical_and(tracker.train_tracking, tracker.val_tracking).any()
    # validation slab along Y
    assert not tracker.train_tracking[..., :16, :].any()
    assert not tracker.val_tracking[..., 16:, :].any()

    ckpt_path = tmp_path / "last.ckpt"
    trainer.save_checkpoint(ckpt_path)
    checkpoint = torch.load(ckpt_path, weights_only=False)
    state = checkpoint[CareamicsDataModule.__qualname__]
    assert state["val_patch_specs"] == datamodule.val_patch_specs


@pytest.mark.parametrize(
    "val_kwargs",
    [
        {"val_data": "even", "val_data_target": "odd"},
        {"val_data": "even"},
        {"val_data_target": "odd"},
    ],
)
def test_validation_data_raises(val_kwargs: dict):
    """Reject validation data with a CryoCARE configuration."""
    even, odd = _data()
    arrays = {"even": even, "odd": odd}
    config = _config()

    with pytest.raises(ValueError, match="CryoCARE does not accept validation data"):
        CareamicsDataModule(
            data_config=config.data_config,
            train_data=even,
            train_data_target=odd,
            **{key: arrays[value] for key, value in val_kwargs.items()},
        )
