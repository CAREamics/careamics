from collections.abc import Sequence

import numpy as np
import pytest
from tests.functional.dataset.utils import track_patching

from careamics.config.data.data_config import DataConfig
from careamics.dataset.factory import (
    TrainValSplitData,
    create_tilt_axis_split_datasets,
)
from careamics.dataset.factory.val_split import create_tilt_axis_split, create_val_split
from careamics.dataset.patching import (
    FixedPatching,
    StratifiedPatching,
)


# TODO move to unit
@pytest.mark.parametrize(
    "data_shapes,patch_size",
    [
        [[(2, 1, 64, 64), (1, 1, 43, 71), (3, 1, 16, 9)], (8, 8)],
        [[(2, 1, 64, 64), (1, 1, 43, 71), (3, 1, 14, 9)], (8, 5)],
        [[(2, 1, 64, 64, 64), (1, 1, 43, 71, 46), (3, 1, 16, 9, 12)], (8, 8, 8)],
        [[(2, 1, 64, 64, 64), (1, 1, 43, 71, 46), (3, 1, 14, 9, 12)], (8, 5, 7)],
    ],
)
def test_train_val_complementary(
    data_shapes: Sequence[Sequence[int]], patch_size: Sequence[int]
):
    """
    Test that created train and validation patching strategies are complements.

    i.e. patches from each do not ever overlap.
    """
    rng = np.random.default_rng(42)
    patching_strategy = StratifiedPatching(data_shapes, patch_size, 42)

    n_val_patches = int(np.ceil(patching_strategy.n_patches * 0.1))  # 10% of patches
    train_strat, val_strat = create_val_split(patching_strategy, n_val_patches, rng)

    train_tracking_arrays = track_patching(
        train_strat, data_shapes, patch_size, epochs=5
    )
    val_tracking_arrays = track_patching(val_strat, data_shapes, patch_size, epochs=5)

    # check not all zeros
    assert any((train_array != 0).any() for train_array in train_tracking_arrays)
    assert any((val_array != 0).any() for val_array in val_tracking_arrays)
    for train_array, val_array in zip(
        train_tracking_arrays, val_tracking_arrays, strict=True
    ):
        # there should never be any pixels ever selected in both the train and val
        assert not np.logical_and(train_array != 0, val_array != 0).all()


@pytest.mark.parametrize("axis_length", [16, 18, 24])
def test_tilt_axis_split_reserves_minimum_validation_patch(axis_length: int):
    """Reserve one validation cell for a small requested fraction."""
    patching_strategy = StratifiedPatching(
        [(1, 1, axis_length, 16, 16)], (8, 8, 8), seed=42
    )

    train, val = create_tilt_axis_split(patching_strategy, "Z", 0.1)
    assert train.n_patches > 0
    assert val.n_patches == 4
    assert all(val.get_patch_spec(i)["coords"][0] == 0 for i in range(val.n_patches))
    assert all(
        train.get_patch_spec(i)["coords"][0] >= 8 for i in range(train.n_patches)
    )


def test_tilt_axis_split_raises_when_no_training_patch_remains():
    """Raise when the rounded validation slab occupies the whole axis."""
    patching_strategy = StratifiedPatching([(1, 1, 16, 16, 16)], (8, 8, 8), seed=42)

    with pytest.raises(ValueError, match="no training patches"):
        create_tilt_axis_split(patching_strategy, "Z", 0.9)


@pytest.mark.parametrize("fraction,cutoff", [(0.24, 16), (0.32, 24), (0.3125, 24)])
def test_tilt_axis_split_rounds_to_nearest_grid_boundary(fraction: float, cutoff: int):
    """Round the validation boundary to the nearest grid boundary, with halves up."""
    patching = StratifiedPatching([(1, 1, 64, 16, 16)], (8, 8, 8), seed=42)
    train, val = create_tilt_axis_split(patching, "Z", fraction)

    assert val.n_patches == cutoff // 8 * 4
    assert (
        max(val.get_patch_spec(i)["coords"][0] + 8 for i in range(val.n_patches))
        == cutoff
    )
    assert all(
        train.get_patch_spec(i)["coords"][0] >= cutoff for i in range(train.n_patches)
    )


def test_create_tilt_axis_split_datasets():
    """Test that train and validation datasets using a tilt-axis split."""
    config = DataConfig(
        mode="training",
        data_type="array",
        axes="SCZYX",
        patching={"name": "stratified", "patch_size": (8, 8, 8), "seed": 42},
        normalization={"name": "none"},
        batch_size=1,
    )
    data = np.zeros((1, 1, 64, 64, 64), dtype=np.float32)

    train_dataset, val_dataset = create_tilt_axis_split_datasets(
        config=config,
        data=TrainValSplitData(train_data=[data], n_val_patches=10),
        loading=None,
        tilt_axis="Y",
        validation_fraction=0.25,
        rng=np.random.default_rng(42),
    )

    assert len(train_dataset) > 0
    assert len(val_dataset) == 10
    assert len(val_dataset) > 0
    train_spec = train_dataset.patch_constructor.patching_strategy.get_patch_spec(0)
    val_spec = val_dataset.patch_constructor.patching_strategy.get_patch_spec(0)
    assert train_spec["coords"][1] >= 16
    assert val_spec["coords"][1] + 8 <= 16


def test_create_tilt_axis_split_datasets_with_patch_filter():
    """Test that background patch filtering is compatible with a tilt-axis split."""
    config = DataConfig(
        mode="training",
        data_type="array",
        axes="SCZYX",
        patching={"name": "stratified", "patch_size": (8, 8, 8), "seed": 42},
        normalization={"name": "none"},
        patch_filter={"name": "max", "threshold": 0.5},
        batch_size=1,
    )
    # foreground in the second half along X, background elsewhere
    data = np.zeros((1, 1, 32, 32, 32), dtype=np.float32)
    data[..., 16:] = 1.0

    train_dataset, val_dataset = create_tilt_axis_split_datasets(
        config=config,
        data=TrainValSplitData(train_data=[data], n_val_patches=4),
        loading=None,
        tilt_axis="Y",
        validation_fraction=0.25,
        rng=np.random.default_rng(42),
    )

    train_patching = train_dataset.patch_constructor.patching_strategy
    val_patching = val_dataset.patch_constructor.patching_strategy
    assert len(train_dataset) > 0
    assert len(val_dataset) > 0
    assert all(
        train_patching.get_patch_spec(i)["coords"][1] >= 8
        for i in range(train_patching.n_patches)
    )
    assert all(
        val_patching.get_patch_spec(i)["coords"][1] + 8 <= 8
        for i in range(val_patching.n_patches)
    )


def _val_coords(val: FixedPatching) -> list[tuple[int, int, tuple[int, ...]]]:
    specs = [val.get_patch_spec(i) for i in range(val.n_patches)]
    return [(s["data_idx"], s["sample_idx"], tuple(s["coords"])) for s in specs]


def test_tilt_axis_split_draws_n_val_patches():
    """Draw the requested number of patches and exclude the whole slab from training."""
    data_shapes = [(2, 1, 64, 64, 64), (1, 1, 32, 64, 48)]
    patching = StratifiedPatching(data_shapes, (8, 8, 8), seed=42)
    train, val = create_tilt_axis_split(
        patching, "Y", 0.25, n_val_patches=30, rng=np.random.default_rng(42)
    )

    val_coords = _val_coords(val)
    assert len(val_coords) == 30
    assert len(set(val_coords)) == 30
    assert all(coords[1] + 8 <= 16 for _, _, coords in val_coords)
    # unselected slab patches are not used for training either
    assert all(
        train.get_patch_spec(i)["coords"][1] >= 16 for i in range(train.n_patches)
    )


def test_tilt_axis_split_is_reproducible():
    """Draw the same validation patches with the same seed."""

    def split(seed: int) -> list[tuple[int, int, tuple[int, ...]]]:
        patching = StratifiedPatching([(2, 1, 32, 32, 32)], (8, 8, 8), seed=42)
        _, val = create_tilt_axis_split(
            patching, "Z", 0.25, n_val_patches=10, rng=np.random.default_rng(seed)
        )
        return _val_coords(val)

    assert split(1) == split(1)
    assert split(1) != split(2)


def test_tilt_axis_split_warns_when_slab_too_small():
    """Use all slab patches and warn when fewer than requested are available."""
    patching = StratifiedPatching([(1, 1, 16, 16, 16)], (8, 8, 8), seed=42)
    with pytest.warns(UserWarning, match="only contains 4 patches"):
        _, val = create_tilt_axis_split(
            patching, "Z", 0.1, n_val_patches=20, rng=np.random.default_rng(42)
        )
    assert val.n_patches == 4
