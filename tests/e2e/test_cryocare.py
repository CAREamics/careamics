"""End-to-end tests for CryoCARE using CryoCAREamist."""

from pathlib import Path

import numpy as np
import pytest
import tifffile

from careamics.config.factories import create_cryocare_config
from careamics.cryocareamist import CryoCAREamist

SHAPE = (64, 64, 64)
TILE_SIZE = (32, 32, 32)
TILE_OVERLAP = (16, 16, 16)


@pytest.fixture
def reconstructions() -> tuple[np.ndarray, np.ndarray]:
    """Odd and even reconstructions of a single tomogram."""
    rng = np.random.default_rng(42)
    odd = rng.random(SHAPE, dtype=np.float32)
    even = rng.random(SHAPE, dtype=np.float32)
    return odd, even


@pytest.fixture
def trained_cryocareamist(
    tmp_path: Path, reconstructions: tuple[np.ndarray, np.ndarray]
) -> CryoCAREamist:
    """CryoCAREamist trained for a single step on `reconstructions`."""
    config = create_cryocare_config(
        experiment_name="e2e_cryocare",
        data_type="array",
        axes="ZYX",
        patch_size=[16, 16, 16],
        batch_size=2,
        num_epochs=1,
        num_steps=1,
        n_val_patches=20,
    )
    careamist = CryoCAREamist(config, work_dir=tmp_path)
    careamist.train(*reconstructions)
    return careamist


def test_train_and_predict(
    trained_cryocareamist: CryoCAREamist,
    reconstructions: tuple[np.ndarray, np.ndarray],
):
    """Test training then tiled prediction on paired reconstructions."""
    predictions, _ = trained_cryocareamist.predict(
        *reconstructions, tile_size=TILE_SIZE, tile_overlap=TILE_OVERLAP
    )

    assert len(predictions) == 1
    assert predictions[0].squeeze().shape == SHAPE
    assert np.isfinite(predictions[0]).all()


def test_predict_to_disk(
    tmp_path: Path,
    trained_cryocareamist: CryoCAREamist,
    reconstructions: tuple[np.ndarray, np.ndarray],
):
    """Test that predictions are written to disk as TIFF files."""
    prediction_dir = tmp_path / "predictions"

    trained_cryocareamist.predict_to_disk(
        *reconstructions,
        tile_size=TILE_SIZE,
        tile_overlap=TILE_OVERLAP,
        prediction_dir=prediction_dir,
    )

    written = list(prediction_dir.rglob("*.tif*"))
    assert len(written) == 1
    assert tifffile.imread(written[0]).squeeze().shape == SHAPE


def test_predict_from_checkpoint(
    tmp_path: Path,
    trained_cryocareamist: CryoCAREamist,
    reconstructions: tuple[np.ndarray, np.ndarray],
):
    """Test that a model reloaded from its checkpoint gives the same predictions."""
    checkpoint_path = (
        tmp_path / "checkpoints" / "e2e_cryocare_0" / "e2e_cryocare_last.ckpt"
    )
    assert checkpoint_path.exists()

    predictions, _ = trained_cryocareamist.predict(
        *reconstructions,
        tile_size=TILE_SIZE,
        tile_overlap=TILE_OVERLAP,
        checkpoint=checkpoint_path,
    )

    loaded = CryoCAREamist(checkpoint_path=checkpoint_path, work_dir=tmp_path)
    loaded_predictions, _ = loaded.predict(
        *reconstructions, tile_size=TILE_SIZE, tile_overlap=TILE_OVERLAP
    )

    np.testing.assert_allclose(loaded_predictions[0], predictions[0], rtol=1e-5)
