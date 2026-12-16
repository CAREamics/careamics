from pathlib import Path

import numpy as np
import pytest

from careamics.careamist import CAREamist
from careamics.config.factories import create_advanced_hdn_config


@pytest.mark.parametrize(
    "n_data_channels, n_channels, channels",
    [
        (2, 2, None),
        (3, None, [0, 2]),
    ],
)
def test_hdn_multichannel(
    tmp_path: Path,
    n_data_channels: int,
    n_channels: int | None,
    channels: list[int] | None,
):
    """Test e2e self-supervised HDN training and prediction on multichannel data."""
    n_model_channels = 2
    rng = np.random.default_rng(42)
    train_data = rng.integers(0, 255, (2, n_data_channels, 64, 64)).astype(np.float32)

    config = create_advanced_hdn_config(
        experiment_name="e2e_hdn_multichannel",
        data_type="array",
        axes="SCYX",
        patch_size=(64, 64),
        batch_size=2,
        num_epochs=1,
        n_channels=n_channels,
        channels=channels,
        model_params={"z_dims": [32, 32], "n_filters": 16},
    )
    assert config.algorithm_config.model.in_channels == n_model_channels
    assert config.algorithm_config.model.output_channels == n_model_channels

    careamist = CAREamist(config=config, work_dir=tmp_path)
    careamist.train(train_data=train_data, val_data=train_data)

    predictions, _ = careamist.predict(pred_data=train_data)
    assert predictions[0].shape == (2, n_model_channels, 64, 64)
