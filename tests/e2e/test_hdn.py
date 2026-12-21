from pathlib import Path

import numpy as np
import pytest

from careamics.careamist import CAREamist
from careamics.config.factories import create_advanced_hdn_config
from careamics.config.noise_model import GaussianMixtureNMConfig, MultiChannelNMConfig
from careamics.noise_model import MultiChannelNoiseModel


def _make_noise_model(n_channels: int, max_signal: float) -> MultiChannelNoiseModel:
    """Create a noise model with random weights."""
    rng = np.random.default_rng(42)
    return MultiChannelNoiseModel.from_config(
        MultiChannelNMConfig(
            noise_models=[
                GaussianMixtureNMConfig(
                    weight=rng.random((6, 2)),
                    min_signal=0.0,
                    max_signal=max_signal,
                    min_var=100.0,
                    n_gaussian=2,
                    n_coeff=2,
                )
                for _ in range(n_channels)
            ]
        )
    )


@pytest.mark.parametrize(
    "n_data_channels, n_channels, channels, use_noise_model",
    [
        (2, 2, None, False),
        (2, 2, None, True),
        (3, None, [0, 2], False),
    ],
)
def test_hdn_multichannel(
    tmp_path: Path,
    n_data_channels: int,
    n_channels: int | None,
    channels: list[int] | None,
    use_noise_model: bool,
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
        use_noise_model=use_noise_model,
        model_params={"z_dims": [32, 32], "n_filters": 16},
    )
    assert config.algorithm_config.model.in_channels == n_model_channels
    assert config.algorithm_config.model.output_channels == n_model_channels

    careamist = CAREamist(config=config, work_dir=tmp_path)
    careamist.train(
        train_data=train_data,
        val_data=train_data,
        noise_model=(
            _make_noise_model(n_model_channels, max_signal=255.0)
            if use_noise_model
            else None
        ),
    )

    predictions, _ = careamist.predict(pred_data=train_data)
    assert predictions[0].shape == (2, n_model_channels, 64, 64)
    assert np.isfinite(predictions[0]).all()
