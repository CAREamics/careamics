"""Tests for the noise model configurations."""

import numpy as np
import pytest

from careamics.config.noise_model import GaussianMixtureNMConfig, MultiChannelNMConfig


def test_multichannel_nm_config_rejects_wrong_channel_order() -> None:
    weights = np.ones((3, 2), dtype=np.float32)
    cfg0, cfg1 = (
        GaussianMixtureNMConfig(
            weight=weights, min_signal=0.0, max_signal=255.0, channel_index=i
        )
        for i in range(2)
    )

    with pytest.raises(ValueError, match="Channel order mismatch"):
        MultiChannelNMConfig(noise_models=[cfg1, cfg0])
