from contextlib import nullcontext as does_not_raise

import pytest

from careamics.config.architectures import LVAEConfig
from careamics.models.lvae import LVAE


@pytest.mark.parametrize(
    "in_channels, multiscale_count, exp_error",
    [
        (1, 1, does_not_raise()),
        (2, 1, does_not_raise()),
        (1, 2, does_not_raise()),
        (2, 2, pytest.raises(ValueError, match="single input channel")),
    ],
)
def test_multichannel_multiscale_incompatible(in_channels, multiscale_count, exp_error):
    """Test that multiple input channels are rejected with multiscale processing."""
    # built from the config defaults, bypassing the config validation
    params = LVAEConfig(architecture="LVAE", z_dims=[32, 32], n_filters=16).model_dump()
    params.update(in_channels=in_channels, multiscale_count=multiscale_count)

    with exp_error:
        LVAE(**params)
