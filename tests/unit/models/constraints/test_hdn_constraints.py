from contextlib import nullcontext

import pytest

from careamics.config.architectures import LVAEConfig
from careamics.models.constraints import HDNConstraints


@pytest.mark.parametrize(
    "n_channels, expected_error",
    [
        (3, nullcontext()),
        (1, pytest.raises(ValueError, match="input image")),
        (4, pytest.raises(ValueError, match="input image")),
    ],
)
def test_validate_input_channels(n_channels, expected_error):
    constraints = HDNConstraints(
        LVAEConfig(architecture="LVAE", in_channels=3, output_channels=3)
    )
    with expected_error:
        constraints.validate_input_channels(n_channels)
