import pytest

from careamics.config.architectures import LVAEConfig
from careamics.models.constraints import MicroSplitConstraints


@pytest.mark.parametrize("n_channels", [1, 2, 5])
def test_validate_input_channels_accepts_any(n_channels):
    """Source data channels do not map to model input channels in MicroSplit."""
    constraints = MicroSplitConstraints(
        LVAEConfig(architecture="LVAE", output_channels=2)
    )
    constraints.validate_input_channels(n_channels)
