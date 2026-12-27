import pytest

from careamics.config.architectures import LVAEConfig
from careamics.models.constraints import COSDDConstraints


def _constraints(input_shape: tuple[int, ...], in_channels: int) -> COSDDConstraints:
    return COSDDConstraints(
        LVAEConfig(
            architecture="LVAE", input_shape=input_shape, in_channels=in_channels
        )
    )


def test_channels():
    """Input and target channels must match the model channels."""
    constraints = _constraints((64, 64), 2)
    constraints.validate_input_channels(2)
    constraints.validate_target_channels(2)

    with pytest.raises(ValueError, match="input image"):
        constraints.validate_input_channels(1)
    with pytest.raises(ValueError, match="target image"):
        constraints.validate_target_channels(3)


def test_non_multiple_spatial_shape_accepted():
    """A spatial shape that is not a multiple of the downsampling factor is accepted."""
    _constraints((64, 64), 1).validate_spatial_shape((37, 101))


def test_spatial_dimensionality_mismatch_raises():
    """A spatial shape with another dimensionality is rejected."""
    with pytest.raises(ValueError, match="dimensionality"):
        _constraints((64, 64), 1).validate_spatial_shape((5, 64, 64))
