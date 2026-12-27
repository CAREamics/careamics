import pytest
import torch

from careamics.models.cosdd import DirectDenoiser


@pytest.mark.parametrize(
    ("spatial", "downsampling"),
    [
        ((7, 6), [[1, 1], [0, 1]]),
        ((3, 5, 4), [[1, 0, 1], [0, 1, 0]]),
    ],
)
def test_output_shape_matches_input_when_size_is_not_a_multiple(spatial, downsampling):
    """Output shape matches the input when a spatial size needs padding."""
    in_channels = 1 if len(spatial) == 2 else 2
    model = DirectDenoiser(
        in_channels=in_channels,
        n_filters=4,
        n_layers=len(downsampling),
        downsampling=downsampling,
        checkpointed=True,
    )
    model.eval()
    image = torch.zeros(1, in_channels, *spatial)
    assert model(image).shape == image.shape
