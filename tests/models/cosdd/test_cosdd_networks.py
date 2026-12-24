"""Tests for the COSDD autoregressive and signal decoders."""

import pytest
import torch

from careamics.models.cosdd import PixelCNN, SDecoder


@pytest.mark.parametrize(
    "noise_direction, axis",
    [("x", -1), ("y", -2)],
)
def test_pixelcnn_is_causal(noise_direction, axis):
    """Test that the autoregressive decoder is causal along the noise direction.

    The parameters predicted for a pixel must only depend on the preceding pixels
    along the noise direction, not on the pixel itself or the following ones.
    """
    torch.manual_seed(0)
    ar_decoder = PixelCNN(
        colour_channels=1,
        s_code_channels=4,
        kernel_size=5,
        noise_direction=noise_direction,
        n_filters=8,
        n_layers=2,
        n_components=2,
    )
    x = torch.randn(1, 1, 16, 16)
    s_code = torch.randn(1, 4, 16, 16)
    position = 7

    x_perturbed = x.clone()
    x_perturbed.select(axis, position).add_(10.0)
    out = ar_decoder(x, s_code)
    out_perturbed = ar_decoder(x_perturbed, s_code)

    index = [slice(None)] * 4
    index[axis] = slice(0, position + 1)
    assert torch.equal(out[tuple(index)], out_perturbed[tuple(index)])
    index[axis] = slice(position + 1, None)
    assert not torch.equal(out[tuple(index)], out_perturbed[tuple(index)])


def test_pixelcnn_none_direction_ignores_noisy_input():
    """Test that pixel-independent noise only depends on the signal code."""
    ar_decoder = PixelCNN(
        colour_channels=1, s_code_channels=4, kernel_size=5, noise_direction="none"
    )
    s_code = torch.randn(1, 4, 8, 8)

    out = ar_decoder(torch.randn(1, 1, 8, 8), s_code)
    assert torch.equal(out, ar_decoder(torch.randn(1, 1, 8, 8), s_code))


@pytest.mark.parametrize("n_channels", [1, 2])
@pytest.mark.parametrize("noise_direction", ["x", "y", "none"])
def test_pixelcnn_loglikelihood_and_sample(n_channels, noise_direction):
    """Test the shapes of the log likelihood and of autoregressive samples."""
    ar_decoder = PixelCNN(
        colour_channels=n_channels,
        s_code_channels=4,
        kernel_size=5,
        noise_direction=noise_direction,
        n_filters=8,
        n_layers=2,
        n_components=3,
    )
    x = torch.randn(2, n_channels, 8, 12)
    s_code = torch.randn(2, 4, 8, 12)

    params = ar_decoder(x, s_code)
    assert params.shape == (2, 3 * 3 * n_channels, 8, 12)
    log_p = ar_decoder.loglikelihood(x, params)
    assert log_p.shape == x.shape
    assert torch.isfinite(log_p).all()

    sample = ar_decoder.sample(s_code)
    assert sample.shape == x.shape
    assert sample.device == s_code.device
    assert sample.std() > 0


def test_s_decoder():
    """Test the signal decoder output shape and minimum number of layers."""
    s_decoder = SDecoder(colour_channels=2, s_code_channels=4, n_filters=8)
    assert s_decoder(torch.randn(1, 4, 8, 8)).shape == (1, 2, 8, 8)

    with pytest.raises(ValueError):
        SDecoder(colour_channels=1, s_code_channels=4, n_layers=1)
