import pytest
import torch
from torch import nn

from careamics.config.architectures import LVAEConfig
from careamics.models.model_factory import model_factory

pytestmark = pytest.mark.lvae


def _config(**overrides) -> LVAEConfig:
    params = {
        "architecture": "LVAE",
        "input_shape": (64, 64),
        "n_filters": 8,
        "z_dims": [8, 8],
    }
    params.update(overrides)
    return LVAEConfig(**params)


def test_in_channels_accepts_three_channel_input():
    """A model with ``in_channels=3`` runs on a 3-channel input."""
    model = model_factory(_config(in_channels=3))
    assert model.color_ch == 3
    model.eval()
    output, _td_data = model(torch.zeros(1, 3, 64, 64))
    assert output.shape[2:] == (64, 64)


def test_conv1x1_head_has_no_output_layer():
    """``conv1x1`` is a kernel-1 convolution and emits ``output_channels``."""
    output_channels = 2
    model = model_factory(
        _config(
            output_channels=output_channels,
            predict_logvar=False,
            decoder_head="conv1x1",
        )
    )
    assert isinstance(model.final_top_down, nn.Conv2d)
    assert model.final_top_down.kernel_size == (1, 1)
    assert model.final_top_down.out_channels == output_channels
    assert all("output_layer" not in key for key in model.state_dict())

    model.eval()
    output, _td_data = model(torch.zeros(1, 1, 64, 64))
    assert output.shape[1] == output_channels


def test_spatial_pad_returns_input_size():
    """Padding accepts a size that is not a multiple of the downsampling.

    ``crop_q_to_even`` is off so an odd latent map is left unchanged.
    """
    spatial = (65, 66)
    model = model_factory(
        _config(
            input_shape=spatial,
            spatial_pad="multiple_of_downsample",
            downsampling=[[1, 1], [1, 0]],
            crop_q_to_even=False,
        )
    )
    model.eval()
    with torch.no_grad():
        output, _td_data = model(torch.zeros(1, 1, *spatial))
    assert output.shape[2:] == spatial


def test_spatial_pad_with_even_crop_predicts_other_size():
    """Padding keeps an even top latent when inference parameters are cropped."""
    model = model_factory(_config(spatial_pad="multiple_of_downsample"))
    model.eval()
    model.reset_for_inference((66, 66))
    with torch.no_grad():
        output, _td_data = model(torch.zeros(1, 1, 66, 66))
    assert output.shape[2:] == (66, 66)


def test_reflect_padding_predicts_smaller_input():
    """A reflect-padded model predicts inputs much smaller than its input shape."""
    model = model_factory(
        _config(
            spatial_pad="multiple_of_downsample",
            downsampling=[[1, 1], [1, 1]],
            stochastic_padding_mode="reflect",
            crop_q_to_even=False,
        )
    )
    model.eval()
    model.reset_for_inference((3, 3))
    with torch.no_grad():
        output, _td_data = model(torch.zeros(1, 1, 3, 3))
    assert output.shape[2:] == (3, 3)


def test_checkpointed_matches_plain_forward():
    """Activation checkpointing does not change the forward output."""
    torch.manual_seed(0)
    plain = model_factory(_config(checkpointed=False))
    torch.manual_seed(0)
    checked = model_factory(_config(checkpointed=True))
    checked.load_state_dict(plain.state_dict())
    plain.eval()
    checked.eval()
    inputs = torch.randn(1, 1, 64, 64)

    torch.manual_seed(1)
    plain_out, _plain_data = plain(inputs)
    torch.manual_seed(1)
    checked_out, _checked_data = checked(inputs)
    assert torch.equal(plain_out, checked_out)
