from contextlib import nullcontext as does_not_raise

import pytest

from careamics.config.architectures import LVAEConfig, UNetConfig
from careamics.config.validators import (
    model_matching_in_out_channels,
    model_no_c_ind_for_mismatching_channels,
    model_without_final_activation,
    model_without_n2v2,
)


def test_model_without_n2v2():
    """Test the validation of the model without the `n2v2` attribute."""
    model = UNetConfig(architecture="UNet", final_activation="None", n2v2=False)
    assert model_without_n2v2(model) == model

    model = UNetConfig(architecture="UNet", final_activation="None", n2v2=True)
    with pytest.raises(ValueError):
        model_without_n2v2(model)


def test_model_without_final_activation():
    """Test the validation of the model without the `final_activation` attribute."""
    model = UNetConfig(
        architecture="UNet",
        final_activation="None",
    )
    assert model_without_final_activation(model) == model

    model = UNetConfig(
        architecture="UNet",
        final_activation="ReLU",
    )
    with pytest.raises(ValueError):
        model_without_final_activation(model)


def test_model_matching_in_out_channels():
    """Test the validation of the model with matching in and out channels."""
    model = UNetConfig(
        architecture="UNet",
        in_channels=1,
        num_classes=1,
    )
    assert model_matching_in_out_channels(model) == model

    model = UNetConfig(
        architecture="UNet",
        in_channels=1,
        num_classes=2,
    )
    with pytest.raises(ValueError):
        model_matching_in_out_channels(model)


@pytest.mark.parametrize(
    "in_channels, output_channels, exp_error",
    [
        (2, 2, does_not_raise()),
        (1, 2, pytest.raises(ValueError, match="same number of input and output")),
    ],
)
def test_model_matching_in_out_channels_lvae(in_channels, output_channels, exp_error):
    """Test the validation of LVAE models with matching in and out channels."""
    model = LVAEConfig(
        architecture="LVAE", in_channels=in_channels, output_channels=output_channels
    )
    with exp_error:
        assert model_matching_in_out_channels(model) == model


def test_model_no_c_ind_for_mismatching_channels():
    """Test the validation of the model with channel independence."""
    model = UNetConfig(
        architecture="UNet",
        in_channels=3,
        num_classes=5,
        independent_channels=False,
    )
    assert model_no_c_ind_for_mismatching_channels(model) == model

    model = UNetConfig(
        architecture="UNet",
        in_channels=3,
        num_classes=5,
        independent_channels=True,
    )
    with pytest.raises(ValueError):
        model_no_c_ind_for_mismatching_channels(model)
