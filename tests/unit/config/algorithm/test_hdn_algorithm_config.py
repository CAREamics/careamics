# TODO - revisit: tests do not follow the new test organization and style
from contextlib import nullcontext as does_not_raise

import pytest

from careamics.config.algorithms import HDNAlgorithm
from careamics.config.architectures import LVAEConfig
from careamics.config.losses import HDNLossConfig


def test_instantiation(minimum_algorithm_hdn: dict):
    """Test the instantiation of the HDNAlgorithm class."""
    config = HDNAlgorithm(**minimum_algorithm_hdn)
    assert config.algorithm == "hdn"
    assert config.loss.loss_type == "hdn"
    assert config.optimizer.name == "Adamax"
    assert not config.is_supervised()


def test_default_loss():
    """Test that the loss defaults to the HDN loss."""
    config = HDNAlgorithm(model=LVAEConfig(architecture="LVAE"))
    assert config.loss.loss_type == "hdn"


def test_wrong_algorithm(minimum_algorithm_hdn: dict):
    """Test that another algorithm name is rejected."""
    minimum_algorithm_hdn["algorithm"] = "microsplit"
    with pytest.raises(ValueError):
        HDNAlgorithm(**minimum_algorithm_hdn)


def test_no_multiscale(minimum_algorithm_hdn: dict):
    """Test that multiscale models are rejected."""
    minimum_algorithm_hdn["model"]["multiscale_count"] = 2
    with pytest.raises(ValueError):
        HDNAlgorithm(**minimum_algorithm_hdn)


@pytest.mark.parametrize(
    "in_channels, output_channels, exp_error",
    [
        (1, 1, does_not_raise()),
        (2, 2, does_not_raise()),
        (1, 2, pytest.raises(ValueError, match="same number of input and output")),
        (2, 1, pytest.raises(ValueError, match="same number of input and output")),
    ],
)
def test_matching_in_out_channels(
    minimum_algorithm_hdn: dict, in_channels, output_channels, exp_error
):
    """Test that the number of input and output channels must match."""
    minimum_algorithm_hdn["model"]["in_channels"] = in_channels
    minimum_algorithm_hdn["model"]["output_channels"] = output_channels
    with exp_error:
        HDNAlgorithm(**minimum_algorithm_hdn)


def test_predict_logvar_mismatch(minimum_algorithm_hdn: dict):
    """Test that model and loss `predict_logvar` must match."""
    minimum_algorithm_hdn["model"]["predict_logvar"] = False
    minimum_algorithm_hdn["loss"] = HDNLossConfig(predict_logvar=True)
    with pytest.raises(ValueError):
        HDNAlgorithm(**minimum_algorithm_hdn)


def test_supervised_rejects_noise_model(minimum_algorithm_hdn: dict):
    """Test that supervised HDN rejects the noise model likelihood."""
    minimum_algorithm_hdn["model"]["predict_logvar"] = False
    minimum_algorithm_hdn["loss"] = HDNLossConfig(predict_logvar=False)
    minimum_algorithm_hdn["supervised"] = True
    with pytest.raises(ValueError, match="supervised mode"):
        HDNAlgorithm(**minimum_algorithm_hdn)
