"""Tests for the COSDD algorithm configuration."""

import pytest

from careamics.config.algorithms import COSDDAlgorithm
from careamics.config.algorithms.cosdd_algorithm_config import (
    create_cosdd_direct_denoiser_config,
    create_cosdd_lvae_config,
    get_cosdd_downsampling,
)
from careamics.config.architectures import DirectDenoiserConfig, LVAEConfig


def _lvae() -> LVAEConfig:
    return create_cosdd_lvae_config((64, 64), 1, 8, 2, False)


def _denoiser() -> DirectDenoiserConfig:
    return create_cosdd_direct_denoiser_config((64, 64), 1, 8, 2, False)


def test_validate_2d_with_and_without_direct_denoiser():
    """Test that a 2D COSDD configuration validates."""
    model = _lvae()
    without = COSDDAlgorithm(model=model)
    assert without.algorithm == "cosdd"
    assert without.direct_denoiser is None

    with_denoiser = COSDDAlgorithm(model=model, direct_denoiser=_denoiser())
    assert with_denoiser.direct_denoiser is not None


def test_lvae_must_output_signal_code():
    """Test that a Ladder VAE predicting a log-variance is rejected."""
    model = _lvae()
    with pytest.raises(ValueError):
        COSDDAlgorithm(
            model=model.model_copy(
                update={"decoder_head": "res_k3", "predict_logvar": True}
            )
        )


def test_direct_prediction_requires_direct_denoiser():
    """Test that `direct_prediction=True` is rejected without a direct denoiser."""
    with pytest.raises(ValueError):
        COSDDAlgorithm(model=_lvae(), direct_prediction=True)


def test_noise_direction_z_requires_3d():
    """Test that noise direction `z` is rejected for a 2D model."""
    with pytest.raises(ValueError):
        COSDDAlgorithm(model=_lvae(), noise_direction="z")


def test_direct_denoiser_must_match_lvae():
    """Test that a direct denoiser with another number of layers is rejected."""
    denoiser = create_cosdd_direct_denoiser_config((64, 64), 1, 8, 3, False)
    with pytest.raises(ValueError):
        COSDDAlgorithm(model=_lvae(), direct_denoiser=denoiser)


def test_get_cosdd_downsampling():
    """Test downsampling against a known value from the reference implementation."""
    assert get_cosdd_downsampling((256, 256), 8) == [[0, 0]] + [[1, 1]] * 7


def test_algorithm_references():
    """Test that the reference methods return values."""
    config = COSDDAlgorithm(model=_lvae())
    assert config.get_algorithm_friendly_name()
    assert config.get_algorithm_keywords()
    assert config.get_algorithm_references()
    assert config.get_algorithm_citations()
    assert config.get_algorithm_description()
