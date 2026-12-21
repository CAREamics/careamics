"""Unit tests for transforming noise models into normalized data space."""

import numpy as np
import pytest
import torch

from careamics.config import GaussianMixtureNMConfig
from careamics.noise_model import GaussianMixtureNoiseModel, MultiChannelNoiseModel

pytestmark = pytest.mark.lvae

MIN_SIGNAL = 0.0
MAX_SIGNAL = 1000.0


def _make_gmm(
    n_gaussian: int = 2, n_coeff: int = 2, min_var: float = 0.125, seed: int = 42
) -> GaussianMixtureNoiseModel:
    """Create a raw-space GMM noise model with random weights."""
    rng = np.random.default_rng(seed)
    config = GaussianMixtureNMConfig(
        weight=rng.random((3 * n_gaussian, n_coeff)),
        min_signal=MIN_SIGNAL,
        max_signal=MAX_SIGNAL,
        min_var=min_var,
        n_gaussian=n_gaussian,
        n_coeff=n_coeff,
    )
    return GaussianMixtureNoiseModel(config)


def _make_pairs(n_channels: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    """Raw-space signal and observation tensors within the model signal range."""
    rng = np.random.default_rng(42)
    signal = rng.uniform(MIN_SIGNAL, MAX_SIGNAL, size=(4, n_channels, 16, 16))
    observation = signal + rng.normal(0.0, 1.0, size=signal.shape)
    return torch.from_numpy(signal).float(), torch.from_numpy(observation).float()


def _assert_likelihood_matches_raw(
    nm: GaussianMixtureNoiseModel | MultiChannelNoiseModel,
    nm_norm: GaussianMixtureNoiseModel | MultiChannelNoiseModel,
    means: list[float],
    stds: list[float],
) -> None:
    """Check that likelihood_norm(T(o), T(s)) equals std * likelihood_raw(o, s)."""
    signal, observation = _make_pairs(n_channels=len(means))
    mean = torch.tensor(means).view(1, -1, 1, 1)
    std = torch.tensor(stds).view(1, -1, 1, 1)

    lik_raw = nm.likelihood(observation, signal)
    lik_norm = nm_norm.likelihood((observation - mean) / std, (signal - mean) / std)

    torch.testing.assert_close(lik_norm, std * lik_raw, rtol=1e-3, atol=1e-5)


@pytest.mark.parametrize("n_gaussian", [1, 2, 3])
@pytest.mark.parametrize("n_coeff", [2, 3])
@pytest.mark.parametrize(
    "data_mean, data_std", [(0.0, 0.1), (-100.0, 5.0), (450.0, 5000.0)]
)
def test_normalized_copy_exactness(n_gaussian, n_coeff, data_mean, data_std):
    """The likelihood of normalized data is the raw likelihood scaled by the std."""
    nm = _make_gmm(n_gaussian=n_gaussian, n_coeff=n_coeff)
    signal, observation = _make_pairs()

    nm_norm = nm.get_normalized_copy(data_mean, data_std)

    lik_raw = nm.likelihood(observation, signal)
    lik_norm = nm_norm.likelihood(
        (observation - data_mean) / data_std, (signal - data_mean) / data_std
    )

    tol = nm.tolerance
    # the additive tolerance term is outside the density, so only the density
    # part scales exactly by data_std
    torch.testing.assert_close(
        lik_norm - tol, data_std * (lik_raw - tol), rtol=1e-4, atol=1e-6
    )


def test_normalized_copy_scales_variance_floor():
    """The minimum variance is expressed in normalized space."""
    # larger than all variances given by the random weights
    nm = _make_gmm(min_var=100.0)

    nm_norm = nm.get_normalized_copy(450.0, 20.0)

    _assert_likelihood_matches_raw(nm, nm_norm, [450.0], [20.0])


def test_normalized_copy_leaves_original_untouched():
    """The source model still computes the raw-space likelihood."""
    nm = _make_gmm()
    signal, observation = _make_pairs()
    likelihood_before = nm.likelihood(observation, signal)

    nm_norm = nm.get_normalized_copy(100.0, 50.0)

    assert nm_norm.is_normalized
    assert not nm.is_normalized
    torch.testing.assert_close(nm.likelihood(observation, signal), likelihood_before)


def test_normalized_copy_invalid_inputs():
    """Non-positive std and double normalization are rejected."""
    nm = _make_gmm()
    with pytest.raises(ValueError, match="positive"):
        nm.get_normalized_copy(0.0, 0.0)
    nm_norm = nm.get_normalized_copy(0.0, 2.0)
    with pytest.raises(ValueError, match="already normalized"):
        nm_norm.get_normalized_copy(0.0, 2.0)


def test_save_normalized_model_raises(tmp_path):
    """The npz format stores raw-space models only."""
    nm_norm = _make_gmm().get_normalized_copy(10.0, 2.0)
    with pytest.raises(ValueError, match="normalized"):
        nm_norm.save(str(tmp_path), "nm.npz")


@pytest.mark.parametrize(
    "means, stds",
    [([100.0, 500.0], [10.0, 250.0]), ([100.0], [10.0])],
    ids=["per_channel", "global"],
)
def test_multichannel_normalized_copy(means, stds):
    """Channels use their own statistics, or share them if there is only one value."""
    multi = MultiChannelNoiseModel([_make_gmm(seed=1), _make_gmm(seed=2)])

    multi_norm = multi.get_normalized_copy(means, stds)

    assert multi_norm.is_normalized
    assert not multi.is_normalized
    n_repeats = 2 // len(means)
    _assert_likelihood_matches_raw(
        multi, multi_norm, means * n_repeats, stds * n_repeats
    )


def test_multichannel_normalized_copy_length_mismatch_raises():
    """The number of statistics must be 1 or the number of channels."""
    multi = MultiChannelNoiseModel([_make_gmm(seed=1), _make_gmm(seed=2)])

    with pytest.raises(ValueError, match="match the number of noise models"):
        multi.get_normalized_copy([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
