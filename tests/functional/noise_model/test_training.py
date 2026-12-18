"""Tests for noise model training and checks."""

import warnings
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.stats import wasserstein_distance

from careamics.noise_model import (
    MultiChannelNoiseModel,
    check_noise_model,
    train_noise_model,
)


def test_train_noise_model_warns_when_sampled_noise_does_not_match() -> None:
    gen = np.random.default_rng(0)
    signal = gen.uniform(0, 255, (4, 32, 32))
    observation = signal + gen.normal(0, 10, signal.shape)

    with pytest.warns(UserWarning, match="Wasserstein distance"):
        train_noise_model(
            signal,
            observation,
            axes="SYX",
            n_gaussian=1,
            n_coeff=2,
            min_sigma=1e5,
            n_epochs=5,
        )


def test_train_noise_model_seed_reproduces_model() -> None:
    gen = np.random.default_rng(0)
    signal = gen.uniform(0, 255, (4, 32, 32))
    observation = signal + gen.normal(0, 10, signal.shape)

    weights = []
    for global_seed in (1, 2):
        np.random.seed(global_seed)
        torch.manual_seed(global_seed)
        noise_model = train_noise_model(
            signal, observation, axes="SYX", n_epochs=5, seed=42
        )
        weights.append(noise_model.noise_models[0].weight.detach())

    torch.testing.assert_close(weights[0], weights[1])


def test_train_noise_model_normalized_shape_mismatch_raises() -> None:
    """A channel-count mismatch is caught once both arrays are normalized."""
    signal = np.random.rand(5, 64, 64, 2)
    observation = np.random.rand(5, 64, 64, 3)

    with pytest.raises(
        ValueError,
        match="Signal and observation shapes must match after axes normalization",
    ):
        train_noise_model(signal, observation, axes="SYXC")


def test_train_noise_model_rejects_axes_shape_mismatch() -> None:
    """Axes that do not describe the array are rejected."""
    signal = np.random.rand(5, 2, 8, 9)

    with pytest.raises(ValueError, match="does not match shape"):
        train_noise_model(signal, signal, axes="SYX", n_epochs=1)


def test_sample_observation_without_channel_axis_matches_noise() -> None:
    gen = np.random.default_rng(42)
    signal = gen.uniform(0, 255, (10, 64, 64))
    observation = signal + gen.normal(0, 20, signal.shape)

    noise_model = train_noise_model(
        signal,
        observation,
        axes="SYX",
        n_gaussian=1,
        n_coeff=3,
        min_sigma=100.0,
        n_epochs=300,
    )

    sampled = noise_model.sample_observation(signal, axes="SYX")

    assert sampled.shape == signal.shape
    real_noise = (observation - signal).ravel()
    sampled_noise = (sampled - signal).ravel()
    distance = wasserstein_distance(real_noise / 255, sampled_noise / 255)
    assert distance < 0.1, f"Wasserstein distance {distance:.4f} too high"


def test_train_noise_model_global_signal_range() -> None:
    """global_signal_range=True uses global min/max across all channels."""
    gen = np.random.default_rng(1)
    signal = np.empty((4, 2, 16, 16), dtype=np.float32)
    signal[:, 0] = gen.uniform(10, 50, (4, 16, 16))
    signal[:, 1] = gen.uniform(150, 200, (4, 16, 16))
    observation = signal + gen.normal(0, 5, signal.shape).astype(np.float32)

    noise_model = train_noise_model(
        signal,
        observation,
        axes="SCYX",
        n_gaussian=1,
        n_coeff=2,
        global_signal_range=True,
        n_epochs=5,
    )

    for nm in noise_model.noise_models:
        assert np.isclose(float(nm.min_signal.item()), float(signal.min()), atol=1e-4)
        assert np.isclose(float(nm.max_signal.item()), float(signal.max()), atol=1e-4)


def test_save_load_roundtrip(tmp_path: Path) -> None:
    gen = np.random.default_rng(42)
    signal = gen.uniform(0, 255, (5, 2, 32, 32))
    observation = signal + gen.normal(0, 10, signal.shape)

    noise_model = train_noise_model(
        signal, observation, axes="SCYX", n_gaussian=2, n_coeff=3, n_epochs=10
    )
    saved_paths = noise_model.save(tmp_path, prefix="test_nm")

    assert [p.name for p in saved_paths] == ["test_nm_ch0.npz", "test_nm_ch1.npz"]

    loaded = MultiChannelNoiseModel.from_npz(saved_paths)

    assert len(loaded) == 2
    for orig, rebuilt in zip(
        noise_model.noise_models, loaded.noise_models, strict=True
    ):
        np.testing.assert_array_almost_equal(
            orig.weight.detach().numpy(), rebuilt.weight.detach().numpy()
        )
        assert orig.min_signal == rebuilt.min_signal
        assert orig.max_signal == rebuilt.max_signal
        assert orig.n_gaussian == rebuilt.n_gaussian
        assert orig.n_coeff == rebuilt.n_coeff


def test_from_npz_rejects_saved_files_in_wrong_channel_order(tmp_path: Path) -> None:
    gen = np.random.default_rng(4)
    signal = gen.uniform(0, 255, (4, 2, 16, 16)).astype(np.float32)
    observation = signal + gen.normal(0, 10, signal.shape).astype(np.float32)

    noise_model = train_noise_model(
        signal, observation, axes="SCYX", n_gaussian=1, n_coeff=2, n_epochs=5
    )
    saved_paths = noise_model.save(tmp_path)

    with pytest.raises(ValueError, match="Channel order mismatch"):
        MultiChannelNoiseModel.from_npz(saved_paths[::-1])


def test_load_old_npz_without_channel_index_backward_compat(tmp_path: Path) -> None:
    weights = np.random.randn(3, 2).astype(np.float32)
    old_path = tmp_path / "old_style.npz"
    np.savez(
        old_path,
        trained_weight=weights,
        min_signal=np.array(0.0),
        max_signal=np.array(255.0),
        min_sigma=np.array(200.0),
    )

    noise_model = MultiChannelNoiseModel.from_npz([old_path])

    np.testing.assert_allclose(noise_model.noise_models[0].weight.detach(), weights)


def test_from_npz_rejects_non_finite_weights(tmp_path: Path) -> None:
    weights = np.ones((3, 2), dtype=np.float32)
    weights[0, 0] = np.nan
    path = tmp_path / "diverged.npz"
    np.savez(
        path,
        trained_weight=weights,
        min_signal=np.array(0.0),
        max_signal=np.array(255.0),
        min_sigma=np.array(200.0),
    )

    with pytest.raises(ValueError, match="NaN or Inf"):
        MultiChannelNoiseModel.from_npz([path])


@pytest.fixture(scope="module")
def channel_last_trained() -> (
    tuple[MultiChannelNoiseModel, np.ndarray, np.ndarray, list[float]]
):
    """Train on channel-last data whose two channels carry different noise."""
    gen = np.random.default_rng(42)
    sigmas = [10.0, 40.0]

    signal = gen.uniform(0, 255, (10, 64, 64, 2))
    observation = np.empty_like(signal)
    for ch, sigma in enumerate(sigmas):
        observation[..., ch] = signal[..., ch] + gen.normal(
            0, sigma, signal[..., ch].shape
        )

    noise_model = train_noise_model(
        signal,
        observation,
        axes="SYXC",
        n_gaussian=1,
        n_coeff=3,
        min_sigma=100.0,
        n_epochs=500,
    )
    return noise_model, signal, observation, sigmas


def test_train_noise_model_learns_per_channel_noise_from_channel_last_data(
    channel_last_trained,
) -> None:
    """Each model learns the noise of its own channel, not of a pixel row."""
    noise_model, signal, _, sigmas = channel_last_trained

    assert len(noise_model) == 2
    for ch, true_sigma in enumerate(sigmas):
        signal_tensor = torch.from_numpy(signal[..., ch]).float()
        _, learned, _ = noise_model.noise_models[ch].get_gaussian_parameters(
            signal_tensor
        )

        assert np.isclose(learned.mean().item(), true_sigma, rtol=0.2), (
            f"Channel {ch}: learned sigma={learned.mean().item():.2f}, "
            f"expected sigma={true_sigma:.2f}"
        )


def test_check_reports_per_channel_noise_for_channel_last_data(
    channel_last_trained,
) -> None:
    """check_noise_model reads each channel from the axes, not a fixed position."""
    noise_model, signal, observation, sigmas = channel_last_trained

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        checks = check_noise_model(
            noise_model, signal=signal, observation=observation, axes="SYXC"
        )

    assert [c["channel_index"] for c in checks] == [0, 1]
    for check, true_sigma in zip(checks, sigmas, strict=True):
        assert np.isclose(check["learned_sigma_mean"], true_sigma, rtol=0.2)
        assert check["signal_range_coverage"] > 0.99
        # a swap of the two channels lands near 0.09, a match near 0.001
        assert check["wasserstein_distance"] < 0.02


def test_check_channel_count_mismatch_raises(channel_last_trained) -> None:
    noise_model, signal, observation, _ = channel_last_trained

    with pytest.raises(ValueError, match="must match number of noise models"):
        check_noise_model(
            noise_model,
            signal=signal[..., :1],
            observation=observation[..., :1],
            axes="SYXC",
        )


def test_sample_observation_restores_axes_and_channel_order(
    channel_last_trained,
) -> None:
    """Samples come back in the input order, with each channel's own noise."""
    noise_model, signal, _, sigmas = channel_last_trained

    sampled = noise_model.sample_observation(signal, axes="SYXC")

    assert sampled.shape == signal.shape
    for ch, true_sigma in enumerate(sigmas):
        sampled_sigma = (sampled[..., ch] - signal[..., ch]).std()

        assert np.isclose(sampled_sigma, true_sigma, rtol=0.25), (
            f"Channel {ch}: sampled sigma={sampled_sigma:.2f}, "
            f"expected sigma={true_sigma:.2f}"
        )


def test_sample_observation_channel_count_mismatch_raises(
    channel_last_trained,
) -> None:
    """A signal whose channel count differs from the models is rejected."""
    noise_model, signal, _, _ = channel_last_trained

    with pytest.raises(ValueError, match="must match number of noise models"):
        noise_model.sample_observation(signal[..., :1], axes="SYXC")
