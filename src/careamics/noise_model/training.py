"""Noise model training from signal-observation pairs."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray

from careamics.config.noise_model import GaussianMixtureNMConfig
from careamics.utils.logging import get_logger
from careamics.utils.reshape_array import reshape_array

from .gaussian_mixture import GaussianMixtureNoiseModel
from .multichannel import MultiChannelNoiseModel

logger = get_logger(__name__)

CHECK_MAX_PIXELS = 1_000_000


def create_histogram(
    bins: int, min_val: float, max_val: float, observation: NDArray, signal: NDArray
) -> NDArray:
    """Create a normalized 2D histogram relating observations to signals.

    Parameters
    ----------
    bins : int
        Number of bins along each histogram axis.
    min_val : float
        Lower bound of the histogram range for both signal and observation values.
    max_val : float
        Upper bound of the histogram range for both signal and observation values.
    observation : numpy.ndarray
        Stack of observed images. Its first dimension must be an integer multiple
        of the first dimension of `signal`.
    signal : numpy.ndarray
        Stack of corresponding signal images. Each signal image is paired with an
        equal number of consecutive observations.

    Returns
    -------
    numpy.ndarray
        Array with shape `(3, bins, bins)`. The first plane contains normalized
        histogram counts; the second and third planes contain the lower and upper
        bin boundaries along the signal axis.
    """
    histogram = np.zeros((3, bins, bins))
    value_range = [min_val, max_val]

    obs_to_signal_shape_factor = int(observation.shape[0] / signal.shape[0])
    signal_indices = np.arange(observation.shape[0]) // obs_to_signal_shape_factor
    signal_values = signal[signal_indices].ravel()
    observation_values = observation.ravel()

    count_histogram, signal_edges, _ = np.histogram2d(
        signal_values, observation_values, bins=bins, range=[value_range, value_range]
    )
    row_sums = count_histogram.sum(axis=1, keepdims=True)
    count_histogram /= np.clip(row_sums, a_min=1e-20, a_max=None)

    histogram[0] = count_histogram
    histogram[1] = signal_edges[:-1][..., np.newaxis]
    histogram[2] = signal_edges[1:][..., np.newaxis]
    return histogram


def train_noise_model(
    signal: NDArray,
    observation: NDArray,
    axes: str,
    *,
    n_gaussian: int = 3,
    n_coeff: int = 3,
    min_sigma: float = 125.0,
    global_signal_range: bool = False,
    n_epochs: int = 2000,
    learning_rate: float = 1e-1,
    batch_size: int = 250000,
    save_dir: Path | str | None = None,
    seed: int | None = None,
) -> MultiChannelNoiseModel:
    """Train one Gaussian mixture noise model per channel.

    The `signal` is a clean or denoised estimate (typically an N2V prediction) and
    the `observation` is the matching raw noisy data. Pass the result to
    `CAREamist.train(noise_model=...)` or to `set_noise_model` of the Lightning
    module.

    Parameters
    ----------
    signal : numpy.ndarray
        Clean or denoised signal, in the order given by `axes`.
    observation : numpy.ndarray
        Noisy observation matching `signal`, in the order given by `axes`.
    axes : str
        Axes describing both arrays, for example `"SCYX"` or `"YXC"`.
    n_gaussian : int, default=3
        Number of Gaussian components per channel.
    n_coeff : int, default=3
        Number of polynomial coefficients for signal-dependent parameters.
    min_sigma : float, default=125.0
        Minimum standard deviation for the Gaussian components.
    global_signal_range : bool, default=False
        Whether the signal range of each channel model is the range over all
        channels, rather than the range of its own channel.
    n_epochs : int, default=2000
        Number of training epochs.
    learning_rate : float, default=1e-1
        Learning rate of the optimizer.
    batch_size : int, default=250000
        Number of signal-observation pairs per optimization step.
    save_dir : pathlib.Path or str or None, default=None
        Directory in which to save the per-channel `.npz` noise models. If `None`,
        the noise models are not saved.
    seed : int or None, default=None
        Seed of the global numpy and torch random number generators, set before
        training. If `None`, the generators are not seeded.

    Returns
    -------
    MultiChannelNoiseModel
        The trained noise model, with one channel model per data channel.

    Raises
    ------
    ValueError
        If `signal` and `observation` shapes do not match after axes
        normalization.

    Warns
    -----
    UserWarning
        If the training loss of a channel model increases, or for any warning of
        `check_noise_model` on a random subset of at most `CHECK_MAX_PIXELS`
        training pixels per channel.
    """
    if seed is not None:
        np.random.seed(seed)
        torch.manual_seed(seed)

    signal_array = reshape_array(signal, axes)
    observation_array = reshape_array(observation, axes)
    if signal_array.shape != observation_array.shape:
        raise ValueError(
            f"Signal and observation shapes must match after axes "
            f"normalization. "
            f"Got signal: {signal_array.shape}, "
            f"observation: {observation_array.shape}"
        )

    n_channels = signal_array.shape[1]
    if global_signal_range:
        signal_ranges = [
            (float(signal_array.min()), float(signal_array.max()))
        ] * n_channels
    else:
        signal_ranges = [
            (float(signal_array[:, c].min()), float(signal_array[:, c].max()))
            for c in range(n_channels)
        ]

    yx_shape = signal_array.shape[-2:]
    noise_models = []
    for channel_idx, (min_signal, max_signal) in enumerate(signal_ranges):
        logger.info(f"Training noise model for channel {channel_idx + 1}/{n_channels}")
        noise_model = GaussianMixtureNoiseModel(
            GaussianMixtureNMConfig(
                min_signal=min_signal,
                max_signal=max_signal,
                n_gaussian=n_gaussian,
                n_coeff=n_coeff,
                min_sigma=min_sigma,
            )
        )
        losses = noise_model.fit(
            signal=signal_array[:, channel_idx].reshape(-1, *yx_shape),
            observation=observation_array[:, channel_idx].reshape(-1, *yx_shape),
            learning_rate=learning_rate,
            batch_size=batch_size,
            n_epochs=n_epochs,
        )

        if len(losses) >= 20:
            early = float(np.mean(losses[:10]))
            late = float(np.mean(losses[-10:]))
            if late > early * 1.1:
                warnings.warn(
                    f"Channel {channel_idx}: Training loss is increasing. "
                    "Consider reducing the learning rate.",
                    UserWarning,
                    stacklevel=2,
                )

        noise_models.append(noise_model)

    multichannel_model = MultiChannelNoiseModel(noise_models)
    n_pixels = signal_array[:, 0].size
    check_idx = np.random.choice(
        n_pixels, min(n_pixels, CHECK_MAX_PIXELS), replace=False
    )
    check_signal, check_observation = (
        np.moveaxis(array, 1, 0).reshape(n_channels, 1, -1)[..., check_idx]
        for array in (signal_array, observation_array)
    )
    check_noise_model(multichannel_model, check_signal, check_observation, "CYX")
    if save_dir is not None:
        multichannel_model.save(save_dir)
    return multichannel_model


def check_noise_model(
    noise_model: MultiChannelNoiseModel,
    signal: NDArray,
    observation: NDArray,
    axes: str,
    wasserstein: bool = True,
) -> list[dict]:
    """Check each channel model of a noise model on signal-observation pairs.

    Parameters
    ----------
    noise_model : MultiChannelNoiseModel
        Noise model in raw data space.
    signal : numpy.ndarray
        Clean or denoised signal, in the order given by `axes`.
    observation : numpy.ndarray
        Noisy observation matching `signal`, in the order given by `axes`.
    axes : str
        Axes describing both arrays, for example `"SCYX"` or `"YXC"`.
    wasserstein : bool, default=True
        Whether to compute the Wasserstein distance between real residuals
        and sampled residuals (slower but informative).

    Returns
    -------
    list[dict]
        One dict per channel with keys ``channel_index``, ``has_nan_weights``,
        ``has_inf_weights``, ``learned_sigma_mean``, ``signal_range_coverage``,
        and optionally ``wasserstein_distance``.

    Raises
    ------
    ValueError
        If the number of channels in `signal` does not match the number of
        channel models.

    Warns
    -----
    UserWarning
        For non-finite weights, a signal range that covers less than 95% of the
        signal, and a Wasserstein distance above 0.2.
    """
    from scipy.stats import wasserstein_distance

    signal = reshape_array(signal, axes)
    observation = reshape_array(observation, axes)
    if signal.shape[1] != len(noise_model):
        raise ValueError(
            f"Number of channels ({signal.shape[1]}) must match number of noise "
            f"models ({len(noise_model)})."
        )

    results = []
    for channel_idx, nm in enumerate(noise_model.noise_models):
        ch_signal = signal[:, channel_idx]
        ch_obs = observation[:, channel_idx]

        weight = nm.weight.detach()
        has_nan = bool(weight.isnan().any().item())
        has_inf = bool(weight.isinf().any().item())

        with torch.no_grad():
            gp = nm.get_gaussian_parameters(torch.from_numpy(ch_signal).float())
        sigmas = torch.stack(gp[nm.n_gaussian : 2 * nm.n_gaussian])

        sig_min = float(nm.min_signal.item())
        sig_max = float(nm.max_signal.item())
        coverage = float(np.mean((ch_signal >= sig_min) & (ch_signal <= sig_max)))

        result: dict = {
            "channel_index": channel_idx,
            "has_nan_weights": has_nan,
            "has_inf_weights": has_inf,
            "learned_sigma_mean": float(sigmas.mean().item()),
            "signal_range_coverage": coverage,
        }

        if wasserstein:
            sampled = nm.sample_observation_from_signal(ch_signal)
            real_noise = (ch_obs - ch_signal).ravel()
            synth_noise = (sampled - ch_signal).ravel()
            scale = sig_max - sig_min if sig_max > sig_min else 1.0
            result["wasserstein_distance"] = float(
                wasserstein_distance(real_noise / scale, synth_noise / scale)
            )

        if has_nan or has_inf:
            warnings.warn(
                f"Channel {channel_idx}: NaN or Inf detected in noise model "
                "weights. The model did not converge properly.",
                UserWarning,
                stacklevel=2,
            )
        if coverage < 0.95:
            warnings.warn(
                f"Channel {channel_idx}: Only {coverage * 100:.1f}% of signal "
                "values fall within [min_signal, max_signal]. Signal range may "
                "be too narrow.",
                UserWarning,
                stacklevel=2,
            )
        if result.get("wasserstein_distance", 0.0) > 0.2:
            warnings.warn(
                f"Channel {channel_idx}: Wasserstein distance between real and "
                f"sampled noise is {result['wasserstein_distance']:.4f} (> 0.2). "
                "The noise model may not accurately capture the noise "
                "distribution.",
                UserWarning,
                stacklevel=2,
            )

        results.append(result)

    return results
