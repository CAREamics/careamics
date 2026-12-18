"""Noise model wrapping one noise model per channel."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import cast

import numpy as np
import torch
import torch.nn as nn
from numpy.typing import NDArray

from careamics.config.noise_model import GaussianMixtureNMConfig, MultiChannelNMConfig
from careamics.utils.reshape_array import reshape_array, restore_array

from .gaussian_mixture import GaussianMixtureNoiseModel


class MultiChannelNoiseModel(nn.Module):
    """Noise model with one Gaussian mixture noise model per channel.

    To handle noise models and the relative likelihood computation for multiple
    output channels (e.g., muSplit, denoiseSplit).

    This class:
    - receives as input a variable number of noise models, one for each channel.
    - computes the likelihood of observations given signals for each channel.
    - returns the concatenation of these likelihoods.

    Parameters
    ----------
    noise_models : list[GaussianMixtureNoiseModel]
        Noise models, one for each channel, in channel order.
    """

    noise_models: Sequence[GaussianMixtureNoiseModel]

    def __init__(self, noise_models: list[GaussianMixtureNoiseModel]) -> None:
        """Constructor.

        Parameters
        ----------
        noise_models : list[GaussianMixtureNoiseModel]
            Noise models, one for each channel, in channel order.

        Raises
        ------
        ValueError
            If `noise_models` is empty.
        """
        super().__init__()
        if len(noise_models) == 0:
            raise ValueError("At least one noise model must be provided.")
        self.noise_models = cast(
            "Sequence[GaussianMixtureNoiseModel]", nn.ModuleList(noise_models)
        )

    def __len__(self) -> int:
        """Return the number of per-channel noise models.

        Returns
        -------
        int
            The number of channels the noise model covers.
        """
        return len(self.noise_models)

    @classmethod
    def from_npz(cls, paths: Sequence[str | Path]) -> MultiChannelNoiseModel:
        """Build a multi-channel noise model from per-channel ``.npz`` files.

        Each file is a raw-space Gaussian-mixture noise model saved by
        ``MultiChannelNoiseModel.save`` or ``GaussianMixtureNoiseModel.save``. The
        files are loaded in the given order (one per output channel); when the
        files carry a ``channel_index``, ordering consistency is validated by
        ``MultiChannelNMConfig``.

        Parameters
        ----------
        paths : Sequence[str or Path]
            Paths to the per-channel ``.npz`` noise-model files.

        Returns
        -------
        MultiChannelNoiseModel
            The assembled multi-channel noise model.

        Raises
        ------
        ValueError
            If ``paths`` is empty, or if a file stores a ``channel_index`` that
            differs from its position in ``paths``.
        """
        if len(paths) == 0:
            raise ValueError("No noise model paths provided.")
        configs = [GaussianMixtureNMConfig.from_npz(Path(p)) for p in paths]
        return cls.from_config(MultiChannelNMConfig(noise_models=configs))

    @classmethod
    def from_config(cls, config: MultiChannelNMConfig) -> MultiChannelNoiseModel:
        """Build a multi-channel noise model from its configuration.

        Parameters
        ----------
        config : MultiChannelNMConfig
            Multi-channel noise model configuration.

        Returns
        -------
        MultiChannelNoiseModel
            The assembled multi-channel noise model.
        """
        return cls([GaussianMixtureNoiseModel(c) for c in config.noise_models])

    def to_config(self) -> MultiChannelNMConfig:
        """Serialize the (raw-space) noise model into a ``MultiChannelNMConfig``.

        Returns
        -------
        MultiChannelNMConfig
            Configuration holding the per-channel trained weights.
        """
        return MultiChannelNMConfig(
            noise_models=[
                nm.to_config(channel_index=i) for i, nm in enumerate(self.noise_models)
            ]
        )

    def likelihood(self, obs: torch.Tensor, signal: torch.Tensor) -> torch.Tensor:
        """Compute the likelihood of observations given signals for each channel.

        Parameters
        ----------
        obs : torch.Tensor
            Noisy observations, i.e., the target(s). Specifically, the input noisy
            image for HDN, or the noisy unmixed images used for supervision
            for denoiSplit. Shape: (B, C, [Z], Y, X), where C is the number of
            unmixed channels.
        signal : torch.Tensor
            Underlying signals, i.e., the (clean) output of the model. Specifically, the
            denoised image for HDN, or the unmixed images for denoiSplit.
            Shape: (B, C, [Z], Y, X), where C is the number of unmixed channels.

        Returns
        -------
        torch.Tensor
            Concatenation of the per-channel likelihoods, with the same shape
            as the inputs.

        Raises
        ------
        ValueError
            If the number of channels of `obs` or `signal` does not match the
            number of noise models.
        """
        if obs.shape[1] != len(self) or signal.shape[1] != len(self):
            raise ValueError(
                f"`obs` ({obs.shape[1]}) and `signal` ({signal.shape[1]}) must have "
                f"one channel per noise model ({len(self)})."
            )
        return torch.cat(
            [
                nm.likelihood(obs[:, i : i + 1], signal[:, i : i + 1])
                for i, nm in enumerate(self.noise_models)
            ],
            dim=1,
        )

    def sample_observation(self, signal: NDArray, axes: str) -> NDArray:
        """Sample noisy observations from the learned noise models.

        Parameters
        ----------
        signal : NDArray
            Clean signal data, in the order given by `axes`.
        axes : str
            Axes describing `signal`, for example `"SCYX"` or `"YXC"`.

        Returns
        -------
        NDArray
            Sampled noisy observation with the same axes order and shape as
            `signal`.

        Raises
        ------
        ValueError
            If the number of channels in `signal` does not match the number of
            noise models.
        """
        signal_array = reshape_array(signal, axes)
        if signal_array.shape[1] != len(self):
            raise ValueError(
                f"Number of channels ({signal_array.shape[1]}) must match number of "
                f"noise models ({len(self)})"
            )
        samples = np.stack(
            [
                nm.sample_observation_from_signal(signal_array[:, i])
                for i, nm in enumerate(self.noise_models)
            ],
            axis=1,
        )
        return restore_array(samples, axes, signal.shape)

    def save(self, path: str | Path, prefix: str = "noise_model") -> list[Path]:
        """Save one `.npz` file per channel, named `{prefix}_ch{i}.npz`.

        Each file stores its channel index, so `from_npz` detects files given in
        the wrong order.

        Parameters
        ----------
        path : str | Path
            Directory to save the files in.
        prefix : str, default="noise_model"
            Prefix of the file names.

        Returns
        -------
        list[Path]
            Paths of the saved files, in channel order.
        """
        path = Path(path)
        saved_paths = []
        for i, nm in enumerate(self.noise_models):
            filename = f"{prefix}_ch{i}.npz"
            nm.save(str(path), filename, channel_index=i)
            saved_paths.append(path / filename)
        return saved_paths

    @property
    def is_normalized(self) -> bool:
        """Whether all wrapped per-channel noise models are normalized.

        Returns
        -------
        bool
            True if every child model operates in normalized data space.
        """
        return all(nm.is_normalized for nm in self.noise_models)

    def get_normalized_copy(
        self, data_means: Sequence[float], data_stds: Sequence[float]
    ) -> MultiChannelNoiseModel:
        """Return a copy with each channel's model in normalized data space.

        Each per-channel noise model is transformed with that channel's
        statistics (see `GaussianMixtureNoiseModel.get_normalized_copy`).
        Length-1 statistics are broadcast to all channels.

        Parameters
        ----------
        data_means : Sequence[float]
            Per-channel means used to normalize the data. Length must be 1 or
            match the number of noise models.
        data_stds : Sequence[float]
            Per-channel standard deviations used to normalize the data. Length
            must be 1 or match the number of noise models.

        Returns
        -------
        MultiChannelNoiseModel
            A new multi-channel model operating on normalized values.

        Raises
        ------
        ValueError
            If the statistics lengths do not match the number of noise models.
        """
        means = list(data_means)
        stds = list(data_stds)
        if len(means) == 1:
            means = means * len(self)
        if len(stds) == 1:
            stds = stds * len(self)
        if len(means) != len(self) or len(stds) != len(self):
            raise ValueError(
                f"Number of data means ({len(means)}) and stds ({len(stds)}) "
                f"must be 1 or match the number of noise models ({len(self)})."
            )
        return MultiChannelNoiseModel(
            [
                nm.get_normalized_copy(mean, std)
                for nm, mean, std in zip(self.noise_models, means, stds, strict=True)
            ]
        )
