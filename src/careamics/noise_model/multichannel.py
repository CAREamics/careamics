"""Noise model wrapping one noise model per channel."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from numpy.typing import NDArray

from careamics.config.noise_model import GaussianMixtureNMConfig, MultiChannelNMConfig
from careamics.utils import get_device

from .gaussian_mixture import GaussianMixtureNoiseModel


class MultiChannelNoiseModel(nn.Module):
    """Noise model that wraps one noise model per output channel.

    To handle noise models and the relative likelihood computation for multiple
    output channels (e.g., muSplit, denoiseSplit).

    This class:
    - receives as input a variable number of noise models, one for each channel.
    - computes the likelihood of observations given signals for each channel.
    - returns the concatenation of these likelihoods.

    Parameters
    ----------
    nmodels : list[GaussianMixtureNoiseModel]
        List of noise models, one for each output channel.
    """

    def __init__(self, nmodels: list[GaussianMixtureNoiseModel]):
        """Constructor.

        Parameters
        ----------
        nmodels : list[GaussianMixtureNoiseModel]
            List of noise models, one for each output channel.
        """
        super().__init__()
        self.device = get_device()

        for i, nmodel in enumerate(nmodels):  # TODO refactor this !!!
            if nmodel is not None:
                self.add_module(
                    f"nmodel_{i}", nmodel
                )  # TODO: wouldn't be easier to use a list?

        self._nm_count = 0
        for nmodel in nmodels:
            if nmodel is not None:
                self._nm_count += 1

    def __len__(self) -> int:
        """Return the number of per-channel noise models.

        Returns
        -------
        int
            The number of channels the noise model covers.
        """
        return self._nm_count

    @classmethod
    def from_npz(cls, paths: Sequence[str | Path]) -> MultiChannelNoiseModel:
        """Build a multi-channel noise model from per-channel ``.npz`` files.

        Each file is a raw-space Gaussian-mixture noise model saved by
        ``GaussianMixtureNoiseModel.save`` / ``NoiseModelTrainer.save``. The files are
        loaded in the given order (one per output channel); when the files carry a
        ``channel_index``, ordering consistency is validated by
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
            If ``paths`` is empty.
        """
        if len(paths) == 0:
            raise ValueError("No noise model paths provided.")
        configs = [GaussianMixtureNMConfig.from_npz(Path(p)) for p in paths]
        # MultiChannelNMConfig validates channel-index ordering / count consistency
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

        Raises
        ------
        NotImplementedError
            If a configured noise model type is not supported.
        """
        noise_models = []
        for nm_config in config.noise_models:
            if nm_config.model_type != "GaussianMixtureNoiseModel":
                raise NotImplementedError(
                    f"Model {nm_config.model_type} is not implemented"
                )
            noise_models.append(GaussianMixtureNoiseModel(nm_config))
        return cls(noise_models)

    def to_config(self) -> MultiChannelNMConfig:
        """Serialize the (raw-space) noise model into a ``MultiChannelNMConfig``.

        Returns
        -------
        MultiChannelNMConfig
            Configuration holding the per-channel trained weights.
        """
        configs = []
        for ch_idx in range(self._nm_count):
            nm = getattr(self, f"nmodel_{ch_idx}")
            configs.append(
                GaussianMixtureNMConfig(
                    weight=nm.weight.detach().cpu().numpy(),
                    min_signal=float(nm.min_signal.item()),
                    max_signal=float(nm.max_signal.item()),
                    min_sigma=float(nm.min_sigma.item()),
                    n_gaussian=nm.n_gaussian,
                    n_coeff=nm.n_coeff,
                    channel_index=ch_idx,
                )
            )
        return MultiChannelNMConfig(
            noise_models=configs, channel_indices=list(range(self._nm_count))
        )

    def to_device(self, device: torch.device) -> None:
        """Move this model and all per-channel noise models to `device`.

        Parameters
        ----------
        device : torch.device
            Device to move the model to.
        """
        self.device = device
        self.to(device)
        for ch_idx in range(self._nm_count):
            nmodel = getattr(self, f"nmodel_{ch_idx}")
            nmodel.to_device(device)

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
        """
        # Case 1: obs and signal have a single channel (e.g., denoising)
        if obs.shape[1] == 1:
            assert signal.shape[1] == 1
            return self.nmodel_0.likelihood(obs, signal)

        # Case 2: obs and signal have multiple channels (e.g., denoiSplit)
        assert obs.shape[1] == self._nm_count, (
            "The number of channels in `obs` must match the number of noise models."
            f" Got instead: obs={obs.shape[1]},  nm={self._nm_count}"
        )
        ll_list = []
        for ch_idx in range(obs.shape[1]):
            nmodel = getattr(self, f"nmodel_{ch_idx}")
            ll_list.append(
                nmodel.likelihood(
                    obs[:, ch_idx : ch_idx + 1], signal[:, ch_idx : ch_idx + 1]
                )  # slicing to keep the channel dimension
            )
        return torch.cat(ll_list, dim=1)

    def sample_observation(self, signal: NDArray) -> NDArray:
        """Sample noisy observations from the learned noise models.

        For each channel, samples noisy observations using the corresponding
        channel's noise model.

        Parameters
        ----------
        signal : NDArray
            Clean signal data in `SC(Z)YX` order, where C matches the number of
            noise models.

        Returns
        -------
        NDArray
            Sampled noisy observation with same shape as input signal.

        Raises
        ------
        ValueError
            If `signal` is not 4D or 5D, or if its number of channels does not
            match the number of noise models.
        """
        if signal.ndim not in (4, 5):
            raise ValueError(
                f"Signal must be 4D (SCYX) or 5D (SCZYX), got {signal.ndim}D"
            )

        n_channels = signal.shape[1]
        if n_channels != self._nm_count:
            raise ValueError(
                f"Number of channels ({n_channels}) must match number of "
                f"noise models ({self._nm_count})"
            )

        samples_list = []
        for ch_idx in range(n_channels):
            nmodel = getattr(self, f"nmodel_{ch_idx}")
            channel_sample = nmodel.sample_observation_from_signal(signal[:, ch_idx])
            samples_list.append(channel_sample)

        return np.stack(samples_list, axis=1)

    @property
    def is_normalized(self) -> bool:
        """Whether all wrapped per-channel noise models are normalized.

        Returns
        -------
        bool
            True if every child model operates in normalized data space.
        """
        return all(
            getattr(self, f"nmodel_{ch_idx}").is_normalized
            for ch_idx in range(self._nm_count)
        )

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
            means = means * self._nm_count
        if len(stds) == 1:
            stds = stds * self._nm_count
        if len(means) != self._nm_count or len(stds) != self._nm_count:
            raise ValueError(
                f"Number of data means ({len(means)}) and stds ({len(stds)}) "
                f"must be 1 or match the number of noise models "
                f"({self._nm_count})."
            )
        return MultiChannelNoiseModel(
            [
                getattr(self, f"nmodel_{ch_idx}").get_normalized_copy(
                    means[ch_idx], stds[ch_idx]
                )
                for ch_idx in range(self._nm_count)
            ]
        )
