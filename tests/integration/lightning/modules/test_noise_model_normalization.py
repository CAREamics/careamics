"""Integration tests between Lightning modules, data normalization and noise models."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from numpy.typing import NDArray

from careamics.config import GaussianMixtureNMConfig
from careamics.config.algorithms import HDNAlgorithm, MicroSplitAlgorithm
from careamics.config.architectures import LVAEConfig
from careamics.config.losses import HDNLossConfig, MicroSplitLossConfig
from careamics.dataset.factory import TrainValData
from careamics.dataset.normalization.mean_std_normalization import MeanStdNormalization
from careamics.lightning.modules.hdn_module import HDNModule
from careamics.lightning.modules.microsplit_module import MicroSplitModule
from careamics.noise_model import GaussianMixtureNoiseModel, MultiChannelNoiseModel

pytestmark = pytest.mark.lvae

MAX_SIGNAL = 1000.0
MEANS = [100.0, 500.0]
STDS = [10.0, 250.0]


def _make_noise_model() -> MultiChannelNoiseModel:
    """Create a raw-space noise model with two different channels."""
    rng = np.random.default_rng(42)
    return MultiChannelNoiseModel(
        [
            GaussianMixtureNoiseModel(
                GaussianMixtureNMConfig(
                    weight=rng.random((6, 2)),
                    min_signal=0.0,
                    max_signal=MAX_SIGNAL,
                    min_var=0.125,
                    n_gaussian=2,
                    n_coeff=2,
                )
            )
            for _ in range(2)
        ]
    )


def _make_pairs() -> tuple[NDArray, NDArray]:
    """Raw-space signal and observation patches, in CYX order."""
    rng = np.random.default_rng(42)
    signal = rng.uniform(0.0, MAX_SIGNAL, size=(2, 16, 16))
    observation = signal + rng.normal(0.0, 1.0, size=signal.shape)
    return signal.astype(np.float32), observation.astype(np.float32)


def _attach_datamodule(module, normalization, has_target: bool) -> None:
    """Attach a trainer whose datamodule only exposes what `on_fit_start` reads."""
    target = object() if has_target else None
    module._trainer = SimpleNamespace(
        datamodule=SimpleNamespace(
            _data=TrainValData(
                train_data=object(),
                val_data=object(),
                train_data_target=target,
                val_data_target=target,
            ),
            train_dataset=SimpleNamespace(normalization=normalization),
        )
    )


def _assert_matches_raw_likelihood(
    noise_model: MultiChannelNoiseModel,
    raw_noise_model: MultiChannelNoiseModel,
    normalized_signal: NDArray,
    normalized_observation: NDArray,
) -> None:
    """Check the likelihood of normalized data against that of the raw data."""
    signal, observation = (torch.from_numpy(x)[None] for x in _make_pairs())
    expected = torch.tensor(STDS).view(1, -1, 1, 1) * raw_noise_model.likelihood(
        observation, signal
    )

    likelihood = noise_model.likelihood(
        torch.from_numpy(normalized_observation)[None],
        torch.from_numpy(normalized_signal)[None],
    )

    torch.testing.assert_close(likelihood, expected, rtol=1e-3, atol=1e-5)


def test_hdn_noise_model_matches_input_normalization():
    """The HDN noise model is in the same space as the normalized input."""
    module = HDNModule(
        HDNAlgorithm(
            loss=HDNLossConfig(predict_logvar=False),
            model=LVAEConfig(
                architecture="LVAE",
                in_channels=2,
                output_channels=2,
                predict_logvar=False,
            ),
        )
    )
    raw_noise_model = _make_noise_model()
    module.set_noise_model(raw_noise_model)
    normalization = MeanStdNormalization(input_means=MEANS, input_stds=STDS)
    _attach_datamodule(module, normalization, has_target=False)
    signal, observation = (normalization(x)[0] for x in _make_pairs())

    module.on_fit_start()

    _assert_matches_raw_likelihood(
        module.noise_model, raw_noise_model, signal, observation
    )


def test_microsplit_noise_model_matches_target_normalization():
    """The MicroSplit noise model is in the same space as the normalized target."""
    module = MicroSplitModule(
        MicroSplitAlgorithm(
            loss=MicroSplitLossConfig(
                noise_model_likelihood_weight=0.9, gaussian_likelihood_weight=0.1
            ),
            model=LVAEConfig(architecture="LVAE", output_channels=2),
        )
    )
    raw_noise_model = _make_noise_model()
    module.set_noise_model(raw_noise_model)
    normalization = MeanStdNormalization(
        input_means=[0.0], input_stds=[1.0], target_means=MEANS, target_stds=STDS
    )
    _attach_datamodule(module, normalization, has_target=True)
    signal, observation = (
        normalization(x.sum(axis=0, keepdims=True), x)[1] for x in _make_pairs()
    )

    module.on_fit_start()
    # called again when training resumes, must not normalize twice
    module.on_fit_start()

    _assert_matches_raw_likelihood(
        module.noise_model, raw_noise_model, signal, observation
    )
