"""Tests for `set_noise_model` and the noise-model checkpoint round trip.

The noise model was moved out of the MicroSplit/HDN configuration and is now a
runtime, loss-side artifact attached via `MicroSplitModule.set_noise_model` /
`HDNModule.set_noise_model` and kept out of the module `state_dict`.
"""

from pathlib import Path

import numpy as np
import pytest
import torch

from careamics.config.factories import (
    create_advanced_hdn_config,
    create_advanced_microsplit_config,
)
from careamics.config.losses import MicroSplitLossConfig
from careamics.config.noise_model import GaussianMixtureNMConfig, MultiChannelNMConfig
from careamics.lightning.modules.hdn_module import HDNModule
from careamics.lightning.modules.microsplit_module import MicroSplitModule
from careamics.lightning.modules.module_utils import (
    load_noise_model_from_checkpoint,
    save_noise_model_to_checkpoint,
)
from careamics.noise_model import MultiChannelNoiseModel

pytestmark = pytest.mark.lvae


def _multichannel_nm(n_channels: int, seed: int = 0) -> MultiChannelNoiseModel:
    """Build a raw-space multi-channel noise model with `n_channels` channels."""
    rng = np.random.default_rng(seed)
    configs = [
        GaussianMixtureNMConfig(
            n_gaussian=2,
            n_coeff=2,
            min_signal=0.0,
            max_signal=1.0,
            min_var=0.1,
            channel_index=i,
            weight=rng.random((6, 2)),
        )
        for i in range(n_channels)
    ]
    nm = MultiChannelNoiseModel.from_config(MultiChannelNMConfig(noise_models=configs))
    assert nm is not None
    return nm


def _microsplit_module(
    output_channels: int = 2, noise_model_likelihood_weight: float = 0.9
) -> MicroSplitModule:
    config = create_advanced_microsplit_config(
        experiment_name="test",
        data_type="array",
        axes="YX",
        patch_size=[64, 64],
        batch_size=2,
        n_channels_out=output_channels,
        multiscale_count=1,
        loss=MicroSplitLossConfig(
            gaussian_likelihood_weight=1.0 - noise_model_likelihood_weight,
            noise_model_likelihood_weight=noise_model_likelihood_weight,
        ),
    )
    return MicroSplitModule(config.algorithm_config)


def _hdn_module(use_noise_model: bool) -> HDNModule:
    config = create_advanced_hdn_config(
        experiment_name="test",
        data_type="array",
        axes="YX",
        patch_size=[64, 64],
        batch_size=2,
        use_noise_model=use_noise_model,
    )
    return HDNModule(config.algorithm_config)


MODULES = [
    pytest.param(lambda: _microsplit_module(output_channels=2), 2, id="microsplit"),
    pytest.param(lambda: _hdn_module(use_noise_model=True), 1, id="hdn"),
]


@pytest.mark.parametrize(("make_module", "n_channels"), MODULES)
def test_set_noise_model_attaches_raw_model(make_module, n_channels: int):
    module = make_module()
    nm = _multichannel_nm(n_channels)

    module.set_noise_model(nm)

    assert module._raw_noise_model is nm


@pytest.mark.parametrize(("make_module", "n_channels"), MODULES)
def test_set_noise_model_not_in_state_dict(make_module, n_channels: int):
    """The noise model is a frozen loss-side artifact, never a module parameter."""
    module = make_module()
    module.set_noise_model(_multichannel_nm(n_channels))

    assert not any("noise_model" in key for key in module.state_dict())


def test_set_noise_model_channel_mismatch_raises():
    module = _microsplit_module(output_channels=2)
    nm = _multichannel_nm(1)

    with pytest.raises(ValueError, match="channel"):
        module.set_noise_model(nm)


def test_set_noise_model_accepts_npz_paths(tmp_path: Path):
    """Per-channel `.npz` paths are loaded and the weights survive the round trip."""
    nm = _multichannel_nm(2)
    nm.nmodel_0.save(str(tmp_path), "ch0.npz", channel_index=0)
    nm.nmodel_1.save(str(tmp_path), "ch1.npz", channel_index=1)

    module = _microsplit_module(output_channels=2)
    module.set_noise_model([tmp_path / "ch0.npz", tmp_path / "ch1.npz"])

    loaded = module._raw_noise_model
    assert len(loaded) == 2
    torch.testing.assert_close(loaded.nmodel_0.weight, nm.nmodel_0.weight)
    torch.testing.assert_close(loaded.nmodel_1.weight, nm.nmodel_1.weight)


def test_microsplit_set_noise_model_warns_when_unused():
    module = _microsplit_module(output_channels=2, noise_model_likelihood_weight=0.0)
    nm = _multichannel_nm(2)

    with pytest.warns(UserWarning, match="will not be used"):
        module.set_noise_model(nm)


def test_hdn_set_noise_model_warns_when_gaussian_likelihood_selected():
    module = _hdn_module(use_noise_model=False)
    nm = _multichannel_nm(1)

    with pytest.warns(UserWarning, match="will not be used"):
        module.set_noise_model(nm)


def test_to_config_roundtrip_reproduces_weights():
    nm = _multichannel_nm(2)

    rebuilt = MultiChannelNoiseModel.from_config(nm.to_config())

    assert rebuilt is not None
    torch.testing.assert_close(rebuilt.nmodel_0.weight, nm.nmodel_0.weight)
    torch.testing.assert_close(rebuilt.nmodel_1.weight, nm.nmodel_1.weight)


def test_microsplit_checkpoint_roundtrip_with_noise_model(tmp_path: Path):
    module = _microsplit_module(output_channels=2)
    module.set_noise_model(_multichannel_nm(2))
    ckpt_path = tmp_path / "model.ckpt"

    checkpoint = {
        "state_dict": module.state_dict(),
        "hyper_parameters": dict(module.hparams),
        "pytorch-lightning_version": "2.0.0",
    }
    module.on_save_checkpoint(checkpoint)
    assert "noise_model" in checkpoint
    torch.save(checkpoint, ckpt_path)

    restored = MicroSplitModule.load_from_checkpoint(ckpt_path, map_location="cpu")

    assert restored._raw_noise_model is not None
    assert len(restored._raw_noise_model) == 2


def test_microsplit_checkpoint_without_noise_model_has_no_key(tmp_path: Path):
    module = _microsplit_module(output_channels=2, noise_model_likelihood_weight=0.0)
    ckpt_path = tmp_path / "model.ckpt"

    checkpoint = {
        "state_dict": module.state_dict(),
        "hyper_parameters": dict(module.hparams),
        "pytorch-lightning_version": "2.0.0",
    }
    module.on_save_checkpoint(checkpoint)
    assert "noise_model" not in checkpoint
    torch.save(checkpoint, ckpt_path)

    restored = MicroSplitModule.load_from_checkpoint(ckpt_path, map_location="cpu")

    assert restored._raw_noise_model is None


def test_load_noise_model_from_old_checkpoint():
    """Checkpoints storing `model_type` and `min_sigma` can still be loaded."""
    nm = _multichannel_nm(2)
    checkpoint = {}
    save_noise_model_to_checkpoint(nm, checkpoint)
    for nm_config in checkpoint["noise_model"]["noise_models"]:
        nm_config["model_type"] = "GaussianMixtureNoiseModel"
        nm_config["min_sigma"] = nm_config.pop("min_var")

    restored = load_noise_model_from_checkpoint(checkpoint)

    assert restored.nmodel_0.min_var == nm.nmodel_0.min_var
    torch.testing.assert_close(restored.nmodel_0.weight, nm.nmodel_0.weight)
    torch.testing.assert_close(restored.nmodel_1.weight, nm.nmodel_1.weight)
