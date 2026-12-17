"""Tests for the COSDD Lightning module."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from lightning.pytorch import Trainer

from careamics.config import MeanStdConfig, create_data_configuration
from careamics.config.algorithms import COSDDAlgorithm
from careamics.config.algorithms.cosdd_algorithm_config import (
    create_cosdd_direct_denoiser_config,
    create_cosdd_lvae_config,
)
from careamics.dataset.image_region_data import ImageRegionData
from careamics.lightning.data import CareamicsDataModule
from careamics.lightning.modules import COSDDModule, create_module, get_module_cls

_INPUT_SHAPE = (16, 16)
_INPUT_SHAPE_3D = (8, 16, 16)


def _algorithm(
    direct_denoiser: bool, input_shape: tuple[int, ...] = _INPUT_SHAPE
) -> COSDDAlgorithm:
    """COSDD configuration with a tiny Ladder VAE."""
    model = create_cosdd_lvae_config(input_shape, 1, 8, 2, False)
    denoiser = (
        create_cosdd_direct_denoiser_config(input_shape, 1, 8, 2, False)
        if direct_denoiser
        else None
    )
    return COSDDAlgorithm(model=model, direct_denoiser=denoiser, n_grad_batches=1)


def _trainer(**kwargs) -> Trainer:
    """A one-batch CPU trainer."""
    params = {
        "max_epochs": 1,
        "limit_train_batches": 1,
        "limit_val_batches": 1,
        "num_sanity_val_steps": 0,
        "accelerator": "cpu",
        "logger": False,
        "enable_checkpointing": False,
        "enable_progress_bar": False,
        "enable_model_summary": False,
    }
    params.update(kwargs)
    return Trainer(**params)


def _datamodule(n_images: int = 2, batch_size: int = 2) -> CareamicsDataModule:
    """`n_images` training images and the same images for validation."""
    rng = np.random.default_rng(0)
    images = rng.normal(size=(n_images, *_INPUT_SHAPE)).astype(np.float32)
    data_config = create_data_configuration(
        data_type="array",
        axes="SYX",
        patch_size=list(_INPUT_SHAPE),
        batch_size=batch_size,
        num_workers=0,
        normalization=MeanStdConfig(input_means=[0.0], input_stds=[1.0]),
    )
    return CareamicsDataModule(
        data_config=data_config, train_data=images, val_data=images
    )


def _region(spatial: tuple[int, ...]) -> ImageRegionData:
    """One collated image of the given spatial shape."""
    return ImageRegionData(
        data=torch.rand(1, 1, *spatial),
        source=["array"],
        data_shape=[
            torch.ones(1),
            torch.ones(1),
            *[torch.full((1,), size) for size in spatial],
        ],
        dtype=["float32"],
        axes=["YX"],
        target_axes=["YX"],
        original_data_shape=[
            torch.ones(1),
            *[torch.full((1,), size) for size in spatial],
        ],
        region_spec={
            "data_idx": torch.zeros(1, dtype=torch.int64),
            "sample_idx": torch.zeros(1, dtype=torch.int64),
        },
        additional_metadata={},
    )


def _attach_normalization(module: COSDDModule) -> None:
    """Give `predict_step` a normalization that leaves values unchanged."""
    module._trainer = SimpleNamespace(  # type: ignore[assignment]
        datamodule=SimpleNamespace(
            predict_dataset=SimpleNamespace(
                normalization=SimpleNamespace(denormalize=lambda patch: patch)
            )
        )
    )


def test_create_module():
    """Test creating the module with and without a direct denoiser."""
    for direct in (True, False):
        config = _algorithm(direct)
        module = create_module(config)
        assert isinstance(module, COSDDModule)
        assert (module.direct_denoiser is not None) is direct
        assert module.vae is not None
        assert module.ar_decoder is not None
        assert module.s_decoder is not None

        from_dict = COSDDModule(config.model_dump())
        assert from_dict.config == config

    assert get_module_cls("cosdd") is COSDDModule
    with pytest.raises(TypeError):
        COSDDModule(object())  # type: ignore[arg-type]


def test_configure_optimizers():
    """Test that each network gets its own optimizer."""
    without = COSDDModule(_algorithm(False)).configure_optimizers()
    with_denoiser = COSDDModule(_algorithm(True)).configure_optimizers()
    assert len(without[0]) == len(without[1]) == 2
    assert len(with_denoiser[0]) == len(with_denoiser[1]) == 3


def test_short_epoch_updates_weights():
    """Test that an epoch shorter than `n_grad_batches` still updates the weights."""
    config = _algorithm(True)
    config.n_grad_batches = 4
    module = COSDDModule(config)
    assert module.direct_denoiser is not None
    networks = (module.vae, module.s_decoder, module.direct_denoiser)
    before = [
        [parameter.detach().clone() for parameter in network.parameters()]
        for network in networks
    ]

    _trainer(limit_train_batches=3).fit(
        module, datamodule=_datamodule(n_images=3, batch_size=1)
    )

    for snapshots, network in zip(before, networks, strict=True):
        assert any(
            not torch.equal(old, parameter)
            for old, parameter in zip(snapshots, network.parameters(), strict=True)
        )


@pytest.mark.parametrize("spatial", [_INPUT_SHAPE, _INPUT_SHAPE_3D])
def test_sample_prior_and_reconstruct_shapes(spatial: tuple[int, ...]):
    """Test prior samples and reconstructions match the image shape in 2D and 3D."""
    module = COSDDModule(_algorithm(False, spatial)).eval()
    noisy = torch.rand(2, 1, *spatial)

    prior = module.sample_prior(noisy.shape[0])
    reconstructed = module.reconstruct(noisy)

    assert prior["x"].shape == noisy.shape
    assert prior["s"].shape == noisy.shape
    assert reconstructed["x_hat"].shape == noisy.shape
    assert reconstructed["s_hat"].shape == noisy.shape


def test_fit_logs_train_loss():
    """Test that a one-batch fit runs and logs the training loss."""
    module = COSDDModule(_algorithm(True))
    trainer = _trainer()

    trainer.fit(module, datamodule=_datamodule())

    logged = {
        name: value
        for name, value in trainer.callback_metrics.items()
        if "train_loss" in name
    }
    assert logged
    assert all(torch.isfinite(value) for value in logged.values())


def test_predict_step_and_forward_shapes():
    """Test output shapes for direct prediction and for two signal samples."""
    module = COSDDModule(_algorithm(True)).eval()
    _attach_normalization(module)
    region = _region(_INPUT_SHAPE)
    x = torch.as_tensor(region.data)

    with torch.no_grad():
        direct = module(x)
        prediction, uncertainty = module.predict_step((region,), 0)
    assert direct.shape == x.shape
    assert prediction.data.shape == x.shape
    assert uncertainty is None

    module.n_samples = 2
    with torch.no_grad():
        prediction, uncertainty = module.predict_step((region,), 0)
    assert prediction.data.shape == x.shape
    assert uncertainty is not None
    assert uncertainty.data.shape == prediction.data.shape


def test_checkpoint_round_trip(tmp_path: Path):
    """Test that a saved checkpoint reloads the same weights."""
    module = COSDDModule(_algorithm(False))
    trainer = _trainer()
    trainer.fit(module, datamodule=_datamodule())
    ckpt_path = tmp_path / "cosdd.ckpt"
    trainer.save_checkpoint(ckpt_path)

    loaded = COSDDModule.load_from_checkpoint(ckpt_path, map_location="cpu")

    assert isinstance(loaded, COSDDModule)
    assert loaded.config == module.config
    for original, restored in zip(
        module.state_dict().values(), loaded.state_dict().values(), strict=True
    ):
        assert torch.equal(original, restored)


def test_prediction_larger_than_training_shape():
    """Test that prediction keeps a size that is not a multiple of the downsampling."""
    module = COSDDModule(_algorithm(False)).eval()
    downsampling = module.config.model.downsampling
    assert downsampling is not None
    factor = 1
    for steps in downsampling:
        factor *= 2 ** steps[0]
    spatial = tuple(size + 1 for size in _INPUT_SHAPE)
    assert spatial[0] % factor != 0
    x = torch.rand(1, 1, *spatial)

    output = module(x)

    assert spatial != _INPUT_SHAPE
    assert output.shape == x.shape
