from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from lightning.pytorch import Callback, Trainer
from yaozarrs import v05, write

from careamics.config.configuration import Configuration
from careamics.config.data.data_config import DataConfig
from careamics.config.data.normalization_config import MeanStdConfig
from careamics.config.factories import (
    create_advanced_care_config,
    create_advanced_n2v_config,
    create_advanced_seg_config,
)
from careamics.config.lightning.training_configuration import (
    TrainingConfig,
    default_training_dict,
)
from careamics.config.losses import MicroSplitLossConfig
from careamics.config.support import SupportedData
from careamics.lightning.callbacks.config_saver_callback import (
    ConfigSaverCallback,
)
from careamics.lightning.data.data_module import CareamicsDataModule
from careamics.lightning.logger import CoLogger
from careamics.lightning.modules import CAREModule, N2VModule, SegModule
from careamics.lightning.utils.load_checkpoint import _create_loaded_exp_name
from careamics.noise_model import train_noise_model

pytest.register_assert_rewrite("functional.dataset.utils")


############################################################
# Zarr fixtures
############################################################


def _ome_image_metadata(spatial_scale: tuple[float, float] = (1.0, 1.0)) -> v05.Image:
    """Create metadata for the two-level OME-Zarr test stores."""
    downsampled_scale = tuple(2.0 * scale for scale in spatial_scale)
    return v05.Image(
        multiscales=[
            v05.Multiscale(
                name="image",
                axes=[
                    v05.SpaceAxis(name="y", unit="micrometer"),
                    v05.SpaceAxis(name="x", unit="micrometer"),
                ],
                datasets=[
                    v05.Dataset(
                        path="0",
                        coordinateTransformations=[
                            v05.ScaleTransformation(scale=list(spatial_scale))
                        ],
                    ),
                    v05.Dataset(
                        path="1",
                        coordinateTransformations=[
                            v05.ScaleTransformation(scale=list(downsampled_scale))
                        ],
                    ),
                ],
            )
        ]
    )


def _validate_ome_zarr_shape(
    shape: tuple[int, ...],
    chunks: tuple[int, ...],
    shards: tuple[int, ...] | None,
) -> None:
    if len(shape) != 2 or len(chunks) != 2:
        raise ValueError("Expected 2D YX shape and chunks.")
    if any(size % 2 != 0 for size in shape):
        raise ValueError("Expected even YX shape for two-level OME-Zarr fixtures.")
    if shards is not None and len(shards) != len(chunks):
        raise ValueError("Shards have the wrong length.")


def _ome_zarr_datasets(shape: tuple[int, int]) -> list[np.ndarray]:
    data_0 = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    shape_1 = tuple(size // 2 for size in shape)
    data_1 = np.arange(np.prod(shape_1), dtype=np.float32).reshape(shape_1)
    return [data_0, data_1]


def create_single_image_ome_zarr(
    store_path: Path,
    data: np.ndarray | None = None,
    *,
    shape: tuple[int, int] = (16, 16),
    chunks: tuple[int, int] = (8, 8),
    shards: tuple[int, ...] | None = None,
    spatial_scale: tuple[float, float] = (1.0, 1.0),
) -> Path:
    """Create a two-level single-image OME-Zarr test store."""
    if data is None:
        _validate_ome_zarr_shape(shape, chunks, shards)
        datasets = _ome_zarr_datasets(shape)
    else:
        datasets = [
            data,
            np.arange(
                np.prod(tuple(size // 2 for size in data.shape)), dtype=np.float32
            ).reshape(tuple(size // 2 for size in data.shape)),
        ]

    return write.v05.write_image(
        store_path,
        _ome_image_metadata(spatial_scale),
        datasets=datasets,
        chunks=chunks,
        shards=shards,
    )


def create_image_collection_ome_zarr(
    store_path: Path,
    images: dict[str, np.ndarray] | None = None,
    *,
    shape: tuple[int, int] = (16, 16),
    chunks: tuple[int, int] = (8, 8),
    shards: tuple[int, ...] | None = None,
    spatial_scale: tuple[float, float] = (1.0, 1.0),
) -> Path:
    """Create a two-level two-image OME-Zarr collection test store."""
    if images is None:
        _validate_ome_zarr_shape(shape, chunks, shards)
        datasets_by_image = {
            name: _ome_zarr_datasets(shape) for name in ("img_0", "img_1")
        }
    else:
        datasets_by_image = {
            name: [
                data,
                np.arange(
                    np.prod(tuple(size // 2 for size in data.shape)), dtype=np.float32
                ).reshape(tuple(size // 2 for size in data.shape)),
            ]
            for name, data in images.items()
        }

    return write.v05.write_bioformats2raw(
        store_path,
        {
            name: (_ome_image_metadata(spatial_scale), datasets)
            for name, datasets in datasets_by_image.items()
        },
        chunks=chunks,
        shards=shards,
    )


# TODO move to compat/conftest.py

############################################################
# Old fixtures below, kept for backwards compatibility, need
# refactoring and cleaning.
############################################################


# Allows CI to run on macos-latest gh runner
@pytest.fixture(autouse=True)
def disable_mps(monkeypatch):
    """Disable MPS for all tests"""
    monkeypatch.setattr("torch._C._mps_is_available", lambda: False)


@pytest.fixture
def gaussian_likelihood_params():
    return {"predict_logvar": "pixelwise", "logvar_lowerbound": -5}


@pytest.fixture
def create_tiff(path: Path, n_files: int):
    """Create tiff files for testing."""
    if not path.exists():
        path.mkdir()

    for i in range(n_files):
        file_path = path / f"file_{i}.tif"
        file_path.touch()


@pytest.fixture
def minimum_algorithm_n2v() -> dict:
    """Create a minimum algorithm dictionary.

    Returns
    -------
    dict
        A minimum algorithm example.
    """
    # create dictionary
    algorithm = {
        "algorithm": "n2v",
        "loss": "n2v",
        "model": {
            "architecture": "UNet",
        },
    }

    return algorithm


@pytest.fixture
def minimum_algorithm_supervised() -> dict:
    """Create a minimum algorithm dictionary.

    Returns
    -------
    dict
        A minimum algorithm example.
    """
    # create dictionary
    algorithm = {
        "algorithm": "n2n",
        "loss": "mae",
        "model": {
            "architecture": "UNet",
        },
    }

    return algorithm


@pytest.fixture
def minimum_algorithm_hdn() -> dict:
    """Create a minimum HDN algorithm dictionary.

    Returns
    -------
    dict
        A minimum HDN algorithm example.
    """
    # create dictionary
    algorithm = {
        "algorithm": "hdn",
        "loss": {"loss_type": "hdn"},
        "model": {
            "architecture": "LVAE",
            "z_dims": (128, 128, 128),
        },
    }

    return algorithm


@pytest.fixture
def minimum_algorithm_microsplit() -> dict:
    """Create a minimum MicroSplit algorithm dictionary.

    Returns
    -------
    dict
        A minimum MicroSplit algorithm example.
    """
    # create dictionary
    algorithm = {
        "algorithm": "microsplit",
        "loss": {"loss_type": "microsplit"},
        "model": {
            "architecture": "LVAE",
            "z_dims": (128, 128, 128),
            "multiscale_count": 2,
            "predict_logvar": True,
        },
    }

    return algorithm


@pytest.fixture
def minimum_data() -> dict:
    """Create a minimum data dictionary.

    Returns
    -------
    dict
        A minimum data example.
    """
    # create dictionary
    data = {
        "data_type": SupportedData.ARRAY.value,
        "patch_size": [8, 8],
        "axes": "YX",
    }

    return data


@pytest.fixture
def minimum_inference() -> dict:
    """Create a minimum inference dictionary.

    Returns
    -------
    dict
        A minimum data example.
    """
    # create dictionary
    predic = {
        "data_type": SupportedData.ARRAY.value,
        "axes": "YX",
        "image_means": [2.0],
        "image_stds": [1.0],
    }

    return predic


@pytest.fixture
def minimum_training() -> dict:
    """Create a minimum training dictionary.

    Returns
    -------
    dict
        A minimum training example.
    """
    # create dictionary
    training = {
        "lightning_trainer_config": {"max_epochs": 1},
    }

    return training


@pytest.fixture
def minimum_n2v_configuration(
    minimum_algorithm_n2v: dict, minimum_data: dict, minimum_training: dict
) -> dict:
    """Create a minimum configuration dictionary.

    Parameters
    ----------
    tmp_path : Path
        Temporary path for testing.
    minimum_algorithm : dict
        Minimum algorithm configuration.
    minimum_data_n2v : dict
        Minimum N2V data configuration.
    minimum_training : dict
        Minimum training configuration.

    Returns
    -------
    dict
        A minimum configuration example.
    """
    # update masked pixel percentage so config validation will pass
    if "n2v_config" not in minimum_algorithm_n2v:
        minimum_algorithm_n2v["n2v_config"] = {}
    mask_pixel_perc = 100 / np.prod(minimum_data["patch_size"])
    mask_pixel_perc = np.ceil(mask_pixel_perc * 10) / 10
    minimum_algorithm_n2v["n2v_config"]["masked_pixel_percentage"] = 100 / np.prod(
        minimum_data["patch_size"]
    )

    # create dictionary
    configuration = {
        "experiment_name": "LevitatingFrog",
        "algorithm_config": minimum_algorithm_n2v,
        "training_config": minimum_training,
        "data_config": minimum_data,
    }

    return configuration


@pytest.fixture
def minimum_supervised_configuration(
    minimum_algorithm_supervised: dict, minimum_data: dict, minimum_training: dict
) -> dict:
    configuration = {
        "experiment_name": "LevitatingFrog",
        "algorithm_config": minimum_algorithm_supervised,
        "training_config": minimum_training,
        "data_config": minimum_data,
    }

    return configuration


@pytest.fixture
def ordered_array() -> Callable:
    """A function that returns an array with ordered values."""

    def _ordered_array(shape: tuple, dtype=int) -> np.ndarray:
        """An array with ordered values.

        Parameters
        ----------
        shape : tuple
            Shape of the array.

        Returns
        -------
        np.ndarray
            Array with ordered values.
        """
        return np.arange(np.prod(shape), dtype=dtype).reshape(shape).astype(np.float32)

    return _ordered_array


@pytest.fixture
def array_2D() -> np.ndarray:
    """A 2D array with shape (1, 3, 10, 9).

    Returns
    -------
    np.ndarray
        2D array with shape (1, 3, 10, 9).
    """
    return np.arange(90 * 3).reshape((1, 3, 10, 9))


@pytest.fixture
def array_3D() -> np.ndarray:
    """A 3D array with shape (1, 3, 5, 10, 9).

    Returns
    -------
    np.ndarray
        3D array with shape (1, 3, 5, 10, 9).
    """
    return np.arange(2048 * 3).reshape((1, 3, 8, 16, 16))


@pytest.fixture
def patch_size() -> tuple[int, int]:
    return (64, 64)


@pytest.fixture
def overlaps() -> tuple[int, int]:
    return (32, 32)


@pytest.fixture
def pre_trained(tmp_path):
    """Fixture to create a pre-trained CAREamist model."""
    from careamics.careamist import CAREamist
    from careamics.config.factories import create_advanced_n2v_config

    # training data
    train_array = np.arange(32 * 32).reshape((32, 32)).astype(np.float32)

    # create configuration
    patch_size = [8, 8]
    masked_pixel_percentage = 100 / np.prod(patch_size)
    config = create_advanced_n2v_config(
        experiment_name="test",
        data_type="array",
        axes="YX",
        patch_size=patch_size,
        batch_size=2,
        masked_pixel_percentage=masked_pixel_percentage,
        num_steps=1,
        num_epochs=2,
    )

    # instantiate CAREamist
    careamist = CAREamist(config=config, work_dir=tmp_path)

    # train CAREamist
    careamist.train(train_data=train_array)

    # check that it trained
    pre_trained_path: Path = tmp_path / "checkpoints" / "test_0" / "test_last.ckpt"
    assert pre_trained_path.exists()

    return pre_trained_path


@pytest.fixture
def lvae_pre_trained(tmp_path):
    """Fixture to create a pre-trained CAREamist MicroSplit(LVAE) model."""
    from careamics.careamist import CAREamist
    from careamics.config.factories import create_advanced_microsplit_config

    # data
    signal_data = np.arange(64 * 64).reshape((64, 64)).astype(np.float32)
    noisy_data = signal_data + 0.1

    # create configuration
    patch_size = [64, 64]
    config = create_advanced_microsplit_config(
        experiment_name="msplit_test",
        data_type="array",
        in_memory=True,
        axes="YX",
        n_channels_out=1,
        patch_size=patch_size,
        batch_size=2,
        num_epochs=2,
        multiscale_count=1,
        loss=MicroSplitLossConfig(
            predict_logvar=True,
            gaussian_likelihood_weight=0.0,
        ),
        seed=13,
    )

    # instantiate CAREamist
    careamist = CAREamist(config=config, work_dir=tmp_path)

    # train noise model
    noise_model = train_noise_model(
        signal=signal_data,
        observation=noisy_data,
        axes="YX",
        n_epochs=100,
        save_dir=tmp_path / "noise_models",
    )

    # check that the noise model was trained
    assert noise_model is not None
    noise_model_path: Path = tmp_path / "noise_models" / "noise_model_ch0.npz"
    assert noise_model_path.exists()

    # train CAREamist
    careamist.train(
        train_data=[noisy_data],
        train_data_target=[signal_data],
        val_data=[noisy_data],
        val_data_target=[signal_data],
        noise_model=noise_model,
    )

    # check that the checkpoint exists
    pre_trained_path: Path = (
        tmp_path / "checkpoints" / "msplit_test_0" / "msplit_test_last.ckpt"
    )
    assert pre_trained_path.exists()

    return pre_trained_path


@pytest.fixture
def create_dummy_noise_model(
    n_gaussians: int = 3,
    n_coeffs: int = 3,
) -> None:
    weights = np.random.rand(3 * n_gaussians, n_coeffs)
    nm_dict = {
        "trained_weight": weights,
        "min_signal": np.array([0]),
        "max_signal": np.array([2**16 - 1]),
        "min_sigma": 0.125,
    }
    return nm_dict


@pytest.fixture
def minimum_lvae_params():
    return {
        "input_shape": (64, 64),
        "output_channels": 2,
        "multiscale_count": 1,
        "encoder_conv_strides": [2, 2],
        "decoder_conv_strides": [2, 2],
        "z_dims": [128, 128, 128, 128],
        "n_filters": 64,
        "encoder_dropout": 0.1,
        "decoder_dropout": 0.1,
        "nonlinearity": "ELU",
        "predict_logvar": "pixelwise",
    }


# NOTE: this fixture is only used in the checkpoint fixture below
# It means that the checkpoint fixture is parametrized with a cartesian prod of params
@pytest.fixture(params=[True, False], ids=["w_ckpt_info", "w/o_ckpt_info"])
def _checkpoint_trainer(request):
    """
    A trainer instance to save checkpoints, with and without CAREamicsCheckpointInfo.
    """

    def _get_trainer_and_info(
        algorithm: str,
        data_config: DataConfig,
    ) -> tuple[Trainer, ConfigSaverCallback | None]:
        if request.param:
            info_callback = ConfigSaverCallback(
                careamics_version="0.3.0",
                experiment_name="testing",
                training_config=TrainingConfig(
                    **default_training_dict(algorithm=algorithm)
                ),
                data_config=data_config,
            )
            callbacks: list[Callback] = [info_callback]
        else:
            info_callback = None
            callbacks = []
        return Trainer(max_epochs=1, callbacks=callbacks, logger=False), info_callback

    return _get_trainer_and_info


@pytest.fixture(params=["n2v", "care", "seg"])
def checkpoint(
    request,
    _checkpoint_trainer: tuple[Trainer, ConfigSaverCallback | None],
    tmp_path: Path,
) -> tuple[Path, type[N2VModule] | type[CAREModule], Configuration]:
    """
    Fixture producing a checkpoint with the expected module type and expected config.

    Returns
    -------
    checkpoint_path : Path
        The path to the checkpoint
    expected_module_cls : type[N2VModule] | type[CAREModule]
        The expected module class type saved in the checkpoint.
    expected_config : Configuration
        The expected config saved in the checkpoint.
    """

    train_data = np.random.rand(32, 32).astype(np.float32)
    val_data = np.random.rand(16, 16).astype(np.float32)
    train_data_target = np.random.rand(32, 32).astype(np.float32)
    val_data_target = np.random.rand(16, 16).astype(np.float32)

    if request.param == "n2v":
        module_cls = N2VModule
        config = create_advanced_n2v_config(
            experiment_name="checkpoint_fixture_n2v",
            data_type="array",
            axes="YX",
            patch_size=[16, 16],
            batch_size=2,
            masked_pixel_percentage=0.4,
            normalization=MeanStdConfig(input_means=[0.5], input_stds=[0.3]),
            num_workers=0,
            num_steps=1,
        )
        data = {"train_data": train_data, "val_data": val_data}

    elif request.param == "care":
        module_cls = CAREModule
        config = create_advanced_care_config(
            experiment_name="checkpoint_fixture_care",
            data_type="array",
            axes="YX",
            patch_size=[16, 16],
            batch_size=2,
            normalization=MeanStdConfig(
                input_means=[0.5],
                input_stds=[0.3],
                target_means=[0.5],
                target_stds=[0.3],
            ),
        )
        data = {
            "train_data": train_data,
            "val_data": val_data,
            "train_data_target": train_data_target,
            "val_data_target": val_data_target,
        }
    elif request.param == "seg":
        module_cls = SegModule
        config = create_advanced_seg_config(
            experiment_name="checkpoint_fixture_seg",
            data_type="array",
            axes="YX",
            patch_size=[16, 16],
            batch_size=2,
            n_classes=3,
            normalization=MeanStdConfig(
                input_means=[0.5], input_stds=[0.3], target_mode="none"
            ),
        )
        data = {
            "train_data": train_data,
            "val_data": val_data,
            "train_data_target": train_data_target,
            "val_data_target": val_data_target,
        }
    else:
        raise ValueError(f"Unexpected algorithm value: {request.param}")

    module = module_cls(config.algorithm_config)
    dmodule = CareamicsDataModule(data_config=config.data_config, **data)
    trainer, info_callback = _checkpoint_trainer(request.param, config.data_config)
    logger = CoLogger(
        experiment_name=config.experiment_name,
        work_dir=tmp_path,
        config=config,
    )
    trainer.loggers.append(logger)
    trainer.fit(model=module, datamodule=dmodule)
    ckpt_path = tmp_path / "checkpoint_test_fixture.ckpt"
    trainer.save_checkpoint(ckpt_path)

    if info_callback is not None:
        config.experiment_name = info_callback.experiment_name
        config.version = info_callback.careamics_version
        config.training_config = info_callback.training_config
    else:
        config.experiment_name = _create_loaded_exp_name(ckpt_path)
        config.training_config = TrainingConfig(**default_training_dict(request.param))

    return ckpt_path, module_cls, config
