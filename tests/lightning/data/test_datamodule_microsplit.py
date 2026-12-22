"""Tests for MicroSplit dataset dispatch in `CareamicsDataModule`.

`CareamicsDataModule.setup` selects how datasets are built from the type of the data
configuration: a `MicroSplitDataConfig` builds MicroSplit datasets, with lateral
context, while any other `DataConfig` builds the basic patch datasets used by CARE,
N2N, N2V and HDN.

Note that `test_microsplit_train_datamodule.py` covers the unrelated legacy
`careamics.lightning.data.microsplit_data_module` and its own, different,
`MicroSplitDataConfig`.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import tifffile

from careamics.config.data import DataConfig, MicroSplitDataConfig
from careamics.dataset.factory import IndependentTargets
from careamics.dataset.patch_constructor import BasicPatchConstr
from careamics.dataset.patch_constructor.microsplit_patch_constructors import (
    IndependentTargetsMsPatchConstr,
    MultiChannelTargetMsPatchConstr,
    PairedInputTargetMsPatchConstr,
    PredMsPatchConstr,
)
from careamics.lightning.data.data_module import CareamicsDataModule
from careamics.lightning.data.grouped_index_sampler import GroupedIndexSampler

PATCH_SIZE = (16, 16)


def _config(microsplit: bool = True, **kwargs: Any) -> DataConfig:
    """Return a training data configuration, MicroSplit or generic."""
    params: dict[str, Any] = {
        "mode": "training",
        "data_type": "array",
        "axes": "SCYX",
        "patching": {"name": "stratified", "patch_size": PATCH_SIZE, "seed": 42},
        "normalization": {"name": "mean_std"},
        "batch_size": 2,
        "seed": 42,
    }
    if microsplit:
        params["multiscale_count"] = 1
    params.update(kwargs)
    return (MicroSplitDataConfig if microsplit else DataConfig)(**params)


def _paired_arrays(
    value: float = 1.0, n_channels: int = 2
) -> tuple[np.ndarray, np.ndarray]:
    """Return a single-channel input and its multi-channel target."""
    target = np.full((2, n_channels, 32, 32), value, dtype=np.float32)
    return target.sum(axis=1, keepdims=True), target


def _datamodule(config: DataConfig, **kwargs: Any) -> CareamicsDataModule:
    """Return a data module built from paired training and validation arrays."""
    train_input, train_target = _paired_arrays()
    val_input, val_target = _paired_arrays()
    data: dict[str, Any] = {
        "train_data": train_input,
        "train_data_target": train_target,
        "val_data": val_input,
        "val_data_target": val_target,
    }
    data.update(kwargs)
    return CareamicsDataModule(config, **data)


def test_fit_builds_target_only_multichannel_datasets() -> None:
    """Test target-only arrays set up a MultiChannelTarget MicroSplit datamodule."""
    target = np.ones((2, 2, 32, 32), dtype=np.float32)
    datamodule = CareamicsDataModule(
        _config(), train_data_target=target, val_data_target=target
    )

    datamodule.setup("fit")

    assert isinstance(
        datamodule.train_dataset.patch_constructor, MultiChannelTargetMsPatchConstr
    )
    assert isinstance(
        datamodule.val_dataset.patch_constructor, MultiChannelTargetMsPatchConstr
    )


def test_fit_builds_independent_targets_datamodule() -> None:
    """Test IndependentTargets sources set up a separate-channel datamodule."""
    ch0 = np.full((2, 1, 32, 32), 1.0, dtype=np.float32)
    ch1 = np.full((2, 1, 28, 36), 2.0, dtype=np.float32)
    targets = IndependentTargets([ch0, ch1])
    datamodule = CareamicsDataModule(
        _config(), train_data_target=targets, val_data_target=targets
    )

    datamodule.setup("fit")

    assert isinstance(
        datamodule.train_dataset.patch_constructor, IndependentTargetsMsPatchConstr
    )
    assert isinstance(
        datamodule.val_dataset.patch_constructor, IndependentTargetsMsPatchConstr
    )


def test_fit_builds_microsplit_datasets() -> None:
    """Test a MicroSplit configuration builds datasets with lateral context.

    The `multiscale_count` matrix is covered at the factory level, in
    `tests/functional/dataset/factory/test_microsplit_factory.py`.
    """
    multiscale_count = 3
    datamodule = _datamodule(_config(multiscale_count=multiscale_count))

    datamodule.setup("fit")

    assert isinstance(
        datamodule.train_dataset.patch_constructor, PairedInputTargetMsPatchConstr
    )
    assert isinstance(
        datamodule.val_dataset.patch_constructor, PairedInputTargetMsPatchConstr
    )

    input_region, target_region = datamodule.train_dataset[0]
    assert input_region.data.shape == (multiscale_count, *PATCH_SIZE)
    assert target_region.data.shape == (2, *PATCH_SIZE)


def test_fit_builds_basic_datasets_for_generic_config() -> None:
    """Test a plain configuration still builds basic patch datasets."""
    datamodule = _datamodule(_config(microsplit=False))

    datamodule.setup("fit")

    assert isinstance(datamodule.train_dataset.patch_constructor, BasicPatchConstr)
    assert isinstance(datamodule.val_dataset.patch_constructor, BasicPatchConstr)


def test_target_only_rejected_for_n2v_care_config() -> None:
    """Test that an N2V or CARE data config with only targets raises ValueError."""
    target = np.ones((2, 1, 32, 32), dtype=np.float32)
    with pytest.raises(ValueError, match="Training data must be provided"):
        CareamicsDataModule(
            _config(microsplit=False),
            train_data_target=target,
            val_data_target=target,
        )


def test_fit_saves_resolved_statistics_to_hparams() -> None:
    """Test the statistics computed during setup are saved to the hyperparameters."""
    datamodule = _datamodule(_config())

    datamodule.setup("fit")

    normalization = datamodule.hparams["data_config"]["normalization"]
    assert normalization["input_means"] == [2.0]
    assert len(normalization["target_means"]) == 2


def test_fit_rejects_validation_splitting() -> None:
    """Test automatic validation splitting is not supported for MicroSplit."""
    train_input, train_target = _paired_arrays()
    datamodule = CareamicsDataModule(
        _config(), train_data=train_input, train_data_target=train_target
    )

    with pytest.raises(NotImplementedError, match="Automatic validation splitting"):
        datamodule.setup("fit")


def test_predict_builds_microsplit_dataset() -> None:
    """Test a MicroSplit configuration builds a MicroSplit prediction dataset."""
    pred_input, _ = _paired_arrays()
    datamodule = CareamicsDataModule(
        _config(mode="predicting", patching={"name": "whole"}), pred_data=pred_input
    )

    datamodule.setup("predict")

    assert isinstance(datamodule.predict_dataset.patch_constructor, PredMsPatchConstr)


def test_predict_builds_basic_dataset_for_generic_config() -> None:
    """Test a plain configuration still builds a basic prediction dataset."""
    pred_input, _ = _paired_arrays(n_channels=1)
    datamodule = CareamicsDataModule(_config(microsplit=False), pred_data=pred_input)

    datamodule.setup("predict")

    assert isinstance(datamodule.predict_dataset.patch_constructor, BasicPatchConstr)


@pytest.mark.parametrize("drop_multiscale_count", [False, True])
def test_microsplit_dictionary_is_validated_as_microsplit(
    drop_multiscale_count: bool,
) -> None:
    """Test a dictionary with any MicroSplit field becomes a `MicroSplitDataConfig`."""
    config_dict = _config(uncorrelated_channel_prob=0.5).model_dump()
    if drop_multiscale_count:
        del config_dict["multiscale_count"]
    train_input, train_target = _paired_arrays()

    datamodule = CareamicsDataModule(
        config_dict, train_data=train_input, train_data_target=train_target
    )

    assert isinstance(datamodule.config, MicroSplitDataConfig)
    assert datamodule.config.uncorrelated_channel_prob == 0.5


def test_generic_dictionary_is_accepted() -> None:
    """Test a plain configuration dictionary is still accepted."""
    config_dict = _config(microsplit=False).model_dump()
    train_input, train_target = _paired_arrays()

    datamodule = CareamicsDataModule(
        config_dict, train_data=train_input, train_data_target=train_target
    )

    assert isinstance(datamodule.config, DataConfig)


def test_sampler_for_non_in_memory_tiff(tmp_path: Path) -> None:
    """Test grouped sampling is used for MicroSplit datasets read from files."""
    input_dir = tmp_path / "inputs"
    target_dir = tmp_path / "targets"
    input_dir.mkdir()
    target_dir.mkdir()

    input_paths, target_paths = [], []
    for index in range(2):
        _, target = _paired_arrays()
        input_path = input_dir / f"image_{index}.tiff"
        target_path = target_dir / f"image_{index}.tiff"
        tifffile.imwrite(
            input_path, target.sum(axis=1, keepdims=True), metadata={"axes": "SCYX"}
        )
        tifffile.imwrite(target_path, target, metadata={"axes": "SCYX"})
        input_paths.append(input_path)
        target_paths.append(target_path)

    datamodule = CareamicsDataModule(
        _config(data_type="tiff"),
        train_data=input_paths,
        train_data_target=target_paths,
        val_data=input_paths,
        val_data_target=target_paths,
    )

    datamodule.setup("fit")

    assert datamodule.train_dataset is not None
    train_fully_loaded = datamodule.train_dataset.patch_constructor.loaded_to_memory
    if not train_fully_loaded:
        assert isinstance(datamodule._sampler("train"), GroupedIndexSampler)

    assert next(iter(datamodule.train_dataloader())) is not None
