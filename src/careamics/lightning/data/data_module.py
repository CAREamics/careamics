"""Next-Generation CAREamics DataModule."""

import copy
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, TypeVar, cast, overload

import lightning.pytorch as L
import numpy as np
from numpy.typing import NDArray
from torch.utils.data import DataLoader, Sampler
from torch.utils.data._utils.collate import default_collate

from careamics.config.data.cryocare_data_config import CryoCAREDataConfig
from careamics.config.data.data_config import DataConfig
from careamics.config.data.microsplit_data_config import MicroSplitDataConfig
from careamics.config.factories.config_discriminators import instantiate_data_config
from careamics.config.support import SupportedData
from careamics.dataset.dataset import CareamicsDataset
from careamics.dataset.factory import (
    ImageStackLoading,
    Loading,
    PredData,
    ReadFuncLoading,
    TrainValData,
    TrainValSplitData,
    create_microsplit_pred_dataset_from_data,
    create_microsplit_train_val_datasets,
    create_pred_dataset,
    create_tilt_axis_split_datasets,
    create_train_val_datasets,
    create_val_split_datasets,
)
from careamics.dataset.image_region_data import ImageRegionData
from careamics.dataset.image_stack import ImageStack
from careamics.dataset.patch_constructor import BasicPatchConstr
from careamics.dataset.patching import (
    FixedPatching,
    PatchSpecs,
    TileSpecs,
)
from careamics.models.constraints import (
    ModelConstraints,
)
from careamics.utils import get_logger

from .data_module_utils import initialize_data_pair, initialize_target_only
from .grouped_index_sampler import GroupedIndexSampler

logger = get_logger(__name__)


InputVar = TypeVar(
    "InputVar", NDArray[Any], Path, str, Sequence[NDArray[Any]], Sequence[Path | str]
)
"""
Data source types, numpy arrays or paths or sequences of either.

(Paths can be `str` or `pathlib.Path`).
"""


_Data = TrainValData[Any] | TrainValSplitData[Any] | PredData[Any]
"""Data for training with validation or validation splitting or data for prediction."""


class CareamicsDataModule(L.LightningDataModule):
    """Data module for Careamics dataset.

    Parameters
    ----------
    data_config : DataConfig
        Pydantic model for CAREamics data configuration.
    train_data : Any, default=None
        Training data. If custom `loading` is provided it can be any type, otherwise
        it must be a `pathlib.Path`, `str`, `numpy.ndarray` or a sequence of these,
        or None.
    train_data_target : Any, default=None
        Training data target. If custom `loading` is provided it can be any type,
        otherwise it must be a `pathlib.Path`, `str`, `numpy.ndarray` or a sequence
        of these, or None.
    train_data_mask : Any, default=None
        Training data mask, an optional mask that can be provided to filter regions
        of the data during training, such as large areas of background. The mask
        should be a binary image where a 1 indicates a pixel should be included in
        the training data.
        If custom `loading` is provided it can be any type, otherwise
        it must be a `pathlib.Path`, `str`, `numpy.ndarray` or a sequence of these,
        or None.
    val_data : Any, default=None
        Validation data. If custom `loading` is provided it can be any type,
        otherwise it must be a `pathlib.Path`, `str`, `numpy.ndarray` or a sequence
        of these, or None.
    val_data_target : Any, default=None
        Validation data target. If custom `loading` is provided it can be any type,
        otherwise it must be a `pathlib.Path`, `str`, `numpy.ndarray` or a sequence
        of these, or None.
    pred_data : Any, default=None
        Prediction data. If custom `loading` is provided it can be any type,
        otherwise it must be a `pathlib.Path`, `str`, `numpy.ndarray` or a sequence
        of these, or None.
    pred_data_target : Any, default=None
        Prediction data target, this may be used for calculating metrics. If custom
        `loading` is provided it can be any type, otherwise it must be a
        `pathlib.Path`, `str`, `numpy.ndarray` or a sequence of these, or None.
    model_constraints : ModelConstraints | None, default=None
        If provided, the data module will validate that the prediction data shape is
        compatible with the model constraints.
    loading : ReadFuncLoading | ImageStackLoading | None, default=None
        The type of loading used for custom data. `ReadFuncLoading` is the use of
        a simple function that will load full images into memory.
        `ImageStackLoading` is for custom chunked or memory-mapped next-generation
        file formats enabling  single patches to be read from disk at a time.
        If the data type is not custom `loading` should be `None`.

    Attributes
    ----------
    config : DataConfig
        Pydantic model for CAREamics data configuration.
    data_type : str
        Type of data, one of SupportedData.
    batch_size : int
        Batch size for the dataloaders.

    Raises
    ------
    ValueError
        If at least one of train_data, val_data or pred_data is not provided.
    ValueError
        If input and target data types are not consistent.
    """

    # if not using ImageStackLoading the input type should be array or path or sequence
    @overload
    def __init__(  # numpydoc ignore=GL08
        self,
        data_config: DataConfig[Any] | dict[str, Any],
        *,
        train_data: InputVar | None = None,
        train_data_target: InputVar | None = None,
        train_data_mask: InputVar | None = None,
        val_data: InputVar | None = None,
        val_data_target: InputVar | None = None,
        pred_data: InputVar | None = None,
        pred_data_target: InputVar | None = None,
        model_constraints: ModelConstraints | None = None,
        loading: ReadFuncLoading | None = None,
    ) -> None: ...

    # if using ImageStackLoading the input data can be anything.
    @overload
    def __init__(  # numpydoc ignore=GL08
        self,
        data_config: DataConfig[Any] | dict[str, Any],
        *,
        train_data: Any | None = None,
        train_data_target: Any | None = None,
        train_data_mask: Any | None = None,
        val_data: Any | None = None,
        val_data_target: Any | None = None,
        pred_data: Any | None = None,
        pred_data_target: Any | None = None,
        model_constraints: ModelConstraints | None = None,
        loading: ImageStackLoading = ...,
    ) -> None: ...

    def __init__(
        self,
        data_config: DataConfig[Any] | dict[str, Any],
        *,
        train_data: Any | None = None,
        train_data_target: Any | None = None,
        train_data_mask: Any | None = None,
        val_data: Any | None = None,
        val_data_target: Any | None = None,
        pred_data: Any | None = None,
        pred_data_target: Any | None = None,
        model_constraints: ModelConstraints | None = None,
        loading: Loading = None,
    ) -> None:
        """
        Data module for Careamics dataset initialization.

        Create a lightning datamodule that handles creating datasets for training,
        validation, and prediction.

        Parameters
        ----------
        data_config : DataConfig
            Pydantic model for CAREamics data configuration.
        train_data : Any, default=None
            Training data. If custom `loading` is provided it can be any type, otherwise
            it must be a `pathlib.Path`, `str`, `numpy.ndarray` or a sequence of these,
            or None.
        train_data_target : Any, default=None
            Training data target. If custom `loading` is provided it can be any type,
            otherwise it must be a `pathlib.Path`, `str`, `numpy.ndarray` or a sequence
            of these, or None.
        train_data_mask : Any, default=None
            Training data mask, an optional mask that can be provided to filter regions
            of the data during training, such as large areas of background. The mask
            should be a binary image where a 1 indicates a pixel should be included in
            the training data.
            If custom `loading` is provided it can be any type, otherwise
            it must be a `pathlib.Path`, `str`, `numpy.ndarray` or a sequence of these,
            or None.
        val_data : Any, default=None
            Validation data. If not provided, `data_config.n_val_patches` patches will
            selected from the training data for validation. For CryoCARE, validation
            patches are always taken from a slab along the tilt axis, sized by
            `data_config.validation_fraction`, and validation data cannot be provided.
            If custom `loading` is provided it can be any type, otherwise it must be a
            `pathlib.Path`, `str`, `numpy.ndarray` or a sequence of these, or None.
        val_data_target : Any, default=None
            Validation data target. If custom `loading` is provided it can be any type,
            otherwise it must be a `pathlib.Path`, `str`, `numpy.ndarray` or a sequence
            of these, or None.
        pred_data : Any, default=None
            Prediction data. If custom `loading` is provided it can be any type,
            otherwise it must be a `pathlib.Path`, `str`, `numpy.ndarray` or a sequence
            of these, or None.
        pred_data_target : Any, default=None
            Prediction data target, this may be used for calculating metrics. If custom
            `loading` is provided it can be any type, otherwise it must be a
            `pathlib.Path`, `str`, `numpy.ndarray` or a sequence of these, or None.
        model_constraints : ModelConstraints, optional
            If provided, the data module will validate input and target channels and
            spatial shapes against the model constraints.
        loading : ReadFuncLoading | ImageStackLoading | None, default=None
            The type of loading used for custom data. `ReadFuncLoading` is the use of
            a simple function that will load full images into memory.
            `ImageStackLoading` is for custom chunked or memory-mapped next-generation
            file formats enabling  single patches to be read from disk at a time.
            If the data type is not custom `loading` should be `None`.

        Raises
        ------
        ValueError
            If validation data is provided with a CryoCARE data configuration.
        """
        super().__init__()

        if isinstance(data_config, DataConfig):
            self.config: DataConfig[Any] = data_config
        else:
            self.config = instantiate_data_config(data_config)

        if isinstance(self.config, CryoCAREDataConfig) and (
            val_data is not None or val_data_target is not None
        ):
            raise ValueError(
                "CryoCARE does not accept validation data, validation patches are "
                "selected from the training data along the tilt axis. Remove "
                "`val_data` and `val_data_target`, and use `validation_fraction` in "
                "the configuration to set the size of the validation region."
            )

        self.rng = np.random.default_rng(seed=self.config.seed)

        self.model_constraints = model_constraints
        self.data_type: SupportedData = SupportedData(self.config.data_type)
        self.batch_size: int = self.config.batch_size

        self._data: _Data = _validate_data(
            self.data_type,
            train_data=train_data,
            train_data_target=train_data_target,
            train_data_mask=train_data_mask,
            val_data=val_data,
            val_data_target=val_data_target,
            n_val_patches=self.config.n_val_patches,
            pred_data=pred_data,
            pred_data_target=pred_data_target,
            loading=loading,
        )
        if (
            isinstance(self._data, TrainValData)
            and self._data.train_data is None
            and not isinstance(self.config, MicroSplitDataConfig)
        ):
            raise ValueError("Training data must be provided.")

        self.loading: Loading = loading

        self.train_dataset: CareamicsDataset[ImageStack] | None = None
        self.val_dataset: CareamicsDataset[ImageStack] | None = None
        self.predict_dataset: CareamicsDataset[ImageStack] | None = None
        self._val_patch_specs: list[dict[str, Any]] | None = None

    @property
    def val_patch_specs(self) -> list[dict[str, Any]] | None:
        """Return a copy of the validation patch locations.

        The list is present after an automatic validation split. Lightning
        stores it in the checkpoint under the key `CareamicsDataModule`,
        field `val_patch_specs`.

        Each dict has these keys:

        - `data_idx`: index of the image stack.
        - `sample_idx`: sample index after non-spatial axes such as `S`
          and `T` merge into `S`.
        - `coords`: pixel coordinates of the patch corner on spatial axes
          `(Z)YX`.
        - `patch_size`: patch size on spatial axes `(Z)YX`.
        - `source`: source of the image stack.

        Returns
        -------
        list of dict or None
            Copy of the specs, or None when validation data is given.
        """
        if self._val_patch_specs is None:
            return None
        return copy.deepcopy(self._val_patch_specs)

    def setup(self, stage: str) -> None:
        """
        Setup datasets.

        Lightning hook that is called at the beginning of fit (train + validate),
        validate, test, or predict. Creates the datasets for a given stage.

        Parameters
        ----------
        stage : str
            The stage to set up datasets for.
            Is either 'fit', 'validate', 'test', or 'predict'.

        Raises
        ------
        NotImplementedError
            If stage is not one of "fit", "validate" or "predict".
        """
        if stage == "fit" or stage == "validate":
            if (self.train_dataset is not None) and (self.val_dataset is not None):
                return

            if isinstance(self._data, TrainValSplitData):
                if isinstance(self.config, MicroSplitDataConfig):
                    raise NotImplementedError(
                        "Automatic validation splitting is not implemented for "
                        "MicroSplit. Please provide explicit validation data through "
                        "`val_data` and `val_data_target`."
                    )
                if isinstance(self.config, CryoCAREDataConfig):
                    (
                        self.train_dataset,
                        self.val_dataset,
                    ) = create_tilt_axis_split_datasets(
                        self.config,
                        self._data,
                        self.loading,
                        tilt_axis=self.config.tilt_axis,
                        validation_fraction=self.config.validation_fraction,
                        rng=self.rng,
                        model_constraints=self.model_constraints,
                    )
                else:
                    self.train_dataset, self.val_dataset = create_val_split_datasets(
                        self.config,
                        self._data,
                        self.loading,
                        self.rng,
                        self.model_constraints,
                    )
                self._val_patch_specs = self._record_val_patch_specs()
            elif isinstance(self._data, TrainValData):
                if isinstance(self.config, MicroSplitDataConfig):
                    (
                        self.train_dataset,
                        self.val_dataset,
                    ) = create_microsplit_train_val_datasets(
                        self.config,
                        self._data,
                        self.loading,
                        self.rng,
                        self.model_constraints,
                    )
                else:
                    self.train_dataset, self.val_dataset = create_train_val_datasets(
                        self.config, self._data, self.loading, self.model_constraints
                    )
            else:
                raise ValueError("Training and validation data has not been provided.")

            # statistics may have been calculated now, save config to hparams
            self._save_hparams()

        elif stage == "predict":
            if not isinstance(self._data, PredData):
                raise ValueError("No data has been provided for prediction.")

            if isinstance(self.config, MicroSplitDataConfig):
                self.predict_dataset = create_microsplit_pred_dataset_from_data(
                    self.config, self._data, self.loading, self.model_constraints
                )
            else:
                self.predict_dataset = create_pred_dataset(
                    self.config, self._data, self.loading, self.model_constraints
                )
        else:
            raise NotImplementedError(f"Stage {stage} not implemented")

    def state_dict(self) -> dict[str, Any]:
        """Return validation patch specs for the checkpoint.

        Returns
        -------
        dict
            `val_patch_specs` when specs exist, otherwise an empty dict.
        """
        if self._val_patch_specs is None:
            return {}
        return {"val_patch_specs": self._val_patch_specs}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Warn if checkpoint validation patches differ from the current split.

        Parameters
        ----------
        state_dict : dict
            Datamodule state from the checkpoint.
        """
        checkpoint_specs = state_dict.get("val_patch_specs")
        if (
            checkpoint_specs is not None
            and self._val_patch_specs is not None
            and checkpoint_specs != self._val_patch_specs
        ):
            logger.warning(
                "Automatic validation split patches differ from those recorded "
                "in the checkpoint. The current split is used. If training continues "
                "on the same data, patches from the previous training set may now be "
                "in the validation set."
            )

    def _sampler(
        self, dataset: Literal["train", "val", "predict"]
    ) -> Sampler[int] | None:
        """Return a sampler for the given dataset (train/val/predict), or None.

        Parameters
        ----------
        dataset : {"train", "val", "predict"}
            Which dataset to build a sampler for.

        Returns
        -------
        Sampler or None
            Sampler for TIFF non-in-memory, else None.
        """
        sampler: GroupedIndexSampler | None
        rng = np.random.default_rng(self.config.seed)
        if not self.config.in_memory and self.config.data_type == SupportedData.TIFF:
            match dataset:
                case "train":
                    ds = self.train_dataset
                case "val":
                    ds = self.val_dataset
                case "predict":
                    ds = self.predict_dataset
                case _:
                    raise (
                        f"Unrecognized dataset '{dataset}', should be one of 'train', "
                        "'val' or 'predict'."
                    )
            assert ds is not None
            sampler = GroupedIndexSampler.from_dataset(ds, rng=rng)
        else:
            sampler = None
        return sampler

    def _record_val_patch_specs(self) -> list[dict[str, Any]]:
        """Serialize validation patch locations after automatic splitting.

        Returns
        -------
        list of dict
            JSON-safe patch specs with source identifiers per data index.
        """
        train_dataset = cast(CareamicsDataset[ImageStack], self.train_dataset)
        val_dataset = cast(CareamicsDataset[ImageStack], self.val_dataset)
        val_patching = cast(
            FixedPatching,
            cast(BasicPatchConstr, val_dataset.patch_constructor).patching_strategy,
        )
        image_stacks = cast(
            BasicPatchConstr, train_dataset.patch_constructor
        ).input_extractor.image_stacks
        return [
            {
                "data_idx": spec["data_idx"],
                "sample_idx": spec["sample_idx"],
                "coords": [int(c) for c in spec["coords"]],
                "patch_size": [int(p) for p in spec["patch_size"]],
                "source": str(image_stacks[spec["data_idx"]].source),
            }
            for spec in val_patching.fixed_patch_specs
        ]

    def _save_hparams(self) -> None:
        """Save configuration in hyperparameters."""
        self.hparams.update(data_config=self.config.model_dump(mode="json"))

    def train_dataloader(self) -> DataLoader[ImageRegionData[PatchSpecs]]:
        """
        Create a dataloader for training.

        Returns
        -------
        DataLoader
            Training dataloader.
        """
        sampler = self._sampler("train")
        dataloader_params = copy.deepcopy(self.config.train_dataloader_params)
        # have to remove shuffle with sampler because of torch error:
        #   ValueError: sampler option is mutually exclusive with shuffle
        # TODO: there might be other parameters mutually exclusive with sampler
        if (sampler is not None) and ("shuffle" in dataloader_params):
            del dataloader_params["shuffle"]
        assert self.train_dataset is not None
        return DataLoader[ImageRegionData[PatchSpecs]](
            self.train_dataset,
            batch_size=self.batch_size,
            collate_fn=default_collate,
            sampler=sampler,
            **dataloader_params,
        )

    def val_dataloader(self) -> DataLoader[ImageRegionData[PatchSpecs]]:
        """
        Create a dataloader for validation.

        Returns
        -------
        DataLoader
            Validation dataloader.
        """
        sampler = self._sampler("val")
        dataloader_params = copy.deepcopy(self.config.val_dataloader_params)
        if (sampler is not None) and ("shuffle" in dataloader_params):
            del dataloader_params["shuffle"]
        assert self.val_dataset is not None
        return DataLoader[ImageRegionData[PatchSpecs]](
            self.val_dataset,
            batch_size=self.batch_size,
            collate_fn=default_collate,
            sampler=sampler,
            **dataloader_params,
        )

    def predict_dataloader(self) -> DataLoader[ImageRegionData[TileSpecs]]:
        """
        Create a dataloader for prediction.

        Returns
        -------
        DataLoader
            Prediction dataloader.
        """
        assert self.predict_dataset is not None
        return DataLoader[ImageRegionData[TileSpecs]](
            self.predict_dataset,
            batch_size=self.batch_size,
            collate_fn=default_collate,
            **self.config.pred_dataloader_params,
        )

    @property
    def predict_source_paths(self) -> list[Path]:
        """
        Source paths of the prediction inputs, excluding in-memory arrays.

        Returns
        -------
        list of pathlib.Path
            Source paths, empty if the dataset is not set up or the inputs are arrays.
        """
        if self.predict_dataset is None:
            return []
        # only prediction patch constructors expose an input extractor
        extractor = getattr(
            self.predict_dataset.patch_constructor, "input_extractor", None
        )
        if extractor is None:
            return []
        return [
            Path(stack.source)
            for stack in extractor.image_stacks
            if str(stack.source) != "array"
        ]


def _validate_data(
    data_type: SupportedData,
    train_data: Any | None = None,
    train_data_target: Any | None = None,
    train_data_mask: Any | None = None,
    val_data: Any | None = None,
    val_data_target: Any | None = None,
    n_val_patches: int | None = None,
    pred_data: Any | None = None,
    pred_data_target: Any | None = None,
    loading: Loading = None,
) -> TrainValData[Any] | TrainValSplitData[Any] | PredData[Any]:
    """Validate the combination of input arguments and their types.

    Parameters
    ----------
    data_type : SupportedData
        The type of the data to validate against.
    train_data : Any, default=None
        Training data. If custom `loading` is provided it can be any type, otherwise
        it must be a `pathlib.Path`, `str`, `numpy.ndarray` or a sequence of these,
        or None.
    train_data_target : Any, default=None
        Training data target. If custom `loading` is provided it can be any type,
        otherwise it must be a `pathlib.Path`, `str`, `numpy.ndarray` or a sequence
        of these, or None.
    train_data_mask : Any, default=None
        Training data mask, an optional mask that can be provided to filter regions
        of the data during training, such as large areas of background. The mask
        should be a binary image where a 1 indicates a pixel should be included in
        the training data.
        If custom `loading` is provided it can be any type, otherwise
        it must be a `pathlib.Path`, `str`, `numpy.ndarray` or a sequence of these,
        or None.
    val_data : Any, default=None
        Validation data. If custom `loading` is provided it can be any type,
        otherwise it must be a `pathlib.Path`, `str`, `numpy.ndarray` or a sequence
        of these, or None.
    val_data_target : Any, default=None
        Validation data target. If custom `loading` is provided it can be any type,
        otherwise it must be a `pathlib.Path`, `str`, `numpy.ndarray` or a sequence
        of these, or None.
    n_val_patches : int | None, default=None
        The number of patches to set aside for validation during training. Only
        applicable for automatic validation splitting.
    pred_data : Any, default=None
        Prediction data. If custom `loading` is provided it can be any type,
        otherwise it must be a `pathlib.Path`, `str`, `numpy.ndarray` or a sequence
        of these, or None.
    pred_data_target : Any, default=None
        Prediction data target, this may be used for calculating metrics. If custom
        `loading` is provided it can be any type, otherwise it must be a
        `pathlib.Path`, `str`, `numpy.ndarray` or a sequence of these, or None.
    loading : ReadFuncLoading | ImageStackLoading | None, default=None
        The type of loading used for custom data. `ReadFuncLoading` is the use of
        a simple function that will load full images into memory.
        `ImageStackLoading` is for custom chunked or memory-mapped next-generation
        file formats enabling  single patches to be read from disk at a time.
        If the data type is not custom `loading` should be `None`.

    Returns
    -------
    TrainValData[Any] | TrainValSplitData[Any] | PredData[Any]
        The validated data wrapped in a dataclass. The `_TrainVal` class is for
        training with validation data provided; the `_TrainValSplit` class is used
        for training with automatic validation splitting, and the `_PredData` class
        is used for prediction.

    Raises
    ------
    ValueError
        In the case of incompatible combinations of arguments.
    """
    match train_data, val_data, n_val_patches, pred_data:
        case None, None, _, None if (
            train_data_target is not None and val_data_target is not None
        ):
            return TrainValData(
                train_data_target=initialize_target_only(
                    data_type, train_data_target, loading
                ),
                val_data_target=initialize_target_only(
                    data_type, val_data_target, loading
                ),
                train_data_mask=train_data_mask,
            )
        case train_data, val_data, _, None if (
            train_data is not None and val_data is not None
        ):
            train_data, train_data_target = initialize_data_pair(
                data_type, train_data, train_data_target, loading
            )
            if train_data_mask is not None:
                train_data_mask, _ = initialize_data_pair(
                    data_type, train_data_mask, None, loading
                )
            val_data, val_data_target = initialize_data_pair(
                data_type, val_data, val_data_target, loading
            )
            return TrainValData(
                train_data=train_data,
                train_data_target=train_data_target,
                train_data_mask=train_data_mask,
                val_data=val_data,
                val_data_target=val_data_target,
            )
        case train_data, None, n_val_patches, None if (
            train_data is not None and n_val_patches is not None
        ):
            train_data, train_data_target = initialize_data_pair(
                data_type, train_data, train_data_target, loading
            )
            if train_data_mask is not None:
                train_data_mask, _ = initialize_data_pair(
                    data_type, train_data_mask, None, loading
                )
            return TrainValSplitData(
                train_data=train_data,
                train_data_target=train_data_target,
                train_data_mask=train_data_mask,
                n_val_patches=n_val_patches,
            )
        case None, None, _, pred_data if pred_data is not None:
            pred_data, pred_data_target = initialize_data_pair(
                data_type, pred_data, pred_data_target, loading
            )
            return PredData(pred_data=pred_data, pred_data_target=pred_data_target)
        case _:
            raise ValueError(
                "Incompatible combination of arguments for CAREamicsDataModule. "
                "Please only provide, training data with validation data OR "
                "training data with validation splitting arguments OR "
                "prediction data."
            )
