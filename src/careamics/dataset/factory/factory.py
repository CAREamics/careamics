"""Factory functions and data types for building CAREamics datasets."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any, Generic, Literal, TypeVar

import numpy as np
from typing_extensions import ParamSpec

from careamics.config.data.data_config import DataConfig
from careamics.config.support import SupportedData
from careamics.dataset.dataset import CareamicsDataset
from careamics.dataset.image_stack import (
    GenericImageStack,
    ImageStack,
)
from careamics.dataset.image_stack_loader import (
    ImageStackLoader,
    load_arrays,
    load_custom_file,
    load_czis,
    load_iter_tiff,
    load_mrcs,
    load_tiffs,
    load_zarrs,
)
from careamics.dataset.patch_constructor import BasicPatchConstr
from careamics.dataset.patch_extractor import LimitFilesPatchExtractor, PatchExtractor
from careamics.dataset.patching import PatchSpecs, StratifiedPatching, create_patching
from careamics.image_io.read import ReadFunc
from careamics.models.constraints import (
    ModelConstraints,
)

from .filter_bg import (
    create_background_predicate,
    create_mask_predicate,
    filter_background,
    filter_background_with_mask,
)
from .val_split import create_tilt_axis_split, create_val_split

P = ParamSpec("P")
T = TypeVar("T")


@dataclass
class ReadFuncLoading:
    """Loading specification using a custom read function."""

    read_source_func: ReadFunc
    """A function for reading image data to numpy arrays."""
    read_kwargs: dict[str, Any] | None = None
    """Additional keyword arguments to pass to the `read_source_func` alongside the
    file path to the image data."""
    extension_filter: str = ""
    """A filter for finding source files using glob-style pattern matching. For example,
    to select files with the extension .npy one should use the filter `"*.npy"`."""


@dataclass
class ImageStackLoading:
    """Loading spec. for a custom image stack loader (chunked / memory-mapped)."""

    image_stack_loader: ImageStackLoader[..., ImageStack]
    """A function that loads image data to a sequence of `ImageStack` objects."""
    image_stack_loader_kwargs: dict[str, Any] | None = None
    """Additional keyword arguments to pass to the `image_stack_loader` alongside the
    source of the image data."""


Loading = ReadFuncLoading | ImageStackLoading | None
"""
The type of loading used for custom data. `ReadFuncLoading` is the use of a simple
function that will load full images into memory. `ImageStackLoading` is for custom
chunked or memory-mapped next-generation file formats enabling  single patches to be
read from disk at a time. If the data type is not custom `loading` should be `None`.
"""


@dataclass
class TrainValData(Generic[T]):
    """Data for training with validation data provided."""

    train_data: T | None = None
    val_data: T | None = None
    train_data_target: T | None = None
    val_data_target: T | None = None
    train_data_mask: T | None = None


@dataclass
class TrainValSplitData(Generic[T]):
    """Data for training with automatic validation splitting."""

    train_data: T
    n_val_patches: int
    train_data_target: T | None = None
    train_data_mask: T | None = None


@dataclass
class PredData(Generic[T]):
    """Data for prediction."""

    pred_data: T
    pred_data_target: T | None = None


# convenience function but should use `create_dataloader` function instead
# For lazy loading custom batch sampler also needs to be set.
# TODO: remove this function? Or is it good for tests
def create_dataset(
    config: DataConfig,
    inputs: Any,
    targets: Any,
    loading: ReadFuncLoading | ImageStackLoading | None = None,
    model_constraints: ModelConstraints | None = None,
) -> CareamicsDataset[ImageStack]:
    """Create a CAREamicsDataset.

    Parameters
    ----------
    config : DataConfig
        The data configuration (data type, axes, patching, etc.).
    inputs : Any
        The input data sources (paths, arrays, or custom).
    targets : Any, optional
        The target data sources, or None.
    loading : ReadFuncLoading or ImageStackLoading or None, optional
        Custom loading specification. Required when `data_type` is "custom":
        use ReadFuncLoading for a read function, or ImageStackLoading for a
        custom image stack loader. Otherwise None.
    model_constraints : ModelConstraints, optional
        If provided, the data module will validate that the input data shape is
        compatible with the model constraints. Only used for prediction datasets.

    Returns
    -------
    CareamicsDataset[ImageStack]
        The configured dataset instance.
    """
    image_stack_loader = select_image_stack_loader(
        data_type=SupportedData(config.data_type),
        in_memory=config.in_memory,
        loading=loading,
    )
    patch_extractor_type = select_patch_extractor_type(
        data_type=SupportedData(config.data_type), in_memory=config.in_memory
    )
    input_extractor = init_patch_extractor(
        patch_extractor_type, image_stack_loader, inputs, config.axes
    )
    target_axes = config.target_axes or config.axes
    if targets is not None:
        target_extractor = init_patch_extractor(
            patch_extractor_type, image_stack_loader, targets, target_axes
        )
    else:
        target_extractor = None

    patching_strategy = create_patching(input_extractor.shapes, config.patching)

    patch_constructor = BasicPatchConstr(
        patching_strategy=patching_strategy,
        input_extractor=input_extractor,
        target_extractor=target_extractor,
        channels=config.channels,
    )
    return CareamicsDataset(
        data_config=config,
        patch_constructor=patch_constructor,
        model_constraints=model_constraints,
    )


def create_train_dataset(
    config: DataConfig,
    data: TrainValData[Any] | TrainValSplitData,
    loading: Loading,
    model_constraints: ModelConstraints | None = None,
) -> CareamicsDataset[ImageStack]:
    """Create a dataset for training.

    Parameters
    ----------
    config : DataConfig
        Data configuration (must have mode='training').
    data : TrainValData | TrainValSplitData
        Train and validation data sources (and optional targets/masks).
    loading : ReadFuncLoading or ImageStackLoading or None
        Custom loading specification when using custom data type.
    model_constraints : ModelConstraints, optional
        If provided, the dataset will validate that the input data shape is
        compatible with the model constraints.

    Returns
    -------
    CareamicsDataset
        The training dataset.

    Raises
    ------
    ValueError
        If the configuration is not in training mode, or if `data.train_data` is None.
    """
    train_dataset, _ = _create_train_dataset_and_mask_extractor(
        config, data, loading, model_constraints
    )
    return train_dataset


def _create_train_dataset_and_mask_extractor(
    config: DataConfig,
    data: TrainValData[Any] | TrainValSplitData,
    loading: Loading,
    model_constraints: ModelConstraints | None = None,
) -> tuple[CareamicsDataset[ImageStack], PatchExtractor[ImageStack] | None]:
    """Create a dataset for training and the extractor of the training masks.

    Parameters
    ----------
    config : DataConfig
        Data configuration (must have mode='training').
    data : TrainValData | TrainValSplitData
        Train and validation data sources (and optional targets/masks).
    loading : ReadFuncLoading or ImageStackLoading or None
        Custom loading specification when using custom data type.
    model_constraints : ModelConstraints, optional
        If provided, the dataset will validate that the input data shape is
        compatible with the model constraints.

    Returns
    -------
    CareamicsDataset
        The training dataset.
    PatchExtractor or None
        The extractor of the training masks, `None` if no mask is provided.

    Raises
    ------
    ValueError
        If the configuration is not in training mode, or if `data.train_data` is None.
    """
    if config.mode != "training":
        raise ValueError(
            f"CAREamicsDataModule configured for {config.mode} cannot be "
            f"used for training. Please create a new CareamicsDataModule with "
            f"a configuration with mode='training'."
        )
    if data.train_data is None:
        raise ValueError("`train_data` must be provided to create a training dataset.")
    inputs = data.train_data
    targets = data.train_data_target
    masks = data.train_data_mask

    # init dataset components
    image_stack_loader = select_image_stack_loader(
        data_type=SupportedData(config.data_type),
        in_memory=config.in_memory,
        loading=loading,
    )
    patch_extractor_type = select_patch_extractor_type(
        data_type=SupportedData(config.data_type), in_memory=config.in_memory
    )
    input_extractor = init_patch_extractor(
        patch_extractor_type, image_stack_loader, inputs, config.axes
    )
    target_axes = config.target_axes or config.axes
    if targets is not None:
        target_extractor = init_patch_extractor(
            patch_extractor_type, image_stack_loader, targets, target_axes
        )
    else:
        target_extractor = None
    if masks is not None:
        mask_extractor = init_patch_extractor(
            patch_extractor_type, image_stack_loader, masks, config.axes
        )
    else:
        mask_extractor = None

    patching_strategy = create_patching(input_extractor.shapes, config.patching)

    # patch filtering
    if config.patch_filter is not None:
        if not isinstance(patching_strategy, StratifiedPatching):
            raise TypeError(
                "Background patch filtering is only compatible with stratified "
                f"patching. Found {config.patching.name} patching in the configuration."
            )
        filter_background(
            config.patch_filter,
            patching_strategy,
            input_extractor,
        )
    # if a mask is provided, apply mask filtering
    if mask_extractor is not None:
        if config.mask_filter is None:
            raise ValueError("No `MaskFilterConfig` found for mask filtering.")
        if not isinstance(patching_strategy, StratifiedPatching):
            raise TypeError(
                "Mask filtering is only compatible with stratified "
                f"patching. Found {config.patching.name} patching in the configuration."
            )
        filter_background_with_mask(
            config.mask_filter,
            patching_strategy,
            mask_extractor,
        )

    patch_constructor = BasicPatchConstr(
        patching_strategy=patching_strategy,
        input_extractor=input_extractor,
        target_extractor=target_extractor,
        channels=config.channels,
    )
    train_dataset: CareamicsDataset[ImageStack] = CareamicsDataset(
        data_config=config,
        patch_constructor=patch_constructor,
        model_constraints=model_constraints,
    )
    return train_dataset, mask_extractor


def _create_val_predicates(
    config: DataConfig,
    input_extractor: PatchExtractor[ImageStack],
    mask_extractor: PatchExtractor[ImageStack] | None,
) -> tuple[Callable[[PatchSpecs], bool] | None, Callable[[PatchSpecs], bool] | None]:
    """Create the predicates used to select validation patches.

    Parameters
    ----------
    config : DataConfig
        Data configuration.
    input_extractor : PatchExtractor
        The extractor of the training inputs.
    mask_extractor : PatchExtractor or None
        The extractor of the training masks.

    Returns
    -------
    Callable[[PatchSpecs], bool] or None
        Predicate returning `True` for background patches according to
        `config.patch_filter`, `None` if no patch filter is configured.
    Callable[[PatchSpecs], bool] or None
        Predicate returning `True` for patches outside of the training masks, `None`
        if no mask is provided.
    """
    is_background = (
        create_background_predicate(config.patch_filter, input_extractor)
        if config.patch_filter is not None
        else None
    )
    if mask_extractor is None:
        return is_background, None

    # ensured by `_create_train_dataset_and_mask_extractor`
    assert config.mask_filter is not None
    return is_background, create_mask_predicate(config.mask_filter, mask_extractor)


def create_train_val_datasets(
    config: DataConfig,
    data: TrainValData[Any],
    loading: Loading,
    model_constraints: ModelConstraints | None = None,
) -> tuple[CareamicsDataset[ImageStack], CareamicsDataset[ImageStack]]:
    """Create train and validation datasets when validation data is provided explicitly.

    Parameters
    ----------
    config : DataConfig
        Data configuration (must have mode='training').
    data : TrainValData
        Train and validation data sources (and optional targets/masks).
    loading : ReadFuncLoading or ImageStackLoading or None
        Custom loading specification when using custom data type.
    model_constraints : ModelConstraints, optional
        If provided, the dataset will validate that the input data shape is
        compatible with the model constraints.

    Returns
    -------
    tuple of (CareamicsDataset, CareamicsDataset)
        (train_dataset, val_dataset).
    """
    if config.mode != "training":
        raise ValueError(
            f"CAREamicsDataModule configured for {config.mode} cannot be "
            f"used for training. Please create a new CareamicsDataModule with "
            f"a configuration with mode='training'."
        )

    train_dataset = create_train_dataset(
        config=config,
        data=data,
        loading=loading,
        model_constraints=model_constraints,
    )

    validation_config = config.convert_mode("validating")

    val_dataset = create_dataset(
        config=validation_config,
        inputs=data.val_data,
        targets=data.val_data_target,
        loading=loading,
        model_constraints=model_constraints,
    )

    return train_dataset, val_dataset


def create_val_split_datasets(
    config: DataConfig,
    data: TrainValSplitData[Any],
    loading: Loading,
    rng: np.random.Generator,
    model_constraints: ModelConstraints | None = None,
) -> tuple[CareamicsDataset[ImageStack], CareamicsDataset[ImageStack]]:
    """Create train and validation datasets by splitting from training data.

    Requires stratified patching in config. Patches outside of the training masks
    are never selected for validation, and patches classified as background by the
    patch filter are only selected if there are not enough other patches.

    Parameters
    ----------
    config : DataConfig
        Data configuration (must have mode='training', patching.name='stratified').
    data : TrainValSplitData
        Training data sources and number of validation patches.
    loading : ReadFuncLoading or ImageStackLoading or None
        Custom loading specification when using custom data type.
    rng : numpy.random.Generator
        Random generator for reproducible validation split.
    model_constraints : ModelConstraints, optional
        If provided, the dataset will validate that the input data shape is
        compatible with the model constraints.

    Returns
    -------
    tuple of (CareamicsDataset, CareamicsDataset)
        (train_dataset, val_dataset).
    """
    if config.mode != "training":
        raise ValueError(
            f"CAREamicsDataModule configured for {config.mode} cannot be "
            f"used for training. Please create a new CareamicsDataModule with "
            f"a configuration with mode='training'."
        )
    if config.patching.name != "stratified":
        # TODO: we could optionally split by samples instead.
        raise ValueError(
            "Validation split is only compatible with stratified patching."
        )

    train_dataset, mask_extractor = _create_train_dataset_and_mask_extractor(
        config, data, loading, model_constraints
    )

    # NOTE: temporary guard before refactoring this further
    if not isinstance(train_dataset.patch_constructor, BasicPatchConstr):
        raise NotImplementedError(
            "Validation splitting is currently only implemented for basic patch "
            "construction used by the algorithms `CARE`, `N2N` and `N2V`."
        )
    train_patching = train_dataset.patch_constructor.patching_strategy
    # ensured by guard on config at the start of function
    assert isinstance(train_patching, StratifiedPatching)

    is_background, is_excluded = _create_val_predicates(
        config, train_dataset.patch_constructor.input_extractor, mask_extractor
    )
    train_patching, val_patching = create_val_split(
        train_patching,
        data.n_val_patches,
        rng=rng,
        is_background=is_background,
        is_excluded=is_excluded,
    )

    patch_constructor = BasicPatchConstr(
        patching_strategy=val_patching,
        input_extractor=train_dataset.patch_constructor.input_extractor,
        target_extractor=train_dataset.patch_constructor.target_extractor,
        channels=config.channels,
    )
    val_dataset: CareamicsDataset[ImageStack] = CareamicsDataset(
        data_config=config.convert_mode("validating"),
        patch_constructor=patch_constructor,
        model_constraints=model_constraints,
    )
    return train_dataset, val_dataset


def create_tilt_axis_split_datasets(
    config: DataConfig[Any],
    data: TrainValSplitData[Any],
    loading: Loading,
    rng: np.random.Generator,
    model_constraints: ModelConstraints | None = None,
    tilt_axis: Literal["Y", "X", "Z"] = "Y",
    validation_fraction: float = 0.1,
) -> tuple[CareamicsDataset[ImageStack], CareamicsDataset[ImageStack]]:
    """Create datasets with validation reserved along a tilt axis (cryoCARE).

    Patches outside of the training masks are never selected for validation, and
    patches classified as background by the patch filter are only selected if there
    are not enough other patches in the validation region.

    Parameters
    ----------
    config : DataConfig
        Data configuration. It must describe a training dataset using stratified
        patching.
    data : TrainValSplitData
        Training data, optional targets and masks, and number of validation patches.
    loading : ReadFuncLoading or ImageStackLoading or None
        Loading specification for the input, target, and optional mask data.
    rng : numpy.random.Generator
        Random generator for reproducible validation patch selection.
    model_constraints : ModelConstraints, optional
        If provided, validate the data shapes against the model constraints.
    tilt_axis : str, default="Y"
        Axis along which to split the volumes. Must be `"Z"`, `"Y"`, or `"X"`.
    validation_fraction : float, default=0.1
        Approximate fraction of the selected axis reserved for validation.

    Returns
    -------
    tuple of CareamicsDataset
        Training and validation datasets.

    Raises
    ------
    ValueError
        If the configuration is not for training or does not use stratified patching.
    """
    if config.mode != "training":
        raise ValueError(
            f"CAREamicsDataModule configured for {config.mode} cannot be used for "
            "training. Please create a new CAREamicsDataModule with a configuration "
            "with mode='training'."
        )
    if config.patching.name != "stratified":
        raise ValueError(
            "Tilt-axis validation splitting is only compatible with stratified "
            f"patching. Found {config.patching.name} patching in the configuration."
        )

    train_dataset, mask_extractor = _create_train_dataset_and_mask_extractor(
        config=config,
        data=data,
        loading=loading,
        model_constraints=model_constraints,
    )

    if not isinstance(train_dataset.patch_constructor, BasicPatchConstr):
        raise NotImplementedError(
            "Tilt-axis validation splitting is currently only implemented for basic "
            "patch construction."
        )
    train_patching = train_dataset.patch_constructor.patching_strategy
    assert isinstance(train_patching, StratifiedPatching)

    is_background, is_excluded = _create_val_predicates(
        config, train_dataset.patch_constructor.input_extractor, mask_extractor
    )
    train_patching, val_patching = create_tilt_axis_split(
        train_patching,
        tilt_axis=tilt_axis,
        validation_fraction=validation_fraction,
        n_val_patches=data.n_val_patches,
        rng=rng,
        is_background=is_background,
        is_excluded=is_excluded,
    )

    patch_constructor = BasicPatchConstr(
        patching_strategy=val_patching,
        input_extractor=train_dataset.patch_constructor.input_extractor,
        target_extractor=train_dataset.patch_constructor.target_extractor,
        channels=config.channels,
    )
    val_dataset: CareamicsDataset[ImageStack] = CareamicsDataset(
        data_config=config.convert_mode("validating"),
        patch_constructor=patch_constructor,
        model_constraints=model_constraints,
    )
    return train_dataset, val_dataset


def create_pred_dataset(
    config: DataConfig,
    data: PredData[Any],
    loading: Loading,
    model_constraints: ModelConstraints | None = None,
) -> CareamicsDataset[ImageStack]:
    """Create the dataset for prediction.

    Parameters
    ----------
    config : DataConfig
        Data configuration.
    data : PredData
        Prediction data sources.
    loading : ReadFuncLoading or ImageStackLoading or None
        Custom loading specification when using custom data type.
    model_constraints : ModelConstraints, optional
        If provided, the dataset will validate that the prediction data shape is
        compatible with the model constraints.

    Returns
    -------
    CareamicsDataset[ImageStack]
        Dataset configured for prediction.
    """
    if config.mode == "validating":
        raise ValueError(
            "CAREamicsDataModule configured for validating cannot be used for "
            "prediction. Please create a new CareamicsDataModule with a "
            "configuration with mode='predicting'."
        )
    return create_dataset(
        config=(
            config.convert_mode("predicting") if config.mode == "training" else config
        ),
        inputs=data.pred_data,
        targets=data.pred_data_target,
        loading=loading,
        model_constraints=model_constraints,
    )


def init_patch_extractor(
    patch_extractor: type[PatchExtractor],
    image_stack_loader: ImageStackLoader[..., GenericImageStack],
    source: Any,
    axes: str,
) -> PatchExtractor[GenericImageStack]:
    """Build a patch extractor by loading image stacks from the source.

    Parameters
    ----------
    patch_extractor : type[PatchExtractor]
        The PatchExtractor class to instantiate (e.g. PatchExtractor).
    image_stack_loader : ImageStackLoader
        Callable that takes (source, axes) and returns a list of image stacks.
    source : Any
        Data source (paths, arrays, etc.) passed to the loader.
    axes : str
        Axis order string passed to the loader.

    Returns
    -------
    PatchExtractor[GenericImageStack]
        The constructed patch extractor instance.
    """
    image_stacks = image_stack_loader(source, axes)
    return patch_extractor(image_stacks)


def select_patch_extractor_type(
    data_type: SupportedData,
    in_memory: bool,
) -> type[PatchExtractor]:
    """Select the appropriate PatchExtractor type based on data type and memory mode.

    If `in_memory` is True, or `data_type` is ZARR or CZI, the standard
    `PatchExtractor` is selected, otherwise the `LimitFilesPatchExtractor` will be used.

    Parameters
    ----------
    data_type : SupportedData
        The type of data being handled.
    in_memory : bool
        Indicates whether data is to be loaded into memory.

    Returns
    -------
    type[PatchExtractor]
        The selected PatchExtractor type.
    """
    if not in_memory and data_type in (SupportedData.TIFF, SupportedData.CUSTOM):
        return LimitFilesPatchExtractor
    else:
        return PatchExtractor


def select_image_stack_loader(
    data_type: SupportedData,
    in_memory: bool,
    loading: ReadFuncLoading | ImageStackLoading | None = None,
) -> ImageStackLoader[..., ImageStack]:
    """Select image stack loader function for the given data type and loading options.

    Parameters
    ----------
    data_type : SupportedData
        The type of data (array, tiff, zarr, czi, custom).
    in_memory : bool
        Whether to load full data into memory (True) or use lazy loading.
    loading : ReadFuncLoading or ImageStackLoading or None, optional
        Custom loading spec, required when data_type is custom.

    Returns
    -------
    ImageStackLoader
        A callable that takes (source, axes) and returns a list of image stacks.
    """
    match data_type:
        case SupportedData.ARRAY:
            return load_arrays
        case SupportedData.TIFF:
            if in_memory:
                return load_tiffs
            else:
                return load_iter_tiff
        case SupportedData.CUSTOM:
            match loading:
                case ReadFuncLoading(read_func, read_kwargs):
                    read_kwargs = {} if read_kwargs is None else read_kwargs
                    return partial(
                        load_custom_file, read_func=read_func, read_kwargs=read_kwargs
                    )
                case ImageStackLoading(image_stack_loader, image_stack_loader_kwargs):
                    if image_stack_loader_kwargs is None:
                        image_stack_loader_kwargs = {}
                    return partial(image_stack_loader, **image_stack_loader_kwargs)
                case None:
                    raise ValueError(
                        "Found `data_type='custom'`, a custom read function or a "
                        "custom image stack loader must be provided."
                    )
        case SupportedData.ZARR:
            # TODO: in_memory or not
            return load_zarrs
        case SupportedData.MRC:
            # TODO: in_memory or not
            return load_mrcs
        case SupportedData.CZI:
            # TODO: in_memory or not
            return load_czis
        case _:
            raise NotImplementedError(
                f"Selecting an image stack for data type '{data_type}' has not been "
                "implemented yet."
            )
