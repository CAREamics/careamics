"""A module for selecting data to be set aside for validation."""

import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence

import numpy as np

from careamics.dataset.patching import (
    FixedPatching,
    PatchSpecs,
    StratifiedPatching,
)

# definitions used to make reading the code easier
SampleID = tuple[int, int]
"""Tuple of (data_idx, sample_idx)."""

GridCoord = tuple[int, ...]
"""Coordinate on the patch grid, in units of patch size."""


def create_tilt_axis_split(
    stratified_patching: StratifiedPatching,
    tilt_axis: str,
    validation_fraction: float,
    n_val_patches: int | None = None,
    rng: np.random.Generator | None = None,
    is_background: Callable[[PatchSpecs], bool] | None = None,
    is_excluded: Callable[[PatchSpecs], bool] | None = None,
) -> tuple[StratifiedPatching, FixedPatching]:
    """Create train and validation patching strategies split along a spatial axis.

    A grid-aligned slab at the start of the selected axis is excluded from training.
    The requested width is rounded to the nearest patch width, with a minimum of
    one patch. Validation patches are selected among the grid patches that fit
    entirely within the slab and for which `is_excluded` is not `True`.

    When `n_val_patches` is given, that many patches are drawn uniformly from the
    candidates of all samples. If `is_background` is given, patches classified as
    background are only drawn when there are not enough other candidates. Candidates
    are evaluated in random order until enough validation patches are found. Slab
    patches that are not selected for validation remain excluded from training.

    Parameters
    ----------
    stratified_patching : StratifiedPatching
        Patching strategy to split. It is modified in place.
    tilt_axis : str
        Axis along which to split the volume. Must be `"Z"`, `"Y"`, or `"X"`.
    validation_fraction : float
        Approximate fraction of the selected spatial axis reserved for validation.
    n_val_patches : int or None, default=None
        Number of validation patches to draw from the slab. If `None`, or larger than
        the number of patches in the slab, all slab patches are used.
    rng : numpy.random.Generator or None, default=None
        Random number generator used to draw the validation patches.
    is_background : Callable[[PatchSpecs], bool] or None, default=None
        Predicate returning `True` for patches considered background.
    is_excluded : Callable[[PatchSpecs], bool] or None, default=None
        Predicate returning `True` for patches that must never be used for
        validation, for instance patches outside of a mask.

    Returns
    -------
    StratifiedPatching
        Modified training strategy.
    FixedPatching
        Fixed validation strategy.

    Raises
    ------
    ValueError
        If the axis, fraction, patch dimensionality, or available split regions are
        invalid.
    """
    patch_size = tuple(stratified_patching.patch_size)
    if len(patch_size) != 3:
        raise ValueError(
            "Tilt-axis validation splitting is only supported for 3D patches."
        )

    axis_idx = "ZYX".index(tilt_axis)

    all_grid_coords = stratified_patching.get_all_grid_coords()
    slab_coords: dict[SampleID, list[GridCoord]] = {}

    # loop over files
    for data_idx, data_shape in enumerate(stratified_patching.data_shapes):
        spatial_shape = tuple(data_shape[-3:])

        # cutoff in sampling grid space
        grid_cutoff = max(
            1,
            int(
                spatial_shape[axis_idx] * validation_fraction / patch_size[axis_idx]
                + 0.5
            ),
        )

        # loop over sample
        for sample_idx in range(data_shape[0]):
            sample_id = (data_idx, sample_idx)

            # grid patches below the cutoff form the slab, excluded from training
            slab_coords[sample_id] = []
            for grid_coord in all_grid_coords[sample_id]:
                if grid_coord[axis_idx] < grid_cutoff:
                    slab_coords[sample_id].append(grid_coord)

            stratified_patching.exclude_patches(
                data_idx, sample_idx, slab_coords[sample_id]
            )

    if stratified_patching.n_patches == 0:
        raise ValueError(
            "The tilt-axis split leaves no training patches. Reduce the validation "
            "fraction or patch size."
        )

    selected = _select_val_coords(
        slab_coords,
        n_val_patches,
        rng if rng is not None else np.random.default_rng(),
        stratified_patching.data_shapes,
        patch_size,
        is_background,
        is_excluded,
    )
    n_selected = sum(len(coords) for coords in selected.values())
    if n_selected == 0:
        raise ValueError(
            "The tilt-axis split leaves no validation patches. Increase the validation "
            "fraction, reduce the patch size or, if a mask is provided, make sure it "
            "covers part of the validation region."
        )
    if n_val_patches is not None and n_selected < n_val_patches:
        warnings.warn(
            f"Requested {n_val_patches} validation patches but the validation "
            f"region only contains {n_selected} patches, all of them will be "
            f"used. Increase `validation_fraction`, reduce the patch size or, if "
            f"a mask is provided, extend it to obtain more validation patches.",
            stacklevel=2,
        )

    validation_specs: list[PatchSpecs] = []
    for sample_id, coords in selected.items():
        for grid_coord in sorted(coords):
            validation_specs.append(
                _grid_coord_to_spec(sample_id, grid_coord, patch_size)
            )

    return stratified_patching, FixedPatching(validation_specs)


def _select_val_coords(
    grid_coords: Mapping[SampleID, Iterable[GridCoord]],
    n_val_patches: int | None,
    rng: np.random.Generator,
    data_shapes: Sequence[Sequence[int]],
    patch_size: Sequence[int],
    is_background: Callable[[PatchSpecs], bool] | None,
    is_excluded: Callable[[PatchSpecs], bool] | None,
) -> dict[SampleID, list[GridCoord]]:
    """Select validation grid coordinates uniformly across all samples.

    A grid patch can be selected if it lies entirely within the image and
    `is_excluded` is not `True` for it. Patches classified as background by
    `is_background` are only selected if there are not enough other patches. If
    fewer than `n_val_patches` patches can be selected, all of them are returned.

    Grid patches are visited in a random order and the checks are only evaluated
    until `n_val_patches` foreground patches are found.

    Parameters
    ----------
    grid_coords : Mapping of {SampleID: Iterable of GridCoord}
        Grid coordinates for each sample.
    n_val_patches : int or None
        Number of validation patches to select. If `None`, all patches that can be
        selected are returned.
    rng : numpy.random.Generator
        Random number generator.
    data_shapes : Sequence of Sequence of int
        Shape of each image stack, with axes SC(Z)YX.
    patch_size : Sequence of int
        Patch size.
    is_background : Callable[[PatchSpecs], bool] or None
        Predicate returning `True` for background patches.
    is_excluded : Callable[[PatchSpecs], bool] or None
        Predicate returning `True` for patches that must not be used for validation.

    Returns
    -------
    dict of {SampleID: list of GridCoord}
        Selected grid coordinates for each sample, with an entry for every sample.
    """
    all_coords: list[tuple[SampleID, GridCoord]] = []
    for sample_id, coords in grid_coords.items():
        for grid_coord in coords:
            all_coords.append((sample_id, grid_coord))

    n_target = len(all_coords) if n_val_patches is None else n_val_patches
    selected: dict[SampleID, list[GridCoord]] = {
        sample_id: [] for sample_id in grid_coords
    }
    n_selected = 0
    # kept aside in case there are not enough foreground patches
    background: list[tuple[SampleID, GridCoord]] = []

    for idx in rng.permutation(len(all_coords)):
        if n_selected == n_target:
            break

        sample_id, grid_coord = all_coords[idx]
        spatial_shape = data_shapes[sample_id[0]][-len(patch_size) :]

        # the last grid cell can overlap the image boundary
        if not _fits_in_image(grid_coord, patch_size, spatial_shape):
            continue

        spec = _grid_coord_to_spec(sample_id, grid_coord, patch_size)
        if is_excluded is not None and is_excluded(spec):
            continue
        if is_background is not None and is_background(spec):
            background.append((sample_id, grid_coord))
            continue

        selected[sample_id].append(grid_coord)
        n_selected += 1

    # only reached with background patches if all grid patches were visited
    for sample_id, grid_coord in background[: n_target - n_selected]:
        selected[sample_id].append(grid_coord)

    return selected


def _fits_in_image(
    grid_coord: GridCoord,
    patch_size: Sequence[int],
    spatial_shape: Sequence[int],
) -> bool:
    """Whether the grid patch lies entirely within the image.

    Parameters
    ----------
    grid_coord : GridCoord
        Grid coordinate, in units of patch size.
    patch_size : Sequence of int
        Patch size.
    spatial_shape : Sequence of int
        Spatial shape of the image.

    Returns
    -------
    bool
        `True` if the patch ends before the image boundary along every axis.
    """
    for grid, p_size, dim_size in zip(
        grid_coord, patch_size, spatial_shape, strict=True
    ):
        patch_end = (grid + 1) * p_size
        if patch_end > dim_size:
            return False
    return True


def _grid_coord_to_spec(
    sample_id: SampleID, grid_coord: GridCoord, patch_size: Sequence[int]
) -> PatchSpecs:
    """Convert a grid coordinate to patch specs.

    Parameters
    ----------
    sample_id : SampleID
        Tuple of (data_idx, sample_idx).
    grid_coord : GridCoord
        Grid coordinate, in units of patch size.
    patch_size : Sequence of int
        Patch size.

    Returns
    -------
    PatchSpecs
        Patch specs of the grid patch.
    """
    data_idx, sample_idx = sample_id
    return {
        "data_idx": data_idx,
        "sample_idx": sample_idx,
        "coords": tuple(
            int(grid * size) for grid, size in zip(grid_coord, patch_size, strict=True)
        ),
        "patch_size": tuple(patch_size),
    }


def create_val_split(
    stratified_patching: StratifiedPatching,
    n_val_patches: int,
    rng: np.random.Generator,
    is_background: Callable[[PatchSpecs], bool] | None = None,
    is_excluded: Callable[[PatchSpecs], bool] | None = None,
) -> tuple[StratifiedPatching, FixedPatching]:
    """
    Create patching strategies for training and validation.

    Validation patches are grid patches that lie entirely within the image and for
    which `is_excluded` is not `True`. They are drawn uniformly from the candidates
    of all samples. If `is_background` is given,
    patches classified as background are only selected when there are not enough
    other candidates. Candidates are evaluated in random order until enough
    validation patches are found.

    Note that the provided `stratified_patching` instance will be modified. The patches
    from the training patching strategy will never overlap with the patches from the
    validation patching strategy.

    Parameters
    ----------
    stratified_patching : StratifiedPatchingStrategy
        The patching strategy to select and exclude validation patches from.
    n_val_patches : int
        The number of validation patches. If there are fewer candidate patches, all
        of them are used.
    rng : numpy.random.Generator
        Random number generator to ensure reproducibility of the validation patch
        choice.
    is_background : Callable[[PatchSpecs], bool] or None, default=None
        Predicate returning `True` for patches considered background.
    is_excluded : Callable[[PatchSpecs], bool] or None, default=None
        Predicate returning `True` for patches that must never be used for
        validation, for instance patches outside of a mask.

    Returns
    -------
    training_patching_strategy : StratifiedPatchingStrategy
        The patching strategy to be used for training. Patches will be sampled in a
        stratified way, for each epoch. It excludes all the patches that should be used
        for validation.
    validation_patching_strategy : FixedPatchingStrategy
        The patching strategy to be used for validation. It will return the same patches
        every epoch.

    Raises
    ------
    ValueError
        If `n_val_patches` is not smaller than the number of training patches, or if
        no patch can be used for validation.
    """
    patch_size = tuple(stratified_patching.patch_size)

    n_train_patches = stratified_patching.n_patches
    if n_val_patches >= n_train_patches:
        raise ValueError(
            f"The number of validation patches to be extracted from the training set "
            f"is too large for given training data size (got {n_val_patches} "
            f"validation patches but only {n_train_patches} training patches available "
            f"with patch size {patch_size}). Make sure you have enough data to train "
            f"with, decrease 'n_val_patches' or the patch size."
        )

    # validation patches have to lie on the grid
    selected = _select_val_coords(
        stratified_patching.get_included_grid_coords(),
        n_val_patches,
        rng,
        stratified_patching.data_shapes,
        patch_size,
        is_background,
        is_excluded,
    )
    n_selected = sum(len(coords) for coords in selected.values())
    if n_val_patches > 0 and n_selected == 0:
        raise ValueError(
            "No patch can be used for validation. Reduce the patch size or, if a mask "
            "is provided, extend it."
        )
    if n_selected < n_val_patches:
        warnings.warn(
            f"Requested {n_val_patches} validation patches but only {n_selected} "
            f"patches can be used for validation, all of them will be used. Reduce "
            f"the patch size or, if a mask is provided, extend it to obtain more "
            f"validation patches.",
            stacklevel=2,
        )

    val_patch_specs: list[PatchSpecs] = []
    for (data_idx, sample_idx), coords in selected.items():
        # exclude the chosen validation patches from training
        stratified_patching.exclude_patches(data_idx, sample_idx, coords)
        val_patch_specs.extend(
            _grid_coord_to_spec((data_idx, sample_idx), grid_coord, patch_size)
            for grid_coord in sorted(coords)
        )

    return stratified_patching, FixedPatching(val_patch_specs)
