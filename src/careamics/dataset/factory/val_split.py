"""A module for selecting data to be set aside for validation."""

import warnings
from collections.abc import Callable, Mapping, Sequence

import numpy as np

from careamics.dataset.patching import (
    FixedPatching,
    PatchSpecs,
    StratifiedPatching,
)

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

    When `n_val_patches` is given, that many patches are drawn from the slab,
    distributed across samples in proportion to their number of candidate patches.
    If `is_background` is also given, foreground patches are drawn first and
    background patches are only used to complete the requested number. Slab patches
    that are not selected for validation remain excluded from training.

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
    candidates: dict[SampleID, list[GridCoord]] = {}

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
            train_excluded_coords: list[GridCoord] = []
            candidates[sample_id] = []

            for grid_coord in all_grid_coords[sample_id]:
                if grid_coord[axis_idx] >= grid_cutoff:
                    continue

                train_excluded_coords.append(grid_coord)
                # patches overlapping the image boundary cannot be validation patches
                fits = all(
                    (grid + 1) * size <= length
                    for grid, size, length in zip(
                        grid_coord, patch_size, spatial_shape, strict=True
                    )
                )
                if fits and (
                    is_excluded is None
                    or not is_excluded(
                        _grid_coord_to_spec(sample_id, grid_coord, patch_size)
                    )
                ):
                    candidates[sample_id].append(grid_coord)

            stratified_patching.exclude_patches(
                data_idx, sample_idx, train_excluded_coords
            )

    if stratified_patching.n_patches == 0:
        raise ValueError(
            "The tilt-axis split leaves no training patches. Reduce the validation "
            "fraction or patch size."
        )

    if n_val_patches is None:
        selected = candidates
    else:
        selected = _select_tilt_axis_val_coords(
            candidates,
            n_val_patches,
            rng if rng is not None else np.random.default_rng(),
            patch_size,
            is_background,
        )

    validation_specs: list[PatchSpecs] = [
        _grid_coord_to_spec(sample_id, grid_coord, patch_size)
        for sample_id, coords in selected.items()
        for grid_coord in sorted(coords)
    ]
    if not validation_specs:
        raise ValueError(
            "The tilt-axis split leaves no validation patches. Increase the validation "
            "fraction, reduce the patch size or, if a mask is provided, make sure it "
            "covers part of the validation region."
        )

    return stratified_patching, FixedPatching(validation_specs)


def _select_tilt_axis_val_coords(
    candidates: dict[SampleID, list[GridCoord]],
    n_val_patches: int,
    rng: np.random.Generator,
    patch_size: tuple[int, ...],
    is_background: Callable[[PatchSpecs], bool] | None,
) -> dict[SampleID, list[GridCoord]]:
    """Select validation grid coordinates among the slab candidates.

    Foreground candidates are drawn first, background candidates complete the
    selection if there are not enough foreground candidates.

    Parameters
    ----------
    candidates : dict of {SampleID: list of GridCoord}
        Candidate grid coordinates for each sample.
    n_val_patches : int
        Number of validation patches to select.
    rng : numpy.random.Generator
        Random number generator.
    patch_size : tuple of int
        Patch size.
    is_background : Callable[[PatchSpecs], bool] or None
        Predicate returning `True` for background patches.

    Returns
    -------
    dict of {SampleID: list of GridCoord}
        Selected grid coordinates for each sample.
    """
    n_candidates = sum(len(coords) for coords in candidates.values())
    if n_val_patches > n_candidates:
        warnings.warn(
            f"Requested {n_val_patches} validation patches but the validation region "
            f"only contains {n_candidates} patches, all of them will be used. Increase "
            f"`validation_fraction` or reduce the patch size to obtain more validation "
            f"patches.",
            stacklevel=2,
        )

    if is_background is None:
        return _sample_up_to(candidates, n_val_patches, rng)

    foreground: dict[SampleID, list[GridCoord]] = {}
    background: dict[SampleID, list[GridCoord]] = {}
    for sample_id, coords in candidates.items():
        foreground[sample_id] = []
        background[sample_id] = []
        for grid_coord in coords:
            spec = _grid_coord_to_spec(sample_id, grid_coord, patch_size)
            if is_background(spec):
                background[sample_id].append(grid_coord)
            else:
                foreground[sample_id].append(grid_coord)

    selected = _sample_up_to(foreground, n_val_patches, rng)
    n_remaining = n_val_patches - sum(len(coords) for coords in selected.values())
    if n_remaining > 0:
        selected_background = _sample_up_to(background, n_remaining, rng)
        for sample_id, coords in selected_background.items():
            selected[sample_id].extend(coords)
    return selected


def _sample_up_to(
    grid_coords: dict[SampleID, list[GridCoord]],
    n_patches: int,
    rng: np.random.Generator,
) -> dict[SampleID, list[GridCoord]]:
    """Sample up to `n_patches` grid coordinates, or return all if there are fewer.

    Parameters
    ----------
    grid_coords : dict of {SampleID: list of GridCoord}
        Grid coordinates for each sample.
    n_patches : int
        Number of grid coordinates to sample.
    rng : numpy.random.Generator
        Random number generator.

    Returns
    -------
    dict of {SampleID: list of GridCoord}
        Sampled grid coordinates for each sample.
    """
    n_available = [len(coords) for coords in grid_coords.values()]
    if n_patches >= sum(n_available):
        return {sample_id: list(coords) for sample_id, coords in grid_coords.items()}
    return _sample_grid_coords(grid_coords, n_available, n_patches, rng)


def _sample_grid_coords(
    grid_coords: Mapping[SampleID, Sequence[GridCoord]],
    weights: Sequence[int],
    n_patches: int,
    rng: np.random.Generator,
) -> dict[SampleID, list[GridCoord]]:
    """Sample grid coordinates without replacement across samples.

    Each draw selects a sample with probability proportional to its remaining
    weight, the weight of the selected sample is then decreased by one. Grid
    coordinates are then drawn uniformly within each sample.

    Parameters
    ----------
    grid_coords : Mapping of {SampleID: Sequence of GridCoord}
        Grid coordinates for each sample.
    weights : Sequence of int
        Weight of each sample, in the order of `grid_coords`. A sample must not be
        selected more often than it has grid coordinates.
    n_patches : int
        Number of grid coordinates to sample.
    rng : numpy.random.Generator
        Random number generator.

    Returns
    -------
    dict of {SampleID: list of GridCoord}
        Sampled grid coordinates for each sample.
    """
    remaining = np.array(weights)
    n_selected = np.zeros_like(remaining)
    for _ in range(n_patches):
        probs = remaining / remaining.sum()
        sampled_idx = rng.choice(np.arange(len(remaining)), p=probs)
        n_selected[sampled_idx] += 1
        remaining[sampled_idx] -= 1

    selected: dict[SampleID, list[GridCoord]] = {}
    for (sample_id, coords), n in zip(grid_coords.items(), n_selected, strict=True):
        coord_indices = rng.choice(len(coords), n, replace=False)
        selected[sample_id] = [coords[coord_idx] for coord_idx in coord_indices]
    return selected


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
    is_excluded: Callable[[PatchSpecs], bool] | None = None,
) -> tuple[StratifiedPatching, FixedPatching]:
    """
    Create patching strategies for training and validation.

    Note that the provided `stratified_patching` instance will be modified. The patches
    from the training patching strategy will never overlap with the patches from the
    validation patching strategy.

    Parameters
    ----------
    stratified_patching : StratifiedPatchingStrategy
        The patching strategy to select and exclude validation patches from.
    n_val_patches : int
        The number of validation patches.
    rng : numpy.random.Generator
        Random number generator to ensure reproducibility of the validation patch
        choice.
    is_excluded : Callable[[PatchSpecs], bool] or None, default=None
        Predicate returning `True` for patches that must never be used for
        validation, for instance patches outside of a mask. When provided, validation
        patches are distributed across samples in proportion to their number of
        non-excluded patches.

    Returns
    -------
    training_patching_strategy : StratifiedPatchingStrategy
        The patching strategy to be used for training. Patches will be sampled in a
        stratified way, for each epoch. It excludes all the patches that should be used
        for validation.
    validation_patching_strategy : FixedPatchingStrategy
        The patching strategy to be used for validation. It will return the same patches
        every epoch.
    """
    patch_size = stratified_patching.patch_size

    # validation patches have to lie on this grid
    grid_coords = stratified_patching.get_included_grid_coords()
    sample_ids = list(grid_coords.keys())
    val_patch_specs: list[PatchSpecs] = []

    # select validation patches
    n_patches_per_image = np.array(
        [
            stratified_patching.image_patching[data_idx][sample_idx].n_patches
            for data_idx, sample_idx in sample_ids
        ]
    )
    n_train_patches = int(n_patches_per_image.sum())
    if n_val_patches >= n_train_patches:
        raise ValueError(
            f"The number of validation patches to be extracted from the training set "
            f"is too large for given training data size (got {n_val_patches} "
            f"validation patches but only {n_train_patches} "
            f"training patches available with patch size "
            f"{patch_size}). Make sure you have enough data to train with, decrease "
            f"'n_val_patches' or the patch size."
        )

    if is_excluded is None:
        selected = _sample_grid_coords(
            grid_coords, n_patches_per_image.tolist(), n_val_patches, rng
        )
    else:
        candidates = {
            sample_id: [
                grid_coord
                for grid_coord in coords
                if not is_excluded(
                    _grid_coord_to_spec(sample_id, grid_coord, patch_size)
                )
            ]
            for sample_id, coords in grid_coords.items()
        }
        n_candidates = [len(coords) for coords in candidates.values()]
        if n_val_patches > sum(n_candidates):
            raise ValueError(
                f"The number of validation patches is larger than the number of "
                f"patches within the mask (got {n_val_patches} validation patches "
                f"but only {sum(n_candidates)} patches of size {patch_size} are "
                f"within the mask). Decrease 'n_val_patches' or the patch size, or "
                f"extend the mask."
            )
        selected = _sample_grid_coords(candidates, n_candidates, n_val_patches, rng)
    for (data_idx, sample_idx), coords in selected.items():
        # exclude the chosen validation patches from training
        stratified_patching.exclude_patches(data_idx, sample_idx, coords)
        val_patch_specs.extend(
            _grid_coord_to_spec((data_idx, sample_idx), grid_coord, patch_size)
            for grid_coord in coords
        )

    val_patching_strategy = FixedPatching(val_patch_specs)
    return stratified_patching, val_patching_strategy
