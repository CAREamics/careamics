"""Functions for applying filtering to a stratified patching strategy."""

from collections.abc import Callable

from tqdm import tqdm

from careamics.config.data.patch_filter.mask_filter_config import MaskPatchFilterConfig
from careamics.config.data.patch_filter.patch_filter_config import PatchFilterConfig
from careamics.utils import get_logger

from ..image_stack import ImageStack
from ..patch_extractor import PatchExtractor
from ..patch_filter import MaskPatchFilter, PatchFilter, create_patch_filter
from ..patching import PatchSpecs, StratifiedPatching

logger = get_logger("Patch filtering")


def filter_background(
    config: PatchFilterConfig,
    patching_strategy: StratifiedPatching,
    input_extractor: PatchExtractor[ImageStack],
) -> None:
    """
    Apply filtering to the `patching_strategy` with a `patch_filter`.

    Parameters
    ----------
    config : PatchFilterConfig
        Configuration for filtering patches.
    patching_strategy : StratifiedPatchingStrategy
        A stratified patching strategy to filter.
    input_extractor : PatchExtractor
        A patch extractor holding the data to filtering.
    """
    patch_filter = create_patch_filter(config)
    patch_size = patching_strategy.patch_size
    region_size = tuple(ps * 2 for ps in patch_size)
    all_grid_coords = patching_strategy.get_all_grid_coords().items()
    n_patches = patching_strategy.n_patches
    n_filtered = 0
    for (data_idx, sample_idx), grid_coords in tqdm(
        all_grid_coords,
        desc=f"Filtering background patches with filtering function {config.name}",
    ):
        probs: dict[tuple[int, ...], float] = {}
        for coords in grid_coords:
            region_coords = tuple(
                ps * c for ps, c in zip(patch_size, coords, strict=True)
            )
            patch = input_extractor.extract_channel_patch(
                data_idx,
                sample_idx=sample_idx,
                channels=[config.ref_channel],
                coords=region_coords,
                patch_size=region_size,
            )
            if patch_filter.filter_out(patch):
                probs[coords] = config.filtered_patch_prob
                n_filtered += 1
        patching_strategy.set_region_probs(data_idx, sample_idx, probs)
    reduced_patches = patching_strategy.n_patches
    logger.info(
        f"Found {n_filtered} background regions. Number of patches has been reduced to "
        f"{reduced_patches} from {n_patches}."
    )


def create_background_predicate(
    config: PatchFilterConfig,
    input_extractor: PatchExtractor[ImageStack],
) -> Callable[[PatchSpecs], bool]:
    """
    Create a predicate classifying patches as background with a `patch_filter`.

    Parameters
    ----------
    config : PatchFilterConfig
        Configuration for filtering patches.
    input_extractor : PatchExtractor
        A patch extractor holding the data to evaluate.

    Returns
    -------
    Callable[[PatchSpecs], bool]
        Function returning `True` if the patch described by the patch specs is
        background.
    """
    return _create_filter_predicate(
        create_patch_filter(config), config.ref_channel, input_extractor
    )


def create_mask_predicate(
    config: MaskPatchFilterConfig,
    mask_extractor: PatchExtractor[ImageStack],
) -> Callable[[PatchSpecs], bool]:
    """
    Create a predicate classifying patches as outside of a mask.

    A patch is outside of the mask if its fraction of masked pixels is below
    `config.coverage`.

    Parameters
    ----------
    config : MaskPatchFilterConfig
        Configuration for filtering with a mask.
    mask_extractor : PatchExtractor[ImageStack]
        A patch extractor holding the mask data.

    Returns
    -------
    Callable[[PatchSpecs], bool]
        Function returning `True` if the patch described by the patch specs is
        outside of the mask.
    """
    return _create_filter_predicate(
        MaskPatchFilter(coverage=config.coverage), config.ref_channel, mask_extractor
    )


def _create_filter_predicate(
    patch_filter: PatchFilter,
    ref_channel: int,
    extractor: PatchExtractor[ImageStack],
) -> Callable[[PatchSpecs], bool]:
    """
    Create a predicate applying `patch_filter` to the patch described by patch specs.

    Parameters
    ----------
    patch_filter : PatchFilter
        Filter deciding whether a patch is filtered out.
    ref_channel : int
        Channel on which the filter is evaluated.
    extractor : PatchExtractor[ImageStack]
        A patch extractor holding the data to evaluate.

    Returns
    -------
    Callable[[PatchSpecs], bool]
        Function returning `True` if the patch is filtered out.
    """

    def is_filtered_out(patch_spec: PatchSpecs) -> bool:
        """
        Whether the patch described by `patch_spec` is filtered out.

        Parameters
        ----------
        patch_spec : PatchSpecs
            Location and size of the patch.

        Returns
        -------
        bool
            `True` if the patch is filtered out.
        """
        patch = extractor.extract_channel_patch(
            data_idx=patch_spec["data_idx"],
            sample_idx=patch_spec["sample_idx"],
            channels=[ref_channel],
            coords=patch_spec["coords"],
            patch_size=patch_spec["patch_size"],
        )
        return patch_filter.filter_out(patch)

    return is_filtered_out


def filter_background_with_mask(
    config: MaskPatchFilterConfig,
    patching_strategy: StratifiedPatching,
    mask_extractor: PatchExtractor[ImageStack],
) -> None:
    """
    Apply filtering to the `patching_strategy` with a mask filter.

    Parameters
    ----------
    config : MaskFilterConfig
        Configuration for filtering with a mask.
    patching_strategy : StratifiedPatchingStrategy
        A stratified patching strategy to filter.
    mask_extractor : PatchExtractor[ImageStack]
        A patch extractor holding the mask data.
    """
    mask_filter = MaskPatchFilter(coverage=config.coverage)
    patch_size = patching_strategy.patch_size
    region_size = tuple(ps * 2 for ps in patch_size)
    all_grid_coords = patching_strategy.get_all_grid_coords().items()
    n_patches = patching_strategy.n_patches
    n_filtered = 0
    for (data_idx, sample_idx), grid_coords in tqdm(
        all_grid_coords, desc="Filtering background patches with provided mask"
    ):
        probs: dict[tuple[int, ...], float] = {}
        for coords in grid_coords:
            region_coords = tuple(
                ps * c for ps, c in zip(patch_size, coords, strict=True)
            )
            mask_patch = mask_extractor.extract_channel_patch(
                data_idx=data_idx,
                sample_idx=sample_idx,
                channels=[config.ref_channel],
                coords=region_coords,
                patch_size=region_size,
            )
            if mask_filter.filter_out(mask_patch):
                probs[coords] = config.filtered_patch_prob
                n_filtered += 1
        patching_strategy.set_region_probs(data_idx, sample_idx, probs)
    reduced_patches = patching_strategy.n_patches
    logger.info(
        f"Found {n_filtered} background regions. Number of patches has been reduced to "
        f"{reduced_patches} from {n_patches}."
    )
