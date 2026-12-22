"""Utilities for managing memory usage when working with patch extractors."""

from collections.abc import Sequence

from careamics.dataset.image_stack import GenericImageStack
from careamics.dataset.patch_extractor import PatchExtractor
from careamics.utils.ram import get_available_ram


def fit_into_memory(
    patch_extractors: Sequence[PatchExtractor[GenericImageStack]],
    memory_threshold: float = 0.75,
) -> bool:
    """Attempt to load all image stacks of the given patch extractors into memory.

    Parameters
    ----------
    patch_extractors : Sequence[PatchExtractor[GenericImageStack]]
        List of patch extractors whose image stacks should be loaded into memory.
    memory_threshold : float, default=0.75
        Fraction of available RAM that can be used for loading image stacks.

    Returns
    -------
    bool
        `True` if all image stacks were successfully loaded into memory,
        otherwise `False`.
    """
    needed_memory = sum(
        [
            stack.size_in_mb
            for extractor in patch_extractors
            for stack in extractor.image_stacks
        ]
    )
    available_memory = get_available_ram()
    print(f"needed memory: {needed_memory} MB, available memory: {available_memory} MB")
    if needed_memory < memory_threshold * available_memory:
        print("Trying to load all the data into memory...")
        try:
            for extractor in patch_extractors:
                for stack in extractor.image_stacks:
                    stack.load()
                extractor.close_stack_on_consume = False
            return True
        except MemoryError:
            print("Failed to load all data into memory.")

    return False
