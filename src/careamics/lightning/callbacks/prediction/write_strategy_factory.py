"""Module containing convenience function to create `WriteStrategy`."""

from typing import Any

from careamics.config.support import SupportedData
from careamics.dataset.image_stack.zarr_access import ZarrBackend, create_zarr_access
from careamics.image_io import SupportedWriteType, WriteFunc, get_write_func

from .image_write_strategy import ImageWriteStrategy
from .mrc_image_write_strategy import MrcImageWriteStrategy
from .mrc_tile_write_strategy import MrcTileWriteStrategy
from .tile_write_strategy import TileWriteStrategy
from .write_strategy import WriteStrategy
from .zarr import ZarrImageWriteStrategy, ZarrTileWriteStrategy


def create_write_strategy(
    write_type: SupportedWriteType,
    tiled: bool,
    write_func: WriteFunc | None = None,
    write_extension: str | None = None,
    write_func_kwargs: dict[str, Any] | None = None,
    zarr_backend: ZarrBackend = "zarr",
) -> WriteStrategy:
    """
    Create a write strategy from convenient parameters.

    Parameters
    ----------
    write_type : {"tiff", "zarr", "custom"}
        The data type to save as, includes custom.
    tiled : bool
        Whether the prediction will be tiled or not.
    write_func : WriteFunc, optional
        If a known `write_type` is selected this argument is ignored. For a custom
        `write_type` a function to save the data must be passed. See notes below.
    write_extension : str, optional
        If a known `write_type` is selected this argument is ignored. For a custom
        `write_type` an extension to save the data with must be passed.
    write_func_kwargs : dict of {str: any}, optional
        Additional keyword arguments to be passed to the save function.
    zarr_backend : {"zarr", "zarrs", "tensorstore"}, default="zarr"
        Backend used to write Zarr arrays, only effective if `write_type` is set to
        `zarr`.

    Returns
    -------
    WriteStrategy
        A strategy for writing predicions.

    Notes
    -----
    The `write_func` function signature must match that of the example below
        ```
        write_func(file_path: Path, img: NDArray, *args, **kwargs) -> None: ...
        ```

    The `write_func_kwargs` will be passed to the `write_func` doing the following:
        ```
        write_func(file_path=file_path, img=img, **kwargs)
        ```
    """
    if write_func_kwargs is None:
        write_func_kwargs = {}

    write_strategy: WriteStrategy
    if not tiled:
        if write_type == "mrc":
            write_strategy = MrcImageWriteStrategy()
        elif write_type == "zarr":
            write_strategy = ZarrImageWriteStrategy()
        else:
            write_func = select_write_func(write_type=write_type, write_func=write_func)
            write_extension = select_write_extension(
                write_type=write_type, write_extension=write_extension
            )
            write_strategy = ImageWriteStrategy(
                write_func=write_func,
                write_extension=write_extension,
                write_func_kwargs=write_func_kwargs,
            )
    else:
        write_strategy = _create_tiled_write_strategy(
            write_type=write_type,
            write_func=write_func,
            write_extension=write_extension,
            write_func_kwargs=write_func_kwargs,
            zarr_backend=zarr_backend,
        )

    return write_strategy


def _create_tiled_write_strategy(
    write_type: SupportedWriteType,
    write_func: WriteFunc | None,
    write_extension: str | None,
    write_func_kwargs: dict[str, Any],
    zarr_backend: ZarrBackend = "zarr",
) -> WriteStrategy:
    """
    Create a tiled write strategy.

    Either `CacheTiles` for caching tiles until a whole image is predicted or
    `ZarrTiles` for writing tiles directly to disk.

    Parameters
    ----------
    write_type : {"tiff", "zarr", "mrc", "custom"}
        The data type to save as, includes custom.
    write_func : WriteFunc, optional
        If a known `write_type` is selected this argument is ignored. For a custom
        `write_type` a function to save the data must be passed. See notes below.
    write_extension : str, optional
        If a known `write_type` is selected this argument is ignored. For a custom
        `write_type` an extension to save the data with must be passed.
    write_func_kwargs : dict of {str: any}
        Additional keyword arguments to be passed to the save function.
    zarr_backend : {"zarr", "zarrs", "tensorstore"}, default="zarr"
        Backend used to write Zarr arrays, only effective if `write_type` is set to
        `zarr`.

    Returns
    -------
    WriteStrategy
        A strategy for writing tiled predictions.

    Raises
    ------
    NotImplementedError
        if `write_type="zarr" is chosen.
    """
    if write_type == "zarr":
        return ZarrTileWriteStrategy(access=create_zarr_access(zarr_backend))
    elif write_type == "mrc":
        return MrcTileWriteStrategy()
    else:
        write_func = select_write_func(write_type=write_type, write_func=write_func)
        write_extension = select_write_extension(
            write_type=write_type, write_extension=write_extension
        )
        return TileWriteStrategy(
            write_func=write_func,
            write_extension=write_extension,
            write_func_kwargs=write_func_kwargs,
        )


def select_write_func(
    write_type: SupportedWriteType, write_func: WriteFunc | None = None
) -> WriteFunc:
    """
    Return a function to write images.

    If `write_type` is "custom" then `write_func`, otherwise the known write function
    is selected.

    Parameters
    ----------
    write_type : {"tiff", "custom"}
        The data type to save as, includes custom.
    write_func : WriteFunc, optional
        If a known `write_type` is selected this argument is ignored. For a custom
        `write_type` a function to save the data must be passed. See notes below.

    Returns
    -------
    WriteFunc
        A function for writing images.

    Raises
    ------
    ValueError
        If `write_type="custom"` but `write_func` has not been given.

    Notes
    -----
    The `write_func` function signature must match that of the example below
        ```
        write_func(file_path: Path, img: NDArray, *args, **kwargs) -> None: ...
        ```
    """
    if write_type == SupportedData.CUSTOM:
        if write_func is None:
            raise ValueError(
                "A save function must be provided for custom data types."
                # TODO: link to how save functions should be implemented
            )
        else:
            write_func = write_func
    else:
        write_func = get_write_func(write_type)
    return write_func


def select_write_extension(
    write_type: SupportedWriteType, write_extension: str | None = None
) -> str:
    """
    Return an extension to add to file paths.

    If `write_type` is "custom" then `write_extension`, otherwise the known
    write extension is selected.

    Parameters
    ----------
    write_type : {"tiff", "custom"}
        The data type to save as, includes custom.
    write_extension : str, optional
        If a known `write_type` is selected this argument is ignored. For a custom
        `write_type` an extension to save the data with must be passed.

    Returns
    -------
    str
        The extension to be added to file paths.

    Raises
    ------
    ValueError
        If `self.save_type="custom"` but `save_extension` has not been given.
    """
    write_type_: SupportedData = SupportedData(write_type)  # new variable for mypy
    if write_type_ == SupportedData.CUSTOM:
        if write_extension is None:
            raise ValueError("A save extension must be provided for custom data types.")
        else:
            write_extension = write_extension
    else:
        # kind of a weird pattern -> reason to move get_extension from SupportedData
        write_extension = write_type_.get_extension(write_type_)
    return write_extension
