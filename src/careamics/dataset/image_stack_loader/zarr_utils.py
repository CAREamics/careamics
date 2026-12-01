"""Zarr path and URI utilities for image stack loaders."""

from pathlib import Path
from urllib.parse import urlparse

import zarr

from careamics.utils import get_logger

logger = get_logger("ZarrUtils")

INPUT = str | Path

ZARR_METADATA_FILES = ("zarr.json", ".zgroup", ".zarray")


def is_valid_uri(path: str | Path) -> bool:
    """
    Check if a path is a valid URI.

    Parameters
    ----------
    path : str | Path
        The path to check.

    Returns
    -------
    bool
        True if the path is valid URI, False otherwise.
    """
    parsed = urlparse(str(path))

    valid_schemes = {"file", "s3", "gs", "az", "https", "http", "zip"}

    if parsed.scheme and parsed.scheme.lower() in valid_schemes:
        return True

    return False


def is_zarr_store(path: str | Path) -> bool:
    """
    Check if a local path is a zarr group or array, based on its zarr metadata.

    A path is a zarr group or array if it is a directory containing `zarr.json` (zarr
    v3), `.zgroup` or `.zarray` (zarr v2). The name of the directory is not considered.
    URIs are not supported and return False.

    Parameters
    ----------
    path : str | Path
        The path to check.

    Returns
    -------
    bool
        True if the path contains zarr metadata, False otherwise.
    """
    if is_valid_uri(path):
        return False

    return _has_zarr_metadata(Path(path))


def collect_arrays(zarr_group: zarr.Group) -> list[str]:
    """
    Collect all arrays in a Zarr group into a list.

    Only run on the first level of the group.

    Parameters
    ----------
    zarr_group : zarr.Group
        The Zarr group to collect arrays from.

    Returns
    -------
    listof str
        A list of Zarr arrays contained in the group as relative path to the group.
    """
    arrays: list[str] = []

    for name in zarr_group.array_keys():
        if isinstance(zarr_group[name], zarr.Array):
            arrays.append(name)

    if arrays == []:
        logger.warning(f"No arrays found in zarr group at '{zarr_group.path}'.")

    return arrays


def decipher_zarr_uri(source: str) -> tuple[str, str, str]:
    """Extract the zarr store path, group path and array path from a zarr source.

    The input string is expected to be in the format:
    `file://path/to/zarr_store/group/path/array_name`.

    The root of the zarr store is the topmost directory, going up from the source,
    that contains zarr metadata (`zarr.json`, `.zgroup` or `.zarray`). If the source
    does not exist on disk, the root of the zarr store is the first entry of the path
    ending with ".zarr".

    Parameters
    ----------
    source : str
        The zarr source string.

    Returns
    -------
    str
        The path to the zarr store.
    str
        The parent group within the zarr store, if it is not the root, else "".
    str
        The group or array name the source is pointing to, or "" if the source is the
        root of the zarr store.

    Raises
    ------
    ValueError
        If the source string does not start with "file://".
    ValueError
        If the source is neither within a zarr store nor contains a ".zarr" entry.
    """
    key = "file://"

    if source[: len(key)] != key:
        raise ValueError(f"Remote file not supported: {source}")

    _source = source[len(key) :]

    if _has_zarr_metadata(Path(_source)):
        return _split_on_store_root(Path(_source))

    if ".zarr" not in source:
        raise ValueError(
            "No zarr metadata found and no .zarr file extension found in source: "
            f"{source}"
        )

    groups = _source.split("/")

    # find .zarr entry
    zarr_index = next((i for i, p in enumerate(groups) if p.endswith(".zarr")))

    path_to_zarr = groups[: zarr_index + 1]
    parent_path = groups[zarr_index + 1 : -1]
    content_path = groups[-1]

    return "/".join(path_to_zarr), "/".join(parent_path), content_path


# TODO use yaozarrs models to validate OME-Zarr structure
def is_ome_zarr(zarr_group: zarr.Group) -> bool:
    """Check if a Zarr group is an OME-Zarr.

    Parameters
    ----------
    zarr_group : zarr.Group
        The Zarr group to check.

    Returns
    -------
    bool
        True if the Zarr group is an OME-Zarr, False otherwise.
    """
    return False


def _has_zarr_metadata(path: Path) -> bool:
    """Check if a directory contains zarr metadata.

    Parameters
    ----------
    path : pathlib.Path
        The directory to check.

    Returns
    -------
    bool
        True if the directory contains `zarr.json`, `.zgroup` or `.zarray`.
    """
    return any((path / name).is_file() for name in ZARR_METADATA_FILES)


def _split_on_store_root(path: Path) -> tuple[str, str, str]:
    """Split the path to a zarr group or array into store, parent group and name.

    Parameters
    ----------
    path : pathlib.Path
        Path to a zarr group or array, which must contain zarr metadata.

    Returns
    -------
    str
        The path to the zarr store, i.e. the topmost ancestor with zarr metadata.
    str
        The parent group within the zarr store, if it is not the root, else "".
    str
        The name of the group or array, or "" if `path` is the root of the store.
    """
    root = path
    while root.parent != root and _has_zarr_metadata(root.parent):
        root = root.parent

    if root == path:
        return str(root), "", ""

    relative = path.relative_to(root)
    parent = relative.parent.as_posix()

    return str(root), "" if parent == "." else parent, relative.name
