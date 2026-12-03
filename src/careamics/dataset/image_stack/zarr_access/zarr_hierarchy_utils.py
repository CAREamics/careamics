"""Utilities for inspecting Zarr hierarchies."""

from typing import Literal

import zarr

from .zarr_access import ZarrArrayNode, ZarrGroupNode, ZarrNode
from .zarr_access_utils import file_uri_to_path


def open_zarr_node(
    node: ZarrNode, mode: Literal["r", "a", "w"] = "r"
) -> zarr.Array | zarr.Group:
    """Open a Zarr node.

    Parameters
    ----------
    node : ZarrNode
        Node to open.
    mode : {"r", "a", "w"}, default="r"
        Open mode.

    Returns
    -------
    zarr.Array or zarr.Group
        Opened node.

    Raises
    ------
    TypeError
        If an internal path is specified but the node is an array.
    """
    store_path = file_uri_to_path(node.store_uri)
    opened = zarr.open(store_path, mode=mode)

    if node.path == "":
        return opened
    if not isinstance(opened, zarr.Group):
        # zarr root can contain an array (#883)
        raise TypeError(
            f"Zarr store at '{store_path}' is an array, cannot access child path "
            f"'{node.path}'."
        )
    return opened[node.path]


def open_zarr_group(
    node: ZarrGroupNode, mode: Literal["r", "a", "w"] = "r"
) -> zarr.Group:
    """Open a Zarr group.

    Parameters
    ----------
    node : ZarrGroupNode
        Group node to open.
    mode : {"r", "a", "w"}, default="r"
        Open mode.

    Returns
    -------
    zarr.Group
        Opened group.

    Raises
    ------
    TypeError
        If the node does not point to a group.
    """
    opened = open_zarr_node(node, mode=mode)
    if not isinstance(opened, zarr.Group):
        raise TypeError(f"Node '{node.source}' is not a zarr.Group.")
    return opened


def resolve_node_type(node: ZarrNode) -> ZarrArrayNode | ZarrGroupNode:
    """Inspect the store and return the node as an array or group node.

    Parameters
    ----------
    node : ZarrNode
        Node to inspect.

    Returns
    -------
    ZarrArrayNode or ZarrGroupNode
        Node typed according to what it points to in the store.
    """
    opened = open_zarr_node(node, mode="r")
    if isinstance(opened, zarr.Array):
        return ZarrArrayNode(store_uri=node.store_uri, path=node.path)
    if isinstance(opened, zarr.Group):
        return ZarrGroupNode(store_uri=node.store_uri, path=node.path)
    raise ValueError(f"Unsupported Zarr node type for '{node.source}': {type(opened)}.")


def list_array_paths(node: ZarrGroupNode) -> list[str]:
    """List first-level arrays beneath a group node.

    Parameters
    ----------
    node : ZarrGroupNode
        Group node to inspect.

    Returns
    -------
    list[str]
        Relative array paths.
    """
    opened = open_zarr_group(node, mode="r")
    return list(opened.array_keys())
