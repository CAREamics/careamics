"""OME-Zarr writing helpers shared across Zarr backends."""

from __future__ import annotations

from typing import Any

import zarr
from yaozarrs import v05

from careamics.dataset.image_stack.zarr_access.ome_utils import (
    default_ome_axes_metadata,
)
from careamics.dataset.image_stack.zarr_access.zarr_access import (
    ZarrArrayNode,
    ZarrNode,
)
from careamics.dataset.image_stack.zarr_access.zarr_access_utils import file_uri_to_path


def resolve_ome_output_node(
    source_node: ZarrNode,
    output_store_uri: str,
    source_ome: dict[str, Any] | None,
) -> ZarrArrayNode:
    """Resolve the output array node for a Zarr source.

    Parameters
    ----------
    source_node : ZarrNode
        Source Zarr node.
    output_store_uri : str
        Output store URI.
    source_ome : dict[str, Any] or None
        Source OME metadata.

    Returns
    -------
    ZarrArrayNode
        Output array node.
    """
    if source_ome is not None:
        image_group_path = source_ome.get("image_group_path", "")
        array_name = source_ome.get("level", "0")
        path = (
            array_name if image_group_path == "" else f"{image_group_path}/{array_name}"
        )
    elif source_node.path == "":
        path = "0"
    else:
        path = f"{source_node.path}/0"

    return ZarrArrayNode(store_uri=output_store_uri, path=path)


def get_ome_dimension_names(
    axes: str,
    source_ome: dict[str, Any] | None,
) -> list[str]:
    """Return output dimension names.

    Parameters
    ----------
    axes : str
        Output axes.
    source_ome : dict[str, Any] or None
        Source OME metadata.

    Returns
    -------
    list[str]
        Output dimension names.
    """
    if source_ome is not None:
        axis_metadata = source_ome.get("axes")
        if isinstance(axis_metadata, list) and len(axis_metadata) == len(axes):
            dimension_names = [axis.get("name") for axis in axis_metadata]
            if all(isinstance(name, str) for name in dimension_names):
                return dimension_names

    return [axis_name.lower() for axis_name in axes]


def _ensure_group(root: zarr.Group, group_path: str) -> zarr.Group:
    """Ensure a nested group exists.

    Parameters
    ----------
    root : zarr.Group
        Root group.
    group_path : str
        Nested group path.

    Returns
    -------
    zarr.Group
        Existing or newly created group.
    """
    if group_path == "":
        return root

    group = root
    for part in group_path.split("/"):
        if part not in group:
            group = group.create_group(part)
        else:
            child = group[part]
            if not isinstance(child, zarr.Group):
                raise RuntimeError(f"Zarr node '{group_path}' is not a group.")
            group = child

    return group


def _build_image_metadata(
    axes: str,
    source_ome: dict[str, Any] | None,
    array_name: str,
) -> dict[str, Any]:
    """Build OME image metadata for one output image group.

    Parameters
    ----------
    axes : str
        CAREamics target axes.
    source_ome : dict[str, Any] or None
        Source OME metadata, if any.
    array_name : str
        Output array name.

    Returns
    -------
    dict[str, Any]
        Group attributes for the image group.
    """
    default_axes = default_ome_axes_metadata(axes)
    if source_ome is not None:
        source_axes = source_ome.get("axes")
        if isinstance(source_axes, list):
            if len(source_axes) == len(axes):
                selected_axes = source_axes
            elif len(source_axes) == len(axes) + 1 and axes.startswith("T"):
                selected_axes = source_axes[1:]
            else:
                raise ValueError(
                    "OME axis metadata length does not match prediction axes: "
                    f"got {len(source_axes)} metadata axes for '{axes}'."
                )
        else:
            selected_axes = default_axes

        # adjust transforms if we are not writing all axes (e.g. S and T present)
        transforms = source_ome.get("coordinate_transformations")
        if isinstance(transforms, list) and isinstance(source_axes, list):
            if len(source_axes) != len(axes):
                transforms = [
                    {
                        **transform,
                        **{
                            key: value[1:]
                            for key in ("scale", "translation")
                            if isinstance(value := transform.get(key), list)
                            and len(value) == len(source_axes)
                        },
                    }
                    for transform in transforms
                ]
    else:
        # source is not OME-NGFF, use defaults
        selected_axes = default_axes
        transforms = [{"type": "scale", "scale": [1.0] * len(selected_axes)}]

    image = v05.Image(
        multiscales=[
            v05.Multiscale(
                axes=selected_axes,
                datasets=[
                    v05.Dataset(
                        path=array_name,
                        coordinateTransformations=transforms,
                    )
                ],
            )
        ]
    )

    group_json = v05.OMEZarrGroupJSON(attributes=v05.OMEAttributes(ome=image))
    return group_json.model_dump(by_alias=True, exclude_none=True)["attributes"]


def _build_collection_metadata(
    image_group_paths: list[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build OME collection metadata for a root store and its `OME` group.

    Parameters
    ----------
    image_group_paths : list[str]
        Image-group paths in the collection.

    Returns
    -------
    dict[str, Any]
        Root-group attributes.
    dict[str, Any]
        `OME` group attributes.
    """
    root_json = v05.OMEZarrGroupJSON(
        attributes=v05.OMEAttributes(ome=v05.Bf2Raw(**{"bioformats2raw.layout": 3}))
    )
    series_json = v05.OMEZarrGroupJSON(
        attributes=v05.OMEAttributes(ome=v05.Series(series=image_group_paths))
    )
    return (
        root_json.model_dump(by_alias=True, exclude_none=True)["attributes"],
        series_json.model_dump(by_alias=True, exclude_none=True)["attributes"],
    )


def ensure_ome_store_structure(
    array_node: ZarrArrayNode,
    axes: str,
    source_ome: dict[str, Any] | None,
    image_group_paths: list[str],
) -> None:
    """Ensure that an output store contains valid OME metadata.

    Parameters
    ----------
    array_node : ZarrArrayNode
        Output array node. Its parent path is the OME image-group path and its
        basename is the multiscale array name.
    axes : str
        CAREamics target axes.
    source_ome : dict[str, Any] or None
        Source OME metadata, if any.
    image_group_paths : list[str]
        All image-group paths currently registered for the store.

    Returns
    -------
    None
        Metadata is written in place.
    """
    image_group_path = array_node.parent_path
    array_name = array_node.basename
    store_path = file_uri_to_path(array_node.store_uri)
    root = zarr.open_group(store_path, mode="a")

    # Image specification
    if image_group_path == "":
        root.attrs.update(
            _build_image_metadata(
                axes=axes,
                source_ome=source_ome,
                array_name=array_name,
            )
        )
        return

    # bioformats2raw.layout specification
    root_attrs, ome_group_attrs = _build_collection_metadata(sorted(image_group_paths))
    root.attrs.update(root_attrs)

    ome_group = _ensure_group(root, "OME")
    ome_group.attrs.update(ome_group_attrs)

    image_group = _ensure_group(root, image_group_path)
    image_group.attrs.update(
        _build_image_metadata(
            axes=axes,
            source_ome=source_ome,
            array_name=array_name,
        )
    )
