"""`zarr` implementation of Zarr access."""

from __future__ import annotations

from collections.abc import Generator, Sequence
from contextlib import contextmanager
from typing import Any, Literal

import zarr
from numpy import asarray
from numpy.typing import DTypeLike, NDArray

from .zarr_access import ZarrArrayNode, ZarrArraySpec
from .zarr_access_utils import file_uri_to_path
from .zarr_hierarchy_utils import open_zarr_node

# --- Zarrs reading utilities


def _normalize_zarrs_patch_index(
    patch_index: Any,
) -> Any:
    """Replace integer indices with slices.

    `patch_index` is generated from `utils.reshape_array.get_patch_slices`.

    Parameters
    ----------
    patch_index : Any
        Index selecting the patch.

    Returns
    -------
    Any
        Normalized index.

    """
    normalized_index = []
    for index in patch_index:
        if isinstance(index, int):
            normalized_index.append(slice(index, index + 1))
        else:
            normalized_index.append(index)
    return tuple(normalized_index)


def _read_zarrs_patch(array: zarr.Array, patch_index: Any) -> NDArray[Any]:
    """Read a patch using zarrs-compatible indexing.

    Parameters
    ----------
    array : zarr.Array
        Array from which to read the patch.
    patch_index : Any
        Indexing object selecting the patch to read.

    Returns
    -------
    NDArray[Any]
        Selected patch data.
    """
    integer_idx = tuple(
        index
        for index, patch_idx in enumerate(patch_index)
        if isinstance(patch_idx, int)
    )
    normalized_index = _normalize_zarrs_patch_index(patch_index)
    patch = asarray(array[normalized_index])

    # remove superfluous singleton dimension
    return patch.squeeze(axis=integer_idx) if integer_idx else patch


# --- Zarr/zarrs access


class DefaultZarrAccess:
    """`zarr`-backed Zarr access.

    Parameters
    ----------
    use_zarrs : bool, default=False
        Whether to use the strict zarrs codec pipeline.
    """

    def __init__(self, use_zarrs: bool = False) -> None:
        """Initialize Zarr access.

        Parameters
        ----------
        use_zarrs : bool, default=False
            Whether to use the strict zarrs codec pipeline.
        """
        self._use_zarrs = use_zarrs

    def get_array_shape(self, node: ZarrArrayNode) -> tuple[int, ...]:
        """Return an array shape.

        Parameters
        ----------
        node : ZarrArrayNode
            Array node to inspect.

        Returns
        -------
        tuple[int, ...]
            Array shape.
        """
        with self._zarr_config():
            return tuple(self._require_array(node).shape)

    def get_array_dtype(self, node: ZarrArrayNode) -> DTypeLike:
        """Return an array dtype.

        Parameters
        ----------
        node : ZarrArrayNode
            Array node to inspect.

        Returns
        -------
        DTypeLike
            Array dtype.
        """
        with self._zarr_config():
            return self._require_array(node).dtype

    def get_array_chunks(self, node: ZarrArrayNode) -> Sequence[int]:
        """Return an array chunk shape.

        Parameters
        ----------
        node : ZarrArrayNode
            Array node to inspect.

        Returns
        -------
        Sequence[int]
            Chunk shape.
        """
        with self._zarr_config():
            return self._require_array(node).chunks

    def get_array_shards(self, node: ZarrArrayNode) -> Sequence[int] | None:
        """Return an array shard shape.

        Parameters
        ----------
        node : ZarrArrayNode
            Array node to inspect.

        Returns
        -------
        Sequence[int] or None
            Shard shape.
        """
        with self._zarr_config():
            return self._require_array(node).shards

    def read_array_patch(self, node: ZarrArrayNode, patch_index: Any) -> NDArray[Any]:
        """Read a patch from an array node.

        Parameters
        ----------
        node : ZarrArrayNode
            Array node to read from.
        patch_index : Any
            Indexing object selecting the patch to read.

        Returns
        -------
        NDArray[Any]
            Selected patch data.
        """
        with self._zarr_config():
            array = self._require_array(node, mode="r")
            if self._use_zarrs:
                return _read_zarrs_patch(array, patch_index)
            return asarray(array[patch_index])

    def create_array(
        self,
        node: ZarrArrayNode,
        spec: ZarrArraySpec,
    ) -> None:
        """Create an output array.

        Parameters
        ----------
        node : ZarrArrayNode
            Output array node.
        spec : ZarrArraySpec
            Output array specification. Parent groups must already exist.
        """
        with self._zarr_config():
            if node.path == "":
                self._create_or_open_root_array(node, spec)
            else:
                self._create_or_open_group_array(node, spec)

    def write_array_tile(
        self, node: ZarrArrayNode, tile_index: Any, data: NDArray[Any]
    ) -> None:
        """Write a tile to an array node.

        Parameters
        ----------
        node : ZarrArrayNode
            Array node to write to.
        tile_index : Any
            Indexing object selecting the tile destination.
        data : NDArray[Any]
            Data to write.
        """
        with self._zarr_config():
            array = self._require_array(node, mode="a")
            array[tile_index] = data

    @contextmanager
    def _zarr_config(self) -> Generator[None, None, None]:
        """Apply the selected codec pipeline.

        Yields
        ------
        None
            The selected Zarr configuration is active.
        """
        if not self._use_zarrs:
            yield
            return

        with zarr.config.set(
            {
                "codec_pipeline.path": "zarrs.ZarrsCodecPipeline",
                "codec_pipeline.strict": True,
            }
        ):
            yield

    def _require_array(
        self, node: ZarrArrayNode, mode: Literal["r", "a", "w"] = "r"
    ) -> zarr.Array:
        """Open a node and require that it is an array.

        Parameters
        ----------
        node : ZarrArrayNode
            Node to inspect.
        mode : {"r", "a", "w"}, default="r"
            Open mode.

        Returns
        -------
        zarr.Array
            Opened array node.
        """
        opened = open_zarr_node(node, mode=mode)
        if not isinstance(opened, zarr.Array):
            raise TypeError(f"Node '{node.source}' is not a zarr.Array.")
        return opened

    def _create_or_open_root_array(
        self,
        node: ZarrArrayNode,
        spec: ZarrArraySpec,
    ) -> zarr.Array:
        """Create or open a root-array output.

        Parameters
        ----------
        node : ZarrArrayNode
            Root output array node.
        spec : ZarrArraySpec
            Output array specification.

        Returns
        -------
        zarr.Array
            Existing or newly created root array.
        """
        store_path = file_uri_to_path(node.store_uri)

        if store_path.exists():
            opened = zarr.open(store_path, mode="a")
            if not isinstance(opened, zarr.Array):
                raise RuntimeError(f"Zarr store at {store_path} is not a root array.")
            return opened

        opened = zarr.create_array(
            store=store_path,
            shape=spec.shape,
            chunks=spec.chunks,
            shards=spec.shards,
            dtype=spec.dtype,
            dimension_names=spec.dimension_names,
            zarr_format=3,
        )
        if not isinstance(opened, zarr.Array):
            raise RuntimeError(f"Zarr store at {store_path} is not a root array.")
        return opened

    def _create_or_open_group_array(
        self,
        node: ZarrArrayNode,
        spec: ZarrArraySpec,
    ) -> zarr.Array:
        """Create or open a group-backed output array.

        Parameters
        ----------
        node : ZarrArrayNode
            Output array node.
        spec : ZarrArraySpec
            Output array specification. Parent groups must already exist.

        Returns
        -------
        zarr.Array
            Existing or newly created group-backed array.
        """
        store_path = file_uri_to_path(node.store_uri)

        opened = zarr.open(store_path, mode="a")
        if not isinstance(opened, zarr.Group):
            raise RuntimeError(f"Zarr store at {store_path} is not a group.")

        group = opened
        if node.parent_path != "":
            existing_group = opened[node.parent_path]
            if not isinstance(existing_group, zarr.Group):
                raise RuntimeError(f"Zarr group at {node.parent_path} is not a group.")
            group = existing_group

        if node.basename not in group:
            array = group.create_array(
                name=node.basename,
                shape=spec.shape,
                shards=spec.shards,
                chunks=spec.chunks,
                dtype=spec.dtype,
                dimension_names=spec.dimension_names,
            )
        else:
            existing_array = group[node.basename]
            if not isinstance(existing_array, zarr.Array):
                raise RuntimeError(f"Zarr array at {node.path} is not an array.")
            array = existing_array

        return array
