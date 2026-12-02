"""Protocol for Zarr access backends."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from numpy.typing import DTypeLike, NDArray


@dataclass(frozen=True)
class ZarrNode:
    """Reference to a Zarr node that may be either an array or a group.

    Subclasses `ZarrArrayNode` and `ZarrGroupNode` state which kind of node is
    expected; `resolve_node_type` determines it from the store.

    Attributes
    ----------
    store_uri : str
        URI of the backing Zarr store.
    path : str, default=""
        Path to the node within the store.
    """

    store_uri: str
    path: str = ""

    @property
    def parent_path(self) -> str:
        """Parent path within the Zarr store.

        Returns
        -------
        str
            Parent path relative to the store root.
        """
        if self.path == "":
            return ""
        return self.path.rpartition("/")[0]

    @property
    def basename(self) -> str:
        """Last path component within the Zarr store.

        Returns
        -------
        str
            Final path component.
        """
        if self.path == "":
            return ""
        return self.path.rpartition("/")[2]

    @property
    def source(self) -> str:
        """Normalized source string.

        Returns
        -------
        str
            Full store URI plus in-store path when present.
        """
        if self.path == "":
            return self.store_uri
        return f"{self.store_uri}/{self.path}"


@dataclass(frozen=True)
class ZarrArrayNode(ZarrNode):
    """Reference to a Zarr array, existing or to be created."""


@dataclass(frozen=True)
class ZarrGroupNode(ZarrNode):
    """Reference to a Zarr group."""


@dataclass(frozen=True)
class ZarrArraySpec:
    """Specification for creating a Zarr array.

    Attributes
    ----------
    shape : tuple[int, ...]
        Array shape.
    chunks : tuple[int, ...]
        Chunk shape.
    shards : tuple[int, ...] or None
        Shard shape.
    dtype : DTypeLike
        Array dtype.
    dimension_names : tuple[str or None, ...] or None
        Optional dimension names.
    """

    shape: tuple[int, ...]
    chunks: tuple[int, ...]
    shards: tuple[int, ...] | None
    dtype: DTypeLike
    dimension_names: tuple[str | None, ...] | None = None


class ZarrAccess(Protocol):
    """Protocol for backend-specific Zarr operations."""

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
        ...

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
        ...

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
        ...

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
        ...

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
        ...

    def create_array(
        self,
        node: ZarrArrayNode,
        spec: ZarrArraySpec,
    ) -> None:
        """Create or open an output array.

        Parameters
        ----------
        node : ZarrArrayNode
            Output array node.
        spec : ZarrArraySpec
            Output array specification. Parent groups must already exist.
        """
        ...

    # TODO not only used to write tile, review signature and name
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
        ...
