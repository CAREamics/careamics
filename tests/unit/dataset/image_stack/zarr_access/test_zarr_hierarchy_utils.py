import itertools

import pytest

from careamics.dataset.image_stack.zarr_access import (
    ZarrArrayNode,
    ZarrGroupNode,
    ZarrNode,
    list_array_paths,
    resolve_node_type,
)

from .test_zarr_access_backends import ARRAYS, GROUP_W_ARRAYS


class TestZarrHierarchyUtils:
    @pytest.mark.parametrize("node_key", GROUP_W_ARRAYS)
    def test_list_arrays(self, zarr_nodes, node_key):
        key, n_arrays = node_key

        assert len(list_array_paths(zarr_nodes[key])) == n_arrays

    @pytest.mark.parametrize(
        "node_key, expected",
        list(itertools.product(ARRAYS, [ZarrArrayNode]))
        + list(itertools.product(GROUP_W_ARRAYS, [ZarrGroupNode])),
    )
    def test_resolve_node_type(self, zarr_nodes, node_key, expected):
        key, _ = node_key
        node = zarr_nodes[key]
        untyped = ZarrNode(store_uri=node.store_uri, path=node.path)

        assert resolve_node_type(untyped) == expected(node.store_uri, node.path)
