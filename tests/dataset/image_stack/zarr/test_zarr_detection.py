"""Tests that zarr stores are detected from their metadata, not their name."""

from pathlib import Path

import numpy as np
import pytest
import zarr

from careamics.dataset.image_stack_loader import load_zarrs
from careamics.dataset.image_stack_loader.zarr_utils import (
    decipher_zarr_uri,
    is_zarr_store,
)


@pytest.fixture(params=[3, 2], ids=["zarr_v3", "zarr_v2"])
def zarr_format(request) -> int:
    return request.param


@pytest.fixture
def store_without_suffix(tmp_path: Path, zarr_format: int) -> Path:
    """Zarr store, with nested groups, whose name does not end with `.zarr`."""
    path = tmp_path / "my_store"
    root = zarr.create_group(path, zarr_format=zarr_format)
    root.create_array("array0", data=np.ones((8, 8)), chunks=(4, 4))
    group = root.create_group("group").create_group("subgroup")
    group.create_array("array1", data=np.ones((8, 8)), chunks=(4, 4))
    return path


@pytest.fixture
def plain_directory(tmp_path: Path) -> Path:
    """Directory that is not a zarr store, but has a `.zarr`-like name."""
    path = tmp_path / "not_a_store.zarr"
    path.mkdir()
    (path / "image.tif").touch()
    return path


def test_is_zarr_store_without_suffix(store_without_suffix: Path):
    assert is_zarr_store(store_without_suffix)
    assert is_zarr_store(str(store_without_suffix))
    assert is_zarr_store(store_without_suffix / "group" / "subgroup")
    assert is_zarr_store(store_without_suffix / "array0")


def test_is_zarr_store_with_suffix(tmp_path: Path, zarr_format: int):
    path = tmp_path / "store.zarr"
    zarr.create_group(path, zarr_format=zarr_format)
    assert is_zarr_store(path)


def test_is_not_zarr_store(tmp_path: Path, plain_directory: Path):
    assert not is_zarr_store(plain_directory)
    assert not is_zarr_store(tmp_path)
    assert not is_zarr_store(plain_directory / "image.tif")
    assert not is_zarr_store(tmp_path / "does_not_exist")
    assert not is_zarr_store("file:///does/not/exist")


def test_load_zarrs_path_without_suffix(store_without_suffix: Path):
    image_stacks = load_zarrs([store_without_suffix], axes="YX")

    assert len(image_stacks) == 1


def test_load_zarrs_uri_array_without_suffix(store_without_suffix: Path):
    uri = f"file://{store_without_suffix}/group/subgroup/array1"

    image_stacks = load_zarrs([uri], axes="YX")

    assert len(image_stacks) == 1


def test_load_zarrs_uri_group_without_suffix(store_without_suffix: Path):
    uri = f"file://{store_without_suffix}/group/subgroup"

    image_stacks = load_zarrs([uri], axes="YX")

    assert len(image_stacks) == 1


def test_load_zarrs_uri_store_root_without_suffix(store_without_suffix: Path):
    uri = f"file://{store_without_suffix}"

    image_stacks = load_zarrs([uri], axes="YX")

    assert len(image_stacks) == 1


def test_load_zarrs_non_zarr_directory_raises(tmp_path: Path, plain_directory: Path):
    with pytest.raises(ValueError):
        load_zarrs([plain_directory], axes="YX")

    with pytest.raises(ValueError):
        load_zarrs([tmp_path], axes="YX")


def test_decipher_zarr_uri_without_suffix(store_without_suffix: Path):
    uri = f"file://{store_without_suffix}/group/subgroup/array1"

    store_path, parent_path, name = decipher_zarr_uri(uri)

    assert store_path == str(store_without_suffix)
    assert parent_path == "group/subgroup"
    assert name == "array1"


def test_decipher_zarr_uri_array_in_root_without_suffix(store_without_suffix: Path):
    uri = f"file://{store_without_suffix}/array0"

    store_path, parent_path, name = decipher_zarr_uri(uri)

    assert store_path == str(store_without_suffix)
    assert parent_path == ""
    assert name == "array0"


def test_decipher_zarr_uri_store_root_without_suffix(store_without_suffix: Path):
    uri = f"file://{store_without_suffix}"

    store_path, parent_path, name = decipher_zarr_uri(uri)

    assert store_path == str(store_without_suffix)
    assert parent_path == ""
    assert name == ""


def test_decipher_zarr_uri_not_a_store_raises(tmp_path: Path):
    with pytest.raises(ValueError):
        decipher_zarr_uri(f"file://{tmp_path}/not_a_store/array")
