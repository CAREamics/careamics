"""Test write strategy factory module."""

from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from careamics.dataset.image_stack.zarr_access import (
    DefaultZarrAccess,
    TensorstoreZarrAccess,
)
from careamics.image_io.write import write_tiff
from careamics.lightning.callbacks.prediction import (
    ImageWriteStrategy,
    MrcImageWriteStrategy,
    TileWriteStrategy,
    ZarrImageWriteStrategy,
    ZarrTileWriteStrategy,
    create_write_strategy,
    select_write_extension,
    select_write_func,
)
from careamics.lightning.callbacks.prediction.mrc_tile_write_strategy import (
    MrcTileWriteStrategy,
)


def save_numpy(file_path: Path, img: NDArray, *args, **kwargs) -> None:
    """Example custom save function."""
    np.save(file_path, img, *args, **kwargs)


def test_create_write_strategy_tiff_tiled():
    """Test write strategy creation for tiled tiff."""
    write_strategy = create_write_strategy(write_type="tiff", tiled=True)

    assert isinstance(write_strategy, TileWriteStrategy)
    assert write_strategy.write_func is write_tiff
    assert write_strategy.write_extension == ".tiff"
    assert write_strategy.write_func_kwargs == {}


def test_create_write_strategy_tiff_untiled():
    """Test write strategy creation for untiled tiff."""
    write_strategy = create_write_strategy(write_type="tiff", tiled=False)

    assert isinstance(write_strategy, ImageWriteStrategy)
    assert write_strategy.write_func is write_tiff
    assert write_strategy.write_extension == ".tiff"
    assert write_strategy.write_func_kwargs == {}


def test_create_write_strategy_zarr_untiled():
    """Test whole-image Zarr strategy creation."""
    write_strategy = create_write_strategy(write_type="zarr", tiled=False)

    assert isinstance(write_strategy, ZarrImageWriteStrategy)
    
    
def test_create_write_strategy_mrc_untiled():
    """Test write strategy creation for whole-image MRC."""
    write_strategy = create_write_strategy(write_type="mrc", tiled=False)

    assert isinstance(write_strategy, MrcImageWriteStrategy)


def test_create_write_strategy_mrc_tiled():
    """Test write strategy creation for tiled MRC."""
    write_strategy = create_write_strategy(write_type="mrc", tiled=True)

    assert isinstance(write_strategy, MrcTileWriteStrategy)


def test_create_write_strategy_custom_tiled():
    """Test write strategy creation for tiled custom type."""
    write_strategy = create_write_strategy(
        write_type="custom", tiled=True, write_func=save_numpy, write_extension=".npy"
    )
    assert isinstance(write_strategy, TileWriteStrategy)
    assert write_strategy.write_func is save_numpy
    assert write_strategy.write_extension == ".npy"
    assert write_strategy.write_func_kwargs == {}


def test_create_write_strategy_custom_untiled():
    """Test write strategy creation for untiled custom type."""
    write_strategy = create_write_strategy(
        write_type="custom", tiled=False, write_func=save_numpy, write_extension=".npy"
    )
    assert isinstance(write_strategy, ImageWriteStrategy)
    assert write_strategy.write_func is save_numpy
    assert write_strategy.write_extension == ".npy"
    assert write_strategy.write_func_kwargs == {}


@pytest.mark.parametrize(
    ("backend", "access_type", "use_zarrs"),
    [
        pytest.param("zarr", DefaultZarrAccess, False, id="zarr"),
        pytest.param("zarrs", DefaultZarrAccess, True, id="zarrs"),
        pytest.param("tensorstore", TensorstoreZarrAccess, None, id="tensorstore"),
    ],
)
def test_create_zarr_write_strategy(backend, access_type, use_zarrs):
    """Test that tiled Zarr writing uses the selected backend."""
    write_strategy = create_write_strategy(
        write_type="zarr", tiled=True, zarr_backend=backend
    )

    assert isinstance(write_strategy, ZarrTileWriteStrategy)
    assert isinstance(write_strategy.access, access_type)
    if use_zarrs is not None:
        assert write_strategy.access._use_zarrs is use_zarrs


def test_select_write_func_tiff():
    """Test tiff write function is selected correctly."""
    write_func = select_write_func(write_type="tiff", write_func=None)
    assert write_func is write_tiff


@pytest.mark.parametrize("write_func", [None, save_numpy])
def test_select_write_func_custom(write_func):
    """Test custom write func is returned or raises error if None."""
    if write_func is None:
        with pytest.raises(ValueError):
            write_func = select_write_func("custom", write_func)
        return
    write_func = select_write_func("custom", write_func)
    assert write_func is save_numpy


def test_select_write_extension_tiff():
    """Test tiff extension is selected correctly."""
    write_extension = select_write_extension(write_type="tiff", write_extension=None)
    assert write_extension == ".tiff"


@pytest.mark.parametrize("write_extension", [None, ".npy"])
def test_select_write_extension_custom(write_extension):
    """Test custom extension is returned or raises if None."""
    if write_extension is None:
        with pytest.raises(ValueError):
            write_extension = select_write_extension("custom", write_extension)
        return
    write_extension = select_write_extension("custom", write_extension)
    assert write_extension == ".npy"
