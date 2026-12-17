import shutil
from contextlib import nullcontext as does_not_raise

import numpy as np
import pytest
import zarr
from yaozarrs import DimSpec, v04, v05, v06

from careamics.dataset.image_stack.zarr_access import (
    ZarrArrayNode,
    ZarrGroupNode,
    path_to_file_uri,
)
from careamics.dataset.image_stack.zarr_access.ome_utils import (
    _get_ome_metadata,
    _raise_for_unsupported_ome_metadata,
    _resolve_dataset,
    default_ome_axes_metadata,
    get_ome_array_metadata,
    resolve_ome_zarr_nodes,
)
from tests.conftest import create_image_collection_ome_zarr

# --- Test utilities


def default_dataset(axes: str) -> list[v05.Dataset]:
    return [
        v05.Dataset(
            path="0",
            coordinateTransformations=[
                v05.ScaleTransformation(scale=[1.0 for _ in axes])
            ],
        )
    ]


IMAGE_METADATA = v05.Image(
    multiscales=[
        v05.Multiscale(
            name="image",
            axes=[
                v05.SpaceAxis(name="y", unit="micrometer"),
                v05.SpaceAxis(name="x", unit="micrometer"),
            ],
            datasets=[
                v05.Dataset(
                    path="0",
                    coordinateTransformations=[
                        v05.ScaleTransformation(scale=[1.0, 1.0])
                    ],
                ),
                v05.Dataset(
                    path="1",
                    coordinateTransformations=[
                        v05.ScaleTransformation(scale=[2.0, 2.0])
                    ],
                ),
            ],
        )
    ]
)

IMAGE_MULT_METADATA: v05.Image = v05.Image(
    multiscales=[
        v05.Multiscale(
            name="image_0",
            axes=[
                v05.SpaceAxis(name="y", unit="micrometer"),
                v05.SpaceAxis(name="x", unit="micrometer"),
            ],
            datasets=[
                v05.Dataset(
                    path="0",
                    coordinateTransformations=[
                        v05.ScaleTransformation(scale=[1.0, 1.0])
                    ],
                )
            ],
        ),
        v05.Multiscale(
            name="image_1",
            axes=[
                v05.SpaceAxis(name="y", unit="micrometer"),
                v05.SpaceAxis(name="x", unit="micrometer"),
            ],
            datasets=[
                v05.Dataset(
                    path="1",
                    coordinateTransformations=[
                        v05.ScaleTransformation(scale=[2.0, 2.0])
                    ],
                )
            ],
        ),
    ]
)

LABEL_METADATA: v05.LabelImage = v05.LabelImage(
    multiscales=[
        v05.Multiscale(
            name="image",
            axes=[
                v05.SpaceAxis(name="y", unit="micrometer"),
                v05.SpaceAxis(name="x", unit="micrometer"),
            ],
            datasets=[
                v05.Dataset(
                    path="0",
                    coordinateTransformations=[
                        v05.ScaleTransformation(scale=[1.0, 1.0])
                    ],
                ),
                v05.Dataset(
                    path="1",
                    coordinateTransformations=[
                        v05.ScaleTransformation(scale=[2.0, 2.0])
                    ],
                ),
            ],
        ),
    ],
    image_label={},
)

BF2LAYOUT: v05.Bf2Raw = v05.Bf2Raw(**{"bioformats2raw.layout": 3})

OME_SERIES: v05.Series = v05.Series(series=["img_0", "img_1"])

PLATE_METADATA: v05.Plate = v05.Plate(
    plate=v05.PlateDef(
        name="plate",
        rows=[v05.Row(name="A")],
        columns=[v05.Column(name="1")],
        wells=[v05.PlateWell(path="A/1", rowIndex=0, columnIndex=0)],
    ),
)

# See fixtures in conftest.py
FIXT_GROUP_TYPE_PAIRS = [
    # image
    ("image", "", v05.Image),
    # collection
    ("collection", "", v05.Bf2Raw),
    ("collection", "OME", v05.Series),
    ("collection", "img_0", v05.Image),
    ("collection", "img_1", v05.Image),
]


# --- Internal OME representation


@pytest.mark.parametrize("axes", ["ZYX", "CYX", "SCZYX"])
def test_default_axes_metadata(axes):
    """Test that default axes are compatible with OME-NGFF."""
    ome_axes = default_ome_axes_metadata(axes)

    assert len(ome_axes) == len(axes)
    for original, ome in zip(axes, ome_axes, strict=True):
        assert original.lower() == ome["name"]

    # validate axes
    v05.Multiscale(
        name="0",
        axes=ome_axes,
        datasets=default_dataset(axes),
    )


@pytest.mark.parametrize(
    "ome_metadata, exp",
    [
        (IMAGE_METADATA, does_not_raise()),
        (
            IMAGE_MULT_METADATA,
            pytest.raises(NotImplementedError, match="are not supported"),
        ),
        (PLATE_METADATA, pytest.raises(NotImplementedError, match="are not supported")),
        (LABEL_METADATA, pytest.raises(NotImplementedError, match="are not supported")),
        (OME_SERIES, pytest.raises(NotImplementedError, match="cannot be directly")),
    ],
)
def test_raise_for_unsupported_ome_metadata(ome_metadata, exp):
    with exp:
        _raise_for_unsupported_ome_metadata(ome_metadata, source="")


@pytest.mark.parametrize("group_data", FIXT_GROUP_TYPE_PAIRS)
def test_get_ome_metadata(
    single_image_ome_zarr_path,
    image_collection_ome_zarr_path,
    group_data,
):
    ome_type, int_path, ome_class = group_data
    path = (
        single_image_ome_zarr_path
        if ome_type == "image"
        else image_collection_ome_zarr_path
    )

    group = zarr.open(store=path, path=int_path)
    assert isinstance(_get_ome_metadata(group), ome_class)


@pytest.mark.parametrize(
    "ome_metadata, level, exp",
    [
        (IMAGE_METADATA, "0", does_not_raise()),
        (IMAGE_METADATA, "1", does_not_raise()),
        (IMAGE_METADATA, "2", pytest.raises(ValueError, match="not found")),
        (IMAGE_MULT_METADATA, "0", pytest.raises(ValueError, match="single")),
    ],
)
def test_resolve_dataset(ome_metadata, level, exp):
    with exp:
        found_level, _ = _resolve_dataset(ome_metadata, level)
        assert found_level == level


def test_resolve_dataset_accepts_named_scale():
    """OME dataset paths are not required to be numeric."""
    metadata = v05.Image(
        multiscales=[
            v05.Multiscale(
                name="image",
                axes=IMAGE_METADATA.multiscales[0].axes,
                datasets=[
                    v05.Dataset(
                        path="full-resolution",
                        coordinateTransformations=[
                            v05.ScaleTransformation(scale=[1.0, 1.0])
                        ],
                    )
                ],
            )
        ]
    )

    found_level, _ = _resolve_dataset(metadata, "full-resolution")

    assert found_level == "full-resolution"


class TestResolveOMEZarrNodes:
    def test_single_image(self, single_image_ome_zarr_path):
        zarr_node = ZarrGroupNode(
            store_uri=path_to_file_uri(single_image_ome_zarr_path), path=""
        )
        assert len(resolve_ome_zarr_nodes(zarr_node)) == 1

    def test_collection_image(self, image_collection_ome_zarr_path):
        zarr_node = ZarrGroupNode(
            store_uri=path_to_file_uri(image_collection_ome_zarr_path), path=""
        )
        assert len(resolve_ome_zarr_nodes(zarr_node)) == 2

    def test_collection_without_images(self, tmp_path):
        """Without an `OME/series` list, a collection MUST have an image group `0`."""
        # not using image_collection_ome_zarr_path here since it's session scoped
        # and we need to break it...
        image = np.zeros((16, 16), dtype=np.float32)
        path = create_image_collection_ome_zarr(
            tmp_path / "collection.zarr", {"img_0": image, "img_1": image}
        )
        shutil.rmtree(path / "OME")
        zarr_node = ZarrGroupNode(store_uri=path_to_file_uri(path), path="")

        with pytest.raises(ValueError, match="has no images"):
            resolve_ome_zarr_nodes(zarr_node)

    @pytest.mark.parametrize("replace_with_group", [True, False])
    def test_level_not_an_array(
        self, single_image_ome_zarr_path, tmp_path, replace_with_group
    ):
        """A level listed in the metadata must be an array in the store."""
        path = shutil.copytree(single_image_ome_zarr_path, tmp_path / "image.zarr")
        group = zarr.open_group(path, mode="a")
        del group["0"]
        if replace_with_group:
            group.create_group("0")
        zarr_node = ZarrGroupNode(store_uri=path_to_file_uri(path), path="")

        with pytest.raises(ValueError, match=r"level '0' .* is not an array"):
            resolve_ome_zarr_nodes(zarr_node, level="0")


def test_vectors_at_path_are_inlined(single_image_ome_zarr_path, tmp_path):
    """Scale and translation vectors stored at a `path` are read into the metadata."""
    path = shutil.copytree(single_image_ome_zarr_path, tmp_path / "image.zarr")
    group = zarr.open_group(path, mode="a")
    # store level 0's scale and translation as "s" and "t" arrays, not inline
    # this is a valid OME-Zarr 0.5 representation, and careamics should pass it through
    # to the output metadata as inline vectors
    s = [0.5, 0.25]
    t = [10.0, 20.0]
    group.create_array("s", data=np.array(s))
    group.create_array("t", data=np.array(t))
    image = v05.Image.model_validate(group.attrs["ome"])
    image.multiscales[0].datasets[0].coordinateTransformations = [
        v05.ScaleTransformation(path="s"),
        v05.TranslationTransformation(path="t"),
    ]
    group.attrs["ome"] = image.model_dump(mode="json")
    node = ZarrGroupNode(store_uri=path_to_file_uri(path), path="")

    resolved = resolve_ome_zarr_nodes(node)

    transforms = resolved[0].additional_metadata["ome"]["coordinate_transformations"]
    assert transforms == [
        {"type": "scale", "scale": s},
        {"type": "translation", "translation": t},
    ]


def _write_v04_image(group: zarr.Group) -> None:
    """Write a two-level OME-Zarr 0.4 image (Zarr v2) in `group`."""
    scales = (0.5, 1.0)
    for level in range(len(scales)):
        size = 16 // 2**level
        group.create_array(str(level), data=np.zeros((size, size), dtype=np.uint16))
    image = v04.Image(
        multiscales=[
            v04.Multiscale(
                version="0.4",
                axes=[
                    v04.SpaceAxis(name="y", unit="micrometer"),
                    v04.SpaceAxis(name="x", unit="micrometer"),
                ],
                datasets=[
                    v04.Dataset(
                        path=str(level),
                        coordinateTransformations=[
                            v04.ScaleTransformation(scale=[scale, scale])
                        ],
                    )
                    for level, scale in enumerate(scales)
                ],
            )
        ]
    )
    group.attrs.update(image.model_dump(mode="json"))


def test_ome_zarr_04_image(tmp_path):
    """OME-Zarr 0.4 images load the requested level with their metadata."""
    path = tmp_path / "image.zarr"
    _write_v04_image(zarr.open_group(path, mode="w", zarr_format=2))
    node = ZarrGroupNode(store_uri=path_to_file_uri(path), path="")

    resolved = resolve_ome_zarr_nodes(node, level="1")

    assert [r.node.path for r in resolved] == ["1"]
    ome = resolved[0].additional_metadata["ome"]
    assert ome["version"] == "0.4"
    assert [axis["unit"] for axis in ome["axes"]] == ["micrometer", "micrometer"]
    assert ome["coordinate_transformations"] == [{"type": "scale", "scale": [1.0, 1.0]}]


def test_ome_zarr_04_collection(tmp_path):
    """The images of an OME-Zarr 0.4 bioformats2raw collection are found."""
    path = tmp_path / "collection.zarr"
    root = zarr.open_group(path, mode="w", zarr_format=2)
    root.attrs["bioformats2raw.layout"] = 3
    for name in ("0", "1"):
        _write_v04_image(root.create_group(name))
    node = ZarrGroupNode(store_uri=path_to_file_uri(path), path="")

    resolved = resolve_ome_zarr_nodes(node)

    assert [r.node.path for r in resolved] == ["0/0", "1/0"]


def test_ome_zarr_06_not_supported(tmp_path):
    """OME-Zarr 0.6 images are rejected rather than loaded as plain Zarr arrays."""
    dims = [DimSpec(name="y"), DimSpec(name="x")]
    image = v06.Image(multiscales=[v06.Multiscale.from_dims(dims)])
    group = zarr.open_group(tmp_path / "image.zarr", mode="w")
    group.create_array("0", data=np.zeros((16, 16), dtype=np.float32))
    group.attrs["ome"] = image.model_dump(mode="json")
    node = ZarrGroupNode(store_uri=path_to_file_uri(tmp_path / "image.zarr"), path="")

    with pytest.raises(NotImplementedError, match=r"OME-Zarr 0\.6"):
        resolve_ome_zarr_nodes(node)


class TestGetOMEArrayMetadata:
    def test_single_image(self, single_image_ome_zarr_path):
        zarr_node = ZarrArrayNode(
            store_uri=path_to_file_uri(single_image_ome_zarr_path), path="1"
        )
        resolved_dict = get_ome_array_metadata(zarr_node)
        assert "ome" in resolved_dict
        assert resolved_dict["ome"]["layout"] == "image"
        assert resolved_dict["ome"]["image_group_path"] == ""  # group path is the root
        assert resolved_dict["ome"]["level"] == "1"

    def test_collection_image(self, image_collection_ome_zarr_path):
        zarr_node = ZarrArrayNode(
            store_uri=path_to_file_uri(image_collection_ome_zarr_path), path="img_0/1"
        )
        resolved_dict = get_ome_array_metadata(zarr_node)
        assert "ome" in resolved_dict
        assert resolved_dict["ome"]["layout"] == "collection"
        assert resolved_dict["ome"]["image_group_path"] == "img_0"
        assert resolved_dict["ome"]["level"] == "1"
