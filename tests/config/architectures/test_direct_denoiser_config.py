import pytest

from careamics.config.architectures import DirectDenoiserConfig


def test_valid_config_dumps_constructor_fields():
    """A valid schedule is accepted and dumped with the constructor fields."""
    config = DirectDenoiserConfig(
        in_channels=1,
        n_filters=8,
        n_layers=2,
        downsampling=[[1, 0], [0, 1]],
    )
    assert config.checkpointed is False
    assert config.model_dump() == {
        "in_channels": 1,
        "n_filters": 8,
        "n_layers": 2,
        "downsampling": [[1, 0], [0, 1]],
        "checkpointed": False,
    }

    config_3d = DirectDenoiserConfig(
        in_channels=2,
        n_filters=4,
        n_layers=1,
        downsampling=[[0, 1, 0]],
        checkpointed=True,
    )
    assert config_3d.model_dump()["downsampling"] == [[0, 1, 0]]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"in_channels": 1, "n_filters": 8, "n_layers": 0, "downsampling": []},
        {"in_channels": 0, "n_filters": 8, "n_layers": 1, "downsampling": [[1, 0]]},
        {"in_channels": 1, "n_filters": 0, "n_layers": 1, "downsampling": [[1, 0]]},
        {"in_channels": 1, "n_filters": 8, "n_layers": 2, "downsampling": [[1, 0]]},
        {"in_channels": 1, "n_filters": 8, "n_layers": 1, "downsampling": [[1]]},
        {
            "in_channels": 1,
            "n_filters": 8,
            "n_layers": 1,
            "downsampling": [[1, 0, 1, 0]],
        },
        {
            "in_channels": 1,
            "n_filters": 8,
            "n_layers": 2,
            "downsampling": [[1, 0], [1, 0, 1]],
        },
        {"in_channels": 1, "n_filters": 8, "n_layers": 1, "downsampling": [[2, 0]]},
        {
            "in_channels": 1,
            "n_filters": 8,
            "n_layers": 1,
            "downsampling": [[1, 0]],
            "extra": 1,
        },
    ],
)
def test_invalid_config(kwargs):
    """Channel and layer counts, row shape, entries and unknown fields are rejected."""
    with pytest.raises(ValueError):
        DirectDenoiserConfig(**kwargs)
