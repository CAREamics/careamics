import pytest

from careamics.config.architectures import LVAEConfig
from careamics.config.support import SupportedActivation

pytestmark = pytest.mark.lvae


def test_instantiation():
    """Test that LVAEModel can be instantiated."""
    model_params = {
        "architecture": "LVAE",
    }

    # instantiate model
    LVAEConfig(**model_params)


def test_architecture_missing():
    """Test that LVAEModel requires architecture."""
    model_params = {
        "input_shape": 64,
    }

    with pytest.raises(ValueError):
        LVAEConfig(**model_params)


@pytest.mark.parametrize("n_filters", [8, 16, 32, 96, 128])
def test_n_filters(n_filters: int):
    """Test that LVAEModel accepts num_channels_init as an even number and
    minimum 8."""
    model_params = {
        "architecture": "LVAE",
        "n_filters": n_filters,
    }

    # instantiate model
    LVAEConfig(**model_params)


@pytest.mark.parametrize("n_filters", [2, 17, 127])
def test_wrong_num_filters(n_filters: int):
    """Test that wrong num_channels_init causes an error."""
    model_params = {"architecture": "LVAE", "n_filters": n_filters}
    with pytest.raises(ValueError):
        LVAEConfig(**model_params)


def test_activations():
    """Test that LVAEModel accepts all activations."""
    for act in SupportedActivation:
        model_params = {
            "architecture": "LVAE",
            "nonlinearity": act.value,
        }

        # instantiate model
        LVAEConfig(**model_params)


def test_all_activations_are_supported():
    """Test that all activations defined in the Literal are supported."""
    # list of supported activations
    activations = list(SupportedActivation)

    # Algorithm json schema
    schema = LVAEConfig.model_json_schema()

    # check that all activations are supported
    for act in schema["properties"]["nonlinearity"]["enum"]:
        assert act in activations


def test_activation_wrong_values():
    """Test that wrong values are not accepted."""
    model_params = {
        "architecture": "LVAE",
        "nonlinearity": "wrong",
    }

    with pytest.raises(ValueError):
        LVAEConfig(**model_params)


def test_residual_block_options():
    """Test that residual-block options accept the COSDD values."""
    config = LVAEConfig(
        architecture="LVAE",
        nonlinearity="Mish",
        gate_nonlinearity="Tanh",
        res_block_type="bacbac",
        scale_initialisation=True,
    )

    assert config.nonlinearity == "Mish"
    assert config.gate_nonlinearity == "Tanh"
    assert config.res_block_type == "bacbac"
    assert config.scale_initialisation is True


def test_residual_block_option_rejects_invalid():
    """Test that an unknown residual-block layout is rejected."""
    with pytest.raises(ValueError):
        LVAEConfig(architecture="LVAE", res_block_type="bacd")


def test_merge_and_resample_options():
    """Test that merge and resampling options accept the COSDD values."""
    config = LVAEConfig(
        architecture="LVAE",
        z_dims=[8, 8],
        merge_type="interleave",
        resample_type="interpolate",
        resample_each_block=True,
        downsampling=[[1, 1], [0, 1]],
    )

    assert config.merge_type == "interleave"
    assert config.resample_type == "interpolate"
    assert config.resample_each_block is True
    assert config.downsampling == [[1, 1], [0, 1]]


def test_stochastic_options():
    """Test that stochastic-block options accept the COSDD values."""
    config = LVAEConfig(
        architecture="LVAE",
        latent_std="softplus",
        stochastic_padding_mode="reflect",
        crop_q_to_even=False,
        var_clip_max=None,
    )

    assert config.latent_std == "softplus"
    assert config.stochastic_padding_mode == "reflect"
    assert config.crop_q_to_even is False
    assert config.var_clip_max is None


def test_latent_std_rejects_invalid():
    """Test that an unknown latent standard-deviation mode is rejected."""
    with pytest.raises(ValueError):
        LVAEConfig(architecture="LVAE", latent_std="clip")


def test_merge_type_rejects_invalid():
    """Test that an unknown merge type is rejected."""
    with pytest.raises(ValueError):
        LVAEConfig(architecture="LVAE", merge_type="sum")


def test_downsampling_rejects_wrong_length():
    """Test that a downsampling matrix with the wrong number of layers is rejected."""
    with pytest.raises(ValueError):
        LVAEConfig(
            architecture="LVAE",
            z_dims=[8, 8, 8],
            downsampling=[[1, 1], [0, 1]],
        )
    with pytest.raises(ValueError):
        LVAEConfig(
            architecture="LVAE",
            z_dims=[8, 8],
            downsampling=[[1, 1], [-1, 0]],
        )
    with pytest.raises(ValueError):
        LVAEConfig(architecture="LVAE", z_dims=[8, 8], downsampling=[[1], [1]])
    with pytest.raises(ValueError):
        LVAEConfig(
            architecture="LVAE",
            z_dims=[8, 8],
            downsampling=[[1, 1], [1, 1]],
            multiscale_count=2,
        )
    with pytest.raises(ValueError):
        LVAEConfig(architecture="LVAE", z_dims=[8, 8], resample_each_block=True)
    with pytest.raises(ValueError):
        LVAEConfig(
            architecture="LVAE",
            z_dims=[8, 8],
            downsampling=[[1, 1], [1, 1]],
            resample_each_block=True,
            encoder_blocks_per_layer=2,
        )
    with pytest.raises(ValueError):
        LVAEConfig(
            architecture="LVAE",
            input_shape=(24, 24),
            z_dims=[8, 8],
            downsampling=[[2, 2], [2, 2]],
        )
    with pytest.raises(ValueError):
        LVAEConfig(
            architecture="LVAE",
            input_shape=(12, 12),
            z_dims=[8, 8],
            downsampling=[[1, 1], [1, 1]],
        )
    with pytest.raises(ValueError):
        LVAEConfig(
            architecture="LVAE",
            input_shape=(8, 64, 64),
            z_dims=[8, 8],
            encoder_conv_strides=[1, 2, 2],
            decoder_conv_strides=[2, 2],
            downsampling=[[0, 1, 1], [0, 1, 1]],
        )


def test_stem_head_options():
    """Test that stem, head, padding and checkpoint options accept COSDD values."""
    config = LVAEConfig(
        architecture="LVAE",
        in_channels=3,
        encoder_conv_padding_mode="replicate",
        decoder_head="conv1x1",
        predict_logvar=False,
        spatial_pad="multiple_of_downsample",
        checkpointed=True,
    )

    assert config.in_channels == 3
    assert config.get_num_input_channels() == 3
    assert config.encoder_conv_padding_mode == "replicate"
    assert config.decoder_head == "conv1x1"
    assert config.spatial_pad == "multiple_of_downsample"
    assert config.checkpointed is True


def test_decoder_head_rejects_invalid():
    """Test that unknown heads and invalid head, channel or padding sets fail."""
    with pytest.raises(ValueError):
        LVAEConfig(architecture="LVAE", decoder_head="linear")
    with pytest.raises(ValueError):
        LVAEConfig(architecture="LVAE", decoder_head="conv1x1")
    with pytest.raises(ValueError):
        LVAEConfig(architecture="LVAE", in_channels=3, multiscale_count=2)
    with pytest.raises(ValueError):
        LVAEConfig(
            architecture="LVAE",
            spatial_pad="multiple_of_downsample",
            multiscale_count=2,
        )


def test_parameters_wrong_values_by_assigment():
    """Test that wrong values are not accepted through assignment."""
    model_params = {
        "architecture": "LVAE",
        "z_dims": (128, 128, 128),
        "multiscale_count": 2,
        "n_filters": 32,
    }
    model = LVAEConfig(**model_params)

    # z_dims
    model.z_dims = model_params["z_dims"]
    with pytest.raises(ValueError):
        model.depth = -1

    # number of channels
    model.n_filters = model_params["n_filters"]
    with pytest.raises(ValueError):
        model.n_filters = 2


def test_get_num_channels():
    """Channel getters return a single input channel and `output_channels`."""
    config = LVAEConfig(architecture="LVAE", output_channels=3)

    assert config.get_num_input_channels() == 1
    assert config.get_num_output_channels() == 3


def test_small_input_shape_requires_downsampling():
    """Test that XY sizes below 64 are only accepted with a ``downsampling``."""
    with pytest.raises(ValueError):
        LVAEConfig(architecture="LVAE", input_shape=(16, 16), z_dims=[8, 8])

    LVAEConfig(
        architecture="LVAE",
        input_shape=(16, 16),
        z_dims=[8, 8],
        downsampling=[[1, 1], [1, 1]],
    )
