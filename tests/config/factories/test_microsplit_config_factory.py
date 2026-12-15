import pytest

from careamics.config.algorithms import MicroSplitAlgorithm
from careamics.config.data import MicroSplitDataConfig
from careamics.config.data.patch_filter import MaxPatchFilterConfig
from careamics.config.factories import (
    create_advanced_microsplit_config,
    create_microsplit_config,
)
from careamics.config.losses import MicroSplitLossConfig
from careamics.config.microsplit_configuration import MicroSplitConfiguration

# TODO refactor similarly to https://github.com/CAREamics/careamics/pull/1005


class TestMicroSplitConfig:
    """Test the MicroSplit configuration factory."""

    def test_create_standard_config(self):
        """Test that a MicroSplit configuration can be created."""
        config = create_microsplit_config(
            experiment_name="test",
            data_type="array",
            axes="YX",
            patch_size=[64, 64],
            batch_size=8,
            n_channels_out=2,
        )
        assert isinstance(config, MicroSplitConfiguration)
        assert isinstance(config.algorithm_config, MicroSplitAlgorithm)
        assert isinstance(config.data_config, MicroSplitDataConfig)
        assert config.algorithm_config.loss.gaussian_likelihood_weight == pytest.approx(
            0.1
        )
        assert config.algorithm_config.loss.noise_model_likelihood_weight == 0.9

    def test_use_noise_model_false_configures_gaussian_likelihood(self):
        """Test that the simple noise-model switch configures a Gaussian loss."""
        config = create_advanced_microsplit_config(
            experiment_name="test",
            data_type="array",
            axes="YX",
            patch_size=[64, 64],
            batch_size=8,
            n_channels_out=2,
            use_noise_model=False,
        )
        assert config.algorithm_config.loss.gaussian_likelihood_weight == 1.0
        assert config.algorithm_config.loss.noise_model_likelihood_weight == 0.0
        assert config.algorithm_config.model.predict_logvar is True

    def test_multiscale_count_propagated(self):
        """Test that multiscale_count is set on both the model and data config."""
        config = create_advanced_microsplit_config(
            experiment_name="test",
            data_type="array",
            axes="YX",
            patch_size=[64, 64],
            batch_size=8,
            n_channels_out=2,
            multiscale_count=2,
        )
        assert config.algorithm_config.model.multiscale_count == 2
        assert config.data_config.multiscale_count == 2

    def test_loss_weights_propagated(self):
        """Test that the loss weights are set on the loss config."""
        loss = MicroSplitLossConfig(
            gaussian_likelihood_weight=0.3,
            noise_model_likelihood_weight=0.7,
        )
        config = create_advanced_microsplit_config(
            experiment_name="test",
            data_type="array",
            axes="YX",
            patch_size=[64, 64],
            batch_size=8,
            n_channels_out=2,
            loss=loss,
        )
        assert config.algorithm_config.loss.gaussian_likelihood_weight == 0.3
        assert config.algorithm_config.loss.noise_model_likelihood_weight == 0.7

    def test_predict_logvar_consistency(self):
        """Test that model and loss agree on predict_logvar.

        `predict_logvar=False` is only valid without the muSplit Gaussian likelihood
        (`gaussian_likelihood_weight=0`), i.e. for pure denoiSplit.
        """
        config = create_advanced_microsplit_config(
            experiment_name="test",
            data_type="array",
            axes="YX",
            patch_size=[64, 64],
            batch_size=8,
            n_channels_out=2,
            loss=MicroSplitLossConfig(
                gaussian_likelihood_weight=0.0,
                noise_model_likelihood_weight=1.0,
                predict_logvar=False,
            ),
        )
        assert config.algorithm_config.model.predict_logvar is False
        assert config.algorithm_config.loss.predict_logvar is False

    def test_loss_and_use_noise_model_are_mutually_exclusive(self):
        """Test that explicit loss settings cannot be combined with the switch."""
        with pytest.raises(ValueError, match="cannot be passed conjointly"):
            create_advanced_microsplit_config(
                experiment_name="test",
                data_type="array",
                axes="YX",
                patch_size=[64, 64],
                batch_size=8,
                n_channels_out=2,
                use_noise_model=True,
                loss=MicroSplitLossConfig(),
            )

    def test_num_epochs_and_num_steps(self):
        """Test that both num_epochs and num_steps can be set simultaneously."""
        config = create_advanced_microsplit_config(
            experiment_name="test",
            data_type="array",
            axes="YX",
            patch_size=[64, 64],
            batch_size=8,
            n_channels_out=2,
            num_epochs=25,
            num_steps=500,
        )
        assert config.training_config.trainer_params["max_epochs"] == 25
        assert config.training_config.trainer_params["limit_train_batches"] == 500

    def test_model_params_override(self):
        """Test that model_params overrides presets but not structural params."""
        config = create_advanced_microsplit_config(
            experiment_name="test",
            data_type="array",
            axes="YX",
            patch_size=[64, 64],
            batch_size=8,
            n_channels_out=2,
            model_params={
                "n_filters": 64,
                "analytical_kl": True,
                "encoder_first_conv_kernel": 5,
                "output_channels": 5,
            },
        )
        model = config.algorithm_config.model
        assert model.n_filters == 64
        assert model.analytical_kl is False
        assert model.encoder_first_conv_kernel == 3
        assert model.output_channels == 2

    def test_patch_filter_config_propagated(self):
        """Test that the created config has the patch filter."""
        patch_filter = MaxPatchFilterConfig(threshold=0.5)
        config = create_advanced_microsplit_config(
            experiment_name="test",
            data_type="array",
            axes="YX",
            patch_size=[64, 64],
            batch_size=8,
            output_channels=2,
            patch_filter_config=patch_filter,
        )
        assert config.data_config.patch_filter == patch_filter


def _base_config() -> MicroSplitConfiguration:
    """Build a valid MicroSplit configuration for cross-validation tests."""
    return create_advanced_microsplit_config(
        experiment_name="test",
        data_type="array",
        axes="YX",
        patch_size=[64, 64],
        batch_size=8,
        n_channels_out=2,
        multiscale_count=1,
    )


def test_normalization_none_rejected():
    """Test that MicroSplit rejects disabled normalization (issue #1015)."""
    with pytest.raises(ValueError, match="requires normalized inputs"):
        create_advanced_microsplit_config(
            experiment_name="test",
            data_type="array",
            axes="YX",
            patch_size=[64, 64],
            batch_size=8,
            n_channels_out=2,
            multiscale_count=1,
            use_noise_model=False,
            normalization="none",
        )


def test_alpha_ranges_must_match_n_channels_out():
    """Test that one alpha range per output channel is required."""
    with pytest.raises(ValueError, match="must match the number of"):
        create_advanced_microsplit_config(
            experiment_name="test",
            data_type="array",
            axes="YX",
            patch_size=[64, 64],
            batch_size=8,
            n_channels_out=2,
            multiscale_count=1,
            use_noise_model=False,
            alpha_ranges=[(0.0, 1.0)],
        )


def test_multiscale_mismatch_rejected():
    """Test that the model and data multiscale_count must agree."""
    base = _base_config()
    mismatched_data = base.data_config.model_copy(update={"multiscale_count": 3})
    with pytest.raises(ValueError, match="multiscale_count"):
        MicroSplitConfiguration(
            experiment_name="test",
            algorithm_config=base.algorithm_config,
            data_config=mismatched_data,
            training_config=base.training_config,
        )


def test_input_shape_must_match_patch_size():
    """Test that the model input_shape must equal the data patch size."""
    base = _base_config()
    mismatched_model = base.algorithm_config.model.model_copy(
        update={"input_shape": (128, 128)}
    )
    algo = base.algorithm_config.model_copy(update={"model": mismatched_model})
    with pytest.raises(ValueError, match="must match the data"):
        MicroSplitConfiguration(
            experiment_name="test",
            algorithm_config=algo,
            data_config=base.data_config,
            training_config=base.training_config,
        )
