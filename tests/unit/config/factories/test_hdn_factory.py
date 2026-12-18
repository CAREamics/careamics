import pytest

from careamics.config.algorithms import HDNAlgorithm
from careamics.config.factories import (
    create_advanced_hdn_config,
    create_hdn_config,
)
from careamics.config.hdn_configuration import HDNConfiguration
from careamics.config.losses import HDNLossConfig

# TODO refactor similarly to PR #1005 once it is merged
# https://github.com/CAREamics/careamics/pull/1005


class TestHDNConfig:
    """Test the HDN configuration factory."""

    def test_create_standard_config(self):
        """Test that an HDN configuration can be created."""
        config = create_hdn_config(
            experiment_name="test",
            data_type="array",
            axes="YX",
            patch_size=[64, 64],
            batch_size=8,
        )
        assert isinstance(config, HDNConfiguration)
        assert isinstance(config.algorithm_config, HDNAlgorithm)
        assert config.algorithm_config.model.architecture == "LVAE"

    def test_predict_logvar_from_noise_model(self):
        """Test that predict_logvar is enabled only without a noise model."""
        config = create_hdn_config(
            experiment_name="test",
            data_type="array",
            axes="YX",
            patch_size=[64, 64],
            batch_size=8,
        )
        assert config.algorithm_config.model.predict_logvar is True
        assert config.algorithm_config.loss.predict_logvar is True

    def test_explicit_loss_is_propagated(self):
        """Test that an explicit HDN loss config controls the model settings."""
        loss = HDNLossConfig(
            reconstruction_weight=0.5,
            kl_weight=0.25,
            predict_logvar=False,
            logvar_lowerbound=None,
        )
        config = create_advanced_hdn_config(
            experiment_name="test",
            data_type="array",
            axes="YX",
            patch_size=[64, 64],
            batch_size=8,
            loss=loss,
        )
        assert config.algorithm_config.loss == loss
        assert config.algorithm_config.model.predict_logvar is False

    def test_loss_and_use_noise_model_are_mutually_exclusive(self):
        """Test that explicit loss settings cannot be combined with the switch."""
        with pytest.raises(
            ValueError, match="Cannot jointly set `loss` and `use_noise_model`"
        ):
            create_advanced_hdn_config(
                experiment_name="test",
                data_type="array",
                axes="YX",
                patch_size=[64, 64],
                batch_size=8,
                use_noise_model=True,
                loss=HDNLossConfig(predict_logvar=False),
            )

    def test_default_optimizer(self):
        """Test the default HDN optimizer."""
        config = create_hdn_config(
            experiment_name="test",
            data_type="array",
            axes="YX",
            patch_size=[64, 64],
            batch_size=8,
        )
        assert config.algorithm_config.optimizer.name == "Adamax"
        assert config.algorithm_config.optimizer.parameters == {"lr": 3e-4}

    @pytest.mark.parametrize(
        "axes, n_channels, channels, expected",
        [
            ("YX", None, None, 1),
            ("CYX", 3, None, 3),
            ("CYX", None, [0, 2], 2),
        ],
    )
    def test_model_channels(self, axes, n_channels, channels, expected):
        """Test that the model channels are set from `n_channels` or `channels`."""
        config = create_advanced_hdn_config(
            experiment_name="test",
            data_type="array",
            axes=axes,
            patch_size=[64, 64],
            batch_size=8,
            n_channels=n_channels,
            channels=channels,
            model_params={"in_channels": 5, "output_channels": 5},
        )
        assert config.algorithm_config.model.in_channels == expected
        assert config.algorithm_config.model.output_channels == expected

    def test_simple_config_n_channels(self):
        """Test that the simple factory sets the model channels from `n_channels`."""
        config = create_hdn_config(
            experiment_name="test",
            data_type="array",
            axes="SCYX",
            patch_size=[64, 64],
            batch_size=8,
            n_channels=2,
        )
        assert config.algorithm_config.model.in_channels == 2
        assert config.algorithm_config.model.output_channels == 2

    def test_channel_axis_requires_n_channels(self):
        """Test that a channel axis requires `n_channels` or `channels`."""
        with pytest.raises(ValueError, match="must be specified"):
            create_hdn_config(
                experiment_name="test",
                data_type="array",
                axes="SCYX",
                patch_size=[64, 64],
                batch_size=8,
            )

    def test_no_aug(self):
        """Test no augmentation."""
        config = create_advanced_hdn_config(
            experiment_name="test",
            data_type="array",
            axes="YX",
            patch_size=[64, 64],
            batch_size=8,
            augmentations=[],
        )
        assert config.data_config.augmentations == []

    def test_num_epochs_and_num_steps(self):
        """Test that both num_epochs and num_steps can be set simultaneously."""
        config = create_advanced_hdn_config(
            experiment_name="test",
            data_type="array",
            axes="YX",
            patch_size=[64, 64],
            batch_size=8,
            num_epochs=25,
            num_steps=500,
        )
        assert config.training_config.trainer_params["max_epochs"] == 25
        assert config.training_config.trainer_params["limit_train_batches"] == 500

    def test_checkpointing_ranks_by_val_loss(self):
        """Test that HDN ranks checkpoints by `val_loss` but does not early stop."""
        config = create_hdn_config(
            experiment_name="test",
            data_type="array",
            axes="YX",
            patch_size=[64, 64],
            batch_size=8,
        )
        assert config.training_config.early_stopping_params is None
        assert config.training_config.checkpoint_params["monitor"] == "val_loss"
        assert config.training_config.checkpoint_params["save_top_k"] > 0

    def test_3d(self):
        """Test that a 3D HDN configuration can be created."""
        config = create_advanced_hdn_config(
            experiment_name="test",
            data_type="array",
            axes="ZYX",
            patch_size=[16, 64, 64],
            batch_size=2,
        )
        assert config.algorithm_config.model.is_3D()
        assert config.data_config.is_3D()

    def test_model_params_defaults(self):
        """Test that the HDN LVAE defaults are applied to the model."""
        config = create_advanced_hdn_config(
            experiment_name="test",
            data_type="array",
            axes="YX",
            patch_size=[64, 64],
            batch_size=8,
        )
        model = config.algorithm_config.model
        assert model.nonlinearity == "ReLU"
        assert model.encoder_dropout == 0.0
        assert model.n_filters == 32

    def test_model_params_override(self):
        """Test that model_params overrides the HDN defaults."""
        config = create_advanced_hdn_config(
            experiment_name="test",
            data_type="array",
            axes="YX",
            patch_size=[64, 64],
            batch_size=8,
            model_params={"nonlinearity": "ELU", "n_filters": 64},
        )
        model = config.algorithm_config.model
        assert model.nonlinearity == "ELU"
        assert model.n_filters == 64

    def test_analytical_kl_is_enabled(self):
        """Test that HDN always selects the analytical KL."""
        config = create_advanced_hdn_config(
            experiment_name="test",
            data_type="array",
            axes="YX",
            patch_size=[64, 64],
            batch_size=8,
        )
        assert config.algorithm_config.model.analytical_kl is True

    def test_topdown_normalize_factor_is_disabled(self):
        """Test that HDN always disables the top-down normalize factor."""
        config = create_advanced_hdn_config(
            experiment_name="test",
            data_type="array",
            axes="YX",
            patch_size=[64, 64],
            batch_size=8,
        )
        assert config.algorithm_config.model.enable_topdown_normalize_factor is False

    def test_encoder_first_conv_kernel_is_five(self):
        """Test that HDN always uses a 5x5 first bottom-up convolution."""
        config = create_advanced_hdn_config(
            experiment_name="test",
            data_type="array",
            axes="YX",
            patch_size=[64, 64],
            batch_size=8,
        )
        assert config.algorithm_config.model.encoder_first_conv_kernel == 5
