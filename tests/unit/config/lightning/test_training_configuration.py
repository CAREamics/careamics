import itertools
from dataclasses import asdict
from types import SimpleNamespace

import pytest
from lightning.pytorch.callbacks import ModelCheckpoint

from careamics.config.lightning.training_configuration import (
    SelfSupervisedCheckpointing,
    SupervisedCheckpointing,
    TrainingConfig,
    default_training_dict,
    default_training_factory,
)


@pytest.mark.parametrize(
    "preset", [SupervisedCheckpointing(), SelfSupervisedCheckpointing()]
)
def test_checkpoint_presets(preset):
    """Tests that the presets are valid parametrization for ModelCheckpoint."""
    ModelCheckpoint(**asdict(preset))


@pytest.mark.parametrize("algo", ["care", "n2n", "n2v"])
@pytest.mark.parametrize(
    "checkpoint_params",
    [
        None,
        {"save_top_k": 5},
    ],
)
def test_default_training_dict(algo, checkpoint_params):
    """Tests that the default training configuration can be created."""
    config = default_training_dict(
        algorithm=algo,
        checkpoint_params=checkpoint_params,
    )
    TrainingConfig(**config)


@pytest.mark.parametrize("algo", ["care", "n2n", "n2v", "hdn", "microsplit", "cosdd"])
def test_default_training_factory(algo):
    """Tests that the default training factory can be created."""
    validated_dict = {
        "algorithm_config": SimpleNamespace(
            algorithm=algo,
            monitor_metric="train_loss",
        )
    }

    config = default_training_factory(validated_dict)
    assert isinstance(config, TrainingConfig)

    # check the algorithm defaults
    if algo in ("care", "hdn", "microsplit", "cosdd"):
        assert config.checkpoint_params == asdict(SupervisedCheckpointing())
    else:
        assert config.checkpoint_params == asdict(SelfSupervisedCheckpointing())

    if algo in ("care", "microsplit"):
        assert config.early_stopping_params is not None
    else:
        assert config.early_stopping_params is None


@pytest.mark.parametrize(
    "param_name, exp_error",
    list(
        itertools.product(
            ["trainer_params", "checkpoint_params", "early_stopping_params"],
            [pytest.raises(ValueError, match="Unknown parameters")],
        )
    ),
)
def test_validation_params(param_name, exp_error):
    """Tests that invalid parameters raise a ValueError.

    This test covers Trainer, ModelCheckpoint and EarlyStopping parameters.
    """
    config = default_training_dict(
        algorithm="care",
        **{param_name: {"unknown_param": 42}},
    )
    with exp_error:
        TrainingConfig(**config)
