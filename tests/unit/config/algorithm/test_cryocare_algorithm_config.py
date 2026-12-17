"""Tests for the CryoCARE algorithm configuration."""

import pytest

from careamics.config.algorithms import CryoCAREAlgorithm
from careamics.config.algorithms.cryocare_algorithm_config import (
    CRYOCARE_LEARNING_RATE,
    CRYOCARE_REDUCE_LR_PARAMETERS,
)
from careamics.config.lightning.optimizer_configs import (
    LrSchedulerConfig,
    OptimizerConfig,
)


def test_default_optimizer() -> None:
    """Default to Adam with the reference learning rate."""
    algorithm = CryoCAREAlgorithm()

    assert algorithm.optimizer.name == "Adam"
    assert algorithm.optimizer.parameters == {"lr": CRYOCARE_LEARNING_RATE}


@pytest.mark.parametrize("name", ["Adam", "Adamax", "AdamW"])
def test_learning_rate_kept_with_other_parameters(name: str) -> None:
    """Keep the reference learning rate when other parameters are specified."""
    algorithm = CryoCAREAlgorithm(
        optimizer={"name": name, "parameters": {"weight_decay": 1e-5}}
    )

    assert algorithm.optimizer.name == name
    assert algorithm.optimizer.parameters == {
        "lr": CRYOCARE_LEARNING_RATE,
        "weight_decay": 1e-5,
    }


def test_user_learning_rate_is_kept() -> None:
    """Use the learning rate specified by the user."""
    algorithm = CryoCAREAlgorithm(
        optimizer=OptimizerConfig(name="Adam", parameters={"lr": 1e-3})
    )

    assert algorithm.optimizer.parameters["lr"] == 1e-3


def test_learning_rate_kept_on_assignment() -> None:
    """Keep the reference learning rate when assigning a new optimizer."""
    algorithm = CryoCAREAlgorithm()
    algorithm.optimizer = OptimizerConfig(name="Adamax")

    assert algorithm.optimizer.parameters["lr"] == CRYOCARE_LEARNING_RATE


def test_default_lr_scheduler() -> None:
    """Default to ReduceLROnPlateau with the reference parameters."""
    algorithm = CryoCAREAlgorithm()

    assert algorithm.lr_scheduler.name == "ReduceLROnPlateau"
    assert algorithm.lr_scheduler.parameters == CRYOCARE_REDUCE_LR_PARAMETERS


def test_reduce_lr_parameters_merged() -> None:
    """Keep unspecified reference parameters and use the specified ones."""
    algorithm = CryoCAREAlgorithm(
        lr_scheduler={
            "name": "ReduceLROnPlateau",
            "parameters": {"patience": 5, "min_lr": 1e-6},
        }
    )

    assert algorithm.lr_scheduler.parameters == {
        "factor": 0.5,
        "patience": 5,
        "threshold": 0.0,
        "min_lr": 1e-6,
    }


def test_reduce_lr_parameters_kept_on_assignment() -> None:
    """Keep the reference parameters when assigning a new scheduler."""
    algorithm = CryoCAREAlgorithm()
    algorithm.lr_scheduler = LrSchedulerConfig(name="ReduceLROnPlateau")

    assert algorithm.lr_scheduler.parameters == CRYOCARE_REDUCE_LR_PARAMETERS


def test_step_lr_parameters_unchanged() -> None:
    """Do not add reference parameters to other schedulers."""
    algorithm = CryoCAREAlgorithm(
        lr_scheduler={"name": "StepLR", "parameters": {"step_size": 10}}
    )

    assert algorithm.lr_scheduler.parameters == {"step_size": 10}
