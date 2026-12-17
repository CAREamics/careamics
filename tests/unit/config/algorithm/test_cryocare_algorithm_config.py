"""Tests for the CryoCARE algorithm configuration."""

import pytest

from careamics.config.algorithms import CryoCAREAlgorithm
from careamics.config.algorithms.cryocare_algorithm_config import (
    CRYOCARE_LEARNING_RATE,
)
from careamics.config.lightning.optimizer_configs import OptimizerConfig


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
