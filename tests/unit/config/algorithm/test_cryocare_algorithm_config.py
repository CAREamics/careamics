"""Tests for the CryoCARE algorithm configuration."""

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


def test_user_learning_rate_is_kept() -> None:
    """Use the learning rate specified by the user."""
    algorithm = CryoCAREAlgorithm(
        optimizer=OptimizerConfig(name="Adam", parameters={"lr": 1e-3})
    )

    assert algorithm.optimizer.parameters["lr"] == 1e-3
