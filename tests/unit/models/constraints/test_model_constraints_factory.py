from types import SimpleNamespace

import pytest

from careamics.config.algorithms import (
    CAREAlgorithm,
    CryoCAREAlgorithm,
    HDNAlgorithm,
    MicroSplitAlgorithm,
    N2NAlgorithm,
    N2VAlgorithm,
    SegAlgorithm,
)
from careamics.config.architectures import LVAEConfig, UNetConfig
from careamics.models.constraints import (
    CryoCAREUNetConstraints,
    HDNConstraints,
    MicroSplitConstraints,
    SegUNetConstraints,
    UNetConstraints,
    get_model_constraints,
)


@pytest.mark.parametrize("algorithm", [N2NAlgorithm, N2VAlgorithm, CAREAlgorithm])
def test_get_model_constraints_unet(algorithm):
    """UNet configs are dispatched to `UNetConstraints`."""
    constraints = get_model_constraints(
        algorithm(model=UNetConfig(architecture="UNet"))
    )
    assert isinstance(constraints, UNetConstraints)


def test_get_model_constraints_seg_unet():
    """Seg configs are dispatched to `SegUNetConstraints`."""
    constraints = get_model_constraints(
        SegAlgorithm(
            model=UNetConfig(
                architecture="UNet",
                num_classes=2,
                independent_channels=False,
            )
        )
    )
    assert isinstance(constraints, SegUNetConstraints)


def test_get_model_constraints_cryocare_unet():
    """cryoCARE configs are dispatched to `CryoCAREUNetConstraints`."""
    constraints = get_model_constraints(CryoCAREAlgorithm())
    assert isinstance(constraints, CryoCAREUNetConstraints)


@pytest.mark.parametrize(
    "algorithm, expected_type",
    [(HDNAlgorithm, HDNConstraints), (MicroSplitAlgorithm, MicroSplitConstraints)],
)
def test_get_model_constraints_lvae(algorithm, expected_type):
    """LVAE configs are dispatched to their algorithm-specific constraints."""
    constraints = get_model_constraints(
        algorithm(model=LVAEConfig(architecture="LVAE"))
    )
    assert isinstance(constraints, expected_type)


def test_get_model_constraints_unsupported_raises():
    """An unsupported architecture raises a `ValueError`."""
    with pytest.raises(ValueError, match="has no corresponding model"):
        get_model_constraints(SimpleNamespace(algorithm="Unknown", model="ViT"))
