"""Unit tests for CryoCAREamist."""

from pathlib import Path

import pytest
import torch

from careamics.config.configuration import Configuration
from careamics.config.cryocare_configuration import CryoCAREConfiguration
from careamics.config.factories import create_cryocare_config, create_n2v_config
from careamics.config.utils.configuration_io import save_configuration
from careamics.cryocareamist import CryoCAREamist


@pytest.fixture
def cryocare_config() -> CryoCAREConfiguration:
    """Minimal CryoCARE configuration."""
    return create_cryocare_config(
        experiment_name="cryo",
        data_type="array",
        axes="ZYX",
        patch_size=[16, 16, 16],
        batch_size=2,
    )


@pytest.fixture
def n2v_config() -> Configuration:
    """Minimal N2V configuration."""
    return create_n2v_config(
        experiment_name="n2v",
        data_type="array",
        axes="YX",
        patch_size=[32, 32],
        batch_size=2,
    )


def test_reject_checkpoint_without_algorithm_config(tmp_path: Path):
    """Test that a checkpoint without algorithm configuration is rejected."""
    checkpoint_path = tmp_path / "no_algorithm.ckpt"
    torch.save({"hyper_parameters": {}}, checkpoint_path)

    with pytest.raises(ValueError, match="does not contain a CAREamics algorithm"):
        CryoCAREamist(checkpoint_path=checkpoint_path, work_dir=tmp_path)


def test_accept_cryocare_config_file(
    tmp_path: Path, cryocare_config: CryoCAREConfiguration
):
    """Test that a CryoCARE configuration file is accepted and loaded."""
    config_path = save_configuration(cryocare_config, tmp_path / "config.yml")

    careamist = CryoCAREamist(config_path, work_dir=tmp_path)

    assert isinstance(careamist._careamist.config, CryoCAREConfiguration)


@pytest.mark.parametrize("as_file", [False, True])
def test_reject_non_cryocare_config(
    tmp_path: Path, n2v_config: Configuration, as_file: bool
):
    """Test that a configuration for another algorithm is rejected."""
    config: Configuration | Path = n2v_config
    if as_file:
        config = save_configuration(n2v_config, tmp_path / "config.yml")

    with pytest.raises(ValueError, match="'n2v' model, expected 'cryocare'"):
        CryoCAREamist(config, work_dir=tmp_path)
