"""Configuration for CryoCARE."""

from careamics.config.algorithms import CryoCAREAlgorithm
from careamics.config.data import CryoCAREDataConfig

from .configuration import Configuration


class CryoCAREConfiguration(Configuration[CryoCAREAlgorithm, CryoCAREDataConfig]):
    """CryoCARE-specific top-level configuration."""
