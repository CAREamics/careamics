"""Factory functions for lightning modules."""

from careamics.config import (
    CAREAlgorithm,
    CryoCAREAlgorithm,
    HDNAlgorithm,
    MicroSplitAlgorithm,
    N2NAlgorithm,
    N2VAlgorithm,
    SegAlgorithm,
)
from careamics.config.algorithms import COSDDAlgorithm
from careamics.config.algorithms.unet_algorithm_config import UNetBasedAlgorithm
from careamics.config.support import SupportedAlgorithm

from .care_module import CAREModule
from .cosdd_module import COSDDModule
from .cryocare_module import CryoCAREModule
from .hdn_module import HDNModule
from .microsplit_module import MicroSplitModule
from .n2v_module import N2VModule
from .seg_unet_module import SegModule

CAREamicsModuleCls = (
    type[N2VModule]
    | type[CAREModule]
    | type[CryoCAREModule]
    | type[HDNModule]
    | type[MicroSplitModule]
    | type[SegModule]
    | type[COSDDModule]
)
CAREamicsModule = (
    N2VModule
    | CAREModule
    | CryoCAREModule
    | HDNModule
    | MicroSplitModule
    | SegModule
    | COSDDModule
)
CAREamicsAlgorithm = (
    UNetBasedAlgorithm
    | HDNAlgorithm
    | MicroSplitAlgorithm
    | CryoCAREAlgorithm
    | SegAlgorithm
    | COSDDAlgorithm
)


def create_module(algorithm_config: CAREamicsAlgorithm) -> CAREamicsModule:
    """
    Initialize the correct Lightning module from an algorithm config.

    Parameters
    ----------
    algorithm_config : CAREamicsAlgorithm
        The pydantic model with algorithm specific parameters.

    Returns
    -------
    CAREamicsModule
        A lightning module for running one of the algorithms supported by CAREamics.

    Raises
    ------
    NotImplementedError
        If the chosen algorithm is not yet supported.
    """
    if isinstance(algorithm_config, CryoCAREAlgorithm):
        return CryoCAREModule(algorithm_config)
    elif isinstance(algorithm_config, CAREAlgorithm | N2NAlgorithm):
        return CAREModule(algorithm_config)
    elif isinstance(algorithm_config, N2VAlgorithm):
        return N2VModule(algorithm_config)
    elif isinstance(algorithm_config, SegAlgorithm):
        return SegModule(algorithm_config)
    elif isinstance(algorithm_config, HDNAlgorithm):
        return HDNModule(algorithm_config)
    elif isinstance(algorithm_config, MicroSplitAlgorithm):
        return MicroSplitModule(algorithm_config)
    elif isinstance(algorithm_config, COSDDAlgorithm):
        return COSDDModule(algorithm_config)
    else:
        algorithm = algorithm_config.algorithm
        raise NotImplementedError(
            f"Support for {algorithm} has not been implemented yet."
        )


def get_module_cls(algorithm: SupportedAlgorithm) -> CAREamicsModuleCls:
    """
    Get the lightning module class for the specified `algorithm`.

    Parameters
    ----------
    algorithm : SupportedAlgorithm
        One of the algorithms supported by CAREamics, e.g. `"n2v"`.

    Returns
    -------
    CAREamicsModuleCls
        A Lightning module class for running the specified `algorithm`.

    Raises
    ------
    NotImplementedError
        If the chosen algorithm is not get supported.
    """
    algorithm = SupportedAlgorithm(algorithm)  # guard against string inputs
    match algorithm:
        case SupportedAlgorithm.CARE | SupportedAlgorithm.N2N:
            return CAREModule
        case SupportedAlgorithm.CRYOCARE:
            return CryoCAREModule
        case SupportedAlgorithm.N2V:
            return N2VModule
        case SupportedAlgorithm.SEG:
            return SegModule
        case SupportedAlgorithm.HDN:
            return HDNModule
        case SupportedAlgorithm.MICROSPLIT:
            return MicroSplitModule
        case SupportedAlgorithm.COSDD:
            return COSDDModule
        case _:
            raise NotImplementedError(
                f"Support for {algorithm.value} has not been implemented yet."
            )
