"""MicroSplit model constraints."""

from careamics.config.architectures import LVAEConfig

from .lvae_constraints import LVAEConstraints


class MicroSplitConstraints(LVAEConstraints):
    """MicroSplit model constraints on input/output tensors spatial shape and channels.

    Parameters
    ----------
    model_config : LVAEConfig
        The LVAE model configuration from which to derive constraints.
    """

    def __init__(self, model_config: LVAEConfig) -> None:
        """Constructor.

        Parameters
        ----------
        model_config : LVAEConfig
            The LVAE model configuration from which to derive constraints.
        """
        super().__init__(model_config)

    def validate_input_channels(self, n_channels: int) -> None:
        """Validate the number of input channels against the model constraints.

        No-op for MicroSplit: the model input is synthesized from the source data
        (e.g. by summing the target channels and stacking lateral context inputs), so
        the channel count of the source data does not correspond to the model's
        number of input channels.

        Parameters
        ----------
        n_channels : int
            The number of channels in the input tensor to validate.
        """
