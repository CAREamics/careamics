"""HDN model constraints."""

from careamics.config.architectures import LVAEConfig

from .lvae_constraints import LVAEConstraints


class HDNConstraints(LVAEConstraints):
    """HDN model constraints on input/output tensors spatial shape and channels.

    Input, output and (in supervised mode) target channels must all match the number
    of channels of the model.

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

        Parameters
        ----------
        n_channels : int
            The number of channels in the input tensor to validate.

        Raises
        ------
        ValueError
            If the number of input channels does not match the model's number of
            input channels.
        """
        if n_channels != self.model_config.in_channels:
            raise ValueError(
                f"Number of channels in input image ({n_channels}) does not match the "
                f"number of input channels expected by the model configuration "
                f"({self.model_config.in_channels}). Use the `channels` parameter to "
                f"specify a subset of channels, or adjust the number of input channels "
                f"in the configuration to match your data."
            )
