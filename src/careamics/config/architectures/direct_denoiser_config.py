"""Direct denoiser configuration."""

from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class DirectDenoiserConfig(BaseModel):
    """Configuration of the COSDD direct denoiser."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    in_channels: int = Field(..., ge=1)
    """Number of colour channels. The network output has the same number."""

    n_filters: int = Field(..., ge=1)
    """Number of channels in the hidden layers."""

    n_layers: int = Field(..., ge=1)
    """Number of bottom-up and top-down layers."""

    downsampling: list[list[int]]
    """Binary downsampling per layer and spatial axis, shape
    ``(n_layers, dimensions)`` with ``dimensions`` equal to 2 or 3. Entries are
    0 or 1."""

    checkpointed: bool = False
    """Whether even-indexed bottom-up and top-down layers are activation
    checkpointed. In training, their batch normalization statistics are then
    updated twice per step."""

    @model_validator(mode="after")
    def validate_downsampling(self) -> Self:
        """Validate the downsampling schedule against the number of layers.

        Returns
        -------
        Self
            The validated configuration.

        Raises
        ------
        ValueError
            If the number of rows is not ``n_layers``, if the rows do not share
            a length of 2 or 3, or if an entry is not 0 or 1.
        """
        if len(self.downsampling) != self.n_layers:
            raise ValueError(
                "downsampling must have one row per layer "
                f"(got {len(self.downsampling)} for {self.n_layers} layers)."
            )
        lengths = [len(row) for row in self.downsampling]
        if len(set(lengths)) != 1 or lengths[0] not in (2, 3):
            raise ValueError(
                "downsampling rows must have the same length, 2 or 3 "
                f"(got {lengths})."
            )
        if any(step not in (0, 1) for row in self.downsampling for step in row):
            raise ValueError(
                f"downsampling entries must be 0 or 1 (got {self.downsampling})."
            )
        return self
