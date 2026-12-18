"""Noise models config."""

from pathlib import Path
from typing import Annotated, Literal, Self, Union

import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PlainSerializer,
    PlainValidator,
    field_validator,
    model_validator,
)

from .serializers import array_to_json, to_numpy

# TODO: this is a temporary solution to serialize and deserialize array fields
# in pydantic models. Specifically, the aim is to enable saving and loading configs
# with such arrays to/from JSON files during, resp., training and evaluation.
Array = Annotated[
    np.ndarray,
    PlainSerializer(array_to_json, return_type=str),
    PlainValidator(to_numpy),
]
"""Annotated array type, used to serialize arrays or tensors to JSON strings
and deserialize them back to arrays."""


# TODO: add histogram-based noise model


# TODO I rogued added the following changes:
# - removed torch.Tensor as a type for the weights
# - removed the ConfigDict options `protected_namespace=()` and `extra="allow"`
class GaussianMixtureNMConfig(BaseModel):
    """Gaussian mixture noise model configuration.

    Weights can be loaded from a previously saved `.npz` file using the
    `from_npz` classmethod, which populates the `weight`, `min_signal`,
    `max_signal`, and `min_sigma` fields directly.
    """

    model_config = ConfigDict(
        validate_assignment=True,
        arbitrary_types_allowed=True,
    )

    model_type: Literal["GaussianMixtureNoiseModel"] = "GaussianMixtureNoiseModel"

    weight: Array | None = None
    """A [3*n_gaussian, n_coeff] sized array containing the values of the weights
    describing the GMM noise model, with each row corresponding to one
    parameter of each gaussian, namely [mean, standard deviation and weight].
    Specifically, rows are organized as follows:
    - first n_gaussian rows correspond to the means
    - next n_gaussian rows correspond to the weights
    - last n_gaussian rows correspond to the standard deviations
    If `weight=None`, the weight array is initialized using the `min_signal`
    and `max_signal` parameters."""

    n_gaussian: int = Field(default=1, ge=1)
    """Number of gaussians used for the GMM."""

    n_coeff: int = Field(default=2, ge=2)
    """Number of coefficients to describe the functional relationship between gaussian
    parameters and the signal. 2 implies a linear relationship, 3 implies a quadratic
    relationship and so on."""

    min_signal: float = Field(default=0.0, ge=0.0)
    """Minimum signal intensity expected in the image."""

    max_signal: float = Field(default=1.0, ge=0.0)
    """Maximum signal intensity expected in the image."""

    min_sigma: float = Field(default=200.0, ge=0.0)
    """Minimum value of `standard deviation` allowed in the GMM.
    All values of `standard deviation` below this are clamped to this value."""

    tol: float = Field(default=1e-10)
    """Tolerance used in the computation of the noise model likelihood."""

    channel_index: int | None = Field(default=None, ge=0)
    """The data channel index this noise model was trained on.
    Used to validate channel ordering when attaching to a multi-channel model."""

    @field_validator("weight")
    @classmethod
    def _validate_weight_is_finite(cls, weight: np.ndarray | None) -> np.ndarray | None:
        """Reject weights that contain NaN or Inf values.

        Parameters
        ----------
        weight : np.ndarray | None
            Weights of the noise model.

        Returns
        -------
        np.ndarray | None
            The validated weights.

        Raises
        ------
        ValueError
            If `weight` contains NaN or Inf values.
        """
        if weight is not None and not np.isfinite(weight).all():
            raise ValueError(
                "Noise model weights contain NaN or Inf values. The noise model "
                "training did not converge."
            )
        return weight

    @classmethod
    def from_npz(cls, path: Union[str, Path]) -> "GaussianMixtureNMConfig":
        """Load a trained Gaussian mixture noise model from a `.npz` file.

        Parameters
        ----------
        path : Union[str, Path]
            Path to the `.npz` file produced by `GaussianMixtureNoiseModel.save`.

        Returns
        -------
        GaussianMixtureNMConfig
            Configuration populated with weights and signal range from the file.
            `channel_index` is populated when present in the file.

        Raises
        ------
        ValueError
            If the path does not exist or does not point to a `.npz` file.
        """
        path = Path(path)
        if not path.exists():
            raise ValueError(f"Path {path} does not exist.")
        if path.suffix != ".npz":
            raise ValueError(f"Path {path} must point to a .npz file.")
        if not path.is_file():
            raise ValueError(f"Path {path} must point to a file.")
        params = np.load(path)
        weight_key = "trained_weight" if "trained_weight" in params else "weight"
        channel_index = (
            int(params["channel_index"]) if "channel_index" in params else None
        )
        return cls(
            weight=params[weight_key],
            min_signal=params["min_signal"].item(),
            max_signal=params["max_signal"].item(),
            min_sigma=params["min_sigma"].item(),
            channel_index=channel_index,
        )


# The noise model is given by a set of GMMs, one for each target
# e.g., 2 target channels, 2 noise models
class MultiChannelNMConfig(BaseModel):
    """Noise Model config aggregating noise models for single output channels.

    `noise_models[i]` is the noise model of output channel `i`.
    """

    model_config = ConfigDict(validate_assignment=True)
    noise_models: list[GaussianMixtureNMConfig]
    """List of noise models, one for each target channel."""

    @model_validator(mode="after")
    def _validate_channel_order(self) -> Self:
        """Validate that each stored `channel_index` matches its position.

        Returns
        -------
        Self
            Validated model instance.

        Raises
        ------
        ValueError
            If a noise model stores a `channel_index` that differs from its
            position in `noise_models`.
        """
        for pos, nm in enumerate(self.noise_models):
            if nm.channel_index is not None and nm.channel_index != pos:
                raise ValueError(
                    f"Noise model at position {pos} has channel_index="
                    f"{nm.channel_index}. Channel order mismatch detected."
                )
        return self
