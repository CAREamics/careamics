"""Test-time augmentation derived from the training augmentations."""

from collections.abc import Callable, Sequence
from typing import Any, NamedTuple

import torch

from careamics.config.augmentations import (
    TiltAxisRandomRotate90Config,
    XYFlipConfig,
    XYRandomRotate90Config,
)

_TILT_ROT_DIMS = {"Z": (-2, -1), "Y": (-3, -1), "X": (-3, -2)}


class TTAVariant(NamedTuple):
    """Deterministic transform: rotation by `rot_k` x 90 degrees, then flip.

    Attributes
    ----------
    rot_k : int
        Number of 90 degree rotations in the plane given by `rot_dims`.
    flip_dim : int or None
        Dimension to flip after rotation, None for no flip.
    rot_dims : tuple of int
        Dimensions of the rotation plane, ``(-2, -1)`` by default.
    """

    rot_k: int
    flip_dim: int | None
    rot_dims: tuple[int, int] = (-2, -1)

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        """Apply the rotation and the optional flip.

        Parameters
        ----------
        tensor : torch.Tensor
            Tensor to transform.

        Returns
        -------
        torch.Tensor
            Transformed tensor.
        """
        tensor = torch.rot90(tensor, k=self.rot_k, dims=self.rot_dims)
        if self.flip_dim is not None:
            tensor = torch.flip(tensor, dims=[self.flip_dim])
        return tensor

    def inverse(self, tensor: torch.Tensor) -> torch.Tensor:
        """Undo the optional flip and the rotation.

        Parameters
        ----------
        tensor : torch.Tensor
            Transformed tensor.

        Returns
        -------
        torch.Tensor
            Tensor in the original orientation.
        """
        if self.flip_dim is not None:
            tensor = torch.flip(tensor, dims=[self.flip_dim])
        return torch.rot90(tensor, k=-self.rot_k, dims=self.rot_dims)


def get_tta_variants(augmentations: Sequence[Any]) -> list[TTAVariant]:
    """Get the deterministic transforms that the training augmentations can produce.

    `XYFlipConfig`, `XYRandomRotate90Config`, and `TiltAxisRandomRotate90Config`
    with a non-zero probability are used. Other augmentations are ignored.
    Tilt-axis rotation uses the plane perpendicular to the configured tilt axis.

    Parameters
    ----------
    augmentations : sequence of augmentation configurations
        Training augmentations.

    Returns
    -------
    list of TTAVariant
        TTA variants, the first one is the identity.
    """
    rot_ks = [0]
    rot_dims = (-2, -1)
    flip_dims: list[int] = []
    for aug in augmentations:
        if isinstance(aug, XYFlipConfig) and aug.p > 0:
            flip_dims = [dim for dim, on in ((-1, aug.flip_x), (-2, aug.flip_y)) if on]
        elif isinstance(aug, XYRandomRotate90Config) and aug.p > 0:
            rot_ks = [0, 1, 2, 3]
            rot_dims = (-2, -1)
        elif isinstance(aug, TiltAxisRandomRotate90Config) and aug.p > 0:
            rot_ks = [0, 1, 2, 3]
            rot_dims = _TILT_ROT_DIMS[aug.tilt_axis]

    # with rotations, a single flip axis already spans all dihedral transforms
    if len(rot_ks) > 1:
        flip_dims = flip_dims[:1]

    return [TTAVariant(k, None, rot_dims) for k in rot_ks] + [
        TTAVariant(k, dim, rot_dims) for dim in flip_dims for k in rot_ks
    ]


def predict_with_tta(
    model: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    variants: Sequence[TTAVariant],
) -> torch.Tensor:
    """Average the model outputs over the TTA variants of the input.

    Parameters
    ----------
    model : callable
        Model.
    x : torch.Tensor
        Input batch.
    variants : sequence of TTAVariant
        TTA variants.

    Returns
    -------
    torch.Tensor
        Mean of the inverse-transformed model outputs.
    """
    total = variants[0].inverse(model(variants[0].forward(x)))
    for variant in variants[1:]:
        total = total + variant.inverse(model(variant.forward(x)))
    return total / len(variants)
