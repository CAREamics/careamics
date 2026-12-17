"""COSDD model utilities.

Ported from the COSDD reference implementation
(https://github.com/krulllab/COSDD, `models/utils.py`), MIT License,
Copyright (c) 2023 krulllab.
"""

from collections.abc import Sequence

import torch
from torch import nn
from torch.distributions import Categorical, MixtureSameFamily, Normal


class Rotate90(nn.Module):
    """Rotate an input tensor and its conditioning tensor by 90 degrees.

    Used by the autoregressive decoder to align the noise correlation axis with the
    last spatial axis.

    Parameters
    ----------
    k : int
        Number of times to rotate by 90 degrees.
    dims : Sequence of int
        Plane of rotation.
    """

    def __init__(self, k: int, dims: Sequence[int]) -> None:
        """Constructor.

        Parameters
        ----------
        k : int
            Number of times to rotate by 90 degrees.
        dims : Sequence of int
            Plane of rotation.
        """
        super().__init__()
        self.k = k
        self.dims = list(dims)

    def forward(
        self, x: torch.Tensor, s_code: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Rotate both tensors.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor.
        s_code : torch.Tensor
            Conditioning tensor.

        Returns
        -------
        tuple of (torch.Tensor, torch.Tensor)
            Rotated input and conditioning tensors.
        """
        x = torch.rot90(x, k=self.k, dims=self.dims)
        s_code = torch.rot90(s_code, k=self.k, dims=self.dims)
        return x, s_code


def sample_mixture_model(
    logweights: torch.Tensor, loc: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """Sample from a Gaussian mixture model.

    Parameters
    ----------
    logweights : torch.Tensor
        Log mixture weights, mixture components along the last axis.
    loc : torch.Tensor
        Component means, mixture components along the last axis.
    scale : torch.Tensor
        Component standard deviations, mixture components along the last axis.

    Returns
    -------
    torch.Tensor
        Samples, with the mixture axis removed.
    """
    px = MixtureSameFamily(Categorical(logits=logweights), Normal(loc, scale))
    return px.sample()
