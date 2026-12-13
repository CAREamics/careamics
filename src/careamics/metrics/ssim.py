"""SSIM-based metrics computed for each sample and channel."""

import numpy as np
import torch
from numpy.typing import NDArray
from skimage.metrics import structural_similarity
from torch import Tensor
from torchmetrics.functional.image import (
    multiscale_structural_similarity_index_measure,
)

from .psnr import _normalise_range, _to_float_tensors


def ssim(prediction: NDArray | Tensor, target: NDArray | Tensor) -> NDArray:
    """Compute the SSIM of each sample and channel.

    SSIM is computed with `skimage.metrics.structural_similarity`, using the target's
    max - min of each sample and channel as data range. 3D images are evaluated as
    volumes.

    Parameters
    ----------
    prediction : numpy.ndarray or torch.Tensor
        Predicted images of shape (B, C, (Z), Y, X).
    target : numpy.ndarray or torch.Tensor
        Ground truth images of shape (B, C, (Z), Y, X).

    Returns
    -------
    numpy.ndarray
        SSIM values of shape (B, C).
    """
    prediction_tensor, target_tensor = _to_float_tensors(prediction, target)
    prediction_arr = prediction_tensor.detach().cpu().numpy().astype(np.float64)
    target_arr = target_tensor.detach().cpu().numpy().astype(np.float64)

    n_samples, n_channels = target_arr.shape[:2]
    values = np.zeros((n_samples, n_channels))
    for b in range(n_samples):
        for c in range(n_channels):
            tar = target_arr[b, c]
            values[b, c] = structural_similarity(
                tar, prediction_arr[b, c], data_range=tar.max() - tar.min()
            )
    return values


def ms_ssim(
    prediction: NDArray | Tensor,
    target: NDArray | Tensor,
    range_invariant: bool = False,
) -> NDArray:
    """Compute the multiscale SSIM of each sample and channel.

    MS-SSIM is computed with torchmetrics, using the target's max - min of each sample
    and channel as data range. With the default five scales, Y and X must be larger
    than 160 pixels.

    In the range-invariant version, the target and prediction are zero-meaned and the
    prediction is rescaled by the least-squares factor that best matches the target,
    making the metric invariant to offsets and scalings of the prediction.

    Parameters
    ----------
    prediction : numpy.ndarray or torch.Tensor
        Predicted images of shape (B, C, Y, X).
    target : numpy.ndarray or torch.Tensor
        Ground truth images of shape (B, C, Y, X).
    range_invariant : bool, default=False
        Whether to compute the range-invariant MS-SSIM.

    Returns
    -------
    numpy.ndarray
        MS-SSIM values of shape (B, C).

    Raises
    ------
    ValueError
        If the inputs are not 2D images of shape (B, C, Y, X).
    """
    prediction_tensor, target_tensor = _to_float_tensors(prediction, target)
    if target_tensor.ndim != 4:
        raise ValueError(
            f"MS-SSIM is only available for 2D images of shape (B, C, Y, X), got "
            f"shape {tuple(target_tensor.shape)}."
        )

    if range_invariant:
        # rescaling is computed for each sample and channel independently
        target_tensor, prediction_tensor = _normalise_range(
            target_tensor, prediction_tensor
        )

    n_samples, n_channels = target_tensor.shape[:2]
    values = np.zeros((n_samples, n_channels))
    with torch.no_grad():
        for b in range(n_samples):
            for c in range(n_channels):
                tar = target_tensor[b : b + 1, c : c + 1]
                pred = prediction_tensor[b : b + 1, c : c + 1]
                values[b, c] = multiscale_structural_similarity_index_measure(
                    pred, tar, data_range=(tar.max() - tar.min()).item()
                ).item()
    return values
