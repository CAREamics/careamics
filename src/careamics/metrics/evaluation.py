"""Evaluation of predicted images against ground truth images."""

from collections.abc import Sequence

import numpy as np
from microssim import MicroMS3IM, MicroSSIM
from numpy.typing import NDArray

from .psnr import range_invariant_psnr
from .ssim import ms_ssim, ssim


def compute_image_metrics(
    predictions: Sequence[NDArray] | NDArray,
    targets: Sequence[NDArray] | NDArray,
) -> dict[str, NDArray]:
    """Compute image quality metrics for each image and channel.

    The metrics are those used to evaluate MicroSplit:

    - `range_invariant_psnr`: range-invariant PSNR, see `range_invariant_psnr`.
    - `ssim`: SSIM, see `ssim`.
    - `ms_ssim`: multiscale SSIM, see `ms_ssim`.
    - `micro_ssim`: MicroSSIM.
    - `micro_ms3im`: MicroMS3IM.

    MicroSSIM and MicroMS3IM are fitted for each channel on all images before scoring
    each image, the other metrics are computed on each image independently. Images
    should be whole images rather than patches, as metric values depend on the
    extent of the image.

    Use `mean_and_standard_error` to summarize the returned values.

    Parameters
    ----------
    predictions : sequence of numpy.ndarray or numpy.ndarray
        Predicted 2D images, each of shape (C, Y, X). Images may differ in size. A
        single array of shape (N, C, Y, X) is also accepted.
    targets : sequence of numpy.ndarray or numpy.ndarray
        Ground truth images, with the same shapes as `predictions`.

    Returns
    -------
    dict of {str: numpy.ndarray}
        Metric values, each of shape (N, C), indexed by metric name.

    Raises
    ------
    ValueError
        If the numbers of predictions and targets differ, or if an image does not
        have shape (C, Y, X).
    """
    if len(predictions) != len(targets):
        raise ValueError(
            f"Got {len(predictions)} predictions and {len(targets)} targets."
        )
    predictions = [np.asarray(pred, dtype=np.float64) for pred in predictions]
    targets = [np.asarray(tar, dtype=np.float64) for tar in targets]
    for pred, tar in zip(predictions, targets, strict=True):
        if pred.shape != tar.shape or tar.ndim != 3:
            raise ValueError(
                f"Each prediction and target must have the same shape (C, Y, X), got "
                f"{pred.shape} and {tar.shape}."
            )

    metrics: dict[str, NDArray] = {
        name: np.stack(
            [
                metric_fn(pred[None], tar[None])[0]
                for pred, tar in zip(predictions, targets, strict=True)
            ]
        )
        for name, metric_fn in (
            ("range_invariant_psnr", range_invariant_psnr),
            ("ssim", ssim),
            ("ms_ssim", ms_ssim),
        )
    }
    metrics["micro_ssim"] = _micro_ssim_scores(MicroSSIM, predictions, targets)
    metrics["micro_ms3im"] = _micro_ssim_scores(MicroMS3IM, predictions, targets)
    return metrics


def mean_and_standard_error(values: NDArray) -> tuple[NDArray, NDArray]:
    """Compute the mean and standard error of the mean over images.

    The standard error is the sample standard deviation (`ddof=1`) divided by the
    square root of the number of images.

    Parameters
    ----------
    values : numpy.ndarray
        Metric values of shape (N, C), as returned by `compute_image_metrics`.

    Returns
    -------
    numpy.ndarray
        Mean of each channel, of shape (C,).
    numpy.ndarray
        Standard error of the mean of each channel, of shape (C,).
    """
    n_images = values.shape[0]
    mean = np.mean(values, axis=0)
    standard_error = np.std(values, axis=0, ddof=1) / np.sqrt(n_images)
    return mean, standard_error


def _micro_ssim_scores(
    metric_type: type[MicroSSIM] | type[MicroMS3IM],
    predictions: list[NDArray],
    targets: list[NDArray],
) -> NDArray:
    """Fit a MicroSSIM-type metric for each channel and score each image.

    Parameters
    ----------
    metric_type : type of microssim.MicroSSIM or microssim.MicroMS3IM
        Metric class to fit and score with.
    predictions : list of numpy.ndarray
        Predicted images, each of shape (C, Y, X).
    targets : list of numpy.ndarray
        Ground truth images, each of shape (C, Y, X).

    Returns
    -------
    numpy.ndarray
        Scores of shape (N, C).
    """
    n_channels = targets[0].shape[0]
    scores = np.zeros((len(targets), n_channels))
    for c in range(n_channels):
        targets_c = [tar[c] for tar in targets]
        predictions_c = [pred[c] for pred in predictions]
        metric = metric_type()
        metric.fit(targets_c, predictions_c)
        for i, (tar, pred) in enumerate(zip(targets_c, predictions_c, strict=True)):
            scores[i, c] = metric.score(tar, pred)
    return scores
