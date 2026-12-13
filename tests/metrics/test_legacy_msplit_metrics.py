"""Equivalence of `careamics.metrics` with the metrics of the MicroSplit paper."""

import numpy as np

from careamics.lvae_training.metrics import (
    RangeInvariantPsnr,
    compute_stats,
    range_invariant_multiscale_ssim,
)
from careamics.metrics import compute_image_metrics, ms_ssim, range_invariant_psnr


def create_images(n_images: int, n_channels: int) -> tuple[np.ndarray, np.ndarray]:
    """Create targets and offset, rescaled and noisy predictions of shape NCYX."""
    rng = np.random.default_rng(0)
    shape = (n_images, n_channels, 192, 192)
    gt = rng.gamma(2, 50, size=shape).astype(np.float32)
    gt *= rng.uniform(0.3, 3, size=(n_images, n_channels, 1, 1)).astype(np.float32)
    pred = 0.7 * gt + 20 + rng.normal(0, 15, size=shape).astype(np.float32)
    return pred, gt


def test_range_invariant_psnr():
    pred, gt = create_images(4, 2)

    values = range_invariant_psnr(pred, gt)

    for b in range(pred.shape[0]):
        for ch in range(pred.shape[1]):
            expected = RangeInvariantPsnr(gt[b : b + 1, ch], pred[b : b + 1, ch])
            np.testing.assert_allclose(values[b, ch], expected.item(), atol=1e-4)


def test_range_invariant_ms_ssim():
    pred, gt = create_images(3, 2)

    values = ms_ssim(pred, gt, range_invariant=True)

    for b in range(pred.shape[0]):
        for ch in range(pred.shape[1]):
            expected = range_invariant_multiscale_ssim(
                gt[b : b + 1, ch], pred[b : b + 1, ch]
            )
            np.testing.assert_allclose(values[b, ch], expected, atol=1e-4)


def test_compute_stats():
    pred, gt = create_images(3, 2)

    metrics = compute_image_metrics(pred, gt)
    # legacy inputs are channel last
    legacy = compute_stats(
        list(np.moveaxis(gt, 1, -1)), list(np.moveaxis(pred, 1, -1)), verbose=False
    )

    name_pairs = {
        "range_invariant_psnr": "rangeinvpsnr",
        "ssim": "ssim",
        "ms_ssim": "msssim",
        "micro_ssim": "microssim",
        "micro_ms3im": "ms3im",
    }
    for name, legacy_name in name_pairs.items():
        legacy_means = [mean for mean, _ in legacy[legacy_name]]
        # legacy PSNR means are rounded to two decimals
        atol = 5e-3 if name == "range_invariant_psnr" else 1e-4
        np.testing.assert_allclose(
            metrics[name].mean(axis=0), legacy_means, atol=atol, err_msg=name
        )
