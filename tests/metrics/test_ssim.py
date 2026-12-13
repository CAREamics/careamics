import numpy as np
import pytest
import torch
from skimage.metrics import structural_similarity

from careamics.metrics import ms_ssim, ssim


def create_toy_data(shape: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(42)
    gt = 50 + np.zeros(shape, dtype=np.float32)
    spatial = shape[2:]
    for b in range(shape[0]):
        for ch in range(shape[1]):
            for _ in range(30):
                corner = [rng.integers(0, s - s // 4) for s in spatial]
                region = tuple(
                    slice(c, c + s // 4) for c, s in zip(corner, spatial, strict=True)
                )
                gt[(b, ch, *region)] += rng.integers(10, 100)
    pred = gt + rng.normal(0, 10, size=shape).astype(np.float32)
    return gt, pred


@pytest.mark.parametrize("shape", [(2, 3, 64, 64), (2, 1, 16, 64, 64)])
def test_ssim_matches_skimage(shape):
    gt, pred = create_toy_data(shape)

    values = ssim(pred, gt)

    assert values.shape == shape[:2]
    for b in range(shape[0]):
        for ch in range(shape[1]):
            tar = gt[b, ch].astype(np.float64)
            expected = structural_similarity(
                tar,
                pred[b, ch].astype(np.float64),
                data_range=tar.max() - tar.min(),
            )
            np.testing.assert_allclose(values[b, ch], expected)


def test_ssim_perfect_prediction():
    gt, _ = create_toy_data((2, 2, 64, 64))

    np.testing.assert_allclose(ssim(gt, gt), 1.0)


def test_ms_ssim_perfect_prediction():
    gt, _ = create_toy_data((2, 2, 192, 192))

    np.testing.assert_allclose(ms_ssim(gt, gt), 1.0, atol=1e-5)
    np.testing.assert_allclose(ms_ssim(gt, gt, range_invariant=True), 1.0, atol=1e-5)


def test_ms_ssim_range_invariance():
    gt, pred = create_toy_data((2, 2, 192, 192))

    values = ms_ssim(pred, gt, range_invariant=True)
    values_affine = ms_ssim(0.5 * pred + 30, gt, range_invariant=True)
    values_plain_affine = ms_ssim(0.5 * pred + 30, gt)

    np.testing.assert_allclose(values, values_affine, atol=1e-4)
    assert np.all(values_plain_affine < values)


@pytest.mark.parametrize("range_invariant", [True, False])
def test_ms_ssim_sample_independence(range_invariant):
    """Test that each image is evaluated independently of the others in the batch."""
    gt, pred = create_toy_data((3, 2, 192, 192))
    gt[1] *= 5

    values = ms_ssim(torch.from_numpy(pred), gt, range_invariant=range_invariant)

    for b in range(gt.shape[0]):
        single = ms_ssim(
            pred[b : b + 1], gt[b : b + 1], range_invariant=range_invariant
        )
        np.testing.assert_allclose(values[b], single[0], atol=1e-6)


def test_ms_ssim_3d_error():
    gt, pred = create_toy_data((1, 1, 8, 192, 192))

    with pytest.raises(ValueError):
        ms_ssim(pred, gt)
