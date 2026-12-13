import numpy as np
import pytest

from careamics.metrics import (
    compute_image_metrics,
    mean_and_standard_error,
    range_invariant_psnr,
)

METRIC_NAMES = {"range_invariant_psnr", "ssim", "ms_ssim", "micro_ssim", "micro_ms3im"}


def create_images(
    shapes: list[tuple[int, ...]],
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    rng = np.random.default_rng(42)
    targets, predictions = [], []
    for shape in shapes:
        gt = 50 + np.zeros(shape, dtype=np.float32)
        for ch in range(shape[0]):
            for _ in range(30):
                y = rng.integers(0, shape[1] - 32)
                x = rng.integers(0, shape[2] - 32)
                gt[ch, y : y + 32, x : x + 32] += rng.integers(10, 100)
        gt += rng.normal(0, 2, size=shape).astype(np.float32)
        targets.append(gt)
        predictions.append(gt + rng.normal(0, 10, size=shape).astype(np.float32))
    return predictions, targets


def test_compute_image_metrics_images_of_different_sizes():
    shapes = [(2, 192, 192), (2, 256, 200), (2, 200, 256)]
    predictions, targets = create_images(shapes)

    metrics = compute_image_metrics(predictions, targets)

    assert set(metrics) == METRIC_NAMES
    for values in metrics.values():
        assert values.shape == (len(shapes), 2)
        assert np.all(np.isfinite(values))

    for i, (pred, tar) in enumerate(zip(predictions, targets, strict=True)):
        np.testing.assert_allclose(
            metrics["range_invariant_psnr"][i],
            range_invariant_psnr(pred[None], tar[None])[0],
        )


def test_compute_image_metrics_stacked_array():
    predictions, targets = create_images([(1, 192, 192)] * 2)

    from_list = compute_image_metrics(predictions, targets)
    from_array = compute_image_metrics(np.stack(predictions), np.stack(targets))

    for name in METRIC_NAMES:
        np.testing.assert_allclose(from_list[name], from_array[name])


def test_compute_image_metrics_different_lengths():
    predictions, targets = create_images([(1, 192, 192)] * 2)

    with pytest.raises(ValueError):
        compute_image_metrics(predictions, targets[:1])


@pytest.mark.parametrize("shape", [(192, 192), (1, 8, 192, 192)])
def test_compute_image_metrics_invalid_shape(shape):
    images = [np.ones(shape)]

    with pytest.raises(ValueError):
        compute_image_metrics(images, images)


def test_mean_and_standard_error():
    values = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 60.0]])

    mean, standard_error = mean_and_standard_error(values)

    np.testing.assert_allclose(mean, [2.0, 30.0])
    np.testing.assert_allclose(
        standard_error, np.std(values, axis=0, ddof=1) / np.sqrt(3)
    )
