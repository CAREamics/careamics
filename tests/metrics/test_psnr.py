import numpy as np
import pytest
import torch
from skimage.metrics import peak_signal_noise_ratio
from torchmetrics import MetricCollection
from torchmetrics.image import PeakSignalNoiseRatio

from careamics.metrics import (
    SIPSNR,
    SampleSIPSNR,
    range_invariant_psnr,
)
from careamics.metrics.metrics import scale_invariant_psnr
from careamics.metrics.psnr import _normalise_range

# `scale_invariant_psnr` is deprecated but used as reference implementation
pytestmark = pytest.mark.filterwarnings(
    "ignore:scale_invariant_psnr is deprecated:DeprecationWarning"
)


def create_toy_data(shape):
    rng = np.random.default_rng(42)

    gt = 50 + np.zeros(shape, dtype=np.float32)
    for ch in range(shape[1]):
        intensity = rng.integers(40, 100)

        for _ in range(50):
            b = rng.integers(0, shape[0])
            x = rng.integers(0, shape[-2] - 20)
            y = rng.integers(0, shape[-1] - 20)

            if len(shape) == 5:
                z = rng.integers(0, shape[2] - 5)
                gt[b, ch, z : z + 5, x : x + 20, y : y + 20] += rng.integers(
                    0, intensity
                )
            else:
                gt[b, ch, x : x + 20, y : y + 20] += rng.integers(0, intensity)

    noisy = gt + rng.normal(0, 15, size=shape).astype(np.float32)
    noisy[noisy < 0] = 0

    return torch.from_numpy(gt), torch.from_numpy(noisy)


@pytest.mark.parametrize(
    "shape",
    [
        (1, 1, 64, 64),
        (2, 1, 64, 64),
        # channels
        (1, 3, 64, 64),
        (2, 3, 64, 64),
    ],
)
def test_fix_range_batch_independence(shape):

    gts, preds = create_toy_data(shape)

    # pass the whole batch
    gts_fixed, preds_fixed = _normalise_range(gts, preds)

    # individual images
    for i in range(shape[0]):

        # keep singleton dim
        gt_fixed, pred_fixed = _normalise_range(gts[[i]], preds[[i]])

        np.testing.assert_almost_equal(
            gt_fixed.numpy(), gts_fixed[[i]].numpy(), decimal=4
        )
        np.testing.assert_almost_equal(
            pred_fixed.numpy(), preds_fixed[[i]].numpy(), decimal=4
        )

    # error raised when not enough dimensions
    with pytest.raises(ValueError):
        _normalise_range(gts[0], preds[0])


@pytest.mark.parametrize(
    "shape, batch_size",
    [
        ((1, 1, 64, 64), 1),  # BC(Z)YX
        ((2, 1, 64, 64), 2),
        ((4, 1, 64, 64), 1),
        ((6, 1, 64, 64), 2),
        # channels
        ((1, 3, 64, 64), 1),
        ((2, 3, 64, 64), 2),
        ((4, 3, 64, 64), 1),
        ((6, 3, 64, 64), 2),
        # Z
        ((1, 1, 8, 64, 64), 1),
        ((2, 1, 8, 64, 64), 2),
        ((4, 1, 8, 64, 64), 1),
        ((6, 1, 8, 64, 64), 2),
        # Z + channels
        ((1, 3, 8, 64, 64), 1),
        ((2, 3, 8, 64, 64), 2),
        ((4, 3, 8, 64, 64), 1),
        ((6, 3, 8, 64, 64), 2),
    ],
)
def test_global_sipsnr(shape, batch_size):

    gts, preds = create_toy_data(shape)
    eps = torch.finfo(preds.dtype).eps

    # create batches
    batches = [
        (
            gts[i * batch_size : (i + 1) * batch_size],
            preds[i * batch_size : (i + 1) * batch_size],
        )
        for i in range(gts.shape[0] // batch_size)
    ]

    # expected value from skimage
    # for this we need to use the range adjusted images and the global data range
    gts_fixed, preds_fixed = _normalise_range(gts, preds)

    dims = tuple(range(2, len(shape)))
    gts_max = torch.amax(gts, dim=(0,) + dims)
    gts_min = torch.amin(gts, dim=(0,) + dims)
    data_range = gts_max - gts_min + eps

    expected_psnr_rng = np.mean(
        [
            [
                peak_signal_noise_ratio(
                    gts_fixed[i][c].numpy(),
                    preds_fixed[i][c].numpy(),
                    data_range=data_range[c].item(),
                )
                for c in range(shape[1])
            ]
            for i in range(gts.shape[0])
        ],
        axis=0,
    )

    # compute metrics over batches
    metrics = [SIPSNR(n_channels=shape[1], output_channel=i) for i in range(shape[1])]
    for gt_batch, pred_batch in batches:
        for metric in metrics:
            metric.update(pred_batch, gt_batch)

    sipsnr = [metric.compute() for metric in metrics]

    assert (metrics[0].glob_max == gts_max).all()
    assert (metrics[0].glob_min == gts_min).all()
    for i, s in enumerate(sipsnr):
        np.testing.assert_almost_equal(s.numpy(), expected_psnr_rng[i], decimal=4)

    # test averaging over channels
    avg_metrics = SIPSNR(n_channels=shape[1], output_channel=-1)
    for gt_batch, pred_batch in batches:
        avg_metrics.update(pred_batch, gt_batch)

    avg_sipsnr = avg_metrics.compute()
    expected_avg_psnr_rng = np.mean(expected_psnr_rng)
    np.testing.assert_almost_equal(avg_sipsnr.numpy(), expected_avg_psnr_rng, decimal=4)


@pytest.mark.parametrize(
    "shape, batch_size",
    [
        ((1, 1, 64, 64), 1),  # BC(Z)YX
        ((2, 1, 64, 64), 2),
        ((4, 1, 64, 64), 1),
        ((6, 1, 64, 64), 2),
        # channels
        ((1, 3, 64, 64), 1),
        ((2, 3, 64, 64), 2),
        ((4, 3, 64, 64), 1),
        ((6, 3, 64, 64), 2),
        # Z
        ((1, 1, 8, 64, 64), 1),
        ((2, 1, 8, 64, 64), 2),
        ((4, 1, 8, 64, 64), 1),
        ((6, 1, 8, 64, 64), 2),
        # Z + channels
        ((1, 3, 8, 64, 64), 1),
        ((2, 3, 8, 64, 64), 2),
        ((4, 3, 8, 64, 64), 1),
        ((6, 3, 8, 64, 64), 2),
    ],
)
def test_global_psnr(shape, batch_size):

    gts, preds = create_toy_data(shape)
    eps = torch.finfo(preds.dtype).eps

    # create batches
    batches = [
        (
            gts[i * batch_size : (i + 1) * batch_size],
            preds[i * batch_size : (i + 1) * batch_size],
        )
        for i in range(gts.shape[0] // batch_size)
    ]

    # expected value from skimage
    dims = tuple(range(2, len(shape)))
    gts_max = torch.amax(gts, dim=(0,) + dims)
    gts_min = torch.amin(gts, dim=(0,) + dims)
    data_range = gts_max - gts_min + eps

    expected_psnr_rng = np.mean(
        [
            [
                peak_signal_noise_ratio(
                    gts[i][c].numpy(),
                    preds[i][c].numpy(),
                    data_range=data_range[c].item(),
                )
                for c in range(shape[1])
            ]
            for i in range(gts.shape[0])
        ],
        axis=0,
    )

    # compute metrics over batches
    metrics = [
        SIPSNR(n_channels=shape[1], output_channel=i, use_scale_invariance=False)
        for i in range(shape[1])
    ]
    for gt_batch, pred_batch in batches:
        for metric in metrics:
            metric.update(pred_batch, gt_batch)

    sipsnr = [metric.compute() for metric in metrics]

    assert (metrics[0].glob_max == gts_max).all()
    assert (metrics[0].glob_min == gts_min).all()
    for i, s in enumerate(sipsnr):
        np.testing.assert_almost_equal(s.numpy(), expected_psnr_rng[i], decimal=4)

    # test averaging over channels
    avg_metrics = SIPSNR(
        n_channels=shape[1], output_channel=-1, use_scale_invariance=False
    )
    for gt_batch, pred_batch in batches:
        avg_metrics.update(pred_batch, gt_batch)

    avg_sipsnr = avg_metrics.compute()
    expected_avg_psnr_rng = np.mean(expected_psnr_rng)
    np.testing.assert_almost_equal(avg_sipsnr.numpy(), expected_avg_psnr_rng, decimal=4)


@pytest.mark.parametrize(
    "shape, batch_size",
    [
        ((1, 1, 64, 64), 1),  # BC(Z)YX
        ((2, 1, 64, 64), 2),
        ((4, 1, 64, 64), 1),
        ((6, 1, 64, 64), 2),
        # channels
        ((1, 3, 64, 64), 1),
        ((2, 3, 64, 64), 2),
        ((4, 3, 64, 64), 1),
        ((6, 3, 64, 64), 2),
        # Z
        ((1, 1, 8, 64, 64), 1),
        ((2, 1, 8, 64, 64), 2),
        ((4, 1, 8, 64, 64), 1),
        ((6, 1, 8, 64, 64), 2),
        # Z + channels
        ((1, 3, 8, 64, 64), 1),
        ((2, 3, 8, 64, 64), 2),
        ((4, 3, 8, 64, 64), 1),
        ((6, 3, 8, 64, 64), 2),
    ],
)
def test_sample_sipsnr(shape, batch_size):

    gts, preds = create_toy_data(shape)
    eps = torch.finfo(preds.dtype).eps

    # create batches
    batches = [
        (
            gts[i * batch_size : (i + 1) * batch_size],
            preds[i * batch_size : (i + 1) * batch_size],
        )
        for i in range(gts.shape[0] // batch_size)
    ]

    # expected value from skimage
    # for this we need to use the range adjusted images and the local data ranges
    gts_fixed, preds_fixed = _normalise_range(gts, preds)

    dims = tuple(range(2, len(shape)))
    gts_max = torch.amax(gts, dim=dims)  # min/max along spatial dims
    gts_min = torch.amin(gts, dim=dims)
    data_range = gts_max - gts_min + eps

    expected_psnr_skimage = np.mean(
        [
            [
                peak_signal_noise_ratio(
                    gts_fixed[i][c].numpy(),
                    preds_fixed[i][c].numpy(),
                    data_range=data_range[i][c].item(),  # local data range
                )
                for c in range(shape[1])
            ]
            for i in range(gts.shape[0])
        ],
        axis=0,
    )
    expected_sipsnr_original = np.mean(
        [
            [
                scale_invariant_psnr(
                    gts_fixed[i][c].numpy(),
                    preds_fixed[i][c].numpy(),
                )
                for c in range(shape[1])
            ]
            for i in range(gts.shape[0])
        ],
        axis=0,
    )

    # compute metrics over batches
    metrics = [
        SampleSIPSNR(n_channels=shape[1], output_channel=i) for i in range(shape[1])
    ]
    for gt_batch, pred_batch in batches:
        for metric in metrics:
            metric.update(pred_batch, gt_batch)

    sipsnr = [m.compute() for m in metrics]

    for i, s in enumerate(sipsnr):
        np.testing.assert_almost_equal(s.numpy(), expected_psnr_skimage[i], decimal=4)
        np.testing.assert_almost_equal(
            s.numpy(), expected_sipsnr_original[i], decimal=4
        )

    # test averaging over channels
    avg_metrics = SampleSIPSNR(n_channels=shape[1], output_channel=-1)
    for gt_batch, pred_batch in batches:
        avg_metrics.update(pred_batch, gt_batch)

    avg_sipsnr = avg_metrics.compute()
    expected_avg_sipsnr = np.mean(expected_psnr_skimage)
    np.testing.assert_almost_equal(avg_sipsnr.numpy(), expected_avg_sipsnr, decimal=4)


@pytest.mark.parametrize(
    "shape, batch_size",
    [
        ((1, 1, 64, 64), 1),  # BC(Z)YX
        ((2, 1, 64, 64), 2),
        ((4, 1, 64, 64), 1),
        ((6, 1, 64, 64), 2),
        # channels
        ((1, 3, 64, 64), 1),
        ((2, 3, 64, 64), 2),
        ((4, 3, 64, 64), 1),
        ((6, 3, 64, 64), 2),
        # Z
        ((1, 1, 8, 64, 64), 1),
        ((2, 1, 8, 64, 64), 2),
        ((4, 1, 8, 64, 64), 1),
        ((6, 1, 8, 64, 64), 2),
        # Z + channels
        ((1, 3, 8, 64, 64), 1),
        ((2, 3, 8, 64, 64), 2),
        ((4, 3, 8, 64, 64), 1),
        ((6, 3, 8, 64, 64), 2),
    ],
)
def test_sample_psnr(shape, batch_size):

    gts, preds = create_toy_data(shape)
    eps = torch.finfo(preds.dtype).eps

    # create batches
    batches = [
        (
            gts[i * batch_size : (i + 1) * batch_size],
            preds[i * batch_size : (i + 1) * batch_size],
        )
        for i in range(gts.shape[0] // batch_size)
    ]

    # expected value from skimage
    dims = tuple(range(2, len(shape)))
    gts_max = torch.amax(gts, dim=dims)  # min/max along spatial dims
    gts_min = torch.amin(gts, dim=dims)
    data_range = gts_max - gts_min + eps

    expected_psnr_skimage = np.mean(
        [
            [
                peak_signal_noise_ratio(
                    gts[i][c].numpy(),
                    preds[i][c].numpy(),
                    data_range=data_range[i][c].item(),  # local data range
                )
                for c in range(shape[1])
            ]
            for i in range(gts.shape[0])
        ],
        axis=0,
    )

    # compute metrics over batches
    metrics = [
        SampleSIPSNR(n_channels=shape[1], output_channel=i, use_scale_invariance=False)
        for i in range(shape[1])
    ]
    for gt_batch, pred_batch in batches:
        for metric in metrics:
            metric.update(pred_batch, gt_batch)

    sample_psnr = [m.compute() for m in metrics]

    for i, s in enumerate(sample_psnr):
        np.testing.assert_almost_equal(s.numpy(), expected_psnr_skimage[i], decimal=4)

    # if not 3D and no channels, compare with torchmetrics
    if len(shape) == 4 and shape[1] == 1:
        expected_psnr_torchmetrics_lst = []
        for i in range(gts.shape[0]):
            psnr_metric = PeakSignalNoiseRatio(data_range=data_range[i].item())
            psnr_metric.update(preds[i].unsqueeze(0), gts[i].unsqueeze(0))
            expected_psnr_torchmetrics_lst.append(psnr_metric.compute().numpy())
        expected_psnr_torchmetrics = np.mean(expected_psnr_torchmetrics_lst, axis=0)

        for s in sample_psnr:
            np.testing.assert_almost_equal(
                s.numpy(), expected_psnr_torchmetrics, decimal=4
            )

    # test averaging over channels
    avg_metrics = SampleSIPSNR(
        n_channels=shape[1], output_channel=-1, use_scale_invariance=False
    )
    for gt_batch, pred_batch in batches:
        avg_metrics.update(pred_batch, gt_batch)

    avg_sipsnr = avg_metrics.compute()
    expected_avg_sipsnr = np.mean(expected_psnr_skimage)
    np.testing.assert_almost_equal(avg_sipsnr.numpy(), expected_avg_sipsnr, decimal=4)


def test_torchmetrics_collection():
    """Test that the PSNR metrics can be used in a torchmetrics MetricCollection."""
    metrics = MetricCollection(
        {
            "glob_sipsnr": SIPSNR(n_channels=3),
            "loc_sipsnr": SampleSIPSNR(n_channels=3),
            "glob_psnr": SIPSNR(n_channels=3, use_scale_invariance=False),
            "sample_psnr": SampleSIPSNR(n_channels=3, use_scale_invariance=False),
        }
    )

    shape = (2, 3, 8, 64, 64)
    gts, preds = create_toy_data(shape)

    metrics.update(preds, gts)
    results = metrics.compute()

    assert "glob_sipsnr" in results
    assert "loc_sipsnr" in results
    assert "glob_psnr" in results
    assert "sample_psnr" in results


@pytest.mark.parametrize(
    "shape",
    [
        (1, 1, 64, 64),
        (3, 2, 64, 64),
        (2, 2, 8, 64, 64),
    ],
)
def test_range_invariant_psnr_matches_sample_sipsnr(shape):
    """Test that the per-sample values average to the SampleSIPSNR metric."""
    gts, preds = create_toy_data(shape)

    values = range_invariant_psnr(preds, gts)
    assert values.shape == shape[:2]

    for ch in range(shape[1]):
        metric = SampleSIPSNR(n_channels=shape[1], output_channel=ch)
        metric.update(preds, gts)
        np.testing.assert_allclose(
            values[:, ch].mean(), metric.compute().item(), rtol=1e-5
        )


def test_range_invariant_psnr_matches_scale_invariant_psnr():
    """Test equality with the reference implementation on single channel images."""
    shape = (3, 2, 64, 64)
    gts, preds = create_toy_data(shape)

    values = range_invariant_psnr(preds.numpy(), gts.numpy())

    for b in range(shape[0]):
        for ch in range(shape[1]):
            expected = scale_invariant_psnr(gts[b, ch].numpy(), preds[b, ch].numpy())
            np.testing.assert_allclose(values[b, ch], expected, atol=1e-4)


def test_range_invariant_psnr_affine_invariance():
    """Test that offsets and scalings of the prediction do not change the PSNR."""
    gts, preds = create_toy_data((2, 2, 64, 64))

    values = range_invariant_psnr(preds, gts)
    values_affine = range_invariant_psnr(3.5 * preds + 20, gts)

    np.testing.assert_allclose(values, values_affine, atol=1e-3)


def test_range_invariant_psnr_integer_inputs():
    """Test that integer inputs are cast to floats."""
    gts, preds = create_toy_data((2, 1, 64, 64))

    values = range_invariant_psnr(preds.numpy().astype(np.uint16), gts.numpy())

    assert values.dtype == np.float32
    assert np.all(np.isfinite(values))


@pytest.mark.parametrize(
    "pred_shape, gt_shape",
    [
        ((2, 1, 64, 64), (2, 1, 64, 32)),
        ((64, 64), (64, 64)),
        ((1, 64, 64), (1, 64, 64)),
    ],
)
def test_range_invariant_psnr_invalid_shapes(pred_shape, gt_shape):
    """Test that an error is raised for mismatched or wrongly sized inputs."""
    with pytest.raises(ValueError):
        range_invariant_psnr(np.ones(pred_shape), np.ones(gt_shape))
