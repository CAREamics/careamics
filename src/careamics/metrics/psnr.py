"""PSNR metrics, as functions and as torchmetrics metrics."""

from typing import Any

import torch
from numpy.typing import NDArray
from torch import Tensor, tensor
from torchmetrics import Metric

# Note: uSplit uses a PSNR implementation that is averaging over pixels by excluding
# NaNs, and counting the number of non-NaN pixels for averaging. Current choice is to
# ignore that implementation since NaNs should not be present in the model, being a sign
# of a more fundamental issue with the training.

# Note: SampleSIPSNR and `range_invariant_psnr` match the range-invariant PSNR used for
# the MicroSplit paper results (per-sample data range). The MicroSplit paper text
# describes a PSNR with a 0.1-99.9 percentile data range, but the published numbers were
# computed with the full target max - min range used here. Default PSNR is SIPSNR, which
# uses a global data range accumulated over batches, which should be more stable and
# less sensitive to patch to patch variations, but gives higher values.

# Note: Running PSNR, and probably SI-PSNR even more, can lead to very different results
# between patches and whole images, so users should be warned.

# TODO add plot function? see torchmetrics docs


def range_invariant_psnr(
    prediction: NDArray | Tensor, target: NDArray | Tensor
) -> NDArray:
    """Compute the range-invariant PSNR of each sample and channel.

    The prediction is zero-meaned and rescaled by the least-squares factor that best
    matches the zero-mean target, making the metric invariant to offsets and scalings
    of the prediction. The data range is the target's max - min, computed for each
    sample and channel.

    This is the PSNR used for the results reported in the MicroSplit paper, and it is
    equal to the per-sample values averaged by `SampleSIPSNR`. Metrics are computed on
    the arrays as passed, so evaluating patches gives different values than evaluating
    whole images.

    Parameters
    ----------
    prediction : numpy.ndarray or torch.Tensor
        Predicted images of shape (B, C, (Z), Y, X).
    target : numpy.ndarray or torch.Tensor
        Ground truth images of shape (B, C, (Z), Y, X).

    Returns
    -------
    numpy.ndarray
        PSNR values of shape (B, C).
    """
    prediction_tensor, target_tensor = _to_float_tensors(prediction, target)
    with torch.no_grad():
        psnr = _sample_psnr(prediction_tensor, target_tensor, use_scale_invariance=True)
    return psnr.cpu().numpy()


def _sample_psnr(preds: Tensor, target: Tensor, use_scale_invariance: bool) -> Tensor:
    """Compute the PSNR of each sample and channel using its own data range.

    Parameters
    ----------
    preds : torch.Tensor
        Predicted images of shape (B, C, (Z), Y, X).
    target : torch.Tensor
        Ground truth images of shape (B, C, (Z), Y, X).
    use_scale_invariance : bool
        Whether to rescale the prediction to the target range before computing the
        PSNR.

    Returns
    -------
    torch.Tensor
        PSNR values of shape (B, C).
    """
    eps = torch.finfo(torch.float32).eps
    dims = tuple(range(2, len(target.shape)))

    # The original `scale_invariant_psnr` also divides the target and the data range
    # by the target std, which cancels out.
    data_range = torch.amax(target, dim=dims) - torch.amin(target, dim=dims) + eps

    if use_scale_invariance:
        target, preds = _normalise_range(target, preds)

    mse = torch.mean((target - preds) ** 2 + eps, dim=dims)
    return 10 * torch.log10(data_range**2 / mse)


def _to_float_tensors(
    prediction: NDArray | Tensor, target: NDArray | Tensor
) -> tuple[Tensor, Tensor]:
    """Validate prediction and target shapes and convert them to float tensors.

    Non floating point inputs are cast to float32.

    Parameters
    ----------
    prediction : numpy.ndarray or torch.Tensor
        Predicted images of shape (B, C, (Z), Y, X).
    target : numpy.ndarray or torch.Tensor
        Ground truth images of shape (B, C, (Z), Y, X).

    Returns
    -------
    torch.Tensor
        Prediction tensor.
    torch.Tensor
        Target tensor.

    Raises
    ------
    ValueError
        If the shapes differ or do not have 4 or 5 dimensions.
    """
    tensors = []
    for array in (prediction, target):
        tensor_ = array if isinstance(array, Tensor) else torch.as_tensor(array)
        if not torch.is_floating_point(tensor_):
            tensor_ = tensor_.to(torch.float32)
        tensors.append(tensor_)
    prediction_tensor, target_tensor = tensors

    if prediction_tensor.shape != target_tensor.shape:
        raise ValueError(
            f"Prediction and target must have the same shape, got "
            f"{tuple(prediction_tensor.shape)} and {tuple(target_tensor.shape)}."
        )
    if target_tensor.ndim not in (4, 5):
        raise ValueError(
            f"Inputs must have 4 or 5 dimensions (B, C, (Z), Y, X), got shape "
            f"{tuple(target_tensor.shape)}."
        )
    return prediction_tensor, target_tensor


def _normalise_range(gt: Tensor, pred: Tensor) -> tuple[Tensor, Tensor]:
    """Normalize the range of ground truth and prediction tensors.

    Parameters
    ----------
    gt : Tensor
        Ground truth tensor.
    pred : Tensor
        Prediction tensor.

    Returns
    -------
    torch.Tensor
        Rescaled ground truth tensor.
    torch.Tensor
        Rescaled prediction tensor.
    """
    eps = torch.finfo(gt.dtype).eps

    if len(gt.shape) < 4 or len(gt.shape) > 5:
        raise ValueError(
            f"Input tensors must have 4 or 5 dimensions (B, C, (Z), Y, X), got "
            f"shape {tuple(gt.shape)}."
        )

    dims = tuple(range(2, len(gt.shape)))

    # normalize range of gt and prediction
    gt_rescaled = gt - torch.mean(gt, dim=dims, keepdim=True)
    pred_zero_mean = pred - torch.mean(pred, dim=dims, keepdim=True)

    # scale prediction
    alpha_num = torch.sum(gt_rescaled * pred_zero_mean, dim=dims, keepdim=True) + eps
    alpha_den = torch.sum(pred_zero_mean * pred_zero_mean, dim=dims, keepdim=True) + eps
    alpha = alpha_num / alpha_den

    pred_rescaled = pred_zero_mean * alpha

    return gt_rescaled, pred_rescaled


# TODO currently in order to log each channel individually, we need to create a single
# metric per channel and add them together. An alternative would be to remove the
# channel mechanism here, and force the Lightning Module to overload the
# on_validation_epoch_end and log the channels individually, similarly to the
# segmentation module
class SIPSNR(Metric):
    """Scale Invariant PSNR metric using a global data range.

    By default, the metric is averaged over channels, but it can also be computed for a
    specific channel by setting `output_channel` to the desired channel index.

    Adapted from juglab/ScaleInvPSNR, this version of PSNR rescales the predictions and
    ground truth to have similar range, then computes the PSNR using a global data range
    accumulated over all batches. Values are therefore not comparable to the
    range-invariant PSNR reported in the MicroSplit paper; for a scale-invariant version
    of PSNR with per-sample data range, see `SampleSIPSNR` and `range_invariant_psnr`.

    Scale invariance can be turned off using `use_scale_invariance=False`, in which case
    the metric is equivalent to `torchmetrics.image.PeakSignalNoiseRatio`, with
    `data_range` equal to the difference between the global max and min over all
    batches.

    Note that as opposed to `torchmetrics.image.PeakSignalNoiseRatio`, this
    implementation is compatible with 3D and can be computed on a single channel.

    Parameters
    ----------
    n_channels : int
        Number of channels in the input images.
    output_channel : int, default=-1
        Channel to compute the metric on. If -1, the metric is computed on all channels.
    use_scale_invariance : bool
        Whether to use scale invariance. If False, the metric is equivalent to PSNR with
        global data range.
    **kwargs : Any
        Additional keyword arguments passed to the parent Metric class.

    Attributes
    ----------
    glob_max : Tensor
        Global maximum values for each channel.
    glob_min : Tensor
        Global minimum values for each channel.
    mse_log : Tensor
        Logarithm of the mean squared error summed over batches.
    total : Tensor
        Total number of samples processed.
    """

    is_differentiable: bool | None = True
    higher_is_better: bool | None = True
    full_state_update: bool = True

    def __init__(
        self,
        n_channels: int,
        output_channel: int = -1,
        use_scale_invariance: bool = True,
        **kwargs: Any,
    ):
        """Initialize a global scale invariant PSNR metric.

        Parameters
        ----------
        n_channels : int
            Number of channels in the input images.
        output_channel : int, default=-1
            Channel to compute the metric on. If -1, the metric is computed on all
            channels.
        use_scale_invariance : bool, default=True
            Whether to use scale invariance. If False, the metric is equivalent to PSNR
            with global data range.
        **kwargs : Any
            Additional keyword arguments passed to the parent Metric class.
        """
        super().__init__(**kwargs)

        self.eps = torch.finfo(torch.float32).eps
        self.output_channel = output_channel
        self.use_scale_invariance = use_scale_invariance

        if self.output_channel != -1 and (
            self.output_channel < 0 or self.output_channel >= n_channels
        ):
            raise ValueError(
                f"Invalid `output_channel` value ({self.output_channel}), must be equal"
                f" to -1 to compute an average over all channels, or between 0 and "
                f"{n_channels - 1} to compute the metric on a single channel."
            )

        self.add_state(
            "glob_max",
            default=tensor([float("-inf") for _ in range(n_channels)]),
            dist_reduce_fx="max",
        )
        self.add_state(
            "glob_min",
            default=tensor([float("inf") for _ in range(n_channels)]),
            dist_reduce_fx="min",
        )
        self.add_state(
            "mse_log",
            default=tensor([0.0 for _ in range(n_channels)]),
            dist_reduce_fx="sum",
        )
        self.add_state(
            "total",
            default=tensor([0.0 for _ in range(n_channels)]),
            dist_reduce_fx="sum",
        )

    def update(self, preds: Tensor, target: Tensor) -> None:
        """Update the metric states with values computed from a new batch.

        Parameters
        ----------
        preds : Tensor
            Predicted images tensor of shape (B, C, (Z), Y, X).
        target : Tensor
            Ground truth images tensor of shape (B, C, (Z), Y, X).
        """
        batch_size = target.shape[0]
        shape = target.shape
        dims = tuple(range(2, len(shape)))

        # compute min/max of the batches and channels
        batch_min = torch.amin(target, dim=(0,) + dims)
        batch_max = torch.amax(target, dim=(0,) + dims)
        # implementation note: in the original function (`scale_invariant_psnr`), the
        # `data_range` is divided by `np.std(gt)`. This mathematically cancels out with
        # the scaling applied directly to `gt` (`_zero_mean(gt) / np.std(gt)`). Here,
        # we compute a global data range but still consider that the same scaling
        # factor is applied to the data range and `gt` (either the sample std, or
        # a global one), so that they cancel out.

        # fix range of gt and prediction
        if self.use_scale_invariance:
            tar_rescaled, pred_rescaled = _normalise_range(target, preds)
        else:
            tar_rescaled, pred_rescaled = target, preds

        # compute mse
        mse = torch.mean((tar_rescaled - pred_rescaled) ** 2 + self.eps, dim=dims)

        # update states
        self.glob_max: torch.Tensor = torch.maximum(self.glob_max, batch_max)
        self.glob_min: torch.Tensor = torch.minimum(self.glob_min, batch_min)
        self.mse_log: torch.Tensor = self.mse_log + torch.log10(mse).sum(dim=0)
        self.total: torch.Tensor = self.total + batch_size

    def compute(self) -> Tensor:
        """Compute the final metric value.

        Returns
        -------
        torch.Tensor
            Tensor of length C containing the computed PSNR for each channel.
        """
        glob_data_range = self.glob_max - self.glob_min + self.eps
        psnr = 10 * (torch.log10(glob_data_range**2) - self.mse_log / self.total)

        if self.output_channel == -1:
            return torch.mean(psnr)
        else:
            return psnr[self.output_channel]


class SampleSIPSNR(Metric):
    """Scale Invariant PSNR metric with per-sample data range.

    By default, the metric is averaged over channels, but it can also be computed for a
    specific channel by setting `output_channel` to the desired channel index.

    Adapted from juglab/ScaleInvPSNR, this version of PSNR rescales the predictions and
    ground truth to have similar range, then computes the PSNR using each patch's data
    range. The metric is the average of the per-sample values returned by
    `range_invariant_psnr`.

    Scale invariance can be turned off using `use_scale_invariance=False`, in which case
    the metric is equivalent to `torchmetrics.image.PeakSignalNoiseRatio`, with
    `data_range` equal to the difference between each patch's max and min, for each
    patch, then averaged.

    Note that as opposed to `torchmetrics.image.PeakSignalNoiseRatio`, this
    implementation is compatible with 3D and multi-channel images.

    Parameters
    ----------
    n_channels : int
        Number of channels in the input images.
    output_channel : int, default=-1
        Channel to compute the metric on. If -1, the metric is computed on all channels.
    use_scale_invariance : bool
        Whether to use scale invariance. If False, the metric is equivalent to PSNR with
        per-sample data range.
    **kwargs : Any
        Additional keyword arguments passed to the parent Metric class.

    Attributes
    ----------
    psnr_sum : Tensor
        Sum of PSNR values for each channel.
    total : Tensor
        Total number of samples processed.
    """

    is_differentiable: bool | None = True
    higher_is_better: bool | None = True
    full_state_update: bool = False

    def __init__(
        self,
        n_channels: int,
        output_channel: int = -1,
        use_scale_invariance: bool = True,
        **kwargs: Any,
    ):
        """Initialize a per-sample scale invariant PSNR metric.

        Parameters
        ----------
        n_channels : int
            Number of channels in the input images.
        output_channel : int, default=-1
            Channel to compute the metric on. If -1, the metric is computed on all
            channels.
        use_scale_invariance : bool, default=True
            Whether to use scale invariance. If False, the metric is equivalent to PSNR
            with per-sample data range.
        **kwargs : Any
            Additional keyword arguments passed to the parent Metric class.
        """
        super().__init__(**kwargs)

        self.output_channel = output_channel
        self.use_scale_invariance = use_scale_invariance

        if self.output_channel != -1 and (
            self.output_channel < 0 or self.output_channel >= n_channels
        ):
            raise ValueError(
                f"Invalid `output_channel` value ({self.output_channel}), must be equal"
                f" to -1 to compute an average over all channels, or between 0 and "
                f"{n_channels - 1} to compute the metric on a single channel."
            )

        self.add_state(
            "psnr_sum",
            default=tensor([0.0 for _ in range(n_channels)]),
            dist_reduce_fx="sum",
        )
        self.add_state(
            "total",
            default=tensor([0.0 for _ in range(n_channels)]),
            dist_reduce_fx="sum",
        )

    def update(self, preds: Tensor, target: Tensor) -> None:
        """Update the metric states with values computed from a new batch.

        Parameters
        ----------
        preds : Tensor
            Predicted images tensor of shape (B, C, (Z), Y, X).
        target : Tensor
            Ground truth images tensor of shape (B, C, (Z), Y, X).
        """
        psnr = _sample_psnr(preds, target, self.use_scale_invariance)

        self.psnr_sum: torch.Tensor = self.psnr_sum + torch.sum(psnr, dim=0)
        self.total: torch.Tensor = self.total + target.shape[0]

    def compute(self) -> Tensor:
        """Compute the final metric value.

        Returns
        -------
        torch.Tensor
            Tensor of length C containing the computed PSNR for each channel.
        """
        psnr = self.psnr_sum / self.total

        if self.output_channel == -1:
            return torch.mean(psnr)
        else:
            return psnr[self.output_channel]
