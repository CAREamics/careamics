"""COSDD loss functions."""

from __future__ import annotations

from typing import Any, Literal

import torch
import torch.nn.functional as F


def cosdd_elbo_loss(
    log_prob: torch.Tensor,
    x: torch.Tensor,
    topdown_data: dict[str, Any],
    kl_weight: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Compute the COSDD negative ELBO.

    The data term is the mean of `-log_prob`. The KL term is `kl_weight` times
    the sum of every element of `topdown_data["kl"]`, divided by the number of
    elements in `x`. Free bits and other rescaling are not applied.

    Parameters
    ----------
    log_prob : torch.Tensor
        Per-element autoregressive log-likelihood.
    x : torch.Tensor
        Noisy input. Its element count normalizes the KL term.
    topdown_data : dict[str, Any]
        LVAE top-down data. `"kl"` is a list of one analytical-KL tensor per
        layer, each of shape `(batch,)`.
    kl_weight : float, optional
        Multiplier of the normalized KL term. Default is 1.

    Returns
    -------
    dict[str, torch.Tensor]
        `"loss"` is the negative ELBO, `"reconstruction_loss"` the mean
        negative log-likelihood, and `"kl_loss"` the weighted KL term.
    """
    kl_sum = topdown_data["kl"][0].sum()
    for layer_kl in topdown_data["kl"][1:]:
        kl_sum = kl_sum + layer_kl.sum()
    nll = -log_prob.mean()
    kl_loss = kl_weight * kl_sum / x.numel()
    return {
        "loss": nll + kl_loss,
        "reconstruction_loss": nll.detach(),
        "kl_loss": kl_loss.detach(),
    }


def cosdd_signal_decoder_loss(x: torch.Tensor, s_hat: torch.Tensor) -> torch.Tensor:
    """Compute the mean squared error of the signal estimate.

    Parameters
    ----------
    x : torch.Tensor
        Noisy input.
    s_hat : torch.Tensor
        Signal estimate.

    Returns
    -------
    torch.Tensor
        Mean of the element-wise squared error between `x` and `s_hat`.
    """
    return F.mse_loss(x, s_hat)


def cosdd_direct_denoiser_loss(
    s_hat: torch.Tensor,
    s_direct: torch.Tensor,
    loss_fn: Literal["MSE", "L1"] = "MSE",
) -> torch.Tensor:
    """Compute the direct denoiser loss against the signal estimate.

    The signal estimate is detached, so this loss trains the direct denoiser
    only.

    Parameters
    ----------
    s_hat : torch.Tensor
        Signal estimate, used as the target.
    s_direct : torch.Tensor
        Direct denoiser prediction.
    loss_fn : Literal["MSE", "L1"], optional
        `"MSE"` is the mean squared error and `"L1"` the mean absolute error.
        Default is `"MSE"`.

    Returns
    -------
    torch.Tensor
        Mean of the element-wise error.

    Raises
    ------
    ValueError
        If `loss_fn` is not `"MSE"` or `"L1"`.
    """
    target = s_hat.detach()
    if loss_fn == "MSE":
        return F.mse_loss(target, s_direct)
    if loss_fn == "L1":
        return F.l1_loss(target, s_direct)
    raise ValueError("loss_fn must be 'MSE' or 'L1'.")
