"""Tests for COSDD losses."""

import pytest
import torch

from careamics.losses import (
    cosdd_direct_denoiser_loss,
    cosdd_elbo_loss,
    cosdd_signal_decoder_loss,
)


@pytest.mark.parametrize(
    ("kl_weight", "expected_loss", "expected_kl"),
    [
        (1.0, -2.0, 1.0),
        (2.0, -1.0, 2.0),
        (0.0, -3.0, 0.0),
    ],
)
def test_cosdd_elbo_loss(
    kl_weight: float, expected_loss: float, expected_kl: float
) -> None:
    """Negative ELBO on a fixed log-probability and fixed per-layer KL.

    `log_prob` is `[0, 2, 4, 6]`, so its mean is 3 and the negative
    log-likelihood is -3. The `"kl"` entries are `[1, 1]` and `[2, 4]`, which
    sum to 8. `x` has shape `(2, 2, 1, 2)` and therefore 8 elements, so the
    unweighted KL term is 1. `kl_restricted` is not part of that sum.
    """
    log_prob = torch.tensor([0.0, 2.0, 4.0, 6.0])
    x = torch.zeros(2, 2, 1, 2)
    topdown_data = {
        "kl": [torch.tensor([1.0, 1.0]), torch.tensor([2.0, 4.0])],
        "kl_restricted": [torch.tensor([1.0e6, 1.0e6]), torch.tensor([1.0e6, 1.0e6])],
    }
    out = cosdd_elbo_loss(log_prob, x, topdown_data, kl_weight=kl_weight)
    assert set(out) == {"loss", "reconstruction_loss", "kl_loss"}
    assert torch.allclose(out["loss"], torch.tensor(expected_loss))
    assert torch.allclose(out["reconstruction_loss"], torch.tensor(-3.0))
    assert torch.allclose(out["kl_loss"], torch.tensor(expected_kl))


def test_cosdd_elbo_loss_default_weight_and_gradient() -> None:
    """Default `kl_weight` is 1, and only `"loss"` keeps a gradient."""
    log_prob = torch.tensor([0.0, 2.0], requires_grad=True)
    kl = torch.tensor([1.0, 3.0], requires_grad=True)
    x = torch.zeros(2, 2)
    out = cosdd_elbo_loss(log_prob, x, {"kl": [kl]})
    assert torch.allclose(out["loss"], torch.tensor(0.0))
    assert out["loss"].requires_grad
    assert not out["reconstruction_loss"].requires_grad
    assert not out["kl_loss"].requires_grad
    out["loss"].backward()
    assert log_prob.grad is not None
    assert kl.grad is not None


def test_cosdd_signal_decoder_loss() -> None:
    """Mean of element-wise squared error against the noisy input."""
    x = torch.tensor([[1.0, 3.0], [2.0, 0.0]])
    s_hat = torch.tensor([[1.0, 1.0], [2.0, 2.0]], requires_grad=True)
    loss = cosdd_signal_decoder_loss(x, s_hat)
    assert torch.allclose(loss, torch.tensor(2.0))
    loss.backward()
    assert s_hat.grad is not None


@pytest.mark.parametrize(
    ("loss_fn", "expected"),
    [
        ("MSE", 1.25),
        ("L1", 0.75),
    ],
)
def test_cosdd_direct_denoiser_loss(loss_fn: str, expected: float) -> None:
    """Mean squared or absolute error against the signal estimate.

    Errors are `(1, 0, -2, 0)`. Squared mean is 1.25. Absolute mean is 0.75.
    """
    s_hat = torch.tensor([[1.0, 3.0], [2.0, 0.0]])
    s_direct = torch.tensor([[0.0, 3.0], [4.0, 0.0]])
    loss = cosdd_direct_denoiser_loss(s_hat, s_direct, loss_fn=loss_fn)
    assert torch.allclose(loss, torch.tensor(expected))


def test_cosdd_direct_denoiser_loss_detaches_signal_estimate() -> None:
    """The signal estimate receives no gradient."""
    s_hat = torch.tensor([3.0], requires_grad=True)
    s_direct = torch.tensor([1.0], requires_grad=True)
    loss = cosdd_direct_denoiser_loss(s_hat, s_direct, loss_fn="L1")
    assert torch.allclose(loss, torch.tensor(2.0))
    loss.backward()
    assert s_hat.grad is None
    assert torch.equal(s_direct.grad, torch.tensor([-1.0]))
