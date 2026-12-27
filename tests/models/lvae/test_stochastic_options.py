import pytest
import torch
from torch.distributions import Normal

from careamics.config.architectures import LVAEConfig
from careamics.models.lvae.stochastic import NormalStochasticBlock
from careamics.models.model_factory import model_factory

pytestmark = pytest.mark.lvae


def _finite_kl(td_data: dict, batch: int, n_layers: int) -> None:
    assert len(td_data["kl"]) == n_layers
    for kl in td_data["kl"]:
        assert kl.shape == (batch,)
        assert torch.isfinite(kl).all()


def test_cosdd_stochastic_forward_returns_finite_kl():
    """COSDD stochastic options run in train and eval and return one KL per layer."""
    config = LVAEConfig(
        architecture="LVAE",
        input_shape=(64, 64),
        n_filters=8,
        z_dims=[8, 8],
        analytical_kl=True,
        latent_std="softplus",
        stochastic_padding_mode="reflect",
        crop_q_to_even=False,
        var_clip_max=None,
    )
    model = model_factory(config)
    stochastic = model.top_down_layers[0].stochastic
    assert stochastic.conv_in_p.padding_mode == "reflect"
    assert stochastic.conv_in_q.padding_mode == "reflect"
    assert stochastic.conv_out.padding_mode == "reflect"

    inputs = torch.randn(2, 1, 64, 64)
    model.train()
    _, train_data = model(inputs)
    _finite_kl(train_data, batch=2, n_layers=2)

    model.eval()
    with torch.no_grad():
        _, eval_data = model(inputs)
    _finite_kl(eval_data, batch=2, n_layers=2)


def test_draw_latent_matches_rsample_in_float32():
    """The latent equals ``Normal.rsample`` in float32 and is float32 under bf16."""
    block = NormalStochasticBlock(c_in=4, c_vars=3, c_out=4)
    mu = torch.randn(2, 3, 8, 8)
    std = torch.rand(2, 3, 8, 8) + 0.1

    torch.manual_seed(0)
    expected = Normal(mu, std).rsample()
    torch.manual_seed(0)
    assert torch.equal(block._draw_latent(Normal(mu, std)), expected)

    latent = block._draw_latent(Normal(mu.bfloat16(), std.bfloat16()))
    assert latent.dtype == torch.float32
