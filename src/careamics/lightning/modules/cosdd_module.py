"""COSDD Lightning module.

Adapted from the COSDD reference implementation
(https://github.com/krulllab/COSDD, `models/hub.py`), MIT License,
Copyright (c) 2023 krulllab.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from functools import partial
from typing import Any, cast

import lightning.pytorch as L
import torch
from torch.optim.lr_scheduler import ReduceLROnPlateau

from careamics.config.algorithms import COSDDAlgorithm
from careamics.dataset import ImageRegionData
from careamics.dataset.factory import TrainValData, TrainValSplitData
from careamics.dataset.normalization.normalization import Normalization
from careamics.lightning.data.data_module import CareamicsDataModule
from careamics.losses.cosdd_losses import (
    cosdd_direct_denoiser_loss,
    cosdd_elbo_loss,
    cosdd_signal_decoder_loss,
)
from careamics.models.cosdd import DirectDenoiser, PixelCNN, SDecoder
from careamics.models.lvae import LVAE
from careamics.models.lvae.utils import spatial_pad_crop
from careamics.models.model_factory import model_factory
from careamics.utils.logging import get_logger

from .module_utils import (
    get_optimizer,
    get_scheduler,
    log_training_stats,
    mmse_and_sample_std,
)

logger = get_logger(__name__)

AR_DECODER_KERNEL_SIZE = 5
"""Kernel size of the autoregressive decoder."""

AR_DECODER_N_FILTERS = 64
"""Number of filters of the autoregressive decoder."""

AR_DECODER_N_LAYERS = 4
"""Number of layers of the autoregressive decoder."""


@contextmanager
def _eval_mode(module: torch.nn.Module) -> Iterator[None]:
    """Put a module in evaluation mode and restore its previous mode on exit.

    Parameters
    ----------
    module : torch.nn.Module
        Module to put in evaluation mode.

    Yields
    ------
    None
        Control is yielded while the module is in evaluation mode.
    """
    was_training = module.training
    module.eval()
    try:
        yield
    finally:
        module.train(was_training)


class COSDDModule(L.LightningModule):
    """CAREamics PyTorch Lightning module for the COSDD algorithm.

    COSDD (COrrelated and Signal-Dependent Denoising) jointly trains:

    - a Ladder VAE encoding the signal into a latent code, together with an
      autoregressive decoder modelling the noisy image given the latent code (ELBO
      loss, logged as `train_loss`/`val_loss`),
    - a signal decoder mapping the latent code to image space (`sd_loss`),
    - an optional direct denoiser predicting the average of the signal samples
      (`dd_loss`).

    Each network is updated by its own optimizer, using manual optimization with
    gradient accumulation over `n_grad_batches` batches. Weights are also updated
    on the last batch of each epoch.

    At prediction, if `n_samples` is 1, the direct denoiser is used according to the
    `direct_prediction` field of the configuration (by default, if one was trained).
    Otherwise, `n_samples` signal samples are drawn and averaged, and their standard
    deviation is returned as an uncertainty estimate if `n_samples > 1`.

    Parameters
    ----------
    algorithm_config : COSDDAlgorithm or dict
        Configuration for the COSDD algorithm, either as a `COSDDAlgorithm` instance
        or a dictionary.
    """

    def __init__(self, algorithm_config: COSDDAlgorithm | dict[str, Any]) -> None:
        """Instantiate COSDDModule.

        Parameters
        ----------
        algorithm_config : COSDDAlgorithm or dict
            Configuration for the COSDD algorithm, either as a `COSDDAlgorithm`
            instance or a dictionary.
        """
        super().__init__()

        if isinstance(algorithm_config, dict):
            config = COSDDAlgorithm(**algorithm_config)
        else:
            config = algorithm_config

        if not isinstance(config, COSDDAlgorithm):
            raise TypeError("algorithm_config must be a COSDDAlgorithm")

        self.save_hyperparameters({"algorithm_config": config.model_dump(mode="json")})
        self.config: COSDDAlgorithm = config

        dimensions = len(self.config.model.input_shape)
        self.vae: LVAE = cast("LVAE", model_factory(self.config.model))
        self.ar_decoder = PixelCNN(
            colour_channels=self.config.model.in_channels,
            s_code_channels=self.config.model.output_channels,
            kernel_size=AR_DECODER_KERNEL_SIZE,
            noise_direction=self.config.noise_direction,
            n_filters=AR_DECODER_N_FILTERS,
            n_layers=AR_DECODER_N_LAYERS,
            n_components=self.config.n_gaussians,
            dimensions=dimensions,
        )
        self.s_decoder = SDecoder(
            colour_channels=self.config.model.in_channels,
            s_code_channels=self.config.model.output_channels,
            n_filters=self.config.model.output_channels,
            checkpointed=self.config.model.checkpointed,
            dimensions=dimensions,
        )
        if self.config.direct_denoiser is None:
            self.direct_denoiser = None
        else:
            self.direct_denoiser = DirectDenoiser(
                **self.config.direct_denoiser.model_dump()
            )

        self.n_grad_batches: int = self.config.n_grad_batches
        self.automatic_optimization = False

        self.n_samples: int = 1
        """Number of signal samples averaged at prediction."""

        self._validated: bool = False
        """Whether validation ran since the schedulers were last stepped."""

    def on_fit_start(self) -> None:
        """On fit start hook for COSDD module."""
        self._validated = False
        assert self._trainer is not None
        datamodule: CareamicsDataModule = self._trainer.datamodule  # type: ignore[union-attr]
        assert isinstance(datamodule._data, (TrainValData, TrainValSplitData))
        if datamodule._data.train_data_target is not None:
            logger.warning(
                "COSDD is an unsupervised algorithm, arguments passed to "
                "`train_data_target` will be ignored.",
            )

    def _predicts_directly(self) -> bool:
        """Whether a single prediction uses the direct denoiser.

        Returns
        -------
        bool
            Whether to use the direct denoiser, as set by `direct_prediction` in the
            configuration.

        Raises
        ------
        ValueError
            If `direct_prediction` is `True` but no direct denoiser was trained.
        """
        direct_prediction = self.config.direct_prediction
        if direct_prediction is None:
            return self.direct_denoiser is not None
        if direct_prediction and self.direct_denoiser is None:
            raise ValueError(
                "No direct denoiser was trained, set `direct_prediction` to `False` "
                "or `None` in the algorithm configuration to draw signal samples "
                "instead."
            )
        return direct_prediction

    def _reset_vae_for_inference(self, x: torch.Tensor) -> None:
        """Reconfigure the VAE for the spatial size of an input.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor, shape (B, C, [Z], Y, X).
        """
        n_spatial_dims = x.dim() - 2
        self.vae.reset_for_inference(tuple(x.shape[-n_spatial_dims:]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Denoise normalized images.

        The direct denoiser is used according to `direct_prediction` in the
        configuration, otherwise a single signal sample is drawn.

        Parameters
        ----------
        x : torch.Tensor
            Normalized noisy images, shape (B, C, [Z], Y, X).

        Returns
        -------
        torch.Tensor
            Denoised images in normalized space.
        """
        if self._predicts_directly():
            assert self.direct_denoiser is not None
            return self.direct_denoiser(x)
        self._reset_vae_for_inference(x)
        s_code, _td_data = self.vae(x)
        return self.s_decoder(s_code)

    def vae_forward(self, x: torch.Tensor) -> dict[str, Any]:
        """Encode the input and predict the noise model parameters.

        Parameters
        ----------
        x : torch.Tensor
            Normalized noisy images, shape (B, C, [Z], Y, X).

        Returns
        -------
        dict of {str: Any}
            Latent signal code (`s_code`), top-down data (`td_data`) and
            autoregressive decoder output (`x_params`).
        """
        # the KL is only computed outside prediction mode
        self.vae.mode_pred = False
        s_code, td_data = self.vae(x)
        x_params = self.ar_decoder(x, s_code)
        return {"s_code": s_code, "td_data": td_data, "x_params": x_params}

    def s_decoder_forward(self, s_code: torch.Tensor) -> torch.Tensor:
        """Decode the latent code into a signal estimate.

        The latent code is detached so that the signal decoder loss does not
        propagate to the VAE.

        Parameters
        ----------
        s_code : torch.Tensor
            Latent signal code.

        Returns
        -------
        torch.Tensor
            Signal estimate in normalized space.
        """
        s_hat = self.s_decoder(s_code.detach())
        return s_hat

    def vae_loss(self, x: torch.Tensor, out: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Compute the negative ELBO, normalized per pixel.

        Parameters
        ----------
        x : torch.Tensor
            Normalized noisy images.
        out : dict of {str: Any}
            Output of `vae_forward`.

        Returns
        -------
        dict of {str: torch.Tensor}
            Negative ELBO (`elbo`), KL divergence (`kl_div`) and negative log
            likelihood (`nll`).
        """
        log_prob = self.ar_decoder.loglikelihood(x, out["x_params"])
        losses = cosdd_elbo_loss(log_prob, x, out["td_data"])
        return {
            "elbo": losses["loss"],
            "kl_div": losses["kl_loss"],
            "nll": losses["reconstruction_loss"],
        }

    def training_step(
        self,
        batch: tuple[ImageRegionData] | tuple[ImageRegionData, ImageRegionData],
        batch_idx: int,
    ) -> None:
        """Training step for COSDD.

        Parameters
        ----------
        batch : ImageRegionData or (ImageRegionData, ImageRegionData)
            A tuple containing the input data and, optionally, ignored target data.
        batch_idx : int
            The index of the current batch in the training loop.
        """
        x = cast(torch.Tensor, batch[0].data)
        batch_size = x.shape[0]
        optimizers = cast(list[Any], self.optimizers())
        update = (
            batch_idx + 1
        ) % self.n_grad_batches == 0 or self.trainer.is_last_batch

        vae_out = self.vae_forward(x)
        vae_losses = self.vae_loss(x, vae_out)
        self.manual_backward(vae_losses["elbo"])
        log_training_stats(self, vae_losses["elbo"], batch_size=batch_size)
        self.log(
            "train_kl",
            vae_losses["kl_div"],
            on_step=False,
            on_epoch=True,
            batch_size=batch_size,
        )
        self.log(
            "train_nll",
            vae_losses["nll"],
            on_step=False,
            on_epoch=True,
            batch_size=batch_size,
        )
        if update:
            optimizers[0].step()
            optimizers[0].zero_grad()

        s_hat = self.s_decoder_forward(vae_out["s_code"])
        sd_loss = cosdd_signal_decoder_loss(x, s_hat)
        self.manual_backward(sd_loss)
        self.log(
            "train_sd_loss",
            sd_loss,
            on_step=False,
            on_epoch=True,
            batch_size=batch_size,
        )
        if update:
            optimizers[1].step()
            optimizers[1].zero_grad()

        if self.direct_denoiser is not None:
            s_direct = self.direct_denoiser(x)
            dd_loss = cosdd_direct_denoiser_loss(
                s_hat, s_direct, loss_fn=self.config.direct_denoiser_loss
            )
            self.manual_backward(dd_loss)
            self.log(
                "train_dd_loss",
                dd_loss,
                on_step=False,
                on_epoch=True,
                batch_size=batch_size,
            )
            if update:
                optimizers[2].step()
                optimizers[2].zero_grad()

    def on_validation_epoch_end(self) -> None:
        """Record that the validation losses were computed for this epoch."""
        if not self.trainer.sanity_checking:
            self._validated = True

    def on_train_epoch_end(self) -> None:
        """Step the learning rate schedulers.

        `ReduceLROnPlateau` schedulers monitor the validation loss of their network
        and are only stepped in epochs in which validation ran.
        """
        schedulers = cast(list[Any], self.lr_schedulers())
        monitored = ["val_loss", "val_sd_loss", "val_dd_loss"]
        for scheduler, metric in zip(schedulers, monitored, strict=False):
            if isinstance(scheduler, ReduceLROnPlateau):
                value = self.trainer.callback_metrics.get(metric)
                if self._validated and value is not None:
                    scheduler.step(value)
            else:
                scheduler.step()
        self._validated = False

    def validation_step(
        self,
        batch: tuple[ImageRegionData] | tuple[ImageRegionData, ImageRegionData],
        batch_idx: int,
    ) -> None:
        """Validation step for COSDD.

        Parameters
        ----------
        batch : ImageRegionData or (ImageRegionData, ImageRegionData)
            A tuple containing the input data and, optionally, ignored target data.
        batch_idx : int
            The index of the current batch in the validation loop.
        """
        x = cast(torch.Tensor, batch[0].data)
        batch_size = x.shape[0]

        vae_out = self.vae_forward(x)
        vae_losses = self.vae_loss(x, vae_out)
        self.log(
            "val_loss",
            vae_losses["elbo"],
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=batch_size,
        )
        self.log("val_kl", vae_losses["kl_div"], batch_size=batch_size)
        self.log("val_nll", vae_losses["nll"], batch_size=batch_size)

        s_hat = self.s_decoder_forward(vae_out["s_code"])
        sd_loss = cosdd_signal_decoder_loss(x, s_hat)
        self.log("val_sd_loss", sd_loss, batch_size=batch_size)

        if self.direct_denoiser is not None:
            s_direct = self.direct_denoiser(x)
            dd_loss = cosdd_direct_denoiser_loss(
                s_hat, s_direct, loss_fn=self.config.direct_denoiser_loss
            )
            self.log("val_dd_loss", dd_loss, batch_size=batch_size)

    def predict_sample(
        self, x_data: torch.Tensor, normalization: Normalization
    ) -> torch.Tensor:
        """Draw one signal sample and denormalize it.

        Parameters
        ----------
        x_data : torch.Tensor
            Normalized noisy images, shape (B, C, [Z], Y, X).
        normalization : Normalization
            Normalization used to map the sample back to the data space.

        Returns
        -------
        torch.Tensor
            A single signal sample, shape (B, C, [Z], Y, X).
        """
        self._reset_vae_for_inference(x_data)
        s_code, _td_data = self.vae(x_data)
        s_hat = self.s_decoder(s_code)
        return normalization.denormalize(s_hat.float())

    def predict_step(
        self,
        batch: tuple[ImageRegionData] | tuple[ImageRegionData, ImageRegionData],
        batch_idx: int,
    ) -> tuple[ImageRegionData, ImageRegionData | None]:
        """Prediction step for COSDD.

        Parameters
        ----------
        batch : ImageRegionData or (ImageRegionData, ImageRegionData)
            A tuple containing the input data and, optionally, the target data.
        batch_idx : int
            The index of the current batch in the prediction loop.

        Returns
        -------
        tuple of (ImageRegionData, ImageRegionData or None)
            The denoised batch and, if several samples were drawn, their standard
            deviation.
        """
        x = batch[0]
        x_data = cast(torch.Tensor, x.data)
        self._reset_vae_for_inference(x_data)
        normalization = self._trainer.datamodule.predict_dataset.normalization  # type: ignore[union-attr]

        std: torch.Tensor | None
        if self.n_samples == 1 and self._predicts_directly():
            assert self.direct_denoiser is not None
            s_direct = self.direct_denoiser(x_data)
            mean, std = normalization.denormalize(s_direct.float()), None
        else:
            mean, std = mmse_and_sample_std(
                partial(self.predict_sample, normalization=normalization),
                x_data,
                self.n_samples,
            )

        prediction = ImageRegionData.from_model_output(x, mean.cpu().numpy())
        if std is None:
            return prediction, None
        uncertainty = prediction._replace(data=std.cpu().numpy())
        return prediction, uncertainty

    @torch.no_grad()
    def sample_prior(
        self, n_imgs: int, normalization: Normalization | None = None
    ) -> dict[str, torch.Tensor]:
        """Generate new images by sampling from the prior.

        Images have the spatial shape of the training patches.

        Parameters
        ----------
        n_imgs : int
            Number of images to generate.
        normalization : Normalization or None, default=None
            If provided, used to map the generated images to the data space.
            Otherwise, they are returned in normalized space.

        Returns
        -------
        dict of {str: torch.Tensor}
            Generated noisy images (`x`) and their clean signal (`s`).
        """
        with _eval_mode(self):
            s_code, _td_data = self.vae.topdown_pass(bu_values=None, n_img_prior=n_imgs)
            s_code = spatial_pad_crop(s_code, self.config.model.input_shape)
            s = self.s_decoder(s_code)
            x = self.ar_decoder.sample(s_code)
        if normalization is not None:
            s = normalization.denormalize(s)
            x = normalization.denormalize(x)

        return {"x": x, "s": s}

    @torch.no_grad()
    def reconstruct(
        self, x: torch.Tensor, normalization: Normalization | None = None
    ) -> dict[str, torch.Tensor]:
        """Sample a signal and a noisy reconstruction of normalized noisy images.

        Parameters
        ----------
        x : torch.Tensor
            Normalized noisy images, shape (B, C, [Z], Y, X).
        normalization : Normalization or None, default=None
            If provided, used to map the outputs to the data space. Otherwise, they
            are returned in normalized space.

        Returns
        -------
        dict of {str: torch.Tensor}
            Noisy reconstruction (`x_hat`) and signal sample (`s_hat`).
        """
        with _eval_mode(self):
            self._reset_vae_for_inference(x)
            s_code, _td_data = self.vae(x)
            s_hat = self.s_decoder(s_code)
            x_hat = self.ar_decoder.sample(s_code)
        if normalization is not None:
            s_hat = normalization.denormalize(s_hat)
            x_hat = normalization.denormalize(x_hat)

        return {"x_hat": x_hat, "s_hat": s_hat}

    def configure_optimizers(self) -> tuple[list[Any], list[Any]]:  # type: ignore[override]
        """Configure one optimizer and learning rate scheduler per network.

        Returns
        -------
        tuple of (list, list)
            Optimizers and schedulers of the VAE with the autoregressive decoder,
            the signal decoder and, if trained, the direct denoiser.
        """
        param_groups = [
            list(self.vae.parameters()) + list(self.ar_decoder.parameters()),
            list(self.s_decoder.parameters()),
        ]
        if self.direct_denoiser is not None:
            param_groups.append(list(self.direct_denoiser.parameters()))

        optimizer_cls = get_optimizer(self.config.optimizer.name)
        scheduler_cls = get_scheduler(self.config.lr_scheduler.name)

        optimizers = []
        schedulers = []
        for params in param_groups:
            optimizer = optimizer_cls(  # type: ignore[call-arg]
                params, **self.config.optimizer.parameters
            )
            optimizers.append(optimizer)
            schedulers.append(
                scheduler_cls(  # type: ignore[call-arg]
                    optimizer, **self.config.lr_scheduler.parameters
                )
            )

        return optimizers, schedulers
