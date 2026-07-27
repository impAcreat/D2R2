"""Linear additive perturbation baseline ported from vcPert/PerturBench."""

import lightning as L
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from d2r2.data.types import Batch
from d2r2.modelcore.models.base import PerturbationModel


class LinearAdditive(PerturbationModel):
    """Predict a perturbation as a learned additive shift from a control cell."""

    def __init__(
        self,
        n_genes: int,
        n_perts: int,
        inject_covariates: bool = False,
        lr: float | None = None,
        wd: float | None = None,
        lr_scheduler_freq: int | None = None,
        lr_scheduler_interval: str | None = None,
        lr_scheduler_patience: int | None = None,
        lr_scheduler_factor: float | None = None,
        softplus_output: bool = True,
        datamodule: L.LightningDataModule | None = None,
    ) -> None:
        super().__init__(
            datamodule=datamodule,
            lr=lr,
            wd=wd,
            lr_scheduler_interval=lr_scheduler_interval,
            lr_scheduler_freq=lr_scheduler_freq,
            lr_scheduler_patience=lr_scheduler_patience,
            lr_scheduler_factor=lr_scheduler_factor,
        )
        self.save_hyperparameters(ignore=["datamodule"])
        self.softplus_output = softplus_output

        if n_genes is not None:
            self.n_genes = n_genes
        if n_perts is not None:
            self.n_perts = n_perts

        self.inject_covariates = inject_covariates
        if inject_covariates:
            if datamodule is None or datamodule.train_context is None:
                raise ValueError(
                    "If inject_covariates is True, datamodule must be provided"
                )
            n_total_covariates = np.sum(
                [
                    len(unique_covs)
                    for unique_covs in datamodule.train_context[
                        "covariate_uniques"
                    ].values()
                ]
            )
            self.fc_pert = nn.Linear(
                self.n_perts + n_total_covariates, self.n_genes
            )
        else:
            self.fc_pert = nn.Linear(self.n_perts, self.n_genes)

    def forward(
        self,
        control_expression: torch.Tensor,
        perturbation: torch.Tensor,
        covariates: dict,
    ) -> torch.Tensor:
        if self.inject_covariates:
            merged_covariates = torch.cat(
                [cov.squeeze() for cov in covariates.values()], dim=1
            )
            perturbation = torch.cat([perturbation, merged_covariates], dim=1)

        predicted = control_expression + self.fc_pert(perturbation)
        if self.softplus_output:
            predicted = F.softplus(predicted)
        return predicted

    def training_step(self, batch: Batch, batch_idx: int) -> torch.Tensor:
        observed, control, perturbation, covariates, _ = self.unpack_batch(batch)
        predicted = self.forward(control, perturbation, covariates)
        loss = F.mse_loss(predicted, observed)
        self.log("train_loss", loss, prog_bar=True, logger=True, batch_size=len(batch))
        return loss

    def validation_step(self, batch: Batch, batch_idx: int) -> torch.Tensor:
        observed, control, perturbation, covariates, _ = self.unpack_batch(batch)
        predicted = self.forward(control, perturbation, covariates)
        val_loss = F.mse_loss(predicted, observed)
        self.log(
            "val_loss",
            val_loss,
            on_step=True,
            prog_bar=True,
            logger=True,
            batch_size=len(batch),
        )
        return val_loss

    def predict(self, batch: Batch) -> torch.Tensor:
        control = batch.gene_expression.squeeze().to(self.device)
        perturbation = batch.perturbations.squeeze().to(self.device)
        covariates = {key: value.to(self.device) for key, value in batch.covariates.items()}
        return self.forward(control, perturbation, covariates)
