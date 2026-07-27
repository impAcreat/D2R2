"""No-perturbation control baseline for counterfactual prediction."""

import lightning as L
import torch

from d2r2.data.types import Batch
from d2r2.modelcore.models.base import PerturbationModel


class Control(PerturbationModel):
    """Return the matched control expression without applying a perturbation."""

    def __init__(
        self,
        n_genes: int,
        n_perts: int,
        datamodule: L.LightningDataModule | None = None,
    ) -> None:
        super().__init__(datamodule=datamodule)
        self.save_hyperparameters(ignore=["datamodule"])
        if n_genes is not None:
            self.n_genes = n_genes
        if n_perts is not None:
            self.n_perts = n_perts

    def predict(self, batch: Batch) -> torch.Tensor:
        return batch.gene_expression.squeeze().to(self.device)
