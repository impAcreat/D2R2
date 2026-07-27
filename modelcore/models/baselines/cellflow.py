"""
CellFlow Model Implementation - End-to-End Flow Matching for Perturbation Prediction

This implementation follows the CellFlow architecture:
- Single-stage training (no separate AE pretraining)
- Conditional velocity field in original data space
- Flow matching loss with encoder regularization
"""

import lightning as L
import torch
import torch.nn as nn
from typing import Any, Dict, Literal, Sequence

from d2r2.data.types import Batch
from d2r2.modelcore.models.base import PerturbationModel
from d2r2.modelcore.nn.cell_flow.cellflow_velocity_field import ConditionalVelocityField
from d2r2.modelcore.nn.cell_flow.cellflow_condition_encoder import ConditionEncoder
from d2r2.modelcore.nn.cell_flow.cellflow_otfm import OTFlowMatching


class CellFlow(PerturbationModel):
    """
    CellFlow model for perturbation prediction using Flow Matching.
   
    Parameters
    ----------
    n_genes: int
        Number of genes (data dimension)
    n_perts: int
        Number of perturbations (condition dimension)
    hidden_dim: int
        Hidden layer dimension (default: 2048)
    n_hidden_layers: int
        Number of hidden layers (default: 3)
    condition_embedding_dim: int
        Dimension of condition embedding (default: 256)
    conditioning: str
        How to combine time/condition/data: "concatenation", "film", or "resnet"
    condition_mode: str
        "deterministic" or "stochastic" condition encoding
    regularization: float
        Regularization strength for condition encoder
    pooling: str
        Pooling method: "mean", "attention_token", or "attention_seed"
    num_flow_steps: int
        Number of ODE integration steps for prediction (default: 100)
    lr: float
        Learning rate
    wd: float
        Weight decay
    """
    
    def __init__(
        self,
        n_genes: int,
        n_perts: int,
        hidden_dim: int = 2048,
        n_hidden_layers: int = 3,
        time_embedding_dim: int = 1024,
        condition_embedding_dim: int = 256,
        conditioning: Literal["concatenation", "film", "resnet"] = "concatenation",
        condition_mode: Literal["deterministic", "stochastic"] = "deterministic",
        regularization: float = 1.0,
        pooling: Literal["mean", "attention_token", "attention_seed"] = "attention_token",
        num_flow_steps: int = 100,
        dropout: float = 0.0,
        layer_norm: bool = False,
        flow_type: str = "constant_noise",
        noise_schedule: float = 0.0,
        inject_covariates: bool = False,
        lr: float | None = None,
        wd: float | None = None,
        lr_scheduler_freq: int | None = None,
        lr_scheduler_interval: str | None = None,
        lr_scheduler_patience: int | None = None,
        lr_scheduler_factor: float | None = None,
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
        
        # Model configuration
        if n_genes is not None:
            self.n_genes = n_genes
        if n_perts is not None:
            self.n_perts = n_perts
        print('[debug] n_genes:', self.n_genes, 'n_perts:', self.n_perts)
        self.hidden_dim = hidden_dim
        self._condition_embedding_dim = condition_embedding_dim
        self.conditioning = conditioning
        self.condition_mode = condition_mode
        self.regularization = regularization
        self.num_flow_steps = num_flow_steps
        self.inject_covariates = inject_covariates
        
        # Sanity check for stochastic mode
        if condition_mode == "stochastic" and regularization <= 0:
            raise ValueError("Stochastic condition encoding requires regularization > 0")
        
        # Build velocity field network
        self.velocity_field = ConditionalVelocityField(
            data_dim=self.n_genes,
            condition_dim=self.n_perts,
            hidden_dim=hidden_dim,
            n_hidden_layers=n_hidden_layers,
            time_embedding_dim=time_embedding_dim,
            condition_embedding_dim=condition_embedding_dim,
            conditioning=conditioning,
            condition_mode=condition_mode,
            regularization=regularization,
            time_freqs=1024,
            time_max_period=10000,
            dropout=dropout,
            pooling=pooling,
            layer_norm=layer_norm,
        )
        
        # Build solver
        self.solver = OTFlowMatching(
            vf=self.velocity_field,
            flow_type=flow_type,
            noise_schedule=noise_schedule,
        )
    
    def forward(
        self,
        x_src: torch.Tensor,
        x_tgt: torch.Tensor,
        perturbations: torch.Tensor,
        covariates: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass computing the flow matching loss.
        
        Args:
            x_src: Source (control) expression, shape (batch_size, n_genes)
            x_tgt: Target (perturbed) expression, shape (batch_size, n_genes)
            perturbations: Perturbation condition, shape (batch_size, n_perts) or (batch_size, 1, n_perts)
            covariates: Additional covariates, optional
        
        Returns:
            Dictionary with 'loss' and other metrics
        """
        # Handle perturbation shape
        if perturbations.dim() == 2:
            perturbations = perturbations.unsqueeze(1)  # (batch, 1, n_perts)
        
        # Build conditions dictionary
        conditions = {
            "perturbations": perturbations,
        }
        if self.inject_covariates and covariates is not None:
            conditions["covariates"] = covariates
        
        # Compute loss
        loss, loss_dict = self.solver(x_src, x_tgt, conditions)
        
        return {"loss": loss, **loss_dict}
    
    def training_step(self, batch: Batch, batch_idx: int) -> torch.Tensor:
        """Training step."""
        x_perturbed, x_control, perturbations, covariates, _ = self.unpack_batch(batch)
        
        # Forward pass
        output = self.forward(
            x_src=x_control,
            x_tgt=x_perturbed,
            perturbations=perturbations,
            covariates=covariates,
        )
        
        loss = output["loss"]
        
        # Log metrics
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train_fm_loss", output["flow_matching_loss"], on_step=False, on_epoch=True)
        self.log("train_reg_loss", output["encoder_regularization"], on_step=False, on_epoch=True)
        
        return loss
    
    def validation_step(self, batch: Batch, batch_idx: int) -> torch.Tensor:
        """Validation step."""
        x_perturbed, x_control, perturbations, covariates, _ = self.unpack_batch(batch)
        
        # Forward pass
        output = self.forward(
            x_src=x_control,
            x_tgt=x_perturbed,
            perturbations=perturbations,
            covariates=covariates,
        )
        
        loss = output["loss"]
        
        # Log metrics
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val_fm_loss", output["flow_matching_loss"], on_step=False, on_epoch=True)
        self.log("val_reg_loss", output["encoder_regularization"], on_step=False, on_epoch=True)
        
        return loss
    
    @torch.no_grad()
    def predict(self, counterfactual_batch: Batch) -> torch.Tensor:
        """
        Predict the perturbed expression by integrating the velocity field.
        
        Args:
            counterfactual_batch: Batch with control expression and perturbations
        
        Returns:
            Predicted perturbed expression, shape (batch_size, n_genes)
        """
        x_control, _, perturbations, covariates, _ = self.unpack_batch(counterfactual_batch)
        
        # Handle perturbation shape
        if perturbations.dim() == 2:
            perturbations = perturbations.unsqueeze(1)  # (batch, 1, n_perts)
        
        # Build conditions
        conditions = {
            "perturbations": perturbations,
        }
        if self.inject_covariates and covariates is not None:
            conditions["covariates"] = covariates
        
        # Integrate ODE to get prediction
        predicted = self.solver.predict(
            src=x_control,
            conditions=conditions,
            num_steps=self.num_flow_steps,
        )
        
        return predicted
    
    def get_condition_embedding(
        self,
        perturbations: torch.Tensor,
        covariates: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Get the learned condition embedding.
        
        Args:
            perturbations: Perturbation condition, shape (batch_size, 1, n_perts) or (batch_size, n_perts)
            covariates: Optional covariates
        
        Returns:
            (mean, logvar) of shape (batch_size, condition_embedding_dim)
        """
        if perturbations.dim() == 2:
            perturbations = perturbations.unsqueeze(1)
        
        conditions = {
            "perturbations": perturbations,
        }
        if self.inject_covariates and covariates is not None:
            conditions["covariates"] = covariates
        
        mean, logvar = self.velocity_field.condition_encoder(conditions, training=False)
        
        return mean, logvar
    
    @property
    def condition_embedding_dim(self) -> int:
        """Get condition embedding dimension."""
        return self.velocity_field.condition_embedding_dim
    
    @property
    def data_dim(self) -> int:
        """Get data dimension."""
        return self.velocity_field.data_dim


if __name__ == "__main__":
    # Test the model
    batch_size = 16
    n_genes = 2000
    n_perts = 128
    
    model = CellFlow(
        n_genes=n_genes,
        n_perts=n_perts,
        hidden_dim=512,
        n_hidden_layers=2,
        condition_mode="stochastic",
        conditioning="concatenation",
        regularization=1.0,
    )
    
    # Create dummy batch
    x_control = torch.randn(batch_size, n_genes)
    x_perturbed = torch.randn(batch_size, n_genes)
    perturbations = torch.randn(batch_size, n_perts)
    
    # Test forward
    output = model(x_control, x_perturbed, perturbations)
    print(f"Loss: {output['loss'].item():.4f}")
    
    # Test prediction
    from d2r2.data.types import Batch
    
    batch = Batch(
        gene_expression=x_control.unsqueeze(1),
        controls=x_control.unsqueeze(1),
        perturbations=perturbations.unsqueeze(1),
        covariates=None,
        embeddings=None,
        gene_names=None,
    )
    
    pred = model.predict(batch)
    print(f"Predicted shape: {pred.shape}")
    
    # Test condition embedding
    mean, logvar = model.get_condition_embedding(perturbations)
    print(f"Condition embedding shape: {mean.shape}, {logvar.shape}")
    
    print("All tests passed!")
