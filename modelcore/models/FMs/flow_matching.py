import lightning as L
import torch
import torch.nn as nn
import torch.nn.functional as F

from d2r2.data.types import Batch
from d2r2.modelcore.models.base import PerturbationModel
from d2r2.modelcore.nn.SiLUmlp import MLP, ResMLP
from d2r2.modelcore.nn.time_encoder import SinusoidalTimeEmbedding


class FlowMatchingModel(PerturbationModel):
    def __init__(
        self,
        n_genes: int,
        n_perts: int,
        latent_dim: int = 64,
        hidden_dim: int = 256,
        n_hidden_layers: int = 3,
        n_flow_steps: int = 20,
        ae_epochs: int = 50,
        alpha_rec: float = 1.0,
        kl_weight: float = 1e-4,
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

        if n_genes is not None:
            self.n_genes = n_genes
        if n_perts is not None:
            self.n_perts = n_perts
        print('[debug] n_genes:', self.n_genes, 'n_perts:', self.n_perts)
        self.latent_dim = latent_dim
        self.n_flow_steps = n_flow_steps
        self.ae_epochs = ae_epochs
        self.kl_weight = kl_weight
        self.alpha_rec = alpha_rec
        self.inject_covariates = inject_covariates

        # Condition dimension setup
        self.condition_dim = self.n_perts
        if inject_covariates and datamodule is not None:
            n_covs = len(datamodule.train_context.get("covariate_keys", []))
            self.condition_dim += n_covs

        # VAE Encoder: Output 2 * latent_dim for mu and logvar
        self.encoder = MLP(
            input_dim=self.n_genes,
            hidden_dim=hidden_dim,
            output_dim=latent_dim * 2,
            n_layers=n_hidden_layers,
            norm="layer",
        )

        # Decoder: Maps latent back to gene expression
        self.decoder = MLP(
            input_dim=latent_dim,
            hidden_dim=hidden_dim,
            output_dim=self.n_genes,
            n_layers=n_hidden_layers,
            norm="layer",
        )

        self._build_velocity_network(latent_dim, hidden_dim, n_hidden_layers)

    def _build_velocity_network(self, latent_dim: int, hidden_dim: int, n_layers: int):
        """Velocity field parameterized by ResMLP."""
        # Sinusoidal embedding + MLP projection
        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        # self.time_embed = MLP(1, hidden_dim, hidden_dim, n_layers=1, norm="layer")

        self.cond_embed = MLP(self.condition_dim, hidden_dim, hidden_dim, n_layers=1, norm="layer")
        self.z_proj = nn.Linear(latent_dim, hidden_dim)
        self.velocity_res = ResMLP(hidden_dim, hidden_dim, n_layers=n_layers)
        self.velocity_out = nn.Linear(hidden_dim, latent_dim)

    def encode(self, x):
        h = self.encoder(x)
        mu, logvar = h.chunk(2, dim=-1)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        return self.decoder(z)

    def compute_velocity(self, z, t, condition):
        t_emb = self.time_mlp(t)
        c_emb = self.cond_embed(condition)
        h = self.z_proj(z) + t_emb + c_emb
        return self.velocity_out(self.velocity_res(h))

    def on_train_epoch_start(self) -> None:
        """Freeze/Unfreeze modules based on training stage."""
        is_ae_stage = self.current_epoch < self.ae_epochs
        # AE parameters
        self.encoder.requires_grad_(is_ae_stage)
        self.decoder.requires_grad_(is_ae_stage)
        # Velocity parameters
        self.time_mlp.requires_grad_(not is_ae_stage)
        self.cond_embed.requires_grad_(not is_ae_stage)
        self.z_proj.requires_grad_(not is_ae_stage)
        self.velocity_res.requires_grad_(not is_ae_stage)
        self.velocity_out.requires_grad_(not is_ae_stage)

    def training_step(self, batch: Batch, batch_idx: int) -> torch.Tensor:
        x_1, x_0, p, covs, _ = self.unpack_batch(batch)
        mu_1, logvar_1 = self.encode(x_1)
        mu_0, logvar_0 = self.encode(x_0)

        # Stage 1: VAE Training
        if self.current_epoch < self.ae_epochs:
            z_1, z_0 = self.reparameterize(mu_1, logvar_1), self.reparameterize(mu_0, logvar_0)
            rec_loss = F.mse_loss(self.decode(z_1), x_1) + F.mse_loss(self.decode(z_0), x_0)
            kl_loss = -0.5 * (torch.sum(1 + logvar_1 - mu_1.pow(2) - logvar_1.exp(), dim=-1).mean() + 
                              torch.sum(1 + logvar_0 - mu_0.pow(2) - logvar_0.exp(), dim=-1).mean())
            loss = rec_loss + self.kl_weight * kl_loss
            self.log_dict({"train_rec": rec_loss, "train_kl": kl_loss}, prog_bar=True)
            return loss

        # Stage 2: Flow Matching (on frozen/stable latent space)
        else:
            condition = p
            if self.inject_covariates and covs is not None:
                condition = torch.cat([condition, covs], dim=1)
            
            t = torch.rand(x_1.shape[0], 1, device=self.device)
            z_t = mu_0 + t * (mu_1 - mu_0)
            v_pred = self.compute_velocity(z_t, t, condition)
            loss_fm = F.mse_loss(v_pred, mu_1 - mu_0)
            self.log("train_fm", loss_fm, prog_bar=True)
            return loss_fm

    def validation_step(self, batch: Batch, batch_idx: int) -> torch.Tensor:
        # Simplified validation tracking
        x_1, x_0, p, _, _ = self.unpack_batch(batch)
        mu_1, _ = self.encode(x_1)
        mu_0, _ = self.encode(x_0)
        
        if self.current_epoch < self.ae_epochs:
            val_loss = F.mse_loss(self.decode(mu_1), x_1) + F.mse_loss(self.decode(mu_0), x_0)
        else:
            t = torch.rand(x_1.shape[0], 1, device=self.device)
            z_t = mu_0 + t * (mu_1 - mu_0)
            v_pred = self.compute_velocity(z_t, t, p)
            val_loss = F.mse_loss(v_pred, mu_1 - mu_0)
            
        self.log("val_loss", val_loss, prog_bar=True)
        return val_loss

    def predict(self, batch: Batch) -> torch.Tensor:
        """ODE Integration with Residual Correction."""
        x_0 = batch.gene_expression.to(self.device)
        p = batch.perturbations.to(self.device)
        
        condition = p
        if self.inject_covariates:
            cov_list = [v.to(self.device) for v in batch.covariates.values()]
            if cov_list: condition = torch.cat([condition] + cov_list, dim=1)

        with torch.no_grad():
            mu_0, _ = self.encode(x_0)
            curr_z = mu_0.clone()
            
            # Euler integration
            dt = 1.0 / self.n_flow_steps
            for step in range(self.n_flow_steps):
                t = torch.full((x_0.shape[0], 1), step * dt, device=self.device)
                curr_z += self.compute_velocity(curr_z, t, condition) * dt

            # Residual Correction: Pred = x_0 + (Dec(z_t) - Dec(z_0))
            delta = self.decode(curr_z) - self.decode(mu_0)
            return x_0 + delta