import lightning as L
import torch
import torch.nn as nn
import torch.nn.functional as F

from d2r2.data.types import Batch
from d2r2.modelcore.models.base import PerturbationModel
from d2r2.modelcore.nn.SiLUmlp import MLP, ResMLP
from d2r2.modelcore.nn.time_encoder import SinusoidalTimeEmbedding

import math

class ConditionalFlowMatching(PerturbationModel):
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
        vae_scaling_factor: float = 1.5625,
        vae_shift_factor: float = 0.25,
        kl_weight: float = 1e-5,
        mode_scale: float = 1.29,
        dropout_conditioning: float = 0.0,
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
        self.latent_dim = latent_dim
        self.n_flow_steps = n_flow_steps
        self.ae_epochs = ae_epochs
        self.vae_scaling_factor = vae_scaling_factor
        self.vae_shift_factor = vae_shift_factor
        self.kl_weight = kl_weight
        self.mode_scale = mode_scale
        self.dropout_conditioning = dropout_conditioning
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
        
    def _build_timestep_mapper(self):
        self.time_mapper = nn.Identity()

    def _build_velocity_network(self, latent_dim: int, hidden_dim: int, n_layers: int):
        """Velocity field parameterized by ResMLP."""
        self._build_timestep_mapper()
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
        x = (x - self.vae_shift_factor) * self.vae_scaling_factor
        h = self.encoder(x)
        mu, logvar = h.chunk(2, dim=-1)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        x = self.decoder(z)
        x = x / self.vae_scaling_factor + self.vae_shift_factor
        return x

    def predict_velocity(self, z, t, condition):
        t_emb = self.time_mlp(self.time_mapper(t))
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
            pred_x1, pred_x0 = self.decode(z_1), self.decode(z_0)
            
            # 1. Combined reconstruction loss: L1 plus cosine similarity.
            rec_loss_val = F.l1_loss(pred_x1, x_1) + F.l1_loss(pred_x0, x_0)
            cos_loss = 2.0 - (F.cosine_similarity(pred_x1, x_1, dim=-1).mean() + 
                              F.cosine_similarity(pred_x0, x_0, dim=-1).mean())
            
            # 2. Non-zero focus loss.
            mask_1, mask_0 = (x_1 > 0).float(), (x_0 > 0).float()
            nz_loss = (F.mse_loss(pred_x1 * mask_1, x_1 * mask_1, reduction='sum') / (mask_1.sum() + 1e-6) +
                       F.mse_loss(pred_x0 * mask_0, x_0 * mask_0, reduction='sum') / (mask_0.sum() + 1e-6))

            # 3. KL linear annealing.
            anneal_progress = min(1.0, self.current_epoch / (self.ae_epochs * 0.5))
            current_kl_weight = self.kl_weight * anneal_progress
            
            kl_div = -0.5 * (torch.sum(1 + logvar_1 - mu_1.pow(2) - logvar_1.exp(), dim=-1).mean() + 
                             torch.sum(1 + logvar_0 - mu_0.pow(2) - logvar_0.exp(), dim=-1).mean())
            
            # 1.0*Rec + 0.5*NZ + 0.5*Cos + KL
            loss = rec_loss_val + 0.5 * nz_loss + 0.5 * cos_loss + current_kl_weight * kl_div
            
            self.log_dict({
                "train_rec": rec_loss_val, 
                "train_nz": nz_loss, 
                "train_cos": cos_loss,
                "train_kl": kl_div,
                "kl_w": current_kl_weight
            }, prog_bar=True)
            return loss

        # Stage 2: Flow Matching (on frozen/stable latent space)
        else:
            z_1, z_0 = self.reparameterize(mu_1, logvar_1), self.reparameterize(mu_0, logvar_0)
            condition = p
            if self.inject_covariates and covs is not None:
                condition = torch.cat([condition, covs], dim=1)
                
            if torch.rand(1).item() < self.dropout_conditioning:
                condition = torch.zeros_like(condition)
            
            # mode sampling from Scaling Rectified Flow Transformers for High-Resolution Image Synthesis(https://arxiv.org/abs/2403.03206)
            u = torch.rand(x_1.shape[0], 1, device=self.device)
            t = 1 - u - self.mode_scale * (torch.cos(math.pi * u / 2) ** 2 - 1 + u)
            z_t = (1 - t) * z_0 + t * z_1
            v_pred = self.predict_velocity(z_t, t, condition)
            loss_fm = F.mse_loss(v_pred, z_1 - z_0)
            self.log("train_fm", loss_fm, prog_bar=True)
            return loss_fm

    def validation_step(self, batch: Batch, batch_idx: int) -> torch.Tensor:
        x_1, x_0, p, covs, _ = self.unpack_batch(batch)
        mu_1, logvar_1 = self.encode(x_1)
        mu_0, logvar_0 = self.encode(x_0)

        # --- Basic evaluation metrics for AE quality ---
        pred_x1 = self.decode(mu_1)
        # Cosine similarity checks whether expression patterns are captured.
        val_cos = F.cosine_similarity(pred_x1, x_1, dim=-1).mean()
        # Non-zero MSE helps detect collapse toward mean predictions.
        mask_1 = (x_1 > 0).float()
        val_nz_mse = F.mse_loss(pred_x1 * mask_1, x_1 * mask_1, reduction='sum') / (mask_1.sum() + 1e-6)
        
        self.log_dict({"val_cos": val_cos, "val_nz_mse": val_nz_mse}, prog_bar=True)

        # --- Stage-wise loss computation ---
        if self.current_epoch < self.ae_epochs:
            # Stage 1: VAE validation with the same L1 logic as training.
            val_loss = F.l1_loss(pred_x1, x_1) + F.l1_loss(self.decode(mu_0), x_0)
        
        else:
            # Stage 2: Flow Matching
            # 1. Use reparameterized z instead of mu.
            z_1, z_0 = self.reparameterize(mu_1, logvar_1), self.reparameterize(mu_0, logvar_0)
            
            # 2. Build conditioning without classifier-free dropout in validation.
            condition = p
            if self.inject_covariates and covs is not None:
                condition = torch.cat([condition, covs], dim=1)
            
            # 3. Mode Sampling (Scaling Rectified Flow)
            u = torch.rand(x_1.shape[0], 1, device=self.device)
            t = 1 - u - self.mode_scale * (torch.cos(torch.pi * u / 2) ** 2 - 1 + u)
            
            # 4. Compute the trajectory point and predicted velocity.
            z_t = (1 - t) * z_0 + t * z_1
            v_pred = self.predict_velocity(z_t, t, condition)
            
            # 5. Align the loss target with z_1 - z_0.
            val_loss = F.mse_loss(v_pred, z_1 - z_0)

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
            curr_z = self.reparameterize(*self.encode(x_0))
            timesteps = torch.linspace(0, 1, self.n_flow_steps + 1, device=self.device)
            
            # Euler integration
            for step in range(self.n_flow_steps):
                dt = timesteps[step + 1] - timesteps[step]
                t = torch.full((x_0.shape[0], 1), timesteps[step], device=self.device)
                curr_z = curr_z + self.predict_velocity(curr_z, t, condition) * dt

            return self.decode(curr_z)
