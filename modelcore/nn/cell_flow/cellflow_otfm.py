"""
OT Flow Matching (OTFM) Solver implementation for CellFlow-style training.

Implements the flow matching loss and optimal transport matching.
"""

import torch
import torch.nn as nn
from typing import Callable, Dict

from d2r2.modelcore.nn.cell_flow.cellflow_velocity_field import ConditionalVelocityField


def linear_matching(src: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    """
    Linear optimal transport matching.
    
    Args:
        src: Source samples, shape (n_samples, data_dim)
        tgt: Target samples, shape (n_samples, data_dim)
    
    Returns:
        Matching matrix of shape (n_samples, n_samples)
    """
    # Compute pairwise distances
    dist = torch.cdist(src, tgt)  # (n_samples, n_samples)
    
    # Convert to matching matrix (can be refined with Hungarian algorithm)
    # For simplicity, use nearest neighbor matching
    matching_indices = torch.argmin(dist, dim=1)
    matching_matrix = torch.zeros_like(dist)
    matching_matrix[torch.arange(src.shape[0]), matching_indices] = 1.0
    
    return matching_matrix


def sample_joint(matching_matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Sample joint indices from matching matrix.
    
    Args:
        matching_matrix: Matching matrix of shape (n_samples, n_samples)
    
    Returns:
        (src_indices, tgt_indices)
    """
    src_indices, tgt_indices = torch.nonzero(matching_matrix, as_tuple=True)
    return src_indices, tgt_indices


class OTFlowMatching(nn.Module):
    """
    Optimal Transport Flow Matching solver for perturbation prediction.
    
    Implements flow matching loss:
        L = E[||v_t(x_t, t, c) - u_t(x_0, x_1, t)||^2]
    
    where:
        x_t = (1-t) * x_0 + t * x_1  (constant noise flow)
        u_t = x_1 - x_0  (target velocity)
    """
    
    def __init__(
        self,
        vf: ConditionalVelocityField,
        flow_type: str = "constant_noise",
        noise_schedule: float = 0.0,
        match_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
        ema_decay: float = 1.0,
    ):
        """
        Args:
            vf: Velocity field network
            flow_type: Type of probability path ("constant_noise" or "bridge")
            noise_schedule: Noise level for constant noise flow (sigma)
            match_fn: Matching function for OT
            ema_decay: EMA decay factor for inference state
        """
        super().__init__()
        
        self.vf = vf
        self.flow_type = flow_type
        self.noise_schedule = noise_schedule
        self.match_fn = match_fn or linear_matching
        self.ema_decay = ema_decay
        self.is_trained = False
    
    def compute_flow_matching_loss(
        self,
        v_pred: torch.Tensor,
        src: torch.Tensor,
        tgt: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute flow matching loss.
        
        Args:
            v_pred: Predicted velocity, shape (batch_size, data_dim)
            src: Source samples, shape (batch_size, data_dim)
            tgt: Target samples, shape (batch_size, data_dim)
            t: Time, shape (batch_size,)
        
        Returns:
            Flow matching loss (scalar)
        """
        # Compute target velocity
        u_t = tgt - src  # (batch_size, data_dim)
        
        # Flow matching loss(mse)
        loss = torch.mean((v_pred - u_t) ** 2)
        
        return loss
    
    def compute_encoder_regularization(
        self,
        cond_mean: torch.Tensor,
        cond_logvar: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute encoder regularization loss.
        
        For deterministic mode: L2 regularization
        For stochastic mode: KL divergence regularization (VAE)
        
        Args:
            cond_mean: Condition mean, shape (batch_size, embedding_dim)
            cond_logvar: Condition log-variance, shape (batch_size, embedding_dim)
        
        Returns:
            Regularization loss (scalar)
        """
        if self.vf.condition_mode == "deterministic":
            # L2 regularization
            reg_loss = 0.5 * torch.mean(cond_mean ** 2)
        elif self.vf.condition_mode == "stochastic":
            # KL divergence: -0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
            kl_loss = -0.5 * torch.mean(1 + cond_logvar - cond_mean ** 2 - torch.exp(cond_logvar))
            # L2 regularization on mean
            l2_loss = 0.5 * torch.mean(cond_mean ** 2)
            reg_loss = kl_loss + l2_loss
        else:
            reg_loss = torch.tensor(0.0, device=cond_mean.device)
        
        return reg_loss * self.vf.regularization
    
    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
        conditions: Dict[str, torch.Tensor],
        t: torch.Tensor | None = None,
        encoder_noise: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Compute loss for a batch.
        
        Args:
            src: Source samples (control), shape (batch_size, data_dim)
            tgt: Target samples (perturbed), shape (batch_size, data_dim)
            conditions: Dictionary of condition tensors
            t: Time samples, shape (batch_size,). If None, sample uniformly
            encoder_noise: Noise for stochastic encoding
        
        Returns:
            (total_loss, loss_dict)
        """
        batch_size = src.shape[0]
        device = src.device
        
        # Sample time if not provided
        if t is None:
            t = torch.rand(batch_size, device=device)
        
        # Ensure t is the right shape
        if t.dim() == 2:
            t = t.squeeze(-1)
        
        # Sample encoder noise if needed
        if encoder_noise is None and self.vf.condition_mode == "stochastic":
            encoder_noise = torch.randn(batch_size, self.vf.condition_embedding_dim, device=device)
        
        # Compute x_t on the flow
        # For constant noise flow: x_t = (1-t) * x_0 + t * x_1
        t_expanded = t.view(-1, 1)  # (batch_size, 1)
        x_t = (1.0 - t_expanded) * src + t_expanded * tgt
        
        # Predict velocity
        v_pred, cond_mean, cond_logvar = self.vf(
            t, x_t, conditions, encoder_noise, training=True
        )
        
        # Compute losses
        fm_loss = self.compute_flow_matching_loss(v_pred, src, tgt, t)
        enc_reg = self.compute_encoder_regularization(cond_mean, cond_logvar)
        total_loss = fm_loss + enc_reg
        
        loss_dict = {
            "loss": total_loss,
            "flow_matching_loss": fm_loss,
            "encoder_regularization": enc_reg,
        }
        
        return total_loss, loss_dict
    
    @torch.no_grad()
    def predict(
        self,
        src: torch.Tensor,
        conditions: Dict[str, torch.Tensor],
        num_steps: int = 100,
    ) -> torch.Tensor:
        """
        Predict target samples by solving ODE.
        
        dx/dt = v_t(x_t, t, c)
        
        Args:
            src: Source samples, shape (batch_size, data_dim)
            conditions: Dictionary of condition tensors
            num_steps: Number of integration steps
        
        Returns:
            Predicted samples, shape (batch_size, data_dim)
        """
        batch_size = src.shape[0]
        device = src.device
        
        # Simple Euler integration
        x_t = src.clone()
        dt = 1.0 / num_steps
        
        for i in range(num_steps):
            t = torch.full((batch_size,), i * dt, device=device)
            
            v_t, _, _ = self.vf(
                t, x_t, conditions, encoder_noise=None, training=False
            )
            
            x_t = x_t + v_t * dt
        
        return x_t


if __name__ == "__main__":
    from d2r2.modelcore.nn.cell_flow.cellflow_velocity_field import ConditionalVelocityField
    
    batch_size = 16
    data_dim = 2000
    condition_dim = 128
    
    vf = ConditionalVelocityField(
        data_dim=data_dim,
        condition_dim=condition_dim,
        hidden_dim=512,
    )
    
    solver = OTFlowMatching(vf)
    
    # Test forward pass
    src = torch.randn(batch_size, data_dim)
    tgt = torch.randn(batch_size, data_dim)
    conditions = {
        "perturbations": torch.randn(batch_size, 1, condition_dim),
    }
    
    loss, loss_dict = solver(src, tgt, conditions)
    
    print(f"Loss: {loss.item():.4f}")
    print(f"Loss dict: {loss_dict}")
    
    # Test prediction
    pred = solver.predict(src, conditions, num_steps=50)
    print(f"Predicted shape: {pred.shape}")
    
    assert loss.shape == torch.Size([])
    assert pred.shape == (batch_size, data_dim)
    
    print("Test passed!")
