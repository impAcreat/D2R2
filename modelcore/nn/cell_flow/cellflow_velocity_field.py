"""
Conditional Velocity Field Network for CellFlow-style flow matching.

Implements the neural network parameterizing the velocity field v_t(x_t, t, c).
"""

import torch
import torch.nn as nn
from typing import Dict, Literal
import math

from d2r2.modelcore.nn.SiLUmlp import MLP, ResMLP
from d2r2.modelcore.nn.cell_flow.cellflow_condition_encoder import ConditionEncoder


class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal time embeddings."""
    
    def __init__(self, hidden_dim: int, time_freqs: int = 1024, time_max_period: int = 10000):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.time_freqs = time_freqs
        self.time_max_period = time_max_period
        
        # Precompute frequency bands
        freqs = torch.arange(0, hidden_dim, 2, dtype=torch.float32)
        freqs = freqs / hidden_dim
        inv_freqs = self.time_max_period ** (-freqs)
        self.register_buffer("inv_freqs", inv_freqs)
    
    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            t: (batch_size,) or (batch_size, 1)
        Returns:
            (batch_size, hidden_dim)
        """
        if t.dim() == 1:
            t = t.unsqueeze(-1)
        
        freqs = torch.einsum("... i , j -> ... i j", t, self.inv_freqs)
        pos_emb = torch.cat([freqs.sin(), freqs.cos()], dim=-1)
        
        # Handle odd hidden_dim by padding
        if pos_emb.shape[-1] < self.hidden_dim:
            pad_size = self.hidden_dim - pos_emb.shape[-1]
            pos_emb = torch.cat([pos_emb, torch.zeros_like(pos_emb[..., :1])], dim=-1)
        
        return pos_emb.squeeze(1)


class FilmBlock(nn.Module):
    """FiLM (Feature-wise Linear Modulation) conditioning block."""
    
    def __init__(self, input_dim: int, cond_dim: int):
        super().__init__()
        self.fc_scale = nn.Linear(cond_dim, input_dim)
        self.fc_shift = nn.Linear(cond_dim, input_dim)
        
        nn.init.zeros_(self.fc_scale.weight)
        nn.init.ones_(self.fc_scale.bias)
        nn.init.zeros_(self.fc_shift.weight)
        nn.init.zeros_(self.fc_shift.bias)
    
    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch_size, input_dim)
            cond: (batch_size, cond_dim)
        Returns:
            (batch_size, input_dim)
        """
        scale = self.fc_scale(cond)
        shift = self.fc_shift(cond)
        return x * scale + shift


class ResNetBlock(nn.Module):
    """Residual connection for conditioning."""
    
    def __init__(self, input_dim: int, cond_dim: int):
        super().__init__()
        self.fc = nn.Linear(cond_dim, input_dim)
        nn.init.zeros_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)
    
    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch_size, input_dim)
            cond: (batch_size, cond_dim)
        Returns:
            (batch_size, input_dim)
        """
        return x + self.fc(cond)


class ConditionalVelocityField(nn.Module):
    """
    Neural network parameterizing the conditional velocity field.
    
    Architecture:
        1. Time encoder: sinusoidal + MLP
        2. Data encoder: MLP
        3. Condition encoder: set encoder (pooling-based)
        4. Conditioning block: concatenation, FiLM, or ResNet
        5. Decoder: MLP
        6. Output layer: Dense layer
    """
    
    def __init__(
        self,
        data_dim: int,
        condition_dim: int,
        hidden_dim: int = 2048,
        n_hidden_layers: int = 3,
        time_embedding_dim: int = 1024,
        condition_embedding_dim: int = 256,
        conditioning: Literal["concatenation", "film", "resnet"] = "concatenation",
        condition_mode: Literal["deterministic", "stochastic"] = "deterministic",
        regularization: float = 1.0,
        time_freqs: int = 1024,
        time_max_period: int = 10000,
        dropout: float = 0.0,
        pooling: Literal["mean", "attention_token", "attention_seed"] = "attention_token",
        layer_norm: bool = False,
    ):
        """
        Args:
            data_dim: Input data dimension (e.g., number of genes)
            condition_dim: Input condition dimension
            hidden_dim: Hidden layer dimension for MLPs
            n_hidden_layers: Number of hidden layers in MLPs
            time_embedding_dim: Dimension of time embedding
            condition_embedding_dim: Dimension of condition embedding
            conditioning: How to combine time/condition/data
            condition_mode: "deterministic" or "stochastic" encoding
            regularization: Regularization strength for encoder
            time_freqs: Number of time frequency bands
            time_max_period: Maximum period for time embeddings
            dropout: Dropout rate
            pooling: Pooling method for condition encoder
            layer_norm: Whether to apply layer normalization before concatenation
        """
        super().__init__()
        
        self.data_dim = data_dim
        self.condition_dim = condition_dim
        self.hidden_dim = hidden_dim
        self.condition_embedding_dim = condition_embedding_dim
        self.conditioning = conditioning
        self.condition_mode = condition_mode
        self.regularization = regularization
        self.layer_norm = layer_norm
        
        # Time encoder
        self.time_encoder_layer = SinusoidalTimeEmbedding(
            hidden_dim=time_embedding_dim,
            time_freqs=time_freqs,
            time_max_period=time_max_period,
        )
        self.time_encoder = MLP(
            input_dim=time_embedding_dim,
            hidden_dim=hidden_dim,
            output_dim=hidden_dim,
            n_layers=n_hidden_layers,
            norm="layer",
            dropout=dropout,
        )
        
        # Data encoder
        self.data_encoder = MLP(
            input_dim=data_dim,
            hidden_dim=hidden_dim,
            output_dim=hidden_dim,
            n_layers=n_hidden_layers,
            norm="layer",
            dropout=dropout,
        )
        
        # Condition encoder
        self.condition_encoder = ConditionEncoder(
            condition_dim=condition_dim,
            output_dim=condition_embedding_dim,
            hidden_dim=hidden_dim,
            n_hidden_layers=2,
            condition_mode=condition_mode,
            regularization=regularization,
            pooling=pooling,
        )
        
        # Layer normalization (optional)
        if layer_norm:
            self.ln_time = nn.LayerNorm(hidden_dim)
            self.ln_data = nn.LayerNorm(hidden_dim)
            self.ln_cond = nn.LayerNorm(condition_embedding_dim)
        else:
            self.ln_time = nn.Identity()
            self.ln_data = nn.Identity()
            self.ln_cond = nn.Identity()
        
        # Conditioning block
        if conditioning == "concatenation":
            concat_dim = hidden_dim + hidden_dim + condition_embedding_dim
            self.decoder = MLP(
                input_dim=concat_dim,
                hidden_dim=hidden_dim,
                output_dim=hidden_dim,
                n_layers=n_hidden_layers,
                norm="layer",
                dropout=dropout,
            )
        elif conditioning == "film":
            self.film_block = FilmBlock(hidden_dim, hidden_dim + condition_embedding_dim)
            self.decoder = MLP(
                input_dim=hidden_dim,
                hidden_dim=hidden_dim,
                output_dim=hidden_dim,
                n_layers=n_hidden_layers,
                norm="layer",
                dropout=dropout,
            )
        elif conditioning == "resnet":
            self.resnet_block = ResNetBlock(hidden_dim, hidden_dim + condition_embedding_dim)
            self.decoder = MLP(
                input_dim=hidden_dim,
                hidden_dim=hidden_dim,
                output_dim=hidden_dim,
                n_layers=n_hidden_layers,
                norm="layer",
                dropout=dropout,
            )
        else:
            raise ValueError(f"Unknown conditioning method: {conditioning}")
        
        # Output layer
        self.output_layer = nn.Linear(hidden_dim, data_dim)
    
    def forward(
        self,
        t: torch.Tensor,
        x_t: torch.Tensor,
        conditions: Dict[str, torch.Tensor],
        encoder_noise: torch.Tensor | None = None,
        training: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            t: Time, shape (batch_size,)
            x_t: Data at time t, shape (batch_size, data_dim)
            conditions: Dictionary of condition tensors
            encoder_noise: Noise for stochastic encoding, shape (batch_size, condition_embedding_dim)
            training: Whether in training mode
        
        Returns:
            v_t: Velocity prediction, shape (batch_size, data_dim)
            cond_mean: Condition mean, shape (batch_size, condition_embedding_dim)
            cond_logvar: Condition log-variance, shape (batch_size, condition_embedding_dim)
        """
        # Encode time
        t_emb = self.time_encoder_layer(t)  # (batch_size, time_embedding_dim)
        t_encoded = self.time_encoder(t_emb)  # (batch_size, hidden_dim)
        
        # Encode data
        x_encoded = self.data_encoder(x_t)  # (batch_size, hidden_dim)
        
        # Encode condition
        cond_mean, cond_logvar = self.condition_encoder(conditions, training=training)
        
        # Sample from stochastic distribution if needed
        if self.condition_mode == "stochastic" and encoder_noise is not None:
            cond_embedding = cond_mean + encoder_noise * torch.exp(cond_logvar / 2.0)
        else:
            cond_embedding = cond_mean
        
        # Apply layer normalization
        t_encoded = self.ln_time(t_encoded)
        x_encoded = self.ln_data(x_encoded)
        cond_embedding = self.ln_cond(cond_embedding)
        
        # Combine encodings
        if self.conditioning == "concatenation":
            combined = torch.cat([t_encoded, x_encoded, cond_embedding], dim=-1)
        elif self.conditioning == "film":
            cond_combined = torch.cat([t_encoded, cond_embedding], dim=-1)
            combined = self.film_block(x_encoded, cond_combined)
        elif self.conditioning == "resnet":
            cond_combined = torch.cat([t_encoded, cond_embedding], dim=-1)
            combined = self.resnet_block(x_encoded, cond_combined)
        else:
            raise ValueError(f"Unknown conditioning: {self.conditioning}")
        
        # Decode and output
        out = self.decoder(combined)
        v_t = self.output_layer(out)
        
        return v_t, cond_mean, cond_logvar
