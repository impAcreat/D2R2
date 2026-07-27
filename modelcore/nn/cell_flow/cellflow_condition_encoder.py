"""
Condition Encoder for CellFlow-style perturbation modeling.

Implements set encoding with deterministic or stochastic modes,
supporting various pooling strategies.
"""

import torch
import torch.nn as nn
from typing import Dict, Literal, Sequence
from d2r2.modelcore.nn.SiLUmlp import MLP


class PoolingModule(nn.Module):
    """Base class for pooling operations."""
    
    def forward(self, x: torch.Tensor, mask: torch.Tensor, training: bool = True) -> torch.Tensor:
        """
        Args:
            x: (batch_size, set_size, feature_dim)
            mask: (batch_size, set_size, 1)
        Returns:
            (batch_size, feature_dim)
        """
        raise NotImplementedError


class MeanPooling(PoolingModule):
    """Simple mean pooling."""
    
    def forward(self, x: torch.Tensor, mask: torch.Tensor, training: bool = True) -> torch.Tensor:
        return torch.sum(x * mask, dim=1) / (torch.sum(mask, dim=1) + 1e-8)


class TokenAttentionPooling(PoolingModule):
    """Attention pooling with a learnable token."""
    
    def __init__(self, hidden_dim: int = 64):
        super().__init__()
        self.token = nn.Parameter(torch.randn(hidden_dim))
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=1,
            batch_first=True,
        )
        nn.init.xavier_uniform_(self.token.unsqueeze(0))
    
    def forward(self, x: torch.Tensor, mask: torch.Tensor, training: bool = True) -> torch.Tensor:
        # x: (batch_size, set_size, hidden_dim)
        # mask: (batch_size, set_size, 1)
        batch_size = x.shape[0]
        
        # Mask out invalid positions
        x_masked = x * mask
        
        # Expand token for batch
        token = self.token.unsqueeze(0).unsqueeze(0).expand(batch_size, 1, -1)  # (batch, 1, hidden_dim)
        
        # Attention
        attn_output, _ = self.attention(
            token, x_masked, x_masked,
            key_padding_mask=(mask.squeeze(-1) < 0.5)
        )
        return attn_output.squeeze(1)  # (batch_size, hidden_dim)


class SeedAttentionPooling(PoolingModule):
    """Attention pooling using the first element as seed."""
    
    def __init__(self, hidden_dim: int = 64):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=1,
            batch_first=True,
        )
    
    def forward(self, x: torch.Tensor, mask: torch.Tensor, training: bool = True) -> torch.Tensor:
        # x: (batch_size, set_size, hidden_dim)
        batch_size = x.shape[0]
        
        # Use first element as seed
        seed = x[:, 0:1, :]  # (batch, 1, hidden_dim)
        
        # Mask out invalid positions
        x_masked = x * mask
        
        # Attention
        attn_output, _ = self.attention(
            seed, x_masked, x_masked,
            key_padding_mask=(mask.squeeze(-1) < 0.5)
        )
        return attn_output.squeeze(1)  # (batch_size, hidden_dim)


class ConditionEncoder(nn.Module):
    """
    Encoder for conditions represented as sets of perturbations.
    
    Supports both deterministic and stochastic encoding modes.
    """
    
    def __init__(
        self,
        condition_dim: int,
        output_dim: int,
        hidden_dim: int = 256,
        n_hidden_layers: int = 2,
        condition_mode: Literal["deterministic", "stochastic"] = "deterministic",
        regularization: float = 1.0,
        pooling: Literal["mean", "attention_token", "attention_seed"] = "attention_token",
        mask_value: float = 0.0,
    ):
        """
        Args:
            condition_dim: Input condition dimension (e.g., perturbation embedding dim)
            output_dim: Output embedding dimension
            hidden_dim: Hidden layer dimension
            n_hidden_layers: Number of hidden layers before pooling
            condition_mode: "deterministic" or "stochastic"
            regularization: Regularization strength
            pooling: Pooling method
            mask_value: Value used for masked elements
        """
        super().__init__()
        
        self.condition_dim = condition_dim
        self.output_dim = output_dim
        self.condition_mode = condition_mode
        self.regularization = regularization
        self.pooling_method = pooling
        self.mask_value = mask_value
        
        # MLP before pooling
        self.mlp_before_pool = MLP(
            input_dim=condition_dim,
            hidden_dim=hidden_dim,
            output_dim=hidden_dim,
            n_layers=n_hidden_layers,
            norm="layer",
        )
        
        # Pooling
        if pooling == "mean":
            self.pool = MeanPooling()
        elif pooling == "attention_token":
            self.pool = TokenAttentionPooling(hidden_dim=hidden_dim)
        elif pooling == "attention_seed":
            self.pool = SeedAttentionPooling(hidden_dim=hidden_dim)
        else:
            raise ValueError(f"Unknown pooling method: {pooling}")
        
        # MLP after pooling for mean
        self.mlp_after_pool_mean = MLP(
            input_dim=hidden_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            n_layers=n_hidden_layers,
            norm="layer",
        )
        
        # MLP after pooling for variance (only for stochastic)
        if condition_mode == "stochastic":
            self.mlp_after_pool_logvar = MLP(
                input_dim=hidden_dim,
                hidden_dim=hidden_dim,
                output_dim=output_dim,
                n_layers=n_hidden_layers,
                norm="layer",
            )
    
    def forward(
        self,
        conditions: Dict[str, torch.Tensor | Dict],
        training: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            conditions: Dictionary of condition tensors or nested dicts, each tensor of shape 
                       (batch_size, set_size, cond_dim) or (batch_size, 1, cond_dim) for non-pooled covariates.
                       If a value is a dict, its tensor values will be concatenated.
            training: Whether in training mode
        
        Returns:
            (mean, logvar) each of shape (batch_size, output_dim)
        """
        # Flatten nested dictionaries and collect all tensors
        condition_list = []
        for k, v in conditions.items():
            if isinstance(v, dict):
                # If value is a dictionary, extract all tensor values
                for sub_v in v.values():
                    if isinstance(sub_v, torch.Tensor):
                        condition_list.append(sub_v)
                    else:
                        # Try to convert to tensor if it's not already
                        try:
                            condition_list.append(torch.as_tensor(sub_v))
                        except (TypeError, ValueError):
                            # Skip values that can't be converted to tensors
                            pass
            elif isinstance(v, torch.Tensor):
                condition_list.append(v)
            else:
                # Try to convert to tensor if it's not already
                try:
                    condition_list.append(torch.as_tensor(v))
                except (TypeError, ValueError):
                    # Skip values that can't be converted to tensors
                    pass
        
        if len(condition_list) == 0:
            raise ValueError("At least one condition tensor must be provided")
        
        # Ensure all tensors have 3 dimensions (batch_size, set_size, cond_dim)
        normalized_tensors = []
        for t in condition_list:
            if t.dim() == 2:
                t = t.unsqueeze(1)  # (batch, cond_dim) -> (batch, 1, cond_dim)
            normalized_tensors.append(t)
        
        # Stack along feature dimension: (batch_size, set_size, total_cond_dim)
        conditions_cat = torch.cat(normalized_tensors, dim=-1)
        batch_size, set_size, cond_dim = conditions_cat.shape
        
        # Create mask (1 for valid, 0 for invalid/masked)
        mask = torch.ones(batch_size, set_size, 1, device=conditions_cat.device)
        
        # Apply MLP before pooling
        # Reshape for MLP: (batch_size * set_size, cond_dim)
        x_reshaped = conditions_cat.view(batch_size * set_size, cond_dim)
        x_encoded = self.mlp_before_pool(x_reshaped)  # (batch_size * set_size, hidden_dim)
        x_encoded = x_encoded.view(batch_size, set_size, -1)  # (batch_size, set_size, hidden_dim)
        
        # Pooling
        x_pooled = self.pool(x_encoded, mask, training=training)  # (batch_size, hidden_dim)
        
        # Apply MLP after pooling
        mean = self.mlp_after_pool_mean(x_pooled)  # (batch_size, output_dim)
        
        if self.condition_mode == "stochastic":
            logvar = self.mlp_after_pool_logvar(x_pooled)  # (batch_size, output_dim)
        else:
            logvar = torch.zeros_like(mean)
        
        return mean, logvar
