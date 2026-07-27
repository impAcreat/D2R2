import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math

class GaussianFourierProjection(nn.Module):
    def __init__(self, embed_dim, scale=30.0):
        super().__init__()
        # W is a fixed random weight and is not trained.
        self.W = nn.Parameter(torch.randn(embed_dim // 2) * scale, requires_grad=False)

    def forward(self, x):
        # x: [Batch, 1]
        x_proj = 2 * np.pi * x * self.W[None, :]
        return torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=-1)
    

class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, embedding_dim: int):
        super().__init__()
        self.embedding_dim = embedding_dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: (batch, 1) in [0, 1]
        half_dim = self.embedding_dim // 2
        # Scale time to a larger range (e.g., 0-1000) for better frequency resolution
        emb = torch.exp(torch.arange(half_dim, device=t.device).float() * -(torch.log(torch.tensor(10000.0)) / (half_dim - 1)))
        emb = t * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb
