import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from d2r2.modelcore.nn.mdm import Config, MDMCrossAttentionBlock


class ControlEmbedder(nn.Module):
    def __init__(
        self,
        input_dim,
        token_dim,
        seq_len,
        config: Config,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.token_dim = token_dim

        self.queries = nn.Parameter(torch.empty(1, seq_len, token_dim))
        self.blocks = nn.ModuleList(
            [MDMCrossAttentionBlock(config) for _ in range(config.n_control_layer)]
        )
        self.input_norm = nn.LayerNorm(input_dim)
        self.context_proj = nn.Linear(1, token_dim)
        self.context_norm = nn.LayerNorm(token_dim)

    def forward(self, x, noise_std: float = 0.0):
        batch_size = x.shape[0]

        queries = self.queries.expand(batch_size, -1, -1)
        x = self.input_norm(x)
        if self.training and noise_std > 0.0:
            x = x + torch.randn_like(x) * noise_std

        context = self.context_proj(x.unsqueeze(-1))
        context = self.context_norm(context)

        out = queries
        for block in self.blocks:
            out = block(out, context)

        return out


class PEOrdinalHead(nn.Module):
    def __init__(self, num_bins: int, config: Config):
        super().__init__()

        pe = torch.zeros(num_bins, config.n_embd)
        position = torch.arange(0, num_bins, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, config.n_embd, 2).float()
            * (-math.log(10000.0) / config.n_embd)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = F.normalize(pe, p=2, dim=-1)
        self.register_buffer("class_embeddings", pe)

        self.adapter = nn.Linear(config.n_embd, config.n_embd, bias=False)
        torch.nn.init.eye_(self.adapter.weight)
        self.temperature = nn.Parameter(torch.tensor(1.0 / math.sqrt(config.n_embd)))

    def forward(self, x):
        x_proj = self.adapter(x)
        logits = F.linear(x_proj, self.class_embeddings)
        return logits * self.temperature
