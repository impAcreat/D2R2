"""Regulatory Policy Module (RPM) for gene reveal ordering.

RPM combines a biological-prior policy with an adaptive MLP policy.  The
components remain independently addressable for the order ablations, while the
full method exposes one module and one scoring interface.
"""
from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Mapping, Optional

import torch
import torch.nn as nn


class RPMMode(str, Enum):
    """Supported policy variants used by the paper."""

    PRIOR = "prior"
    LEARNED = "learned"
    FULL = "full"


class AdaptiveOrderPolicy(nn.Module):
    """State-aware gene-priority policy optimized with GRPO."""

    def __init__(
        self,
        n_genes: int,
        n_perts: int,
        n_covs: int = 1,
        token_vocab_size: int = 64,
        emb_dim: int = 64,
        hidden_dim: int = 128,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.gene_embedding = nn.Embedding(n_genes, emb_dim)
        self.token_embedding = nn.Embedding(token_vocab_size, emb_dim)
        self.perturbation_projection = nn.Linear(n_perts, emb_dim)
        self.covariate_projection = nn.Linear(max(n_covs, 1), emb_dim)
        self.scorer = nn.Sequential(
            nn.Linear(emb_dim * 4, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        masked_tokens: torch.Tensor,
        perturbation: torch.Tensor,
        covariates: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch_size, sequence_length = masked_tokens.shape
        gene_indices = torch.arange(sequence_length, device=masked_tokens.device)
        gene_features = self.gene_embedding(gene_indices).unsqueeze(0)
        gene_features = gene_features.expand(batch_size, -1, -1)
        token_features = self.token_embedding(
            masked_tokens.long().clamp(0, self.token_embedding.num_embeddings - 1)
        )
        perturbation_features = self.perturbation_projection(
            perturbation.float()
        ).unsqueeze(1)
        perturbation_features = perturbation_features.expand(
            -1, sequence_length, -1
        )
        if covariates is None:
            covariates = masked_tokens.new_zeros(
                (batch_size, self.covariate_projection.in_features),
                dtype=torch.float,
            )
        covariate_features = self.covariate_projection(
            covariates.float()
        ).unsqueeze(1)
        covariate_features = covariate_features.expand(-1, sequence_length, -1)
        features = torch.cat(
            (
                gene_features,
                token_features,
                perturbation_features,
                covariate_features,
            ),
            dim=-1,
        )
        return self.scorer(features).squeeze(-1)


class RegulatoryPolicyModule(nn.Module):
    """Unified biological-prior and adaptive policy.

    Component trainability is controlled by the training stage, not hard-coded
    in the module.  This keeps prior pretraining, GRPO optimization, and
    inference as explicit and reversible modes.
    """

    def __init__(
        self,
        *,
        mode: RPMMode | str,
        biological_prior: Optional[nn.Module] = None,
        adaptive_policy: Optional[AdaptiveOrderPolicy] = None,
        adaptive_weight: float = 0.1,
    ) -> None:
        super().__init__()
        self.mode = RPMMode(mode)
        self.biological_prior = biological_prior
        self.adaptive_policy = adaptive_policy
        self.adaptive_weight = float(adaptive_weight)
        self._validate_components()

    def _validate_components(self) -> None:
        if self.mode in {RPMMode.PRIOR, RPMMode.FULL}:
            if self.biological_prior is None:
                raise ValueError(f"RPM mode {self.mode.value!r} requires a biological prior.")
        if self.mode in {RPMMode.LEARNED, RPMMode.FULL}:
            if self.adaptive_policy is None:
                raise ValueError(f"RPM mode {self.mode.value!r} requires an adaptive policy.")

    @staticmethod
    def standardize(scores: torch.Tensor) -> torch.Tensor:
        scores = scores.float()
        mean = scores.mean(dim=-1, keepdim=True)
        std = scores.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-6)
        return (scores - mean) / std

    def forward(
        self,
        masked_tokens: torch.Tensor,
        perturbation: torch.Tensor,
        covariates: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.mode is RPMMode.PRIOR:
            return self.biological_prior(masked_tokens, perturbation, covariates)
        if self.mode is RPMMode.LEARNED:
            return self.adaptive_policy(masked_tokens, perturbation, covariates)

        prior_scores = self.standardize(
            self.biological_prior(masked_tokens, perturbation, covariates)
        )
        adaptive_scores = self.standardize(
            self.adaptive_policy(masked_tokens, perturbation, covariates)
        )
        return prior_scores + self.adaptive_weight * adaptive_scores

    def set_trainable_components(
        self,
        *,
        biological_prior: bool,
        adaptive_policy: bool,
    ) -> None:
        """Select trainable RPM components for the current training stage."""
        if self.biological_prior is not None:
            self.biological_prior.requires_grad_(biological_prior)
        if self.adaptive_policy is not None:
            self.adaptive_policy.requires_grad_(adaptive_policy)

    @staticmethod
    def _adaptive_state_from_checkpoint(
        checkpoint: Mapping[str, object],
    ) -> dict[str, torch.Tensor]:
        state = checkpoint.get("state_dict", checkpoint)
        if not isinstance(state, Mapping):
            raise TypeError("Adaptive policy checkpoint does not contain a state dictionary.")

        prefixes = (
            "rpm.adaptive_policy.",
            "planner_module.",
            "adaptive_policy.",
        )
        for prefix in prefixes:
            extracted = {
                key[len(prefix) :]: value
                for key, value in state.items()
                if isinstance(key, str) and key.startswith(prefix)
            }
            if extracted:
                return RegulatoryPolicyModule._translate_legacy_keys(extracted)

        tensor_state = {
            key: value
            for key, value in state.items()
            if isinstance(key, str) and isinstance(value, torch.Tensor)
        }
        return RegulatoryPolicyModule._translate_legacy_keys(tensor_state)

    @staticmethod
    def _translate_legacy_keys(
        state: Mapping[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        replacements = {
            "gene_emb.": "gene_embedding.",
            "token_emb.": "token_embedding.",
            "pert_proj.": "perturbation_projection.",
            "cov_proj.": "covariate_projection.",
        }
        translated: dict[str, torch.Tensor] = {}
        for key, value in state.items():
            for old, new in replacements.items():
                if key.startswith(old):
                    key = new + key[len(old) :]
                    break
            translated[key] = value
        return translated

    def load_adaptive_checkpoint(self, path: str | Path) -> None:
        if self.adaptive_policy is None:
            raise RuntimeError("RPM has no adaptive policy to load.")
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        state = self._adaptive_state_from_checkpoint(checkpoint)
        self.adaptive_policy.load_state_dict(state, strict=True)
