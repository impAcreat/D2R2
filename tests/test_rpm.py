from __future__ import annotations

import torch
import torch.nn as nn

from d2r2.modelcore.models.rpm import (
    AdaptiveOrderPolicy,
    RegulatoryPolicyModule,
)
from d2r2.modelcore.models.rl_utils import reveal_size_at_step


class ConstantPolicy(nn.Module):
    def __init__(self, scores: list[float]) -> None:
        super().__init__()
        self.scores = nn.Parameter(torch.tensor(scores))

    def forward(self, tokens, perturbation, covariates=None):
        return self.scores.unsqueeze(0).expand(tokens.shape[0], -1)


def test_reveal_size_assigns_remainder_to_last_step() -> None:
    assert [reveal_size_at_step(10, 3, step) for step in range(3)] == [3, 3, 4]


def test_full_rpm_combines_standardized_component_scores() -> None:
    prior = ConstantPolicy([1.0, 2.0, 4.0])
    adaptive = ConstantPolicy([4.0, 1.0, 2.0])
    rpm = RegulatoryPolicyModule(
        mode="full",
        biological_prior=prior,
        adaptive_policy=adaptive,
        adaptive_weight=0.2,
    )
    tokens = torch.zeros(2, 3, dtype=torch.long)
    perturbation = torch.zeros(2, 1)

    expected = rpm.standardize(prior(tokens, perturbation))
    expected += 0.2 * rpm.standardize(adaptive(tokens, perturbation))
    torch.testing.assert_close(rpm(tokens, perturbation), expected)


def test_trainability_is_selected_by_stage() -> None:
    rpm = RegulatoryPolicyModule(
        mode="full",
        biological_prior=ConstantPolicy([1.0, 2.0]),
        adaptive_policy=ConstantPolicy([2.0, 1.0]),
    )
    rpm.set_trainable_components(
        biological_prior=False,
        adaptive_policy=True,
    )
    assert not next(rpm.biological_prior.parameters()).requires_grad
    assert next(rpm.adaptive_policy.parameters()).requires_grad


def test_legacy_adaptive_checkpoint_keys_are_supported(tmp_path) -> None:
    policy = AdaptiveOrderPolicy(
        n_genes=3,
        n_perts=2,
        token_vocab_size=5,
        emb_dim=4,
        hidden_dim=6,
    )
    legacy_names = {
        "gene_embedding.": "gene_emb.",
        "token_embedding.": "token_emb.",
        "perturbation_projection.": "pert_proj.",
        "covariate_projection.": "cov_proj.",
    }
    legacy_state = {}
    for key, value in policy.state_dict().items():
        for current, old in legacy_names.items():
            if key.startswith(current):
                key = old + key[len(current) :]
                break
        legacy_state[f"planner_module.{key}"] = value.clone()

    checkpoint = tmp_path / "legacy.ckpt"
    torch.save({"state_dict": legacy_state}, checkpoint)
    restored = AdaptiveOrderPolicy(
        n_genes=3,
        n_perts=2,
        token_vocab_size=5,
        emb_dim=4,
        hidden_dim=6,
    )
    rpm = RegulatoryPolicyModule(mode="learned", adaptive_policy=restored)
    rpm.load_adaptive_checkpoint(checkpoint)

    for expected, actual in zip(
        policy.state_dict().values(),
        restored.state_dict().values(),
        strict=True,
    ):
        torch.testing.assert_close(actual, expected)
