from __future__ import annotations

import torch

from d2r2.modelcore.models.mdm_utils import (
    indices_to_values,
    logits_to_values,
)


def test_lookup_returns_selected_bin_midpoint() -> None:
    edges = torch.tensor([[0.0, 2.0, 6.0]])
    indices = torch.tensor([[0, 1]])
    torch.testing.assert_close(
        indices_to_values(indices, edges),
        torch.tensor([[1.0, 4.0]]),
    )


def test_expectation_returns_probability_weighted_midpoint() -> None:
    edges = torch.tensor([[0.0, 2.0, 6.0]])
    probabilities = torch.tensor([[[0.25, 0.75]]])
    logits = probabilities.log()
    torch.testing.assert_close(
        logits_to_values(logits, edges),
        torch.tensor([[3.25]]),
    )
