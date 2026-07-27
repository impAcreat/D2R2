"""Gene-axis filtering transforms for single cell data."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from scipy.sparse import csr_matrix

from .base import Transform


class FilterGenes(Transform):
    """Filter any gene-axis field with precomputed indices."""

    def __init__(
        self,
        gene_indices: Sequence[int] | np.ndarray | torch.Tensor | None,
    ) -> None:
        if isinstance(gene_indices, torch.Tensor):
            gene_indices = gene_indices.detach().cpu().numpy()

        if gene_indices is not None:
            gene_indices = np.asarray(gene_indices).reshape(-1)
            if gene_indices.dtype == np.bool_:
                gene_indices = np.flatnonzero(gene_indices)
            gene_indices = gene_indices.astype(np.int64, copy=False)

        self.gene_indices = gene_indices

    def __call__(
        self,
        data: csr_matrix | torch.Tensor | np.ndarray | list | None,
    ) -> csr_matrix | torch.Tensor | np.ndarray | list | None:
        """Apply the same gene subset to expressions, ids, or names."""
        if data is None:
            return None
        if self.gene_indices is None:
            raise ValueError("FilterGenes requires precomputed gene_indices.")

        if isinstance(data, list):
            return list(np.asarray(data)[self.gene_indices])
        if isinstance(data, csr_matrix):
            return data[:, self.gene_indices]
        return data[..., self.gene_indices]

    def __repr__(self) -> str:
        num_selected = None if self.gene_indices is None else len(self.gene_indices)
        return f"FilterGenes(num_selected={num_selected})"

