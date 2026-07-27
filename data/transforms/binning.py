"""Gene expression binning transform for single cell data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_matrix, issparse

from .base import Transform


class BinGeneExpression(Transform):
    """Bin gene expression values with precomputed bin edges loaded from disk."""

    def __init__(self, bin_load_path: str | None) -> None:
        self.bin_load_path = bin_load_path
        self.bin_edges = None if bin_load_path is None else np.load(Path(bin_load_path))
        self._bin_edges_tensor = None

    def __call__(self, data: csr_matrix | torch.Tensor | np.ndarray) -> csr_matrix | torch.Tensor | np.ndarray:
        """Apply binning, returning the same format as input."""
        if self.bin_edges is None:
            raise ValueError("BinGeneExpression requires bin_load_path.")

        if issparse(data):
            return self._bin_sparse(data)
        if isinstance(data, torch.Tensor):
            return self._bin_torch(data)
        return self._bin_numpy(data)

    def _bin_sparse(self, expr: csr_matrix) -> csr_matrix:
        binned_data = np.digitize(expr.data, self.bin_edges) - 1
        binned_data = np.clip(binned_data, 0, len(self.bin_edges) - 2)
        return csr_matrix((binned_data.astype(np.int32), expr.indices, expr.indptr), shape=expr.shape)

    def _bin_numpy(self, expr: np.ndarray) -> np.ndarray:
        binned = np.digitize(expr, self.bin_edges) - 1
        return np.clip(binned, 0, len(self.bin_edges) - 2).astype(np.int32)

    def _bin_torch(self, expr: torch.Tensor) -> torch.Tensor:
        if self._bin_edges_tensor is None or self._bin_edges_tensor.device != expr.device:
            self._bin_edges_tensor = torch.as_tensor(self.bin_edges, dtype=expr.dtype, device=expr.device)
        binned = torch.bucketize(expr, self._bin_edges_tensor) - 1
        binned.clamp_(0, len(self.bin_edges) - 2)
        return binned

    def get_bin_edges(self):
        return torch.asarray(self.bin_edges).unsqueeze(0)

    def __repr__(self) -> str:
        return f"BinGeneExpression(bin_load_path={self.bin_load_path!r})"




class GetBinEdge(Transform):
    """Get bin edges from a fitted BinGeneExpression transform."""

    def __init__(self, bin_gene):
        self.bin_gene = bin_gene

    def __call__(self, data) -> object:
        return self.bin_gene.get_bin_edges()

    def __repr__(self) -> str:
        return f"GetBinEdge"