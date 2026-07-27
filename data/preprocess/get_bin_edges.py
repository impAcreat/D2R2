from __future__ import annotations

import argparse
from pathlib import Path
from typing import Literal, Optional

import anndata as ad
import numpy as np
from scipy.sparse import issparse


Strategy = Literal["equal_width", "equal_freq", "equal_freq_unique"]


class GeneExpressionBinner:
    def __init__(
        self,
        n_bins: int,
        strategy: Strategy = "equal_freq",
        bin_load_path: Optional[str] = None,
        include_zero_for_sparse: bool = True,
    ) -> None:
        if n_bins <= 0:
            raise ValueError("n_bins must be > 0")
        if strategy not in {"equal_width", "equal_freq", "equal_freq_unique"}:
            raise ValueError("strategy must be 'equal_width', 'equal_freq' or 'equal_freq_unique'")

        self.n_bins = n_bins
        self.strategy = strategy
        self.bin_load_path = bin_load_path
        self.include_zero_for_sparse = include_zero_for_sparse
        self.bin_edges: Optional[np.ndarray] = None

    def fit(self, gene_expression) -> "GeneExpressionBinner":
        if self.bin_load_path and Path(self.bin_load_path).exists():
            self.bin_edges = np.load(self.bin_load_path)
            return self

        if issparse(gene_expression):
            flat_expr = gene_expression.data
            if flat_expr.size == 0:
                min_val, max_val = 0.0, 0.0
            else:
                min_val = 0.0 if gene_expression.nnz < np.prod(gene_expression.shape) else float(flat_expr.min())
                max_val = float(flat_expr.max())
        else:
            flat_expr = np.asarray(gene_expression).ravel()
            if flat_expr.size == 0:
                raise ValueError("Empty input gene_expression")
            min_val = float(flat_expr.min())
            max_val = float(flat_expr.max())

        if self.strategy == "equal_width":
            if issparse(gene_expression) and self.include_zero_for_sparse:
                min_val = min(min_val, 0.0)
            self.bin_edges = np.linspace(min_val, max_val, self.n_bins)
        elif self.strategy == "equal_freq_unique":
            unique_values = np.unique(flat_expr)
            if issparse(gene_expression) and self.include_zero_for_sparse:
                unique_values = np.unique(np.append(unique_values, 0.0))
            self.bin_edges = np.quantile(unique_values, np.linspace(0, 1, self.n_bins))
            self.bin_edges = np.insert(self.bin_edges, 1, 1e-12)
        elif self.strategy == "equal_freq":  # equal-frequency bins over non-zero values.
            if not issparse(gene_expression):
                # Remove zero values from dense inputs.
                flat_expr = flat_expr[flat_expr != 0]
            self.bin_edges = np.quantile(flat_expr, np.linspace(0, 1, self.n_bins-1))
            # at the beginning of the first bin, we set the edge 0 to ensure that 0 values are binned into the first bin
            self.bin_edges = np.insert(self.bin_edges, 0, 0.0)
            self.bin_edges = np.insert(self.bin_edges, 1, 1e-12)

        self.bin_edges = self._fix_duplicate_edges(self.bin_edges)

        if self.bin_load_path:
            save_path = Path(self.bin_load_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(save_path, self.bin_edges)

        return self

    def transform(self, gene_expression):
        if self.bin_edges is None:
            raise RuntimeError("Please call fit() first")

        if issparse(gene_expression):
            out = gene_expression.copy()
            if out.nnz > 0:
                out.data = np.digitize(out.data, self.bin_edges[1:-1], right=False).astype(np.int32)
            return out

        x = np.asarray(gene_expression)
        return np.digitize(x, self.bin_edges[1:-1], right=False).astype(np.int32)

    def fit_transform(self, gene_expression):
        return self.fit(gene_expression).transform(gene_expression)

    @staticmethod
    def _fix_duplicate_edges(edges: np.ndarray) -> np.ndarray:
        edges = np.asarray(edges, dtype=np.float64)
        edges = np.maximum.accumulate(edges)
        for i in range(1, len(edges)):
            if edges[i] <= edges[i - 1]:
                edges[i] = np.nextafter(edges[i - 1], np.inf)
        return edges


def load_h5ad_matrix(h5ad_path: str, layer: Optional[str] = None, hvg_key: Optional[str] = None):
    adata = ad.read_h5ad(h5ad_path)

    if layer is not None:
        if layer not in adata.layers:
            raise ValueError(f"Layer '{layer}' not found")
        data = adata.layers[layer]
    else:
        data = adata.X
    
    if hvg_key is not None:
        hvg_indices = adata.var[hvg_key].to_numpy()
        print(f"num of hvgs: {hvg_indices.sum()}")
        return data[:, hvg_indices]
    
    return data


def fit_h5ad_bins(
    h5ad_path: str,
    out_path: str,
    n_bins: int,
    strategy: Strategy = "equal_width",
    layer: Optional[str] = None,
    hvg_key: Optional[str] = None,
    include_zero_for_sparse: bool = True,
) -> np.ndarray:
    x = load_h5ad_matrix(h5ad_path, layer=layer, hvg_key=hvg_key)
    binner = GeneExpressionBinner(
        n_bins=n_bins,
        strategy=strategy,
        bin_load_path=out_path,
        include_zero_for_sparse=include_zero_for_sparse,
    )
    binner.fit(x)
    return binner.bin_edges


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit bin edges from h5ad and save as .npy")
    parser.add_argument("--h5ad", required=True, help="Input .h5ad file")
    parser.add_argument("--out", required=True, help="Output .npy path for bin edges")
    parser.add_argument("--n-bins", type=int, required=True, help="Number of bins")
    parser.add_argument(
        "--strategy",
        choices=["equal_width", "equal_freq"],
        default="equal_width",
        help="equal_width or equal_freq (based on unique values)",
    )
    parser.add_argument("--layer", default=None, help="Use adata.layers[layer]")
    parser.add_argument("--hvg-key", default=None, help="Count on hvgs")
    args = parser.parse_args()

    edges = fit_h5ad_bins(
        h5ad_path=args.h5ad,
        out_path=args.out,
        n_bins=args.n_bins,
        strategy=args.strategy,
        layer=args.layer,
        hvg_key=args.hvg_key,
    )
    
    print("saved bin edges to:", args.out)
    print(edges)

def directly_use(h5ad, out, strategy, hvg_key):
    n_bins=50
    layer=None

    edges = fit_h5ad_bins(
        h5ad_path=h5ad,
        out_path=out,
        n_bins=n_bins,
        strategy=strategy,
        layer=layer,
        hvg_key=hvg_key,
    )
    
    print("saved bin edges to:", out)
    print(edges)
    print(len(edges))

if __name__ == "__main__":
    project_root = Path.cwd()
    h5ad_path = project_root / "data"
    out_path = project_root / "data" / "files"
    h5ad_out_dict = {"jiang24_processed_id.h5ad": "jiang24_hvg_freq.npy",
                "mcfaline23_gxe_processed_id.h5ad": "mcfaline23_hvg_freq.npy",
                "op3_processed_selfid.h5ad": "op3_hvg_freq.npy",
                "srivatsan20_highest_dose_processed_selfid.h5ad": "srivatsan20_hvg_freq.npy"
    }
    for h5ad,out in h5ad_out_dict.items():
        directly_use(h5ad=f"{h5ad_path}/{h5ad}", out=f"{out_path}/{out}",
                    strategy="equal_freq", hvg_key='highly_variable')
