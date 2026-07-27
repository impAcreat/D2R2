#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.sparse import issparse

from d2r2.data.preprocess.get_bin_edges import GeneExpressionBinner


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--h5ad", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n-bins", type=int, default=200)
    args = parser.parse_args()

    if args.out.exists():
        raise FileExistsError(f"Refusing to reuse existing bin edges: {args.out}")
    if args.n_bins < 2:
        raise ValueError("--n-bins must be at least 2")

    adata = ad.read_h5ad(args.h5ad, backed="r")
    split = pd.read_csv(args.split, index_col=0, header=None).iloc[:, 0]
    if not split.index.equals(adata.obs_names):
        raise ValueError("Split index does not exactly match adata.obs_names")

    train_mask = split.eq("train").to_numpy()
    if not train_mask.any():
        raise ValueError("No training cells found in split")
    train_adata = adata[train_mask, :].to_memory()

    binner = GeneExpressionBinner(
        n_bins=args.n_bins,
        strategy="equal_freq",
        bin_load_path=str(args.out),
        include_zero_for_sparse=True,
    )
    binner.fit(train_adata.X)
    edges = np.asarray(binner.bin_edges)

    expected_edges = args.n_bins + 1
    if edges.shape != (expected_edges,):
        raise ValueError(f"Expected {expected_edges} edges, got {edges.shape}")
    if edges[0] != 0.0 or not np.all(np.diff(edges) > 0):
        raise ValueError("Bin edges must start at zero and be strictly increasing")

    transformed = binner.transform(train_adata.X)
    if issparse(transformed):
        nonzero_tokens = transformed.data
        implicit_zeros = int(np.prod(transformed.shape) - transformed.nnz)
    else:
        nonzero_tokens = transformed[transformed != 0]
        implicit_zeros = int((transformed == 0).sum())

    token_min = int(nonzero_tokens.min()) if nonzero_tokens.size else 0
    token_max = int(nonzero_tokens.max()) if nonzero_tokens.size else 0
    if token_min < 0 or token_max >= args.n_bins:
        raise ValueError(f"Token range [{token_min}, {token_max}] is invalid")

    occupancy = np.bincount(nonzero_tokens.astype(np.int64), minlength=args.n_bins)
    metadata = {
        "h5ad": str(args.h5ad),
        "split": str(args.split),
        "split_sha256": sha256(args.split),
        "strategy": "equal_freq_non_unique_nonzero",
        "n_bins": args.n_bins,
        "n_edges": int(edges.size),
        "train_cells": int(train_mask.sum()),
        "genes": int(train_adata.n_vars),
        "train_nnz": int(train_adata.X.nnz) if issparse(train_adata.X) else int(np.count_nonzero(train_adata.X)),
        "implicit_zero_count": implicit_zeros,
        "token_min_nonzero_storage": token_min,
        "token_max_nonzero_storage": token_max,
        "empty_token_bins": np.flatnonzero(occupancy == 0).tolist(),
        "edges_first": edges[:8].tolist(),
        "edges_last": edges[-8:].tolist(),
    }
    metadata_path = args.out.with_suffix(".json")
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))
    print(f"edges={args.out}")
    print(f"metadata={metadata_path}")


if __name__ == "__main__":
    main()
