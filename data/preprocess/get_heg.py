import argparse
import gc
import os
from pathlib import Path

import anndata as ad
import numpy as np


DEFAULT_DIR = Path.cwd() / "data"
DEFAULT_GLOB = "*_processed_id.h5ad"
DEFAULT_TOP_GENES = 1000
DEFAULT_LAYER = None
DEFAULT_HEG_KEY = "highly_expressed"
DEFAULT_HEG_RANK_KEY = "highly_expressed_rank"
DEFAULT_HEG_MEAN_KEY = "highly_expressed_mean"


def compute_gene_means(matrix) -> np.ndarray:
    means = np.asarray(matrix.mean(axis=0)).reshape(-1)
    return means.astype(np.float64, copy=False)


def annotate_heg_and_overwrite(
    h5ad_path: str | Path,
    n_top_genes: int = DEFAULT_TOP_GENES,
    layer: str | None = DEFAULT_LAYER,
    heg_key: str = DEFAULT_HEG_KEY,
    heg_rank_key: str = DEFAULT_HEG_RANK_KEY,
    heg_mean_key: str = DEFAULT_HEG_MEAN_KEY,
) -> None:
    path = Path(h5ad_path)
    print(f"\n=== Processing {path.name} ===")

    adata = ad.read_h5ad(path)
    print("Original shape:", adata.shape)

    if adata.n_vars == 0:
        raise ValueError(f"{path.name} has no gene dimension, so HEGs cannot be computed")

    n_select = min(n_top_genes, adata.n_vars)
    if n_select <= 0:
        raise ValueError(f"n_top_genes must be greater than 0, got {n_top_genes}")

    if layer is None:
        expression_matrix = adata.X
        source_name = "X"
    else:
        if layer not in adata.layers:
            raise KeyError(
                f"{path.name} does not contain layer={layer!r}; available layers: {list(adata.layers.keys())}"
            )
        expression_matrix = adata.layers[layer]
        source_name = f"layer:{layer}"

    gene_means = compute_gene_means(expression_matrix)
    sortable_means = np.nan_to_num(gene_means, nan=-np.inf)
    sorted_idx = np.argsort(-sortable_means, kind="stable")
    top_idx = sorted_idx[:n_select]

    heg_mask = np.zeros(adata.n_vars, dtype=bool)
    heg_mask[top_idx] = True

    heg_rank = np.full(adata.n_vars, np.nan, dtype=np.float64)
    heg_rank[top_idx] = np.arange(n_select, dtype=np.float64)

    adata.var[heg_mean_key] = gene_means
    adata.var[heg_key] = heg_mask
    adata.var[heg_rank_key] = heg_rank

    print("Expression source:", source_name)
    print(f"Number of HEGs: {int(heg_mask.sum())}")
    preview_n = min(10, n_select)
    if preview_n > 0:
        print("Top genes preview:")
        for idx in top_idx[:preview_n]:
            print(f" - {adata.var_names[idx]}: mean={gene_means[idx]:.6f}")

    tmp_path = path.with_suffix(path.suffix + ".tmp")
    adata.write_h5ad(tmp_path)
    os.replace(tmp_path, path)
    print("Overwritten:", path)

    del adata
    gc.collect()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Annotate top expressed genes in h5ad.var.")
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR, help="Directory containing h5ad files.")
    parser.add_argument("--glob", default=DEFAULT_GLOB, help="Glob pattern for h5ad files.")
    parser.add_argument("--n-top-genes", type=int, default=DEFAULT_TOP_GENES, help="Number of HEGs to mark.")
    parser.add_argument(
        "--layer",
        default=DEFAULT_LAYER,
        help="Optional layer used to compute gene mean expression. Defaults to adata.X.",
    )
    parser.add_argument("--heg-key", default=DEFAULT_HEG_KEY, help="Boolean var column for HEG mask.")
    parser.add_argument(
        "--heg-rank-key",
        default=DEFAULT_HEG_RANK_KEY,
        help="var column storing HEG rank, NaN for unselected genes.",
    )
    parser.add_argument(
        "--heg-mean-key",
        default=DEFAULT_HEG_MEAN_KEY,
        help="var column storing per-gene mean expression.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print("anndata version:", ad.__version__)
    print("numpy version:", np.__version__)

    h5ad_paths = sorted(args.dir.glob(args.glob))
    print("Number of candidate h5ad files:", len(h5ad_paths))
    for p in h5ad_paths:
        print(" -", p)

    print(
        {
            "n_top_genes": args.n_top_genes,
            "layer": args.layer,
            "heg_key": args.heg_key,
            "heg_rank_key": args.heg_rank_key,
            "heg_mean_key": args.heg_mean_key,
        }
    )

    for h5ad_path in h5ad_paths:
        annotate_heg_and_overwrite(
            h5ad_path=h5ad_path,
            n_top_genes=args.n_top_genes,
            layer=args.layer,
            heg_key=args.heg_key,
            heg_rank_key=args.heg_rank_key,
            heg_mean_key=args.heg_mean_key,
        )


if __name__ == "__main__":
    main()
