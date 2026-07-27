"""Build a fixed PageRank generation-order tensor in MDDM gene-index space."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pagerank-csv", required=True)
    parser.add_argument("--index-csv", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    pagerank = pd.read_csv(args.pagerank_csv).sort_values("Rank")
    index = pd.read_csv(args.index_csv)
    gene_to_index = dict(zip(index["gene"].astype(str), index["index"].astype(int)))

    ranked = [
        gene_to_index[gene]
        for gene in pagerank["Gene"].astype(str)
        if gene in gene_to_index
    ]
    seen = set(ranked)
    ranked.extend(idx for idx in sorted(gene_to_index.values()) if idx not in seen)

    expected = list(range(len(gene_to_index)))
    if sorted(ranked) != expected:
        raise ValueError(
            "Constructed order is not a complete permutation: "
            f"length={len(ranked)}, expected={len(expected)}"
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(torch.tensor(ranked, dtype=torch.long), output)
    print(
        f"saved={output} genes={len(ranked)} "
        f"pagerank_mapped={len(seen)} first10={ranked[:10]}"
    )


if __name__ == "__main__":
    main()
