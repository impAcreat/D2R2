"""
Utility functions for the GRN planner module.

This module provides helpers for GRN edge loading, PageRank soft-label
processing, and ESM2 embedding alignment. The interfaces are kept consistent
with bio_order/src/utils.py while adapting to the planner data format.
"""

import os
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
import torch


# GRN edge loading

def load_grn_edges(
    grn_path: str,
    h5ad_gene_to_idx: Dict[str, int],
) -> Tuple[torch.Tensor, torch.Tensor, List[str], Dict[str, int]]:
    """
    Load a filtered GRN edge file.

    Expected format: TF, target, importance.

    Args:
        grn_path: Path to the threshold-filtered GRN CSV file.
        h5ad_gene_to_idx: Mapping from gene_name to its index in the h5ad file.

    Returns:
        edge_index: [2, n_edges] long tensor for directed edges (TF -> target).
        edge_attr:  [n_edges, 1] float tensor with normalized importance weights.
        all_genes:  Full ordered gene list from the h5ad mapping.
        grn_gene_to_idx: Mapping from gene_name to graph node index.
    """
    if not os.path.exists(grn_path):
        raise FileNotFoundError(f"GRN file not found: {grn_path}")

    df = pd.read_csv(grn_path)

    # Support the default grnboost2 output format.
    if "TF" in df.columns and "target" in df.columns:
        sources = df["TF"].astype(str).str.strip().tolist()
        targets = df["target"].astype(str).str.strip().tolist()
        importance = df["importance"].values.astype(np.float32)
    elif "source" in df.columns and "target" in df.columns:
        sources = df["source"].astype(str).str.strip().tolist()
        targets = df["target"].astype(str).str.strip().tolist()
        importance = df.get("importance", pd.Series(np.ones(len(df)))).values.astype(np.float32)
    else:
        raise ValueError(f"GUnexpected GRN file columns: {df.columns.tolist()}")

    # Build a deterministic gene vocabulary.
    all_grn_genes: List[str] = set(sources) | set(targets)
    all_genes: List[str] = list(h5ad_gene_to_idx.keys())  
    #gene_to_idx: Dict[str, int] = {g: i for i, g in enumerate(all_genes)}
    grn_gene_to_idx: Dict[str, int] = {g: h5ad_gene_to_idx[g] for g in all_grn_genes if g in h5ad_gene_to_idx}

    valid_edges = [(s, t, imp) for s, t, imp in zip(sources, targets, importance) 
                   if s in grn_gene_to_idx and t in grn_gene_to_idx]
    if len(valid_edges) == 0:
        raise ValueError(f"No GRN edges have both endpoint genes present in h5ad. Number of h5ad genes: {len(h5ad_gene_to_idx)}")
    
    valid_sources, valid_targets, valid_importance = zip(*valid_edges)
    src_idx = [grn_gene_to_idx[s] for s in valid_sources]
    tgt_idx = [grn_gene_to_idx[t] for t in valid_targets]

    valid_importance = np.array(valid_importance, dtype=np.float32)
    imp_min, imp_max = valid_importance.min(), valid_importance.max()
    imp_norm = (valid_importance - imp_min) / (imp_max - imp_min + 1e-8)

    edge_index = torch.tensor([src_idx, tgt_idx], dtype=torch.long)
    edge_attr = torch.from_numpy(imp_norm).unsqueeze(-1)  # [n_edges, 1]

    return edge_index, edge_attr, all_genes, grn_gene_to_idx


# PageRank soft-label loading

def load_pagerank_scores(pagerank_path: str,h5ad_gene_to_idx: Dict[str, int],) -> Dict[str, float]:
    """
    Load PageRank Influence_Score values and normalize them to [0, 0.5].

    The [0, 0.5] range keeps PageRank-based candidate labels clearly separated
    from next-step target labels with value 1.0.

    Expected format: Rank, Gene, Final_Score, Out_Degree_Ratio, In_Degree_Ratio.

    Args:
        pagerank_path: Path to the PageRank CSV file.

    Returns:
        pagerank_norm_scores: Mapping from gene_name to normalized Final_Score in [0, 0.5].
    """
    if not os.path.exists(pagerank_path):
        raise FileNotFoundError(f"PageRank file not found: {pagerank_path}")

    df = pd.read_csv(pagerank_path)

    if "Gene" not in df.columns or "Final_Score" not in df.columns:
        raise ValueError(f"PageRank file is missing required columns. Current column: {df.columns.tolist()}")
    # filter genes to those in h5ad
    df = df[df["Gene"].isin(h5ad_gene_to_idx.keys())].copy()
    genes = df["Gene"].astype(str).str.strip().tolist()
    scores = df["Final_Score"].values.astype(np.float32)

    # Apply min-max normalization to [0, 0.5].
    s_min, s_max = scores.min(), scores.max()
    scores_norm = (scores - s_min) / (s_max - s_min + 1e-8) * 0.5

    return {gene: float(score) for gene, score in zip(genes, scores_norm)}


def build_gene_order(
    pagerank_scores: Dict[str, float],
    all_genes: List[str],
) -> List[str]:
    """
    Build a global gene prediction order sorted by PageRank Influence_Score.

    Genes missing from the PageRank file receive a default score of 0 and are
    placed at the end.

    Args:
        pagerank_scores: Mapping from gene_name to Influence_Score.
        all_genes: Full gene-name list from the GRN gene set.

    Returns:
        gene_order: Gene names sorted by descending influence score.
    """
    gene_score_pairs = [(g, pagerank_scores.get(g, 0.0)) for g in all_genes]
    gene_score_pairs.sort(key=lambda x: x[1], reverse=True)
    return [g for g, _ in gene_score_pairs]


# ---------------------------------------------------------------------------
# ESM2 embedding loading
# ---------------------------------------------------------------------------

def load_esm2_embeddings(esm2_path: str, gene_list: List[str]) -> torch.Tensor:
    """
    Load ESM2 protein embeddings and align them to the provided gene list.

    Expected format: Dict[gene_name, Tensor[1280]] stored as a .pt file.
    Genes missing from the ESM2 dictionary are filled with zero vectors.

    Args:
        esm2_path: Path to the ESM2 embedding file in .pt format.
        gene_list: Target gene-name list defining the output row order.

    Returns:
        embeddings: [len(gene_list), esm2_dim] float tensor.
    """
    if not os.path.exists(esm2_path):
        raise FileNotFoundError(f"ESM2 embedding file not found: {esm2_path}")

    esm2_dict: Dict[str, torch.Tensor] = torch.load(
        esm2_path, map_location="cpu", weights_only=False
    )

    first_key = next(iter(esm2_dict.keys()))
    esm2_dim = esm2_dict[first_key].shape[0]

    embeddings = torch.zeros(len(gene_list), esm2_dim)
    for i, gene in enumerate(gene_list):
        if gene in esm2_dict:
            embeddings[i] = esm2_dict[gene]

    return embeddings  # [n_genes, esm2_dim]
