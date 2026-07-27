"""
GRN DataModule for Planner Module

Single-cell GRN autoregressive prediction dataset and LightningDataModule.

Core Design:
- Sample granularity: single-cell level, each (cell_idx, step) forms one training sample
- Mask mechanism: genes already predicted in step t retain ground-truth expression, rest set to 0
- Soft labels: predicted=0, next-step target=1.0, future genes=PageRank-normalized soft probabilities
- Data split: split train/val/test by perturbation, avoiding cross-set leakage of the same perturbation
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import scanpy as sc
import torch
from torch.utils.data import DataLoader, Dataset
import lightning as L

from ..utils import (
    build_gene_order,
    load_esm2_embeddings,
    load_grn_edges,
    load_pagerank_scores,
)


class GRNDataset(Dataset):
    """
    Single-cell GRN autoregressive prediction dataset.

    Each sample = (cell_idx, step), representing a single cell at a specific
    autoregressive step. Mask features and soft labels are constructed dynamically
    in __getitem__ to prevent data leakage.
    """

    def __init__(
        self,
        h5ad_path: str,
        grn_path: str,
        pagerank_path: str,
        esm2_path: str,
        pert_col: str = "perturbation",
        cell_type_col: str = "cell_type",
        ctrl_label: str = "control",
        next_step_size: int = 25,
        max_steps: int = 50,
        cell_indices: Optional[np.ndarray] = None,
    ) -> None:
        """
        Args:
            h5ad_path:      Path to single-cell expression data (.h5ad)
            grn_path:       Path to filtered GRN edge file (TF, target, importance)
            pagerank_path:  Path to PageRank score file (Rank, Gene, Influence_Score, ...)
            esm2_path:      Path to ESM2 protein embedding file (.pt, Dict[gene -> Tensor[1280]])
            pert_col:       Column name for perturbation labels in adata.obs
            cell_type_col:  Column name for cell type labels in adata.obs
            ctrl_label:     Label value for control group (used for filtering)
            next_step_size: Number of genes predicted per autoregressive step
            max_steps:      Maximum number of autoregressive steps
            cell_indices:   Optional, subset of cell indices to use (for train/val/test split)
        """
        super().__init__()

        self.pert_col = pert_col
        self.cell_type_col = cell_type_col
        self.ctrl_label = ctrl_label
        self.next_step_size = next_step_size
        self.max_steps = max_steps

        print("[GRNDataset] Loading GRN edges...")
        self.fixed_edge_index, self.fixed_edge_attr, self.all_genes, self.gene_to_idx = (
            load_grn_edges(grn_path)
        )
        self.num_genes = len(self.all_genes)
        print(f"[GRNDataset] GRN genes: {self.num_genes}, edges: {self.fixed_edge_index.shape[1]}")

        print("[GRNDataset] Loading PageRank scores...")
        self.pagerank_norm_scores = load_pagerank_scores(pagerank_path)
        self.gene_order: List[str] = build_gene_order(self.pagerank_norm_scores, self.all_genes)
        print(f"[GRNDataset] PageRank-covered genes: {len(self.pagerank_norm_scores)}")

        print(f"[GRNDataset] Loading h5ad: {h5ad_path}")
        adata_full = sc.read_h5ad(h5ad_path)

        # Filter out control cells, keep only perturbation cells
        pert_mask = adata_full.obs[pert_col] != ctrl_label
        adata_full = adata_full[pert_mask].copy()
        print(f"[GRNDataset] Perturbation cells (after filtering control): {adata_full.n_obs}")

        # If cell subset is specified, apply additional filtering
        if cell_indices is not None:
            adata_full = adata_full[cell_indices].copy()
            print(f"[GRNDataset] Using cell subset: {adata_full.n_obs}")

        self.adata = adata_full

        # Align h5ad gene set with GRN gene set
        if "gene_symbol" in self.adata.var.columns:
            adata_genes = self.adata.var["gene_symbol"].astype(str).str.strip().tolist()
        else:
            adata_genes = self.adata.var_names.astype(str).tolist()

        adata_gene_to_idx = {g: i for i, g in enumerate(adata_genes)}
        common_genes = sorted(set(self.all_genes) & set(adata_genes))
        print(f"[GRNDataset] Common genes between GRN and h5ad: {len(common_genes)}")

        self.common_gene_indices = np.array([self.gene_to_idx[g] for g in common_genes])
        self.adata_gene_indices = np.array([adata_gene_to_idx[g] for g in common_genes])

        # Extract expression matrix [n_common_genes, n_cells]
        X = self.adata.X
        if hasattr(X, "toarray"):
            X = X.toarray()
        X = np.asarray(X, dtype=np.float32)
        self.expr_full = X[:, self.adata_gene_indices].T  # [n_common_genes, n_cells]

        print("[GRNDataset] Loading ESM2 embeddings...")
        self.esm2_embeddings: torch.Tensor = load_esm2_embeddings(esm2_path, self.all_genes)
        print(f"[GRNDataset] ESM2 embedding shape: {self.esm2_embeddings.shape}")

        # Build perturbation and cell type vocabularies
        self.pert_vocab: Dict[str, int] = {
            p: i for i, p in enumerate(sorted(self.adata.obs[pert_col].unique()))
        }
        self.cell_type_vocab: Dict[str, int] = {
            c: i for i, c in enumerate(sorted(self.adata.obs[cell_type_col].unique()))
        }
        print(f"[GRNDataset] Perturbations: {len(self.pert_vocab)}, Cell types: {len(self.cell_type_vocab)}")

        # Pre-generate sample list: (cell_idx, step)
        # Total samples = n_cells x max_steps
        self.samples: List[Tuple[int, int]] = []
        n_cells = self.adata.n_obs
        effective_steps = min(max_steps, len(self.gene_order) // next_step_size)
        for cell_idx in range(n_cells):
            for step in range(effective_steps):
                self.samples.append((cell_idx, step))

        print(f"[GRNDataset] Total samples: {len(self.samples)} "
              f"({n_cells} cells x {effective_steps} steps)")

        # Pre-compute labels for all steps (only effective_steps unique patterns, cell-independent)
        print("[GRNDataset] Pre-computing labels cache...")
        self._labels_cache: List[torch.Tensor] = [
            self._build_pagerank_labels(s) for s in range(effective_steps)
        ]

        # Pre-compute masked gene indices for all steps (list of GRN indices for already-predicted genes)
        self._masked_gene_indices: List[Optional[torch.Tensor]] = []
        for s in range(effective_steps):
            already_count = s * self.next_step_size
            indices = []
            for i in range(already_count):
                if i < len(self.gene_order):
                    gene = self.gene_order[i]
                    if gene in self.gene_to_idx:
                        indices.append(self.gene_to_idx[gene])
            self._masked_gene_indices.append(
                torch.tensor(indices, dtype=torch.long) if indices else None
            )

    # ------------------------------------------------------------------
    # Dataset interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Fetch a single training sample.

        Returns:
            x_masked:     [n_genes, 1]  -- Masked expression features for step t
            pert_id:      scalar long   -- Perturbation ID
            cell_type_id: scalar long   -- Cell type ID
            labels:       [n_genes]     -- Soft probability labels (pre-computed cache)
            step:         scalar long   -- Current step index
        """
        cell_idx, step = self.samples[idx]

        # Extract single-cell expression, expand to full gene set
        expr_common = self.expr_full[:, cell_idx]  # [n_common_genes]

        # Build X_masked using pre-computed gene indices
        x_masked = torch.zeros(self.num_genes, dtype=torch.float32)
        masked_indices = self._masked_gene_indices[step]
        if masked_indices is not None and len(masked_indices) > 0:
            x_masked[self.common_gene_indices] = torch.from_numpy(expr_common)
            # Zero out genes that are not yet masked (i.e., genes after current step)
            keep_mask = torch.zeros(self.num_genes, dtype=torch.bool)
            keep_mask[masked_indices] = True
            x_masked = x_masked * keep_mask.float()

        x_masked_t = x_masked.unsqueeze(-1)  # [n_genes, 1]

        # Get perturbation and cell type IDs
        pert_name = str(self.adata.obs[self.pert_col].iloc[cell_idx])
        cell_type = str(self.adata.obs[self.cell_type_col].iloc[cell_idx])
        pert_id = torch.tensor(self.pert_vocab.get(pert_name, 0), dtype=torch.long)
        cell_type_id = torch.tensor(self.cell_type_vocab.get(cell_type, 0), dtype=torch.long)

        # Use pre-computed labels cache
        labels = self._labels_cache[step]

        return {
            "x_masked": x_masked_t,
            "pert_id": pert_id,
            "cell_type_id": cell_type_id,
            "labels": labels,
            "step": torch.tensor(step, dtype=torch.long),
        }

    def _build_pagerank_labels(self, step: int) -> torch.Tensor:
        """
        Build soft probability labels for step.

        Label rules:
        - Predicted genes (gene_order[:step*next_step_size]): 0
        - Next-step target genes (gene_order[step*next_step_size:(step+1)*next_step_size]): 1.0
        - Future genes (gene_order[(step+1)*next_step_size:]): PageRank-normalized soft probabilities [0, 0.5]

        Args:
            step: Current autoregressive step index

        Returns:
            labels: [n_genes] float tensor
        """
        labels = torch.zeros(self.num_genes, dtype=torch.float32)

        already_count = step * self.next_step_size
        next_start = already_count
        next_end = min(next_start + self.next_step_size, len(self.gene_order))

        # Future genes: fill with PageRank soft probabilities (applied first, overwritten by targets)
        for i in range(next_end, len(self.gene_order)):
            gene = self.gene_order[i]
            if gene in self.gene_to_idx:
                gidx = self.gene_to_idx[gene]
                labels[gidx] = self.pagerank_norm_scores.get(gene, 0.0)

        # Next-step target genes: 1.0 (overwrites PageRank values)
        for i in range(next_start, next_end):
            gene = self.gene_order[i]
            if gene in self.gene_to_idx:
                gidx = self.gene_to_idx[gene]
                labels[gidx] = 1.0

        # Predicted genes: 0 (already zero by initialization)
        return labels


# ---------------------------------------------------------------------------
# GRNDataModule
# ---------------------------------------------------------------------------

class GRNDataModule(L.LightningDataModule):
    """
    LightningDataModule for GRN autoregressive prediction.

    Data split strategy: split train/val/test by perturbation, ensuring all cells
    from the same perturbation appear in only one split to avoid data leakage.
    """

    def __init__(
        self,
        h5ad_path: str,
        grn_path: str,
        pagerank_path: str,
        esm2_path: str,
        pert_col: str = "perturbation",
        cell_type_col: str = "cell_type",
        ctrl_label: str = "control",
        next_step_size: int = 25,
        max_steps: int = 50,
        batch_size: int = 16,
        num_workers: int = 8,
        train_val_test_split: Tuple[float, float, float] = (0.8, 0.1, 0.1),
        seed: int = 42,
    ) -> None:
        """
        Args:
            h5ad_path:            Path to single-cell expression data
            grn_path:             Path to GRN edge file
            pagerank_path:         Path to PageRank score file
            esm2_path:             Path to ESM2 embedding file
            pert_col:              Perturbation label column name
            cell_type_col:         Cell type label column name
            ctrl_label:            Control group label value
            next_step_size:        Number of genes predicted per step
            max_steps:             Maximum number of steps
            batch_size:            DataLoader batch size
            num_workers:           Number of DataLoader workers
            train_val_test_split:   (train, val, test) ratios, split by perturbation
            seed:                  Random seed
        """
        super().__init__()
        self.save_hyperparameters(logger=False)

        self.h5ad_path = h5ad_path
        self.grn_path = grn_path
        self.pagerank_path = pagerank_path
        self.esm2_path = esm2_path
        self.pert_col = pert_col
        self.cell_type_col = cell_type_col
        self.ctrl_label = ctrl_label
        self.next_step_size = next_step_size
        self.max_steps = max_steps
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.train_val_test_split = train_val_test_split
        self.seed = seed

        self.train_dataset: Optional[GRNDataset] = None
        self.val_dataset: Optional[GRNDataset] = None
        self.test_dataset: Optional[GRNDataset] = None

    def setup(self, stage: Optional[str] = None) -> None:
        """
        Split dataset by perturbation and construct train/val/test GRNDataset.

        Args:
            stage: 'fit', 'validate', 'test', or 'predict'
        """
        if self.train_dataset is not None:
            return  # Avoid redundant initialization

        # Read h5ad obs for perturbation list (lightweight, reads obs only)
        print("[GRNDataModule] Reading h5ad obs for perturbation split...")
        adata_obs = sc.read_h5ad(self.h5ad_path, backed="r").obs
        all_perts = sorted([
            p for p in adata_obs[self.pert_col].unique()
            if p != self.ctrl_label
        ])
        print(f"[GRNDataModule] Total perturbations: {len(all_perts)}")

        # Random split by perturbation
        rng = np.random.default_rng(self.seed)
        perts_shuffled = rng.permutation(all_perts).tolist()

        n_total = len(perts_shuffled)
        n_train = int(n_total * self.train_val_test_split[0])
        n_val = int(n_total * self.train_val_test_split[1])

        train_perts = set(perts_shuffled[:n_train])
        val_perts = set(perts_shuffled[n_train:n_train + n_val])
        test_perts = set(perts_shuffled[n_train + n_val:])

        print(f"[GRNDataModule] Perturbation split -- train: {len(train_perts)}, "
              f"val: {len(val_perts)}, test: {len(test_perts)}")

        # Get cell indices for each split (positional indices within control-filtered adata)
        pert_mask = adata_obs[self.pert_col] != self.ctrl_label
        pert_obs = adata_obs[pert_mask]

        def _get_cell_indices(pert_set: set) -> np.ndarray:
            mask = pert_obs[self.pert_col].isin(pert_set)
            return np.where(mask.values)[0]

        train_indices = _get_cell_indices(train_perts)
        val_indices = _get_cell_indices(val_perts)
        test_indices = _get_cell_indices(test_perts)

        # Build Dataset for each split
        common_kwargs = dict(
            h5ad_path=self.h5ad_path,
            grn_path=self.grn_path,
            pagerank_path=self.pagerank_path,
            esm2_path=self.esm2_path,
            pert_col=self.pert_col,
            cell_type_col=self.cell_type_col,
            ctrl_label=self.ctrl_label,
            next_step_size=self.next_step_size,
            max_steps=self.max_steps,
        )

        if stage in ("fit", None):
            self.train_dataset = GRNDataset(**common_kwargs, cell_indices=train_indices)
            self.val_dataset = GRNDataset(**common_kwargs, cell_indices=val_indices)

        if stage in ("test", None):
            self.test_dataset = GRNDataset(**common_kwargs, cell_indices=test_indices)

    # ------------------------------------------------------------------
    # DataLoader factories
    # ------------------------------------------------------------------

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
            collate_fn=_collate_fn,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
            collate_fn=_collate_fn,
        )

    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
            collate_fn=_collate_fn,
        )

    @property
    def n_perts(self) -> int:
        """Perturbation vocabulary size (call after setup)."""
        assert self.train_dataset is not None, "Please call setup() first"
        return len(self.train_dataset.pert_vocab)

    @property
    def n_cell_types(self) -> int:
        """Cell type vocabulary size (call after setup)."""
        assert self.train_dataset is not None, "Please call setup() first"
        return len(self.train_dataset.cell_type_vocab)


# ---------------------------------------------------------------------------
# Custom collate function
# ---------------------------------------------------------------------------

def _collate_fn(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """
    Custom collate function.

    All samples share the same GRN graph; edge_index/edge_attr/esm2_emb are
    provided by the DataModule directly to the model. This function only stacks
    node-level features and labels.
    """
    x_masked = torch.stack([item["x_masked"] for item in batch])          # [B, n_genes, 1]
    pert_ids = torch.stack([item["pert_id"] for item in batch])            # [B]
    cell_type_ids = torch.stack([item["cell_type_id"] for item in batch])  # [B]
    labels = torch.stack([item["labels"] for item in batch])               # [B, n_genes]
    steps = torch.stack([item["step"] for item in batch])                  # [B]

    return {
        "x_masked": x_masked,
        "pert_id": pert_ids,
        "cell_type_id": cell_type_ids,
        "labels": labels,
        "step": steps,
    }
