"""
WrappedAnnDataModule: wraps AnnDataLitModule with Planner-specific masking and PageRank labels.

This module adds:
1. Autoregressive masking: genes predicted before step t keep their true expression values; others are masked.
2. PageRank soft labels: next-step target genes are labeled as 1.0, and future genes use normalized PageRank scores.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import numpy as np
import pandas as pd
from d2r2 import data
import scipy
import scanpy as sc
import torch
from torch.utils.data import DataLoader, Dataset
import lightning as L
from torch_geometric.data import Data, Batch
from omegaconf import DictConfig, OmegaConf
from hydra.utils import get_class, instantiate
from d2r2.data.modules import AnnDataLitModule
from d2r2.planner.src.utils import (
    build_gene_order,
    load_esm2_embeddings,
    load_grn_edges,
    load_pagerank_scores,
)


class PlannerDataset(Dataset):
    """
    Planner dataset built on top of AnnDataLitModule datasets.

    Adds masking and PageRank-based soft labels to the base dataset.
    """

    def __init__(
        self,
        base_dataset,  
        covariate_key: str,
        grn_path: Dict[str,str],
        pagerank_path: Dict[str,str],
        esm2_path: str,
        mask_token_id: int = 63,
        next_step_size: int = 50,
        max_steps: int = 20,
    ) -> None:
        super().__init__()
        self.base_dataset = base_dataset
        self.next_step_size = next_step_size
        self.max_steps = max_steps
        self.covariate_key = covariate_key
        self.mask_token_id = mask_token_id
        print(f"[PlannerDataset] mask_token_id:{self.mask_token_id}")
        # Build vocabularies from the base dataset.
        self.pert_vocab = {}
        self.cell_type_vocab = {}
        gene_names = base_dataset[0].gene_names  
        self.h5adgene_to_h5adidx: Dict[str, int] = {gene_name: idx for idx, gene_name in enumerate(gene_names)}
        print(f"[PlannerDataset] Number of H5AD genes: {len(self.h5adgene_to_h5adidx)}")

        # Cache graph structure, PageRank scores, gene order, and labels per cell type.
        self.edge_index = {}
        self.edge_attr = {}
        self.pagerank_norm_scores = {}
        self.gene_order = {}
        self._labels_cache = {}
        effective_steps:Dict[str, int] = {}
        # Load graph structure and PageRank scores, then precompute labels for each step.
        # Node sets are shared across cell types, so they are loaded once.
        first_ct = list(grn_path.keys())[0]
        _, _, self.all_genes, self.grngene_to_h5adidx = load_grn_edges(grn_path[first_ct], self.h5adgene_to_h5adidx)
        self.num_genes = len(self.all_genes)
        for ct in grn_path.keys():
            print(f"[PlannerDataset] Loading cell-type-specific network for {ct}...")

            # Load edges.
            self.edge_index[ct], self.edge_attr[ct], _, _ = load_grn_edges(grn_path[ct], self.h5adgene_to_h5adidx)
            print(f"[PlannerDataset] Number of GRN edges for {ct}: {self.edge_index[ct].shape[1]}")

            # Load PageRank scores and gene order.
            pr_norm_scores = load_pagerank_scores(pagerank_path[ct], self.h5adgene_to_h5adidx)
            self.pagerank_norm_scores[ct] = pr_norm_scores
            self.gene_order[ct] = build_gene_order(pr_norm_scores, self.all_genes)
            effective_steps[ct] = min(self.max_steps, len(self.gene_order[ct]) // self.next_step_size)
            # Precompute labels for each step under this cell type.
            self._labels_cache[ct] = [
                self._build_pagerank_labels(s,ct) for s in range(effective_steps[ct])
            ]

        
        print("[PlannerDataset] Loading ESM2 embeddings...")
        self.esm2_embeddings: torch.Tensor = load_esm2_embeddings(esm2_path, self.all_genes)
        print(f"[PlannerDataset] ESM2 embedding shape: {self.esm2_embeddings.shape}")

        self._masked_gene_idx: Dict[str, List[Optional[torch.Tensor]]] = {}
        for ct in grn_path.keys():
            self._masked_gene_idx[ct] = self._compute_masked_indices(ct, effective_steps[ct])

        self.samples: List[Tuple[int, int]] = []
        n_cells = len(self.base_dataset)
        cell_type_array = self.base_dataset.covariates[covariate_key]
        for cell_idx in range(n_cells):
            cell_type = cell_type_array[cell_idx]
            for step in range(effective_steps[cell_type]):
                self.samples.append((cell_idx, step))

        print(f"[PlannerDataset] Total samples: {len(self.samples)} ")

    def _compute_masked_indices(self,ct:str,effective_steps_ct:int) -> List[Optional[torch.Tensor]]:
        """
        Compute masked gene indices.
        """
        gene_order_ct = self.gene_order[ct]
        masked_gene_idx_ct = []
        for s in range(effective_steps_ct):
            already_count = s * self.next_step_size
            h5ad_indices = []

            for i in range(already_count):
                if i < len(gene_order_ct):
                    gene = gene_order_ct[i]
                    if gene in self.grngene_to_h5adidx and gene in self.h5adgene_to_h5adidx:
                        h5ad_idx = self.h5adgene_to_h5adidx[gene]
                        h5ad_indices.append(h5ad_idx)
            masked_gene_idx_ct.append(torch.tensor(h5ad_indices, dtype=torch.long) if h5ad_indices else None)
        return masked_gene_idx_ct

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        cell_idx, step = self.samples[idx]
        trans_sample = self.base_dataset[cell_idx]

        pert_id = trans_sample.perturbations.squeeze(0)
        cell_type_id = trans_sample.covariates[self.covariate_key].squeeze(0)
        ct = self.base_dataset.covariates[self.covariate_key][cell_idx]
        gene_expr = trans_sample.gene_expression
        if hasattr(gene_expr, 'toarray'):
            gene_expr = gene_expr.toarray()
        gene_expr = np.asarray(gene_expr, ).flatten()  # [n_h5ad_genes]
        x_masked = torch.full((self.num_genes,), self.mask_token_id, dtype=torch.long) 
        masked_h5ad_idx = self._masked_gene_idx[ct][step]  
        if masked_h5ad_idx is not None and len(masked_h5ad_idx) > 0:
            expr_tensor = torch.from_numpy(gene_expr)
            x_masked[masked_h5ad_idx] = expr_tensor[masked_h5ad_idx]
        x_masked_t = x_masked.unsqueeze(-1)  # [n_genes, 1]

        return {
            "x_masked": x_masked_t,
            "pert_id": pert_id,
            "cell_type_id": cell_type_id,
            "labels": self._labels_cache[ct][step],
            "step": torch.tensor(step, dtype=torch.long),
        }

    def _build_pagerank_labels(self, step: int, ct: str) -> torch.Tensor:
        """Build soft labels for the given step."""
        gene_order_ct = self.gene_order[ct]
        pagerank_scores_ct = self.pagerank_norm_scores[ct]
        labels = torch.zeros(self.num_genes, dtype=torch.float32)

        already_count = step * self.next_step_size
        next_start = already_count
        next_end = min(next_start + self.next_step_size, len(gene_order_ct))

        for i in range(next_end, len(gene_order_ct)):
            gene = gene_order_ct[i]
            if gene in self.grngene_to_h5adidx:
                gidx = self.grngene_to_h5adidx[gene]
                labels[gidx] = pagerank_scores_ct.get(gene, 0.0)

        for i in range(next_start, next_end):
            gene = gene_order_ct[i]
            if gene in self.grngene_to_h5adidx:
                gidx = self.grngene_to_h5adidx[gene]
                labels[gidx] = 1.0

        return labels


class WrappedAnnDataModule(L.LightningDataModule):
    """
     Wrap AnnDataLitModule with Planner-specific masking and PageRank labels.
    """

    def __init__(
        self,
        config: DictConfig,
        planner_test: bool = True,
        next_step_size: int = 50,
        max_steps: int = 20,
    ) -> None:
        """
        Args:
            h5ad_path: Path to single-cell expression data.
            grn_path: Path to GRN edge files.
            pagerank_path: Path to PageRank score files.
            esm2_path: Path to ESM2 embeddings.
            pert_col: Perturbation column name.
            cell_type_col: Cell-type column name.
            ctrl_label: Control label.
            next_step_size: Number of genes predicted per autoregressive step.
            max_steps: Maximum number of autoregressive steps.
            batch_size: Training batch size.
            num_workers: Number of DataLoader workers.
        """
        super().__init__()
        self.splitter = config.get("splitter")
        self.transform = config.get("transform")
        self.testdata_transform = config.get("testdata_transform")
        self.evaluation = config.get("evaluation")
        self.h5ad_path = config.datapath
        self.grn_path = config.grn_path
        self.pagerank_path = config.pagerank_path
        self.esm2_path = config.esm2_path
        self.pert_col = config.perturbation_key
        self.cell_type_col = config.covariate_keys
        self.ctrl_label = config.perturbation_control_value
        self.perturbation_combination_delimiter = config.perturbation_combination_delimiter
        self.add_controls = config.add_controls
        self.gene_id_key = config.gene_id_key
        self.hvg_key = config.get("hvg_key", None)
        self.seed = config.seed
        self.planner_test = planner_test
        self.next_step_size = next_step_size
        self.max_steps = max_steps
        self.batch_size = config.batch_size
        self.num_workers = config.num_workers

        self._anndata_module: Optional[AnnDataLitModule] = None
        self.train_planner_dataset: Optional[PlannerDataset] = None
        self.val_planner_dataset: Optional[PlannerDataset] = None
        self.test_planner_dataset: Optional[PlannerDataset] = None

    def setup(self, stage: Optional[str] = None) -> None:
        """Initialize AnnDataLitModule and create Planner datasets"""

        self._anndata_module = AnnDataLitModule(
            planner_test=self.planner_test,
            datapath=self.h5ad_path,
            add_controls=self.add_controls,
            perturbation_key=self.pert_col,
            perturbation_control_value=self.ctrl_label,
            batch_size=self.batch_size,
            perturbation_combination_delimiter=self.perturbation_combination_delimiter,
            covariate_keys=self.cell_type_col,
            splitter=self.splitter,
            evaluation = self.evaluation,
            num_workers=self.num_workers,
            transform=self.transform,
            testdata_transform = self.testdata_transform,
            collate=None,
            batch_sample=True,
            use_counts=False,
            embedding_key=None,
            gene_id_key=self.gene_id_key,
            hvg_key=self.hvg_key,
            seed=self.seed,
        )

        self._anndata_module.setup(stage="fit")

        if stage in ("fit", None):
            base_train = self._anndata_module.train_dataset
            base_val = self._anndata_module.val_dataset

            #if base_train is not None:
            self.train_planner_dataset = PlannerDataset(
                base_dataset=base_train,
                grn_path=self.grn_path,
                pagerank_path=self.pagerank_path,
                covariate_key=self.cell_type_col[0],
                esm2_path=self.esm2_path,
                next_step_size=self.next_step_size,
                max_steps=self.max_steps,
            )
            #if base_val is not None:
            self.val_planner_dataset = PlannerDataset(
                base_dataset=base_val,
                grn_path=self.grn_path,
                pagerank_path=self.pagerank_path,
                covariate_key=self.cell_type_col[0],
                esm2_path=self.esm2_path,
                next_step_size=self.next_step_size,
                max_steps=self.max_steps,
            )
            self._build_vocab('fit')
        if stage in ("test", None):
            self._anndata_module.setup(stage="test")
            base_test = self._anndata_module.test_dataset
            if base_test is not None:
                self.test_planner_dataset = PlannerDataset(
                    base_dataset=base_test,
                    grn_path=self.grn_path,
                    pagerank_path=self.pagerank_path,
                    covariate_key=self.cell_type_col[0],
                    esm2_path=self.esm2_path,
                    next_step_size=self.next_step_size,
                    max_steps=self.max_steps,
                )
            self._build_vocab('test')
   
    def _build_vocab(self,stage:str):
        """Build perturbation and cell-type vocabularies from AnnDataLitModule train_context."""
        train_context = self._anndata_module.train_context

        pert_uniques = train_context.get("perturbation_uniques", [])
        self.pert_vocab = {p: i for i, p in enumerate(pert_uniques)}

        covariate_uniques = train_context.get("covariate_uniques", {})
        if isinstance(covariate_uniques, dict):
            cell_type_values = covariate_uniques.get(self.cell_type_col[0], [])
            if not cell_type_values:
                for key, values in covariate_uniques.items():
                    cell_type_values = values
                    break
            self.cell_type_vocab = {c: i for i, c in enumerate(cell_type_values)}
        else:
            self.cell_type_vocab = {c: i for i, c in enumerate(covariate_uniques)}

        if stage in ("fit", None):
            self.train_planner_dataset.pert_vocab = self.pert_vocab
            self.train_planner_dataset.cell_type_vocab = self.cell_type_vocab
            self.val_planner_dataset.pert_vocab = self.pert_vocab
            self.val_planner_dataset.cell_type_vocab = self.cell_type_vocab
        if stage in ("test", None):
            self.test_planner_dataset.pert_vocab = self.pert_vocab
            self.test_planner_dataset.cell_type_vocab = self.cell_type_vocab


    @property
    def n_perts(self) -> int:
        return len(self.pert_vocab)

    @property
    def n_cell_types(self) -> int:
        return len(self.cell_type_vocab)

    @property
    def train_dataset(self) -> Optional[PlannerDataset]:
        return self.train_planner_dataset

    def train_dataloader(self) -> DataLoader:
        if self.train_planner_dataset is None:
            raise RuntimeError(" setup()")
        return DataLoader(
            self.train_planner_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            collate_fn=_collate_fn,
        )

    def val_dataloader(self) -> DataLoader:
        if self.val_planner_dataset is None:
            raise RuntimeError(" setup()")
        return DataLoader(
            self.val_planner_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            collate_fn=_collate_fn,
        )

    def test_dataloader(self) -> DataLoader:
        if self.test_planner_dataset is None:
            raise RuntimeError(" setup()")
        return DataLoader(
            self.test_planner_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            collate_fn=_collate_fn,
        )


def _collate_fn(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """Custom collate function that stacks node-level features only; graph structure is provided by model buffers."""
    return {
        "x_masked": torch.stack([item["x_masked"] for item in batch]),
        "pert_id": torch.stack([item["pert_id"] for item in batch]),
        "cell_type_id": torch.stack([item["cell_type_id"] for item in batch]),
        "labels": torch.stack([item["labels"] for item in batch]),
        "step": torch.stack([item["step"] for item in batch]),
    }
