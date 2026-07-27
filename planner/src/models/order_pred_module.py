"""
OrderPredModule: LightningModule for GRN autoregressive planner training.
GRNOrderPlanner: OrderPlanner interface implementation for GRPO inference.

This file defines two core classes:
1. OrderPredModule — a LightningModule with an inline PlannerGAT for supervised training.
2. GRNOrderPlanner — an OrderPlanner implementation for GRPO inference with a trained model.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
import lightning as L
from torch_geometric.nn import GATConv

# ---------------------------------------------------------------------------
# OrderPredModule: LightningModule
# ---------------------------------------------------------------------------

class OrderPredModule(L.LightningModule):
    """
    LightningModule for GRN autoregressive prediction with an inline PlannerGAT.

    Architecture:
      1. Feature fusion: concatenate four inputs, then project them to hidden_dim
         with a two-layer MLP using LayerNorm and GELU.
      2. GAT stack: run message passing over the GRN topology with three GATConv layers.
      3. Prediction head: apply a residual connection followed by a linear output head.

    ESM2 embeddings and GRN edges are registered as buffers and are not passed
    through the DataLoader. After training, this module can be wrapped by
    GRNOrderPlanner to expose the OrderPlanner interface.
    """

    def __init__(
        self,
        n_perts: int,
        n_covs: int,
        esm2_embeddings: Optional[torch.Tensor] = None,
        edge_index: Optional[Dict[str, torch.Tensor]] = None,
        edge_attr: Optional[Dict[str, torch.Tensor]] = None,
        cell_type_vocab: Optional[Dict[str, int]] = None,
        esm2_input_dim: int = 1280,
        esm2_proj_dim: int = 64,
        pert_emb_dim: int = 32,
        ct_emb_dim: int = 16,
        hidden_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 3,
        dropout: float = 0.1,
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-5,
        use_weighted_loss: bool = True,
        next_step_weight: float = 3.0,
        scheduler_type: str = "cosine",
        warmup_epochs: int = 5,
        max_epochs: int = 50,
        # Shape metadata — auto-computed on first init, restored from hparams on ckpt load
        _n_genes: int = 0,
        _num_types: int = 0,
        _max_n_edges: int = 1,
    ) -> None:
        super().__init__()

        # Compute shape metadata when data is available (fresh training init).
        # On checkpoint load these args are None and the values come from hparams.
        if esm2_embeddings is not None:
            _n_genes = esm2_embeddings.shape[0]
        if edge_index is not None:
            _max_n_edges = max(
                (ei.shape[1] for ei in edge_index.values() if ei.numel() > 0),
                default=1,
            )
        if cell_type_vocab is not None:
            #_num_types = max(max(cell_type_vocab.values()) + 1, n_covs)
            _num_types = n_covs

        self.save_hyperparameters(logger=False, ignore=["esm2_embeddings", "edge_index", "edge_attr"])

        # ── ESM2 buffer ──────────────────────────────────────────────────────
        if esm2_embeddings is not None:
            self.register_buffer("esm2_embeddings", esm2_embeddings)
        else:
            # Placeholder shape; actual values restored from checkpoint state_dict.
            self.register_buffer("esm2_embeddings", torch.zeros(_n_genes, esm2_input_dim))

        # ── Graph-structure buffers ───────────────────────────────────────────
        # all_edge_index: [num_types, 2, max_n_edges]
        # all_edge_attr:  [num_types, max_n_edges, 1]
        # all_num_edges:  [num_types]
        all_edge_index = torch.zeros(_num_types, 2, _max_n_edges, dtype=torch.long)
        all_edge_attr  = torch.zeros(_num_types, _max_n_edges, 1, dtype=torch.float32)
        all_num_edges  = torch.zeros(_num_types, dtype=torch.long)

        if edge_index is not None and edge_attr is not None and cell_type_vocab is not None:
            for ct, ct_id in cell_type_vocab.items():
                if ct in edge_index:
                    ei = edge_index[ct]
                    ea = edge_attr[ct]
                    n_edges = ei.shape[1]
                    all_edge_index[ct_id, :, :n_edges] = ei
                    all_edge_attr[ct_id, :n_edges, :]  = ea
                    all_num_edges[ct_id] = n_edges

        self.register_buffer("all_edge_index", all_edge_index)
        self.register_buffer("all_edge_attr",  all_edge_attr)
        self.register_buffer("all_num_edges",  all_num_edges)

        self.esm2_proj = nn.Linear(esm2_input_dim, esm2_proj_dim)
        self.pert_embedding = nn.Embedding(n_perts, pert_emb_dim)
        self.cov_embedding = nn.Embedding(n_covs, ct_emb_dim)
        fusion_input_dim = 1 + esm2_proj_dim + pert_emb_dim + ct_emb_dim
        self.fusion_mlp = nn.Sequential(
            nn.Linear(fusion_input_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.gat_layers = nn.ModuleList([
            GATConv(hidden_dim, hidden_dim, heads=num_heads, concat=True, dropout=dropout),
            GATConv(hidden_dim * num_heads, hidden_dim, heads=num_heads, concat=True, dropout=dropout),
            GATConv(hidden_dim * num_heads, hidden_dim, heads=1, concat=False, dropout=dropout),
        ])

        self.output_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )
        if use_weighted_loss:
            self.loss_fn = CombinedLoss(
                mse_weight=1.0,
                ranking_weight=0.0,
                use_weighted=True,
                next_step_weight=next_step_weight,
            )
        else:
            self.loss_fn = soft_label_mse_loss

        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.scheduler_type = scheduler_type
        self.warmup_epochs = warmup_epochs
        self.max_epochs = max_epochs

    def forward(
        self,
        x_masked: torch.Tensor,
        pert: torch.Tensor,
        covs: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x_masked: [B, n_genes, 1]
            pert:     [B] int id or [B, n_perts] float one-hot/soft encoding.
            covs:     [B] int id, [B, n_covs] float encoding, or None.
        """
        if x_masked.dim()==2:
            x_masked = x_masked.unsqueeze(-1)
        B, n_genes, _ = x_masked.shape

        esm2_proj = self.esm2_proj(self.esm2_embeddings).unsqueeze(0).expand(B, -1, -1)

        pert_emb = pert.float() @ self.pert_embedding.weight
        pert_emb = pert_emb.unsqueeze(1).expand(-1, n_genes, -1)

        ct_ids = covs.argmax(dim=1) # transform one-hot to ct_id
        cov_emb = self.cov_embedding(ct_ids)
        cov_emb = cov_emb.unsqueeze(1).expand(-1, n_genes, -1)
        features = [x_masked, esm2_proj, pert_emb, cov_emb]

        x_fused = torch.cat(features, dim=-1)
        h = self.fusion_mlp(x_fused)
        batch_edge_index = self.all_edge_index[ct_ids] 
        batch_edge_attr = self.all_edge_attr[ct_ids]
        batch_num_edges = self.all_num_edges[ct_ids]

        offsets = (torch.arange(B, device=x_masked.device) * n_genes).view(B, 1, 1)
        batch_edge_index = batch_edge_index + offsets

        max_edges = batch_edge_index.size(2)
        mask = torch.arange(max_edges, device=x_masked.device).unsqueeze(0) < batch_num_edges.unsqueeze(1)
        total_edge_index = batch_edge_index.permute(0, 2, 1)[mask].t()
        total_edge_attr = batch_edge_attr[mask]
        h_flat = h.view(B * n_genes, -1)  # [B*n_genes, hidden_dim]

        # ------- GAT Processing -------
        h_encoded = h_flat

        for gat_layer in self.gat_layers:
            h_flat = F.elu(gat_layer(h_flat, total_edge_index, edge_attr=total_edge_attr))
        h_out = h_flat + h_encoded
        output_flat = self.output_head(h_out)  # [B*n_genes, 1]
        return output_flat.view(B, n_genes, 1).squeeze(-1)

    def _shared_step(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        #covs = batch.get("cell_type_id")
        pred_probs = nn.Sigmoid(self(batch["x_masked"], batch["pert_id"], batch["cell_type_id"]))
        loss = self.loss_fn(pred_probs, batch["labels"])
        return pred_probs, loss

    def training_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        _, loss = self._shared_step(batch)
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)
        return loss

    def validation_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        pred_probs, loss = self._shared_step(batch)
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)

        probs_sample = pred_probs[0]
        labels_sample = batch["labels"][0]
        for k in (50, 10, 20):
            pred_topk = set(torch.topk(probs_sample, k).indices.tolist())
            true_topk = set(torch.topk(labels_sample, k).indices.tolist())
            self.log(f"val_top{k}_acc", len(pred_topk & true_topk) / k,
                     on_step=False, on_epoch=True, sync_dist=True)
        return loss

    def test_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        pred_probs, loss = self._shared_step(batch)
        self.log("test_loss", loss, on_step=False, on_epoch=True, sync_dist=True)

        probs_sample = pred_probs[0]
        labels_sample = batch["labels"][0]
        for k in (50, 10, 20):
            pred_topk = set(torch.topk(probs_sample, k).indices.tolist())
            true_topk = set(torch.topk(labels_sample, k).indices.tolist())
            self.log(f"test_top{k}_acc", len(pred_topk & true_topk) / k,
                     on_step=False, on_epoch=True, sync_dist=True)
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )

        if self.scheduler_type == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=max(self.max_epochs - self.warmup_epochs, 1),
                eta_min=self.learning_rate * 0.01,
            )
            return {
                "optimizer": optimizer,
                "lr_scheduler": {"scheduler": scheduler, "interval": "epoch", "frequency": 1},
            }
        elif self.scheduler_type == "step":
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
            return {
                "optimizer": optimizer,
                "lr_scheduler": {"scheduler": scheduler, "interval": "epoch", "frequency": 1},
            }
        else:
            return optimizer
    

# ---------------------------------------------------------------------------
# Loss Functions
# ---------------------------------------------------------------------------

def soft_label_mse_loss(
    pred_probs: torch.Tensor,
    target_probs: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if target_probs.dim() == 3:
        target_probs = target_probs.squeeze(-1)
    mse = F.mse_loss(pred_probs, target_probs, reduction='none')
    if weight is not None:
        mse = mse * weight
    return mse.mean()


def weighted_soft_label_loss(
    pred_probs: torch.Tensor,
    target_probs: torch.Tensor,
    next_step_weight: float = 2.0,
    threshold: float = 0.5,
) -> torch.Tensor:
    if target_probs.dim() == 3:
        target_probs = target_probs.squeeze(-1)
    mse = F.mse_loss(pred_probs, target_probs, reduction='none')
    weights = torch.ones_like(target_probs)
    weights[target_probs > threshold] = next_step_weight
    return (mse * weights).mean()


def ranking_loss(
    pred_probs: torch.Tensor,
    target_probs: torch.Tensor,
    margin: float = 0.00001,
) -> torch.Tensor:
    pred_i = pred_probs.unsqueeze(2)
    pred_j = pred_probs.unsqueeze(1)
    target_i = target_probs.unsqueeze(2)
    target_j = target_probs.unsqueeze(1)
    should_rank_higher = (target_i > target_j).float()
    violation = torch.relu(margin - (pred_i - pred_j))
    return (violation * should_rank_higher).sum() / (should_rank_higher.sum() + 1e-8)


class CombinedLoss(nn.Module):
    def __init__(
        self,
        mse_weight: float = 1.0,
        ranking_weight: float = 0.1,
        use_weighted: bool = False,
        next_step_weight: float = 2.0,
    ):
        super().__init__()
        self.mse_weight = mse_weight
        self.ranking_weight = ranking_weight
        self.use_weighted = use_weighted
        self.next_step_weight = next_step_weight

    def forward(self, pred_probs: torch.Tensor, target_probs: torch.Tensor) -> torch.Tensor:
        if target_probs.dim() == 3:
            target_probs = target_probs.squeeze(-1)

        if self.use_weighted:
            mse = weighted_soft_label_loss(pred_probs, target_probs, self.next_step_weight)
        else:
            mse = soft_label_mse_loss(pred_probs, target_probs)

        total_loss = self.mse_weight * mse
        if self.ranking_weight > 0:
            total_loss = total_loss + self.ranking_weight * ranking_loss(pred_probs, target_probs)
        return total_loss
