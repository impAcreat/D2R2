import torch
import numpy as np
from pathlib import Path

_RESOURCE_DIR = Path(__file__).resolve().parents[1] / "data" / "files"

_BIN_EDGES = torch.from_numpy(np.load(_RESOURCE_DIR / "frangieh_bin50.npy")).float()
_SELECT_IDX = torch.from_numpy(np.load(_RESOURCE_DIR / "frangieh_genes.npy")).long()

def evaluate_acc(pred: torch.Tensor, target: torch.Tensor, select_idx: torch.Tensor = None) -> float:
    global _BIN_EDGES, _SELECT_IDX
    device = pred.device
    edges = _BIN_EDGES.to(device)
    
    if select_idx is None:
        idx = _SELECT_IDX.to(device)
    else:
        idx = torch.as_tensor(select_idx, device=device)

    # 1. Select genes.
    pred = pred[:, idx]
    target = target[:, idx]

    # 2. Bin values.
    pred_bin = torch.bucketize(pred, edges, right=False) - 1
    pred_bin = torch.clamp(pred_bin, 0, len(edges) - 2)
    
    target_bin = torch.bucketize(target, edges, right=False) - 1
    target_bin = torch.clamp(target_bin, 0, len(edges) - 2)

    # 3. Compute accuracy.
    correct_mask = (pred_bin == target_bin)
    correct_ratio_per_row = correct_mask.float().mean(dim=1)
    
    return correct_ratio_per_row.mean().item()
