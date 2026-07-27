from typing import Optional

import torch

def pos_perm_to_groups(pos_perm: torch.Tensor, num_iters: int) -> torch.Tensor:
    """
    Use in inference (discrete steps)
    """
    if pos_perm.dim() != 2:
        raise ValueError(f"pos_perm must be (B,T), got {tuple(pos_perm.shape)}")
    if num_iters <= 0:
        raise ValueError("num_iters must be > 0")
    B, T = pos_perm.shape
    device = pos_perm.device

    base = T // num_iters
    group_ids = torch.arange(num_iters, device=device).repeat_interleave(base)
    if group_ids.numel() < T:
        group_ids = torch.cat([group_ids, group_ids.new_full((T - group_ids.numel(),), num_iters - 1)], dim=0)
    else:
        group_ids = group_ids[:T]
    group_ids = group_ids.unsqueeze(0).expand(B, -1)  # (B,T)

    groups = torch.zeros_like(pos_perm)
    groups.scatter_(1, pos_perm, group_ids)
    return groups


def indices_to_values(indices: torch.Tensor, bin_edges: torch.Tensor) -> torch.Tensor:
    indices = indices.clamp(0, bin_edges.shape[1] - 2)
    starts = torch.gather(bin_edges, 1, indices)
    ends = torch.gather(bin_edges, 1, indices + 1)
    return ((starts + ends) / 2.0).float()


def logits_to_values(logits: torch.Tensor, bin_edges: torch.Tensor) -> torch.Tensor:
    bin_values = ((bin_edges[:, :-1] + bin_edges[:, 1:]) / 2.0).to(
        logits.device, logits.dtype
    )
    probs = torch.softmax(logits[..., : bin_values.shape[1]], dim=-1)
    return (probs * bin_values.unsqueeze(1)).sum(dim=-1)

def build_condition_vec(
    perturbation: Optional[torch.Tensor],
    covariates: Optional[dict[str, torch.Tensor]],
    inject_covariates: bool,
    n_perts: int,
    n_total_covariates: int,
    device: Optional[torch.device] = None,
) -> Optional[torch.Tensor]:
    batch_size = None
    dtype = None
    cond_list = []

    if perturbation is not None:
        perturbation = perturbation.to(device) if device is not None else perturbation
        if perturbation.ndim == 1:
            perturbation = perturbation.unsqueeze(0)
        batch_size = perturbation.shape[0]
        dtype = perturbation.dtype
        cond_list.append(perturbation)

    cov_list = []
    if inject_covariates and covariates:
        for cov in covariates.values():
            cov = cov.to(device) if device is not None else cov
            if cov.ndim == 1:
                cov = cov.unsqueeze(1)
            else:
                cov = cov.reshape(cov.shape[0], -1)
            if batch_size is None:
                batch_size = cov.shape[0]
                dtype = cov.dtype
            cov_list.append(cov)

    if batch_size is None:
        return None

    if perturbation is None:
        cond_list.append(torch.zeros(batch_size, n_perts, device=device, dtype=dtype))

    if inject_covariates and n_total_covariates > 0:
        if cov_list:
            cond_list.append(torch.cat(cov_list, dim=1))
        else:
            cond_list.append(
                torch.zeros(batch_size, n_total_covariates, device=device, dtype=dtype)
            )

    return torch.cat(cond_list, dim=1)

def get_selected_gene_idxs(
    gene_ids: torch.Tensor,
    gene_ids_original: torch.Tensor,
) -> torch.Tensor:
    subset_ids = gene_ids[0]
    full_ids = gene_ids_original[0].to(gene_ids.device)
    matches = subset_ids.unsqueeze(1) == full_ids.unsqueeze(0)
    return matches.float().argmax(dim=1)


def build_hybrid_expression(
    pred_values: torch.Tensor,
    control_expression: torch.Tensor,
    selected_gene_idx: torch.Tensor,
) -> torch.Tensor:
    hybrid_expression = control_expression.clone()
    hybrid_expression.scatter_(
        1,
        selected_gene_idx.unsqueeze(0).expand(pred_values.shape[0], -1),
        pred_values.to(control_expression.dtype),
    )
    return hybrid_expression
