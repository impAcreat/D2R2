from __future__ import annotations
from typing import Optional, Tuple
import torch


def prepare_order(order: torch.Tensor, batch_size: int, seq_len: int, device: torch.device) -> torch.Tensor:
    """
    order: gene-id order, shape can be (T,), (1,T), (B,T)
    returns: (B,T) on device
    """
    if order.dim() == 1:
        if order.numel() != seq_len:
            raise ValueError(f"order length must be {seq_len}, got {order.numel()}")
        order = order.unsqueeze(0)  # (1,T)
    elif order.dim() == 2:
        if order.shape[1] != seq_len:
            raise ValueError(f"order must have shape (*,{seq_len}), got {tuple(order.shape)}")
    else:
        raise ValueError(f"order must be 1D or 2D, got {order.dim()}D")

    if order.shape[0] == 1 and batch_size > 1:
        order = order.expand(batch_size, -1)
    elif order.shape[0] != batch_size:
        raise ValueError(f"order batch dim must be 1 or {batch_size}, got {order.shape[0]}")

    return order.to(device)


def gene_order_to_pos_perm(gene_ids: torch.Tensor, order_gene: torch.Tensor) -> torch.Tensor:
    """
    gene_ids: (B,T)
    order_gene: (B,T)
    returns: pos_perm (B,T), with values in [0..T-1] indicating each generated token position.
    """
    if gene_ids.dim() != 2:
        raise ValueError(f"gene_ids must be (B,T), got {tuple(gene_ids.shape)}")
    if order_gene.shape != gene_ids.shape:
        raise ValueError(f"order_gene shape {tuple(order_gene.shape)} != gene_ids shape {tuple(gene_ids.shape)}")

    sorted_gene, sorted_pos = torch.sort(gene_ids, dim=1)         # (B,T), (B,T)
    idx_in_sorted = torch.searchsorted(sorted_gene, order_gene)   # (B,T)
    pos_perm = torch.gather(sorted_pos, 1, idx_in_sorted)         # (B,T)

    # Optional debug check.
    # recovered = torch.gather(gene_ids, 1, pos_perm)
    # if not torch.equal(recovered, order_gene):
    #     raise ValueError("order contains gene ids not matching gene_ids (missing/duplicate).")

    return pos_perm


def mask_with_order(
    input_ids: torch.Tensor,
    pos_perm: torch.Tensor,
    mask_token_id: int,
    k: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Use in train and val(continuous steps)

    input_ids: (B,T)
    pos_perm:  (B,T) 
    k: (B,), in [0..T]
    returns: noisy_ids, mask_indices(bool), (B,T)
    """
    if input_ids.shape != pos_perm.shape:
        raise ValueError(f"input_ids and pos_perm must have same shape (B,T) \ninput_ids: {tuple(input_ids.shape)} \npos_perm: {tuple(pos_perm.shape)}")
    B, T = input_ids.shape
    if k.dim() != 1 or k.shape[0] != B:
        raise ValueError(f"k must be (B,), got {tuple(k.shape)}")
    k = k.clamp(0, T)

    ar = torch.arange(T, device=input_ids.device).unsqueeze(0).expand(B, -1)  # (B,T)
    mask_in_order = ar >= k.unsqueeze(1)  # (B,T)

    mask_indices = torch.zeros((B, T), dtype=torch.bool, device=input_ids.device)
    mask_indices.scatter_(1, pos_perm, mask_in_order)

    noisy_ids = torch.where(mask_indices, input_ids.new_full((), mask_token_id), input_ids)
    return noisy_ids, mask_indices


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
