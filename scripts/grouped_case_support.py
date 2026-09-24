"""Independent-case-group support and diversity selection; no model integration."""
from __future__ import annotations

import numpy as np
import torch
from torch import Tensor


def group_effective_count(weights: Tensor, case_groups: Tensor, case_mask: Tensor) -> Tensor:
    """Return group ESS[B,H] for nonnegative weights[B,H,K].

    Group IDs[B,K] are local integer labels, with arbitrary nonnegative IDs for
    valid cases and ignored IDs for masked cases. Summing weights within a group
    before inverse concentration prevents repeated records of the same event
    from being counted as independent support. No outcome values are used.

    Weights need not sum to one. Masked NaNs are ignored; all-masked/empty/zero
    support has exact zero output and finite zero gradients. K-by-K equality
    avoids imposing an allocation proportional to the largest group label.
    """
    if weights.ndim != 3 or not weights.is_floating_point():
        raise ValueError('Expected floating weights[B,H,K]')
    b, h, k = weights.shape
    if b < 1 or h < 1 or case_groups.shape != (b, k) or case_mask.shape != (b, k):
        raise ValueError('Expected positive B/H and groups/mask[B,K]')
    if case_groups.dtype not in (torch.int32, torch.int64) or case_mask.dtype != torch.bool:
        raise ValueError('Group IDs must be integers and mask boolean')
    if case_groups.device != weights.device or case_mask.device != weights.device:
        raise ValueError('Support inputs must share a device')
    if (case_groups[case_mask] < 0).any():
        raise ValueError('Valid cases need nonnegative group labels')
    safe = torch.where(case_mask[:, None, :], weights, torch.zeros_like(weights))
    if not torch.isfinite(safe).all() or (safe < 0).any():
        raise ValueError('Valid case weights must be finite and nonnegative')
    if k == 0:
        return safe.sum(-1)
    mass = safe.sum(-1, keepdim=True)
    normalized = safe / mass.clamp_min(1e-8)
    same_group = ((case_groups[:, :, None] == case_groups[:, None, :])
                  & case_mask[:, :, None] & case_mask[:, None, :])
    group_mass_at_case = torch.matmul(normalized, same_group.to(weights.dtype))
    # sum_k(w_k * W_group(k)) = sum_group(W_group ** 2).
    concentration = (normalized * group_mass_at_case).sum(-1)
    support = mass.squeeze(-1) > 0
    denominator = torch.where(support, concentration, torch.ones_like(concentration)).clamp_min(1e-8)
    count = denominator.reciprocal()
    return torch.where(support, count, torch.zeros_like(count))


def select_group_capped_indices(similarity, candidate_groups, legal, top_k=16, max_per_group=2):
    """Stable full-bank ranking with a per-group cap, returning [Q,top_k].

    The caller owns time/maturity legality. Candidates with nonfinite scores are
    excluded. Fail when a complete capped bank cannot be formed rather than
    silently relaxing the cap or filling from illegal candidates.
    """
    similarity, candidate_groups, legal = map(np.asarray, (similarity, candidate_groups, legal))
    if similarity.ndim != 2 or legal.shape != similarity.shape or legal.dtype != np.bool_:
        raise ValueError('Expected similarities and boolean legal mask[Q,N]')
    if candidate_groups.shape != (similarity.shape[1],):
        raise ValueError('Expected candidate groups[N]')
    if any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in (top_k, max_per_group)):
        raise ValueError('Positive integer top_k and max_per_group required')
    ranking = np.argsort(-np.where(legal & np.isfinite(similarity), similarity, -np.inf),
                         axis=1, kind='stable')
    output = np.empty((len(similarity), top_k), dtype=np.int64)
    for row, ranked in enumerate(ranking):
        counts, chosen = {}, []
        for idx in ranked:
            if not legal[row, idx] or not np.isfinite(similarity[row, idx]):
                continue
            group = candidate_groups[idx].item()
            if counts.get(group, 0) >= max_per_group:
                continue
            chosen.append(int(idx))
            counts[group] = counts.get(group, 0) + 1
            if len(chosen) == top_k:
                break
        if len(chosen) != top_k:
            raise ValueError(f'Query {row} has only {len(chosen)} legal capped candidates; needs {top_k}')
        output[row] = chosen
    return output
