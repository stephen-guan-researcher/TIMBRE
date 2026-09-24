"""Trainable historical-residual readout with explicit candidate availability.

This module loads no data or model. The caller selects lawful donors, normalizes
their residuals using history-only scales, and supplies observable query features.
Forecast accuracy and final correction size remain the parent model's concern.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import Tensor, nn

from scripts.grouped_case_support import group_effective_count


def select_candidate_indices(similarity, query_origins, case_origins, available_at,
                             query_ids, case_ids, top_k, mode="strict"):
    """Return int64[Q,top_k] bank indices, with -1 for missing donors.

    Strict mode requires finite numeric timestamps on a shared clock for every
    row: case_origin < query_origin and available_at <= query_origin. Availability
    should be max(text availability, full outcome availability) supplied by the
    caller. Equality at availability means the observation is already received.
    Self IDs are excluded in both modes. Nonfinite similarity entries are never
    selected; finite similarities need not be positive. Ties preserve bank order.

    ``offline_support`` is an explicit disjoint-support mode for datasets without
    a publication ledger (e.g. synthetic CAF). It ignores all timestamp arguments
    and makes no chronological claim. IDs are still required; the caller must
    establish donor/query entity disjointness at the dataset level.
    """
    if mode not in ("strict", "offline_support"):
        raise ValueError("mode must be strict or offline_support")
    if isinstance(top_k, (bool, np.bool_)) or not isinstance(top_k, (int, np.integer)) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    scores = np.asarray(similarity, dtype=np.float64)
    if scores.ndim != 2:
        raise ValueError("similarity must have shape [Q,N]")
    q, n = scores.shape
    qids, cids = np.asarray(query_ids), np.asarray(case_ids)
    if qids.shape != (q,) or cids.shape != (n,):
        raise ValueError("query_ids and case_ids must have [Q] and [N] shapes")
    for values in (qids, cids):
        if any(value is None or str(value) in ("", "nan", "None") for value in values):
            raise ValueError("Every query and donor needs a nonmissing case ID")
    allowed = np.isfinite(scores) & (qids.astype(str)[:, None] != cids.astype(str)[None, :])
    if mode == "strict":
        time_vectors = (query_origins, case_origins, available_at)
        if any(value is None for value in time_vectors):
            raise ValueError("Strict retrieval requires complete query, case and availability times")
        if any(np.asarray(value).dtype.kind not in "iuf" for value in time_vectors):
            raise ValueError("Convert complete dates to numeric timestamps on a shared clock first")
        try:
            qt, ct, at = (np.asarray(value, dtype=np.float64) for value in time_vectors)
        except (TypeError, ValueError) as error:
            raise ValueError("Strict times must be numeric timestamps on one shared clock") from error
        if (qt.shape != (q,) or ct.shape != (n,) or at.shape != (n,)
                or not all(np.isfinite(value).all() for value in (qt, ct, at))):
            raise ValueError("Strict times must be finite with [Q], [N], [N] shapes")
        if np.any(at < ct):
            raise ValueError("A complete outcome cannot be available before its case origin")
        allowed &= (ct[None, :] < qt[:, None]) & (at[None, :] <= qt[:, None])
    result = np.full((q, int(top_k)), -1, dtype=np.int64)
    for index in range(q):
        eligible = np.flatnonzero(allowed[index])
        selected = eligible[np.argsort(-scores[index, eligible], kind="stable")[:top_k]]
        result[index, :len(selected)] = selected
    return result


class ForecastCaseMemory(nn.Module):
    """Query-conditioned weighted historical residuals, without query outcomes.

    Inputs: query[B,H,D], case_residuals[B,K,H], case_match[B,K,M], bool
    case_mask[B,K]. Default match coordinates are text similarity, numerical
    similarity, impact-score similarity and recency; normalize them upstream.
    Output memory/dispersion/effective_count[B,H] and weights[B,H,K]. Optional
    case_groups[B,K] makes effective_count reflect independent groups; the
    original case count is always retained as case_effective_count[B,H].

    ``learned`` reranks each donor separately at each lead. ``uniform`` retains
    the same candidate information without learning weights. ``none`` disables
    the branch exactly. Masked payloads may contain NaNs and are sanitized before
    any arithmetic; unmasked nonfinite payloads are rejected. A missing bank has
    exact zero outputs and remains differentiable with finite zero gradients.

    Dispersion is a weighted standard deviation with a 1e-12 variance smoothing
    term, offset to be exactly zero for equal donors. Residuals are not clipped;
    their history-based normalization and final forecast gate are caller-owned.
    """
    def __init__(self, query_dim: int, match_dim: int = 4, hidden_dim: int = 32):
        super().__init__()
        for name, value in (("query_dim", query_dim), ("match_dim", match_dim), ("hidden_dim", hidden_dim)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.query_dim, self.match_dim = query_dim, match_dim
        self.reranker = nn.Sequential(nn.Linear(query_dim + match_dim, hidden_dim),
                                      nn.Tanh(), nn.Linear(hidden_dim, 1))
        # Near-uniform initial weights, with a small nonzero route for gradients
        # through query/match features on the first optimizer update.
        nn.init.normal_(self.reranker[-1].weight, std=1e-3)
        nn.init.zeros_(self.reranker[-1].bias)

    def forward(self, query: Tensor, case_residuals: Tensor, case_match: Tensor,
                case_mask: Tensor, mode: str = "learned", case_groups: Tensor | None = None) -> dict[str, Tensor]:
        if mode not in ("learned", "uniform", "none"):
            raise ValueError("mode must be learned, uniform or none")
        if query.ndim != 3 or query.shape[-1] != self.query_dim:
            raise ValueError("query must have shape [B,H,query_dim]")
        batch, horizon, _ = query.shape
        if batch < 1 or horizon < 1 or not query.is_floating_point():
            raise ValueError("query requires positive B/H and floating-point values")
        if case_residuals.ndim != 3:
            raise ValueError("case_residuals must have shape [B,K,H]")
        k = case_residuals.shape[1]
        if (case_residuals.shape != (batch, k, horizon)
                or case_match.shape != (batch, k, self.match_dim)
                or case_mask.shape != (batch, k) or case_mask.dtype != torch.bool):
            raise ValueError("Expected residuals[B,K,H], match[B,K,M], bool mask[B,K]")
        if any(value.device != query.device for value in (case_residuals, case_match, case_mask)):
            raise ValueError("Memory inputs must be on the same device")
        if any(value.dtype != query.dtype for value in (case_residuals, case_match)):
            raise ValueError("Query, residual and match floating-point dtypes must agree")
        if not torch.isfinite(query).all():
            raise ValueError("Observable query features must be finite")
        active = case_mask if mode != "none" else torch.zeros_like(case_mask)
        residuals = torch.where(active[..., None], case_residuals, torch.zeros_like(case_residuals))
        matches = torch.where(active[..., None], case_match, torch.zeros_like(case_match))
        if not torch.isfinite(residuals).all() or not torch.isfinite(matches).all():
            raise ValueError("Unmasked donor residuals and match features must be finite")
        if k == 0:
            zero = query.sum(dim=-1) * 0.
            for parameter in self.parameters():
                zero = zero + parameter.sum() * 0.
            weights = zero[..., None] + query.new_zeros(batch, horizon, 0)
            grouped_count = zero if case_groups is None else group_effective_count(weights, case_groups, active)
            return {"memory": zero, "dispersion": zero, "effective_count": grouped_count,
                    "case_effective_count": zero, "weights": weights}
        features = torch.cat((query[:, :, None, :].expand(-1, -1, k, -1),
                              matches[:, None, :, :].expand(-1, horizon, -1, -1)), dim=-1)
        logits = self.reranker(features).squeeze(-1)
        if mode != "learned":
            logits = logits * 0.
        valid = active[:, None, :].expand(-1, horizon, -1)
        logits = logits.masked_fill(~valid, torch.finfo(logits.dtype).min)
        # Finite logits for the all-masked case avoid softmax(-inf,...,-inf).
        shifted = logits - logits.amax(dim=-1, keepdim=True)
        exponent = torch.exp(shifted) * valid.to(logits.dtype)
        denominator = exponent.sum(dim=-1, keepdim=True)
        weights = exponent / denominator.clamp_min(1e-8)
        values = residuals.transpose(1, 2)
        memory = (weights * values).sum(dim=-1)
        variance = (weights * (values - memory[..., None]).square()).sum(dim=-1)
        smoothing = max(1e-12, torch.finfo(variance.dtype).tiny)
        dispersion = torch.sqrt(variance + smoothing) - smoothing ** .5
        support = denominator.squeeze(-1) > 0
        # Substitute a benign denominator BEFORE reciprocal. Computing 1/tiny
        # and masking afterward produces 0 * inf in ReciprocalBackward0 when
        # the zero-initialized parent head sends zero upstream gradients.
        squared_weight_sum = weights.square().sum(dim=-1)
        count_denominator = torch.where(support, squared_weight_sum,
                                        torch.ones_like(squared_weight_sum)).clamp_min(1e-8)
        count = count_denominator.reciprocal()
        count = torch.where(support, count, torch.zeros_like(count))
        effective_count = count if case_groups is None else group_effective_count(weights, case_groups, active)
        return {"memory": memory, "dispersion": dispersion, "effective_count": effective_count,
                "case_effective_count": count, "weights": weights}
