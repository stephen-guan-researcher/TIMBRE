"""Explicit data boundaries: inference objects never contain future outcomes."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import torch


@dataclass(frozen=True)
class Bundle:
    root: Path
    manifest_sha256: str
    manifest: Mapping[str, Any]
    records: Mapping[str, Any]
    sources: Mapping[str, Any]
    scores: Mapping[str, Any]
    memories: Mapping[str, Any]
    splits: Mapping[str, Any]
    validation: Mapping[str, Any]
    allowed_splits: tuple[str, ...]


@dataclass(frozen=True)
class EvidenceBatch:
    record_ids: tuple[str, ...]
    variable_ids: tuple[tuple[str, ...], ...]
    families: tuple[str, ...]
    context: torch.Tensor
    context_mask: torch.Tensor
    history_times: torch.Tensor
    history_mask: torch.Tensor
    origins: torch.Tensor
    target_times: torch.Tensor
    target_mask: torch.Tensor
    lead_hours: torch.Tensor
    group_ids: torch.Tensor
    text: torch.Tensor
    text_mask: torch.Tensor
    document_ids: tuple[tuple[str | None, ...], ...]
    source_sets: tuple[tuple[tuple[str, ...] | None, ...], ...]
    available_at: torch.Tensor
    score_values: torch.Tensor
    score_status: torch.Tensor
    score_reference: torch.Tensor
    reference_mask: torch.Tensor
    score_receipts: tuple[Mapping[str, Any], ...]
    memory: torch.Tensor
    memory_times: torch.Tensor
    memory_mask: torch.Tensor
    dispersion: torch.Tensor
    effective_count: torch.Tensor
    memory_reference: torch.Tensor
    memory_reference_mask: torch.Tensor
    memory_receipts: tuple[Mapping[str, Any], ...]
    identity: Mapping[str, Any]


@dataclass(frozen=True)
class TrainTargets:
    values: torch.Tensor
    mask: torch.Tensor
    record_ids: tuple[str, ...]


@dataclass(frozen=True)
class NumericCache:
    hidden: torch.Tensor
    loc: torch.Tensor
    scale: torch.Tensor
    future_covariates_mask: torch.Tensor
    identity: Mapping[str, Any]


@dataclass(frozen=True)
class CanonicalEvidence:
    values: torch.Tensor
    mask: torch.Tensor
    source_sets: tuple[tuple[tuple[str, ...] | None, ...], ...]
    view_ids: torch.Tensor
    times: torch.Tensor
    reference: torch.Tensor
    reference_mask: torch.Tensor
    relation_codes: torch.Tensor


@dataclass(frozen=True)
class ResponseView:
    curve: torch.Tensor
    mask: torch.Tensor
    dispersion: torch.Tensor
    effective_count: torch.Tensor
    warp: torch.Tensor
    amplitude: torch.Tensor
    alpha: torch.Tensor
    beta: torch.Tensor
    reference: torch.Tensor
    reference_mask: torch.Tensor


@dataclass(frozen=True)
class ReliabilityOutput:
    advice: torch.Tensor
    advice_mask: torch.Tensor
    r: torch.Tensor
    u: torch.Tensor
    source_mask: torch.Tensor
    disagreement: torch.Tensor
    disagreement_mask: torch.Tensor


@dataclass(frozen=True)
class ReadoutOutput:
    quantiles: torch.Tensor
    median: torch.Tensor
    correction_count: int
    correction_max: float


@dataclass(frozen=True)
class ForecastOutput:
    quantiles: torch.Tensor
    median: torch.Tensor
    source_advice: torch.Tensor
    advice_mask: torch.Tensor
    diagnostics: Mapping[str, Any]
    record_ids: tuple[str, ...]
