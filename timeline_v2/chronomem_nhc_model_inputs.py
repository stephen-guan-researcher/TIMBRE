"""Leakage-safe tensorization of accepted NHC development grid rows."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from typing import Iterable

import numpy as np

INPUT_KEYS = ("x_initial_intensity_kt", "x_observed_mask", "known_future_forecast_intensity_kt", "known_future_mask")
LABEL_KEYS = ("y_target_intensity_kt", "evaluation_mask")
TEXT_KEYS = ("storm_id", "advisory_number", "split", "origin_issue_time", "texts")


class ModelInputError(ValueError):
    pass


def _dt(value: str) -> datetime:
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if result.tzinfo is None:
        raise ModelInputError("timezone-naive timestamp")
    return result.astimezone(timezone.utc)


def _float_array(values, length: int) -> np.ndarray:
    if len(values) != length:
        raise ModelInputError("grid length mismatch")
    result = np.asarray([np.nan if v is None else float(v) for v in values], dtype=np.float32)
    if np.isinf(result).any():
        raise ModelInputError("nonfinite_grid_value")
    return result


def _binary_mask(values, length: int) -> np.ndarray:
    if len(values) != length or any(type(v) not in (int, bool) or int(v) not in (0, 1) for v in values):
        raise ModelInputError("nonbinary_mask")
    return np.asarray(values, dtype=np.uint8)


def _regular(times, hours: int = 3) -> bool:
    return all((b-a).total_seconds() == hours*3600 for a,b in zip(times,times[1:]))


def tensorize_grid_row(row: dict) -> tuple[dict, dict, dict]:
    """Return inputs, labels, and text metadata without consulting diagnostics."""
    if row.get("asof_ready") is not True:
        raise ModelInputError("not_asof_ready")
    if row.get("split") not in ("train", "validation"):
        raise ModelInputError("invalid_split")
    storm = row.get("storm_id", "")
    if not re.fullmatch(r"[A-Z]{2}\d{6}", storm):
        raise ModelInputError("invalid_storm_id")
    season = int(storm[-4:])
    if (row["split"] == "train" and not 1999 <= season <= 2018) or (row["split"] == "validation" and not 2019 <= season <= 2021):
        raise ModelInputError("storm_split_year_mismatch")
    if row.get("step_hours") != 3:
        raise ModelInputError("invalid_step_hours")
    origin = _dt(row["origin_issue_time"])
    if origin.year != season and not (origin.year == season+1 and origin.month == 1):
        raise ModelInputError("origin_outside_storm_season")
    inputs = row["inputs"]
    past, future = inputs["past_grid"], inputs["known_future_grid"]
    labels = row["labels"]["future_grid"]
    past_times = [_dt(v) for v in past["valid_time"]]
    future_times = [_dt(v) for v in future["valid_time"]]
    if len(past_times) != 64 or not _regular(past_times) or any(t > origin for t in past_times):
        raise ModelInputError("invalid_past_times")
    if len(future_times) != 40 or not _regular(future_times) or any(t <= origin for t in future_times):
        raise ModelInputError("invalid_future_times")
    if "valid_time" in labels and [_dt(v) for v in labels["valid_time"]] != future_times:
        raise ModelInputError("label_future_time_mismatch")
    x = _float_array(past["initial_intensity_kt"], 64)
    xmask = _binary_mask(past["observed_mask"]["initial_intensity_kt"], 64)
    known = _float_array(future["forecast_intensity_kt"], 40)
    knownmask = _binary_mask(future["observed_mask"]["forecast_intensity_kt"], 40)
    y = _float_array(labels["target_intensity_kt"], 40)
    present = _binary_mask(labels["label_present_mask"], 40)
    if not np.array_equal(xmask.astype(bool), ~np.isnan(x)) or not np.array_equal(knownmask.astype(bool), ~np.isnan(known)):
        raise ModelInputError("value/mask mismatch")
    source_times = past["source_issue_time"]
    source_hashes = past["source_body_sha256"]
    correction_flags = past["correction_availability_unknown_mask"]
    if not all(len(v) == 64 for v in (source_times, source_hashes, correction_flags)):
        raise ModelInputError("source_marker_length_mismatch")
    for occupied, issued, digest, correction in zip(xmask, source_times, source_hashes, correction_flags):
        if issued is not None and _dt(issued) > origin:
            raise ModelInputError("future_past_source")
        if correction:
            raise ModelInputError("unknown_correction_in_past")
        if occupied and (issued is None or not isinstance(digest, str) or len(digest) != 64):
            raise ModelInputError("missing_past_source_marker")
    current_digest = inputs["current_source"].get("source_body_sha256")
    if not isinstance(current_digest, str) or len(current_digest) != 64:
        raise ModelInputError("invalid_current_source_marker")
    if inputs["current_source"].get("correction_availability_unknown"):
        raise ModelInputError("unknown_current_correction")
    refs = []
    for ref in inputs["text_references"]:
        if _dt(ref["issue_time"]) > origin:
            raise ModelInputError("future_text")
        if ref.get("correction_availability_unknown"):
            raise ModelInputError("unknown_text_correction")
        text = ref.get("sanitized_rationale_full")
        digest = ref.get("source_body_sha256")
        if text and isinstance(digest, str) and len(digest) == 64:
            refs.append(ref)
    # Stable hash ordering makes duplicate selection independent of source order.
    unique = {}
    for ref in sorted(refs, key=lambda r: (r["source_body_sha256"], _dt(r["issue_time"]))):
        unique.setdefault(ref["source_body_sha256"], ref)
    selected = sorted(unique.values(), key=lambda r: (_dt(r["issue_time"]), r["source_body_sha256"]))[-4:]
    texts = [{"source_body_sha256": r["source_body_sha256"], "issue_time": r["issue_time"],
              "age_hours": (origin - _dt(r["issue_time"])).total_seconds()/3600,
              "sanitized_rationale_full": r["sanitized_rationale_full"]} for r in selected]
    evaluation = ((~np.isnan(known)) & (~np.isnan(y)) & present.astype(bool)).astype(np.uint8)
    if not xmask.any():
        raise ModelInputError("no_past_observation")
    if not evaluation.any():
        raise ModelInputError("no_evaluation_target")
    identity = {"storm_id": row["storm_id"], "advisory_number": row["advisory_number"],
                "split": row["split"], "origin_issue_time": row["origin_issue_time"]}
    model_inputs = {**identity, INPUT_KEYS[0]: x, INPUT_KEYS[1]: xmask,
                    INPUT_KEYS[2]: known, INPUT_KEYS[3]: knownmask}
    model_labels = {**identity, LABEL_KEYS[0]: y, LABEL_KEYS[1]: evaluation}
    return model_inputs, model_labels, {**identity, "texts": texts}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()
