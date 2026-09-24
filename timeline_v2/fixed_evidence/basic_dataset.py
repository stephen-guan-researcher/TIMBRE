"""Bounded, content-bound FIT/TUNE dataset over the basic forecast export.

This path deliberately exposes only independent numeric observations and raw
audited text embeddings.  It does not synthesize scores, memories, or labels.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np
import torch

from .native_time import native_target_positions


_SPLITS = {"FIT", "TUNE"}
_MODES = {"numeric", "text"}
_REQUIRED_FILES = {"FIT.jsonl", "TUNE.jsonl", "SOURCE_VIEWS.jsonl", "MISSING_TEXT.jsonl"}


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field: {key}")
        result[key] = value
    return result


def _json(raw, label):
    try:
        value = json.loads(raw, object_pairs_hook=_unique)
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError, json.JSONDecodeError) as error:
        raise ValueError(f"{label}: invalid JSON") from error
    return value


def _digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def _hash(value, label):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError(f"{label}: SHA256 required")


def _stamp(value, label):
    if not isinstance(value, str):
        raise ValueError(f"{label}: timestamp required")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError(f"{label}: invalid timestamp") from error
    if parsed.tzinfo is None:
        raise ValueError(f"{label}: timezone-aware timestamp required")
    return parsed.astimezone(timezone.utc)


def _safe_child(root, relative, label):
    if not isinstance(relative, str) or not relative:
        raise ValueError(f"{label}: path required")
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"{label}: path outside cache")
    resolved = (root / path).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as error:
        raise ValueError(f"{label}: path outside cache") from error
    return resolved


def _rows(path, label):
    """Read JSONL by physical lines; str.splitlines would split U+0085 text."""
    with path.open("r", encoding="utf-8", newline="") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            yield _json(line, f"{label} line {number}")


def _ids(values, label):
    if not isinstance(values, list) or any(not isinstance(x, str) or not x for x in values):
        raise ValueError(f"{label}: source identifiers required")
    if len(values) != len(set(values)):
        raise ValueError(f"{label}: duplicate source identifier")
    return values


def _masked(values, masks, label):
    if not isinstance(values, list) or not isinstance(masks, list) or len(values) != len(masks):
        raise ValueError(f"{label}: values/mask shape mismatch")
    result = []
    for value, present in zip(values, masks):
        if type(present) is not bool:
            raise ValueError(f"{label}: boolean mask required")
        if present:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{label}: visible values must be finite")
            cast = np.float32(value)
            if not np.isfinite(cast):
                raise ValueError(f"{label}: value is not finite in float32")
            result.append(float(cast))
        else:
            if value is not None:
                raise ValueError(f"{label}: masked values must be null")
            result.append(float("nan"))
    return result


class BasicForecastDataset(torch.utils.data.Dataset):
    """Development-only dataset for one frozen basic forecast package."""

    def __init__(self, root, split="FIT", mode="numeric"):
        # These gates precede even Path(root), so sealed/unsupported requests do
        # not inspect a caller-controlled filesystem location.
        if split not in _SPLITS:
            raise PermissionError("basic dataset permits FIT/TUNE only")
        if mode not in _MODES:
            raise ValueError("mode must be numeric or text")
        self.root = Path(root).resolve()
        self.split = split
        self.mode = mode
        manifest_path = self.root / "BASIC_MANIFEST.json"
        manifest = _json(manifest_path.read_text(encoding="utf-8"), "manifest")
        if not isinstance(manifest, dict):
            raise ValueError("manifest object required")
        if manifest.get("schema") != "basic-forecast-data-v1":
            raise ValueError("manifest schema mismatch")
        if manifest.get("status") != "ready_for_development":
            raise ValueError("manifest status is not ready for development")
        if manifest.get("full_architecture_ready") is not False:
            raise ValueError("manifest full architecture ready must be false")
        cache_value = manifest.get("text_cache_root")
        if not isinstance(cache_value, str) or not Path(cache_value).is_absolute():
            raise ValueError("manifest text cache root must be absolute")
        self.text_cache_root = Path(cache_value).resolve()
        if not self.text_cache_root.is_dir():
            raise ValueError("manifest text cache root must exist")
        files = manifest.get("files")
        if not isinstance(files, dict) or not _REQUIRED_FILES <= set(files):
            raise ValueError("manifest files missing required package files")
        for name, expected in files.items():
            _hash(expected, f"manifest files {name}")
            path = _safe_child(self.root, name, "manifest file")
            if not path.is_file() or _digest(path) != expected:
                raise ValueError(f"{name}: file hash mismatch")
        self.manifest = manifest
        self.sources = self._load_sources(self.root / "SOURCE_VIEWS.jsonl")
        self.missing_rows = self._load_missing(self.root / "MISSING_TEXT.jsonl")
        self.rows = []
        seen = set()
        for row in _rows(self.root / f"{split}.jsonl", split):
            record_id = self._validate_row(row)
            if record_id in seen:
                raise ValueError(f"duplicate record_id: {record_id}")
            seen.add(record_id)
            self.rows.append(row)
        audited = {record_id for side_split, record_id in self.missing_rows if side_split == split}
        expected = {row["record"]["record_id"] for row in self.rows if row["missing_source_ids"]}
        if audited != expected:
            raise ValueError(f"{split}: dangling or absent missing-text sidecar")

    def _load_missing(self, path):
        result = {}
        for row in _rows(path, "MISSING_TEXT"):
            if not isinstance(row, dict) or set(row) != {"record_id", "split", "source_ids", "all_text_missing", "reason"}:
                raise ValueError("missing-text sidecar exact schema required")
            record_id, split = row["record_id"], row["split"]
            if not isinstance(record_id, str) or not record_id or split not in _SPLITS:
                raise ValueError("missing-text sidecar record_id/split invalid")
            _ids(row["source_ids"], "missing-text sidecar sources")
            if not row["source_ids"] or type(row["all_text_missing"]) is not bool:
                raise ValueError("missing-text sidecar requires sources and boolean all_text_missing")
            if not isinstance(row["reason"], str) or not row["reason"].strip():
                raise ValueError("missing-text sidecar reason required")
            key = (split, record_id)
            if key in result:
                raise ValueError(f"duplicate missing-text sidecar: {record_id}")
            result[key] = row
        return result

    def _load_sources(self, path):
        sources = {}
        text_config = self.manifest.get("text")
        for source in _rows(path, "SOURCE_VIEWS"):
            required = {"source_id", "text", "text_sha256", "issued_at", "available_at", "encoding", "token_mask"}
            if not isinstance(source, dict) or not required <= set(source):
                raise ValueError("source exact metadata fields required")
            source_id = source["source_id"]
            if not isinstance(source_id, str) or not source_id:
                raise ValueError("source_id required")
            if source_id in sources:
                raise ValueError(f"duplicate source_id: {source_id}")
            text = source["text"]
            if not isinstance(text, str) or hashlib.sha256(text.encode()).hexdigest() != source["text_sha256"]:
                raise ValueError(f"{source_id}: text hash mismatch")
            _stamp(source["issued_at"], "source issued_at")
            if _stamp(source["issued_at"], "source issued_at") > _stamp(source["available_at"], "source available_at"):
                raise ValueError(f"{source_id}: source available before issued")
            enc = source["encoding"]
            keys = {"path", "sha256", "shape", "dtype", "encoder_revision", "tokenizer_revision", "representation"}
            if not isinstance(enc, dict) or set(enc) != keys:
                raise ValueError(f"{source_id}: encoding exact schema required")
            _safe_child(self.text_cache_root, enc["path"], "encoding path")
            _hash(enc["sha256"], "encoding hash")
            if (not isinstance(enc["shape"], list) or len(enc["shape"]) != 2
                    or any(type(x) is not int or x <= 0 for x in enc["shape"])):
                raise ValueError(f"{source_id}: encoding shape invalid")
            if enc["dtype"] not in {"float16", "float32", "float64"}:
                raise ValueError(f"{source_id}: encoding dtype invalid")
            mask = source["token_mask"]
            if not isinstance(mask, list) or len(mask) != enc["shape"][0] or any(type(x) is not bool for x in mask):
                raise ValueError(f"{source_id}: token_mask invalid")
            if text_config:
                for key in ("encoder_revision", "tokenizer_revision", "representation"):
                    if enc[key] != text_config.get(key):
                        raise ValueError(f"{source_id}: {key} mismatch")
                if enc["shape"][1] != text_config.get("dimension"):
                    raise ValueError(f"{source_id}: encoding dimension mismatch")
            sources[source_id] = source
        return sources

    def _validate_row(self, row):
        expected = {"record", "target", "native_target_indices", "usable_source_ids", "missing_source_ids"}
        if not isinstance(row, dict) or set(row) != expected:
            raise ValueError("sample exact schema required")
        record, target = row["record"], row["target"]
        if not isinstance(record, dict) or not isinstance(target, dict):
            raise ValueError("record and target objects required")
        record_id = record.get("record_id")
        if not isinstance(record_id, str) or not record_id or target.get("record_id") != record_id:
            raise ValueError("target record_id mismatch")
        if record.get("split") != self.split:
            raise ValueError(f"{record_id}: split mismatch")
        if record.get("target_times") != target.get("target_times"):
            raise ValueError(f"{record_id}: target_times mismatch")
        context = record.get("context")
        context_mask = record.get("context_mask")
        history_times = record.get("history_times")
        if not isinstance(context, list) or not context or not isinstance(context_mask, list) or len(context) != len(context_mask):
            raise ValueError(f"{record_id}: context shape mismatch")
        if not isinstance(history_times, list) or len(history_times) < 2:
            raise ValueError(f"{record_id}: history grid invalid")
        variable_ids = record.get("variable_ids")
        if (not isinstance(variable_ids, list) or not variable_ids or len(set(variable_ids)) != len(variable_ids)
                or any(not isinstance(x, str) or not x for x in variable_ids) or len(context) != len(variable_ids)):
            raise ValueError(f"{record_id}: context variable axis mismatch")
        for values, masks in zip(context, context_mask):
            if len(values) != len(history_times):
                raise ValueError(f"{record_id}: context history shape mismatch")
            _masked(values, masks, "context")
        values, masks = target.get("values"), target.get("mask")
        if not isinstance(values, list) or not values or not isinstance(masks, list) or len(values) != len(masks):
            raise ValueError(f"{record_id}: target shape mismatch")
        if len(values) != len(variable_ids):
            raise ValueError(f"{record_id}: target variable axis mismatch")
        times = target.get("target_times")
        if not isinstance(times, list) or not times:
            raise ValueError(f"{record_id}: target_times required")
        for row_values, row_masks in zip(values, masks):
            if len(row_values) != len(times):
                raise ValueError(f"{record_id}: target values shape mismatch")
            _masked(row_values, row_masks, "target")
        history_seconds = torch.tensor([_stamp(x, "history time").timestamp() for x in history_times], dtype=torch.float64)[None]
        target_seconds = torch.tensor([_stamp(x, "target time").timestamp() for x in times], dtype=torch.float64)[None]
        evidence = SimpleNamespace(
            history_times=history_seconds,
            history_mask=torch.ones_like(history_seconds, dtype=torch.bool),
            target_times=target_seconds,
            target_mask=torch.ones_like(target_seconds, dtype=torch.bool),
        )
        try:
            expected_indices = native_target_positions(evidence)[0].tolist()
        except ValueError as error:
            raise ValueError(f"{record_id}: invalid native target grid") from error
        indices = row["native_target_indices"]
        if (not isinstance(indices, list) or any(type(x) is not int or x < 0 for x in indices)
                or indices != expected_indices):
            raise ValueError(f"{record_id}: native target indices mismatch")
        usable = _ids(row["usable_source_ids"], "usable sources")
        missing = _ids(row["missing_source_ids"], "missing sources")
        if set(usable) & set(missing):
            raise ValueError(f"{record_id}: source classification overlaps")
        request = record.get("request")
        request_texts = request.get("texts") if isinstance(request, dict) else None
        if not isinstance(request_texts, list):
            raise ValueError(f"{record_id}: original request texts required")
        bindings = {}
        for binding in request_texts:
            if not isinstance(binding, dict) or not {"source_id", "text", "issued_at", "available_at"} <= set(binding):
                raise ValueError(f"{record_id}: source binding invalid")
            sid = binding["source_id"]
            if sid in bindings:
                raise ValueError(f"{record_id}: duplicate source binding")
            bindings[sid] = binding
        if set(usable) | set(missing) != set(bindings):
            raise ValueError(f"{record_id}: source sets do not partition original texts")
        sidecar = self.missing_rows.get((self.split, record_id))
        if missing:
            if (sidecar is None or sidecar["source_ids"] != missing
                    or sidecar["all_text_missing"] != (not usable)):
                raise ValueError(f"{record_id}: missing sources disagree with audited sidecar")
        elif sidecar is not None:
            raise ValueError(f"{record_id}: sidecar present without missing sources")
        origin = _stamp(request.get("origin"), "origin")
        for sid in usable + missing:
            source = self.sources.get(sid)
            if source is None:
                raise ValueError(f"{record_id}: classified source absent: {sid}")
            binding = bindings[sid]
            for source_key, binding_key in (("text", "text"), ("issued_at", "issued_at"), ("available_at", "available_at")):
                if source[source_key] != binding[binding_key]:
                    raise ValueError(f"{record_id}: source {source_key} binding mismatch")
            if _stamp(source["available_at"], "source available_at") > origin:
                raise ValueError(f"{record_id}: future source available after origin")
        return record_id

    def __len__(self):
        return len(self.rows)

    def _embedding(self, source):
        enc = source["encoding"]
        path = _safe_child(self.text_cache_root, enc["path"], "encoding path")
        if not path.is_file() or _digest(path) != enc["sha256"]:
            raise ValueError(f"{source['source_id']}: encoding hash mismatch")
        try:
            array = np.load(path, allow_pickle=False)
        except Exception as error:
            raise ValueError(f"{source['source_id']}: invalid encoding") from error
        if list(array.shape) != enc["shape"] or str(array.dtype) != enc["dtype"]:
            raise ValueError(f"{source['source_id']}: encoding shape or dtype mismatch")
        mask = np.asarray(source["token_mask"], dtype=bool)
        if not np.isfinite(array[mask]).all():
            raise ValueError(f"{source['source_id']}: visible token encoding is nonfinite")
        return torch.from_numpy(np.array(array, copy=True)).to(torch.float32)

    def __getitem__(self, index):
        row = self.rows[index]
        record, target = row["record"], row["target"]
        context = torch.tensor([_masked(v, m, "context") for v, m in zip(record["context"], record["context_mask"])], dtype=torch.float32)
        context_mask = torch.tensor(record["context_mask"], dtype=torch.bool)
        values = torch.tensor([_masked(v, m, "target") for v, m in zip(target["values"], target["mask"])], dtype=torch.float32)
        target_mask = torch.tensor(target["mask"], dtype=torch.bool)
        texts = [self.sources[sid] for sid in row["usable_source_ids"]]
        embeddings = [self._embedding(source) for source in texts] if self.mode == "text" else []
        token_masks = [torch.tensor(source["token_mask"], dtype=torch.bool) for source in texts] if self.mode == "text" else []
        return {
            "record_id": record["record_id"],
            "family": record.get("family"),
            "split": record["split"],
            "context": context,
            "context_mask": context_mask,
            "target": values,
            "target_mask": target_mask,
            "native_target_indices": torch.tensor(row["native_target_indices"], dtype=torch.long),
            "texts": texts,
            "text_embeddings": embeddings,
            "text_token_masks": token_masks,
            "missing_source_ids": list(row["missing_source_ids"]),
        }
