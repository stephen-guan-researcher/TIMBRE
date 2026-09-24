#!/usr/bin/env python3
"""As-of LLM feature scoring with immutable prompt/input/model cache identity.

This scorer never loads forecast labels. Prompt selection is performed separately
by downstream forecasting on the TRAIN-internal selection split. It supports an
explicit remote provider or an explicit local MLX baseline, never auto-fallback.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CANDIDATES = ROOT / "research/2026-09-16-fixed-architecture/PROMPT_CANDIDATES.json"
SCHEMA = "forecast-impact-score-v1"
HORIZONS = (5, 15, 30)
FEATURE_NAMES = ["relevance", "impact5", "impact15", "impact30", "confidence5", "confidence15", "confidence30"]


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def stamp(value: Any) -> datetime:
    if not isinstance(value, str):
        raise ValueError("timestamp must be an explicit ISO string")
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if result.tzinfo is None:
        raise ValueError("timezone-aware timestamps required")
    return result.astimezone(timezone.utc)


def number(value: Any, lo: float | None = None, hi: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("finite JSON number required")
    result = float(value)
    if not math.isfinite(result) or (lo is not None and result < lo) or (hi is not None and result > hi):
        raise ValueError("number outside permitted range")
    return result


def validate_request(row: dict[str, Any]) -> dict[str, Any]:
    allowed = {"record_id", "domain", "target", "origin", "history", "texts", "forecast_offsets_hours", "split", "source_kind"}
    if not isinstance(row, dict) or set(row) != allowed:
        raise ValueError("request fields must exactly match the as-of schema; no future/label fields permitted")
    for key in ("record_id", "domain", "target"):
        if not isinstance(row[key], str) or not row[key].strip():
            raise ValueError("nonempty request identifier/domain/target required")
    if row["split"] not in {"train_fit", "train_select", "development", "test"}:
        raise ValueError("explicit train_fit/train_select/development/test split required")
    if row["source_kind"] not in {"empirical_asof", "synthetic_scenario"}:
        raise ValueError("explicit source kind required")
    origin = stamp(row["origin"])
    if not isinstance(row["history"], list) or not isinstance(row["texts"], list):
        raise ValueError("history and texts must be lists")
    previous = None
    for item in row["history"]:
        if not isinstance(item, dict) or set(item) != {"time", "available_at", "value"}:
            raise ValueError("history records require time/available_at/value only")
        observed, available = stamp(item["time"]), stamp(item["available_at"])
        if observed > origin or available > origin or available < observed:
            raise ValueError("history is not available at forecast origin")
        if previous is not None and observed <= previous:
            raise ValueError("history times must be unique and sorted")
        number(item["value"])
        previous = observed
    seen = set()
    for item in row["texts"]:
        if not isinstance(item, dict) or set(item) != {"source_id", "issued_at", "available_at", "text"}:
            raise ValueError("text records require source_id/issued_at/available_at/text only")
        issued, available = stamp(item["issued_at"]), stamp(item["available_at"])
        if issued > available or available > origin:
            raise ValueError("text is not available at forecast origin")
        if not isinstance(item["source_id"], str) or not item["source_id"] or item["source_id"] in seen:
            raise ValueError("unique nonempty source IDs required")
        if not isinstance(item["text"], str) or not item["text"].strip():
            raise ValueError("nonempty source text required")
        seen.add(item["source_id"])
    offsets = row["forecast_offsets_hours"]
    if not isinstance(offsets, list) or not offsets:
        raise ValueError("actual positive forecast offsets required")
    leads = [number(x, lo=1e-9) for x in offsets]
    if leads != sorted(set(leads)):
        raise ValueError("forecast offsets must be unique and sorted")
    canonical(row)  # Reject non-finite values anywhere before serialization.
    return row


def build_messages(row: dict[str, Any], candidate: dict[str, Any], bundle: dict[str, Any]) -> list[dict[str, str]]:
    validate_request(row)
    payload = {key: row[key] for key in ("domain", "target", "origin", "history", "texts", "forecast_offsets_hours", "source_kind")}
    return [
        {"role": "system", "content": bundle["common_system"] + "\n\n" + candidate["instruction"]},
        {"role": "user", "content": "Score only this as-of input JSON:\n" + canonical(payload)},
    ]


def parse_response(raw: str, row: dict[str, Any]) -> dict[str, Any]:
    obj = json.loads(raw.strip())  # Malformed output is a failure, never silently neutral.
    if not isinstance(obj, dict) or set(obj) != {"schema", "relevance", "impacts", "forecast_impacts", "evidence_source_ids"}:
        raise ValueError("response schema fields differ")
    if obj["schema"] != SCHEMA:
        raise ValueError("response schema version differs")
    number(obj["relevance"], 0, 1)
    if not isinstance(obj["impacts"], dict) or set(obj["impacts"]) != {f"impact_{h}_days" for h in HORIZONS}:
        raise ValueError("exact calendar-day horizons required")
    def check_impact(node: Any, extras: set[str] | None = None) -> None:
        if not isinstance(node, dict) or set(node) != {"score", "confidence", "supported"} | (extras or set()):
            raise ValueError("impact node schema differs")
        number(node["score"], -1, 1)
        number(node["confidence"], 0, 1)
        if type(node["supported"]) is not bool:
            raise ValueError("supported must be a boolean")
        if not node["supported"] and (node["score"] != 0 or node["confidence"] != 0):
            raise ValueError("unsupported horizon must have zero score and confidence")
    for node in obj["impacts"].values():
        check_impact(node)
    actual = obj["forecast_impacts"]
    if not isinstance(actual, list) or len(actual) != len(row["forecast_offsets_hours"]):
        raise ValueError("actual forecast horizon coverage differs")
    for item, lead in zip(actual, row["forecast_offsets_hours"]):
        check_impact(item, {"offset_hours"})
        if number(item["offset_hours"]) != float(lead):
            raise ValueError("actual forecast offsets differ")
    refs = obj["evidence_source_ids"]
    allowed = {x["source_id"] for x in row["texts"]}
    if not isinstance(refs, list) or any(not isinstance(x, str) for x in refs) or len(refs) != len(set(refs)) or not set(refs) <= allowed:
        raise ValueError("evidence IDs must refer to supplied sources")
    if not refs and (obj["relevance"] != 0 or any(n["supported"] for n in list(obj["impacts"].values()) + actual)):
        raise ValueError("supported evidence must cite supplied source IDs")
    return obj


def pack_features(obj: dict[str, Any]) -> dict[str, Any]:
    nodes = [obj["impacts"][f"impact_{h}_days"] for h in HORIZONS]
    return {"names": FEATURE_NAMES,
            "values": [obj["relevance"], *[n["score"] for n in nodes], *[n["confidence"] for n in nodes]],
            "mask": [True, *[n["supported"] for n in nodes], *[n["supported"] for n in nodes]],
            "units": "dimensionless signed evidence strength; not percent target change"}


def local_model_identity(model: Path) -> dict[str, Any]:
    if not model.is_dir():
        raise ValueError("local MLX model directory missing")
    files = sorted(p for p in model.rglob("*") if p.is_file() and (p.suffix in {".json", ".safetensors", ".model", ".txt"}))
    if not any(p.suffix == ".safetensors" for p in files):
        raise ValueError("local MLX weights missing")
    return {"path": str(model.resolve()), "files": {str(p.relative_to(model)): file_digest(p) for p in files}}


def select_candidates(bundle: dict[str, Any], names: str) -> list[dict[str, Any]]:
    candidates = bundle["candidates"]
    if len({c["id"] for c in candidates}) != len(candidates):
        raise ValueError("duplicate prompt IDs")
    wanted = names.split(",") if names else [c["id"] for c in candidates]
    lookup = {c["id"]: c for c in candidates}
    if len(set(wanted)) != len(wanted) or not set(wanted) <= set(lookup):
        raise ValueError("unknown or duplicate selected prompt IDs")
    return [lookup[name] for name in wanted]


def run(args: argparse.Namespace) -> None:
    bundle = json.loads(args.candidates.read_text())
    candidates = select_candidates(bundle, args.prompts)
    rows = []
    with args.input.open() as f:
        for line in f:
            if line.strip():
                rows.append(validate_request(json.loads(line)))
    if args.limit:
        rows = rows[:args.limit]
    if not rows or len({r["record_id"] for r in rows}) != len(rows):
        raise ValueError("nonempty unique request IDs required")
    if any(r["split"] == "test" for r in rows) and not args.frozen_prompt:
        raise ValueError("test scoring requires explicit --frozen-prompt with exactly one selected prompt")
    if args.frozen_prompt and len(candidates) != 1:
        raise ValueError("frozen prompt application requires exactly one prompt")
    if args.max_tokens <= 0 or args.limit < 0 or args.retries < 0:
        raise ValueError("invalid generation/run limits")
    model = args.model
    if not model:
        model = "qwen3.6-plus" if args.provider == "api" else str(ROOT / "data/chronomem_sota/doublecast_bundle_20260907/mlx-community__Qwen3-14B-4bit")
    endpoint = urlsplit(args.base_url)
    if endpoint.username or endpoint.password or endpoint.query or endpoint.fragment or endpoint.scheme not in {"http", "https"}:
        raise ValueError("API base URL must be a plain HTTP(S) endpoint with no embedded credentials")
    settings = {"provider": args.provider, "model": model, "model_revision": args.model_revision,
                "temperature": 0.0, "max_tokens": args.max_tokens, "thinking": False, "seed": 20260916,
                "base_url": args.base_url if args.provider == "api" else None}
    prepared = [{"record_id": row["record_id"], "split": row["split"], "prompt_id": candidate["id"],
                 "input_sha256": digest(row), "prompt_sha256": digest({"common": bundle["common_system"], "candidate": candidate}),
                 "messages": build_messages(row, candidate, bundle)} for row in rows for candidate in candidates]
    args.output.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        report = {"status": "dry_run_no_model_or_network", "schema": SCHEMA, "rows": len(rows), "requests": len(prepared),
                  "settings": settings, "input_file_sha256": file_digest(args.input), "candidates_sha256": file_digest(args.candidates),
                  "credential_available": bool(os.environ.get(args.api_key_env)) if args.provider == "api" else None,
                  "requests_preview": prepared[:min(2, len(prepared))], "feature_names": FEATURE_NAMES}
        write_json(args.output / "DRY_RUN.json", report)
        print(canonical({k: v for k, v in report.items() if k != "requests_preview"}))
        return
    # Provider initialization is deliberately delayed until all request schemas pass.
    if args.provider == "api":
        key = os.environ.get(args.api_key_env)
        if not key:
            raise ValueError("selected API credential environment variable is unset; no provider substitution performed")
        if not args.model_revision:
            raise ValueError("API model revision/provenance label required for distinct cache identity")
        from openai import OpenAI
        client = OpenAI(api_key=key, base_url=args.base_url, timeout=90.0, max_retries=0)
        model_identity = {"provider": "api", "model": model, "revision_label": args.model_revision,
                          "remote_revision_pinning": "provider alias may drift; record system_fingerprint per response"}
        def generate(messages: list[dict[str, str]]) -> tuple[str, dict[str, Any]]:
            response = client.chat.completions.create(model=model, messages=messages, temperature=0.0,
                        max_tokens=args.max_tokens, extra_body={"enable_thinking": False})
            return response.choices[0].message.content or "", {"id": response.id, "model": response.model,
                     "system_fingerprint": getattr(response, "system_fingerprint", None),
                     "usage": response.usage.model_dump() if response.usage else None}
    else:
        model_identity = local_model_identity(Path(model))
        import mlx.core as mx
        from mlx_lm import load, generate as mlx_generate
        from mlx_lm.sample_utils import make_sampler
        mx.set_memory_limit(args.memory_gib * 1024**3)
        mx.set_cache_limit(128 * 1024**2)
        network, tokenizer = load(model)
        network.eval()
        def generate(messages: list[dict[str, str]]) -> tuple[str, dict[str, Any]]:
            mx.random.seed(20260916)
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            raw = mlx_generate(network, tokenizer, prompt=prompt, max_tokens=args.max_tokens,
                               sampler=make_sampler(temp=0.0), verbose=False)
            mx.clear_cache()
            return raw, {"model": model, "local_baseline": True}
    model_sha = digest(model_identity)
    write_json(args.output / ("MODEL_" + model_sha + ".json"), model_identity)
    cache = args.output / "cache"
    cache.mkdir(exist_ok=True)
    records = []
    start = time.monotonic()
    for row in rows:
        for candidate in candidates:
            messages = build_messages(row, candidate, bundle)
            identity = {"schema": SCHEMA, "input_sha256": digest(row), "messages_sha256": digest(messages),
                        "prompt_sha256": digest({"common": bundle["common_system"], "candidate": candidate}),
                        "model_sha256": model_sha, "settings": settings}
            cache_key = digest(identity)
            path = cache / (cache_key + ".json")
            receipt = None
            if path.exists():
                existing = json.loads(path.read_text())
                if existing.get("identity") != identity:
                    raise ValueError("cache identity mismatch")
                obj = parse_response(existing["raw_response"], row)
                if existing.get("score") != obj or existing.get("features") != pack_features(obj):
                    raise ValueError("cache response/feature integrity mismatch")
                receipt = existing
            else:
                for attempt in range(args.retries + 1):
                    try:
                        raw, provider_meta = generate(messages)
                        obj = parse_response(raw, row)
                        receipt = {"identity": identity, "record_id": row["record_id"], "prompt_id": candidate["id"],
                                   "score": obj, "features": pack_features(obj), "raw_response": raw,
                                   "provider_response": provider_meta, "attempt": attempt + 1}
                        write_json(path, receipt)
                        break
                    except Exception as error:
                        # Provider exceptions may contain request headers; record type only.
                        write_json(args.output / "failures" / (cache_key + f"_{attempt}.json"),
                                   {"record_id": row["record_id"], "prompt_id": candidate["id"],
                                    "identity": identity, "attempt": attempt + 1, "error_type": type(error).__name__})
                        if attempt < args.retries:
                            time.sleep(min(2 ** attempt, 8))
                if receipt is None:
                    print(canonical({"record_id": row["record_id"], "prompt_id": candidate["id"], "status": "failed"}), flush=True)
            record = {"record_id": row["record_id"], "split": row["split"], "prompt_id": candidate["id"],
                      "cache_key": cache_key, "status": "scored" if receipt else "failed",
                      "features": receipt["features"] if receipt else None,
                      "forecast_impacts": receipt["score"]["forecast_impacts"] if receipt else None}
            records.append(record)
            write_json(args.output / "SCORES.json", records)
            print(canonical({k: v for k, v in record.items() if k not in {"features", "forecast_impacts"}}), flush=True)
    successes = sum(r["status"] == "scored" for r in records)
    write_json(args.output / "RESULT.json", {"status": "complete" if successes == len(records) else "partial_failure",
               "rows": len(rows), "requests": len(records), "scored": successes, "failed": len(records) - successes,
               "seconds": time.monotonic() - start, "provider": args.provider, "model_sha256": model_sha,
               "input_file_sha256": file_digest(args.input), "candidates_sha256": file_digest(args.candidates),
               "selection_performed": False, "query_future_loaded": False})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Strict source-only as-of request JSONL")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--prompts", default="", help="Comma-separated IDs; default all five")
    parser.add_argument("--provider", choices=["api", "mlx"], required=True)
    parser.add_argument("--model", default="")
    parser.add_argument("--model-revision", default="")
    parser.add_argument("--base-url", default="https://dashscope.aliyuncs.com/compatible-mode/v1")
    parser.add_argument("--api-key-env", default="QWEN_API_KEY", help="Name only; key never written to artifacts")
    parser.add_argument("--limit", type=int, default=64, help="Maximum rows, 0 for all explicit input rows")
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--retries", type=int, default=1)
    parser.add_argument("--memory-gib", type=int, default=10)
    parser.add_argument("--frozen-prompt", action="store_true", help="Apply exactly one previously selected prompt")
    parser.add_argument("--dry-run", action="store_true", help="Validate and save prompt preview; no network/model load")
    args = parser.parse_args()
    try:
        run(args)
    except Exception as error:
        # Avoid printing remote exception bodies that can contain credentials.
        print(f"forecast_prompt_search failed: {type(error).__name__}", file=sys.stderr)
        if isinstance(error, ValueError):
            print(str(error), file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
