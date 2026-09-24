"""Rebuild CAF generic panels from fixed splits and selected numeric adapters.

All three families remain in the panel. A family that fails the prespecified
internal gate keeps its original backbone and is explicitly marked unchanged.
Only TRAIN/bank outcomes are loaded; original DEV inputs stay target-free.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(key, "4")
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts/chronomem_sota"
DATA = ART / "conditional_forecast_20260916/data_v3"
BANKS = ART / "conditional_forecast_20260916/bank_inputs"
RUNS = ART / "caf_backbone_trainonly_20260916"
OUT = ART / "conditional_forecast_20260916/data_caf_adapted"
FAMILIES = ("m4_monthly", "m4_weekly", "mexico_city_bikes")


def read_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    with Path(path).open("x") as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-6)


def text_key(data):
    values = np.where(data["text_mask"][..., None], data["text"], 0.)
    return unit(values.sum(1) / np.maximum(data["text_mask"].sum(1, keepdims=True), 1))


def ordered_quantiles(q):
    q = q.copy()
    median = q[:, 10:11].copy()
    q[:, :10] = np.minimum(np.sort(q[:, :10], axis=1), median)
    q[:, 11:] = np.maximum(np.sort(q[:, 11:], axis=1), median)
    if not np.array_equal(q[:, 10:11], median) or np.any(np.diff(q, axis=1) < 0):
        raise ValueError("Quantile repair changed the model median or left crossings")
    return q


def same(actual, expected):
    return np.array_equal(actual, expected, equal_nan=actual.dtype.kind in "fc")


def prepare_family(family, staging):
    dest = staging / family
    dest.mkdir()
    result_path = RUNS / family / "RESULT.json"
    result = json.loads(result_path.read_text())
    if result["status"] != "completed":
        raise ValueError("Numeric training recipe is incomplete")
    changed = bool(result["adapted_cache_export_eligible"])
    cache_dir = RUNS / family / "winner_cache"
    if changed and json.loads((cache_dir / "RESULT.json").read_text())["status"] != "completed":
        raise ValueError("Selected adapted cache is incomplete")
    original_bank = read_npz(BANKS / family / "BANK_INPUTS.npz")
    outcomes = read_npz(BANKS / family / "BANK_OUTCOMES.npz")
    if not same(original_bank["ids"], outcomes["ids"]):
        raise ValueError("Original bank inputs/outcomes identity mismatch")
    if changed:
        bank = read_npz(cache_dir / "bank.npz")
        for key in ("ids", "text", "text_mask", "x", "lead_days", "mase_scale"):
            if not same(bank[key], original_bank[key]):
                raise ValueError(f"Adapted bank changes fixed input {key}")
        if not same(bank["native_median"], original_bank["base_q"][:, 10]):
            raise ValueError("Bank original reference changed")
        if not same(bank["y"], outcomes["y"]):
            raise ValueError("Bank outcomes changed")
    else:
        bank = {k: original_bank[k] for k in ("ids", "x", "hidden", "base_q", "scale", "text", "text_mask", "lead_days", "mase_scale", "levels")}
        bank.update(y=outcomes["y"], target_mask=outcomes["target_mask"],
                    native_median=original_bank["base_q"][:, 10].copy())
    residuals = np.clip((bank["y"] - bank["base_q"][:, 10]) / np.maximum(bank["scale"], 1e-5)[:, None], -10, 10).astype(np.float32)
    bank["normalized_residual"] = residuals
    np.savez_compressed(dest / "BANK.npz", **bank)
    reports = {}
    bank_ids = set(bank["ids"].tolist())
    id_sets = []
    for name in ("fit", "search", "diagnostic_inputs"):
        original_path = DATA / family / f"{name}.npz"
        data = read_npz(original_path)
        if name == "diagnostic_inputs" and any(k in data for k in ("y", "target_mask")):
            raise ValueError("Original DEV input has labels")
        query_ids = set(data["ids"].tolist())
        if query_ids & bank_ids:
            raise ValueError("Query/bank identity overlap")
        id_sets.append(query_ids)
        original_median = data.get("native_median", data["base_q"][:, 10]).copy()
        original_neighbor_ids = data["neighbor_ids"].copy()
        if changed:
            cache_name = "dev_inputs" if name == "diagnostic_inputs" else name
            cache = read_npz(cache_dir / f"{cache_name}.npz")
            for key in ("ids", "text", "text_mask", "lead_days", "mase_scale"):
                if not same(data[key], cache[key]):
                    raise ValueError(f"Adapted query changes fixed {name}/{key}")
            for key in ("y", "target_mask"):
                if key in data and not same(data[key], cache[key]):
                    raise ValueError("Adapted query changed TRAIN outcome")
            if not same(cache["native_median"], original_median):
                raise ValueError("Adapted query original reference changed")
            data.update(hidden=cache["hidden"], base_q=ordered_quantiles(cache["base_q"]),
                        scale=np.maximum(cache["scale"], 1e-5), native_scale=cache["scale"], loc=cache["loc"])
        data["native_median"] = original_median
        textsim = text_key(data) @ text_key(bank).T
        numsim = unit(data["hidden"].mean(1)) @ unit(bank["hidden"].mean(1)).T
        neighbors = np.argsort(-.5 * (textsim + numsim), axis=1, kind="stable")[:, :16]
        rr = np.arange(len(data["ids"]))[:, None]
        data["case_residuals"] = residuals[neighbors]
        data["case_match"] = np.stack((textsim[rr, neighbors], numsim[rr, neighbors],
                                       np.zeros_like(neighbors), np.zeros_like(neighbors)), axis=-1).astype(np.float32)
        data["case_mask"] = np.ones(neighbors.shape, bool)
        data["neighbor_ids"] = bank["ids"][neighbors]
        np.savez_compressed(dest / f"{name}.npz", **data)
        text_source = cache_dir / ("dev_inputs_texts.json" if name == "diagnostic_inputs" else f"{name}_texts.json") if changed else DATA / family / f"{name}_texts.json"
        if text_source.exists():
            shutil.copyfile(text_source, dest / f"{name}_texts.json")
        else:
            meta = json.loads((ART / "feedback_fixed_text_panel_20260914" / family / "metadata.json").read_text())
            records = meta["splits"]["dev_inputs" if name == "diagnostic_inputs" else "train"]["records"]
            lookup = {str(r["entity_id"]): r for r in records}
            write_json(dest / f"{name}_texts.json", [lookup[str(e)] for e in data["ids"]])
        reports[name] = {"rows": len(data["ids"]), "target_free": "y" not in data,
                         "original_reference_preserved_exact": True,
                         "non_numeric_fields_preserved": True,
                         "neighbor_positions_changed": int(np.sum(original_neighbor_ids != data["neighbor_ids"])),
                         "source_sha256": sha(original_path), "output_sha256": sha(dest / f"{name}.npz")}
    if any(a & b for i, a in enumerate(id_sets) for b in id_sets[i+1:]):
        raise ValueError("Query split identities overlap")
    manifest = {"status": "completed", "family": family, "backbone_changed": changed,
                "original_reference_preserved": True,
                "native_median_definition": "fixed original frozen Chronos-2 median, identical to original data_v3",
                "base_q_definition": "selected TRAIN-only CAF numeric LoRA, median-preserving quantile repair" if changed else "original frozen Chronos-2; recipe failed export gate",
                "fit": reports["fit"]["rows"], "search": reports["search"]["rows"],
                "diagnostic": reports["diagnostic_inputs"]["rows"], "bank": len(bank["ids"]),
                "horizon": bank["base_q"].shape[-1], "text_dim": bank["text"].shape[-1],
                "fit_search_bank_dev_identity_overlap": 0, "bank_used_for_backbone_fitting": False,
                "internal_only_numeric_result": {k: result[k] for k in ("fixed_original", "selected", "relative_internal_mase_improvement", "best_step", "actual_updates")},
                "memory_residual": "clip((TRAIN bank y minus selected backbone median)/max(native scale,1e-5),-10,10)",
                "retrieval": "top16 stable descending mean of existing text cosine and selected backbone mean-hidden cosine",
                "memory_semantics": "original independent offline calibration entities; not a certified publication-time archive",
                "case_match_columns": ["text_cosine", "numeric_cosine", "missing_score_similarity_zero", "offline_recency_zero"],
                "score_fields": "copied from existing data_v3; no teacher calls",
                "DEV_labels_read": False, "sealed_targets_read": False,
                "new_model_calls": 0, "new_LLM_calls": 0, "reports": reports,
                "source_hashes": {str(p): sha(p) for p in (Path(__file__), result_path,
                    BANKS / family / "BANK_INPUTS.npz", BANKS / family / "BANK_OUTCOMES.npz")},
                "output": str(OUT / family), "bank_sha256": sha(dest / "BANK.npz")}
    write_json(dest / "MANIFEST.json", manifest)
    print(json.dumps({"family": family, "status": "completed", "backbone_changed": changed,
                      "fit": manifest["fit"], "search": manifest["search"], "bank": manifest["bank"], "dev": manifest["diagnostic"]}), flush=True)
    return manifest


def main():
    if OUT.exists():
        raise FileExistsError("Refusing to overwrite existing adapted CAF panel")
    if json.loads((RUNS / "RESULT.json").read_text())["status"] != "completed":
        raise ValueError("All three single-recipe results must be completed")
    staging = OUT.with_name(f"{OUT.name}.preparing-{os.getpid()}")
    staging.mkdir(parents=True, exist_ok=False)
    reports = {f: prepare_family(f, staging) for f in FAMILIES}
    write_json(staging / "MANIFEST.json", {"status": "completed", "families": reports,
                "all_three_fixed_families_retained": True, "DEV_labels_read": False, "sealed_targets_read": False})
    staging.rename(OUT)
    print(json.dumps({"status": "completed", "output": str(OUT)}), flush=True)


if __name__ == "__main__":
    main()
