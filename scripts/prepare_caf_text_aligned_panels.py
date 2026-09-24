"""Publish original/adapted CAF panels with consistent expanded TRAIN prompts.

Only the128 new weekly and128 new hourly query text rows and their retrieval
fields change. Old query rows, bank files and target-free DEV files are preserved.
"""
from __future__ import annotations

import copy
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
BASE = ART / "conditional_forecast_20260916"
ALIGNED = ART / "caf_short_prompt_alignment_20260916"
VIEWS = {"original": (BASE / "data_v3", BASE / "data_text_aligned"),
         "adapted": (BASE / "data_caf_adapted", BASE / "data_caf_adapted_text_aligned")}
FAMILIES = ("m4_monthly", "m4_weekly", "mexico_city_bikes")
CHANGED_KEYS = {"text", "text_mask", "case_residuals", "case_match", "case_mask", "neighbor_ids"}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()


def read_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def equal(a, b):
    return np.array_equal(a, b, equal_nan=a.dtype.kind in "fc")


def write(path, value):
    with Path(path).open("x") as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-6)


def text_key(data):
    values = np.where(data["text_mask"][..., None], data["text"], 0.)
    return unit(values.sum(1) / np.maximum(data["text_mask"].sum(1, keepdims=True), 1))


def copy_unchanged(source, dest, name):
    path = source / name
    if path.exists():
        shutil.copyfile(path, dest / name)
        if sha(path) != sha(dest / name):
            raise ValueError(f"Unchanged file copy differs: {path}")
        return sha(path)
    return None


def prepare_family(view, source_root, output, staging, family):
    source, dest = source_root / family, staging / family
    dest.mkdir()
    source_manifest = json.loads((source / "MANIFEST.json").read_text())
    unchanged_files = {}
    if family == "m4_monthly":
        for name in ("fit.npz", "search.npz", "diagnostic_inputs.npz", "BANK.npz",
                     "fit_texts.json", "search_texts.json", "diagnostic_inputs_texts.json"):
            digest = copy_unchanged(source, dest, name)
            if digest:
                unchanged_files[name] = digest
        report = {"family": family, "changed_query_text_rows": 0,
                  "all_model_inputs_preserved_byte_for_byte": True, "unchanged_files_sha256": unchanged_files}
    else:
        features = read_npz(ALIGNED / family / "ALIGNED_TRAIN_TEXT.npz")
        mapping = json.loads((ALIGNED / family / "MAPPING.json").read_text())
        feature_lookup = {str(e): i for i, e in enumerate(features["ids"])}
        metadata_lookup = {r["entity_id"]: r for r in mapping}
        if len(feature_lookup) != 128 or not np.array_equal(features["source_rows"], np.arange(48, 176)):
            raise ValueError("Aligned features are not exactly the new128 source rows")
        bank = read_npz(source / "BANK.npz")
        if set(bank["ids"].tolist()) & set(feature_lookup):
            raise ValueError("New TRAIN text replacement overlaps bank")
        residuals = bank.get("normalized_residual")
        if residuals is None:
            residuals = np.clip((bank["y"] - bank["base_q"][:, 10]) /
                                np.maximum(bank["scale"], 1e-5)[:, None], -10, 10)
        with np.load(source / "diagnostic_inputs.npz", allow_pickle=False) as z:
            if "y" in z.files or "target_mask" in z.files or set(z["ids"].tolist()) & set(feature_lookup):
                raise ValueError("Diagnostic inputs contain labels or replacement identity")
        for name in ("BANK.npz", "diagnostic_inputs.npz", "diagnostic_inputs_texts.json"):
            digest = copy_unchanged(source, dest, name)
            if digest:
                unchanged_files[name] = digest
        reports, updated_ids = {}, set()
        for split in ("fit", "search"):
            original = read_npz(source / f"{split}.npz")
            data = {k: v.copy() for k, v in original.items()}
            replace = np.asarray([str(e) in feature_lookup for e in data["ids"]])
            take = np.flatnonzero(replace)
            indices = np.asarray([feature_lookup[str(data["ids"][i])] for i in take])
            if "case_groups" in data:
                raise ValueError("Unexpected grouped retrieval requires explicit updated group mapping")
            data["text"][take] = features["text"][indices]
            data["text_mask"][take] = features["text_mask"][indices]
            query = {"text": data["text"][take], "text_mask": data["text_mask"][take]}
            textsim = text_key(query) @ text_key(bank).T
            numsim = unit(data["hidden"][take].mean(1)) @ unit(bank["hidden"].mean(1)).T
            neighbors = np.argsort(-.5 * (textsim + numsim), axis=1, kind="stable")[:, :16]
            rr = np.arange(len(take))[:, None]
            data["case_residuals"][take] = residuals[neighbors].astype(data["case_residuals"].dtype)
            data["case_match"][take] = np.stack((textsim[rr, neighbors], numsim[rr, neighbors],
                np.zeros_like(neighbors), np.zeros_like(neighbors)), axis=-1).astype(data["case_match"].dtype)
            data["case_mask"][take] = True
            data["neighbor_ids"][take] = bank["ids"][neighbors]
            for key in data:
                if key not in CHANGED_KEYS and not equal(data[key], original[key]):
                    raise ValueError(f"Nontext/retrieval field changed: {view}/{family}/{split}/{key}")
                if key in CHANGED_KEYS and not equal(data[key][~replace], original[key][~replace]):
                    raise ValueError("Old query row changed")
            updated_ids.update(str(e) for e in data["ids"][take])
            np.savez_compressed(dest / f"{split}.npz", **data)
            records = json.loads((source / f"{split}_texts.json").read_text())
            for record in records:
                eid = str(record["entity_id"])
                if eid in feature_lookup:
                    meta = metadata_lookup[eid]
                    record["previous_feature_source"] = record.get("feature_source")
                    record["feature_source"] = meta["new_feature"]
                    record["active_prompt_sha256"] = meta["short_prompt_sha256"]
                    record["active_prompt_scale_factor"] = meta["short_history_scale"]
                    record["active_prompt_history_length"] = meta["history_length"]
                    record["actual_text_has_full_history_scale"] = False
                    record["active_feature_uses_short_history_scale"] = True
                    record["feature_normalization_fix"] = "Only scale_factor changed to the original bank/DEV short-history template"
            write(dest / f"{split}_texts.json", records)
            reports[split] = {"rows": len(data["ids"]), "changed_text_rows": len(take),
                "unchanged_old_query_rows": int((~replace).sum()),
                "old_query_fields_preserved_exact": True, "nontext_nonretrieval_fields_preserved_exact": True,
                "neighbor_positions_changed": int(np.sum(data["neighbor_ids"] != original["neighbor_ids"])),
                "source_sha256": sha(source / f"{split}.npz"), "output_sha256": sha(dest / f"{split}.npz")}
        if updated_ids != set(feature_lookup):
            raise ValueError("Aligned TRAIN replacements missing or applied outside current fit/search")
        report = {"family": family, "changed_query_text_rows": len(updated_ids),
                  "prompt_scale_actually_changed_rows": sum(r["prompt_changed"] for r in mapping),
                  "bank_and_DEV_preserved_byte_for_byte": True,
                  "old24_query_rows_preserved_exact": True,
                  "old48_source_rows_preserved": "original24 bank plus24 original query entities",
                  "unchanged_files_sha256": unchanged_files, "splits": reports,
                  "aligned_feature_sha256": sha(ALIGNED / family / "ALIGNED_TRAIN_TEXT.npz")}
    inherited_keys = ("family", "fit", "search", "diagnostic", "bank", "horizon", "text_dim",
                      "history_length", "backbone_changed", "native_median_definition", "base_q_definition",
                      "memory_semantics", "case_match_columns", "quantile_repair")
    manifest = {k: copy.deepcopy(source_manifest[k]) for k in inherited_keys if k in source_manifest}
    manifest.update({"status": "completed", "family": family,
        "backbone_changed": bool(source_manifest.get("backbone_changed", False)),
        "text_normalization_aligned": True, "text_alignment": report,
        "version_source": str(source), "version_source_manifest_sha256": sha(source / "MANIFEST.json"),
        "output": str(output / family), "source_prompt_words_unchanged_except_scale_factor": True,
        "original_reference_preserved": True, "TRAIN_labels_changed": False,
        "DEV_labels_read": False, "sealed_targets_read": False,
        "selection_based_on_DEV_labels": False,
        "retrieval_alignment": "Only changed TRAIN query rows re-retrieve top16 from exactly unchanged bank using mean text+numeric cosine; matching residuals retain bank outcome source",
        "source_encoder": str(ROOT / "scripts/encode_caf_doublecast_mlx.py"),
        "source_feature_cache": str(ALIGNED), "builder_sha256": sha(__file__)})
    write(dest / "MANIFEST.json", manifest)
    print(json.dumps({"view": view, "family": family, "status": "prepared", "updated_train_rows": report["changed_query_text_rows"]}), flush=True)
    return manifest


def main():
    feature_result = json.loads((ALIGNED / "RESULT.json").read_text())
    if feature_result["status"] != "completed" or feature_result["rows_encoded"] != 256:
        raise ValueError("Full aligned feature cache not complete")
    for _, output in VIEWS.values():
        if output.exists():
            raise FileExistsError(f"Refusing to overwrite {output}")
    prepared = []
    for view, (source, output) in VIEWS.items():
        staging = output.with_name(f"{output.name}.preparing-{os.getpid()}")
        staging.mkdir(parents=True, exist_ok=False)
        reports = {family: prepare_family(view, source, output, staging, family) for family in FAMILIES}
        write(staging / "MANIFEST.json", {"status": "completed", "view": view, "families": reports,
            "new_TRAIN_text_rows_updated": 256, "all_three_families_retained": True,
            "feature_cache": str(ALIGNED), "feature_cache_result_sha256": sha(ALIGNED / "RESULT.json"),
            "normalization_consistency_fix": True, "DEV_labels_read": False, "sealed_targets_read": False})
        prepared.append((staging, output))
    for staging, output in prepared:
        staging.rename(output)
    print(json.dumps({"status": "completed", "outputs": [str(p) for _, p in prepared]}), flush=True)


if __name__ == "__main__":
    main()
