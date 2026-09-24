# Reproduction and input contracts

## What is included

The release contains the source and fixed configuration for the completed one-epoch development run. It includes the FULL and ordinary-fusion training paths, historical-memory preparation and learning, metric computation, and frozen-weight diagnostic code. Model weights are distributed separately at [XinyuGuan/TIMBRE](https://huggingface.co/XinyuGuan/TIMBRE).

No experiment records, source documents, embeddings, cached numeric states, per-record predictions, annotation ledgers, or generated reports are included. Therefore cloning this repository alone does not reproduce the historical data panel or its reported metrics. Historical preparation helpers expect the original source snapshots and authenticated manifests; the archive collector additionally expects the historical source Git objects. Their absence must not be handled by bypassing hash or temporal checks.

## Model inputs

`timeline_v2.fixed_evidence.types.EvidenceBatch` describes the tensors consumed by the model. `build_evidence(bundle, record_ids)` constructs them from a validated `Bundle`:

- Numeric context, masks, history times, requested target times, variable identities and complete groups.
- Frozen text-token features of width 1024 with source identities and availability times. The downstream run keeps a maximum of 256 tokens, allocated across sources.
- Two auxiliary score channels, `signed_strength` and `supported_vote_fraction`, with explicit status and reference masks. Scores are subjective advice, not target residuals or probabilities.
- Historical response values in target units, their frozen numeric reference, lead-specific masks, donor dispersion and effective support counts.

Missing evidence stays masked. NHC memory is sparse by lead; an available memory window does not imply support at every forecast time. Targets are handled by the training/evaluation interface and are not forecast inputs.

After loading `base` and `model` as shown in the README, an accepted input bundle can be used as follows:

```python
import torch
from timeline_v2.fixed_evidence.data import load_bundle, build_evidence
from timeline_v2.fixed_evidence.cache import encode_numeric

bundle = load_bundle("path/to/validated_bundle")
evidence = build_evidence(bundle, record_ids)
cache = encode_numeric(base, evidence)
with torch.no_grad():
    forecast = model(evidence, cache)
```

`record_ids` must be an explicit list of complete groups from that bundle. The published development input package did not claim this accepted-bundle gate; its separate `DevelopmentData` loader retains those limitations.

## Published memory snapshots

```python
import json
from pathlib import Path
from huggingface_hub import snapshot_download
from timeline_v2.fixed_memory.learn import load_model, memory_forward

root = Path(snapshot_download(
    "XinyuGuan/TIMBRE", allow_patterns=["memory/*", "memory/**/*"]
)) / "memory"
index = json.loads((root / "SNAPSHOTS.json").read_text())
snapshot = index["snapshots"]["BTC:BTC"]
memory_model = load_model(root, snapshot)
```

Use each snapshot only after its recorded `available_at` cutoff. `memory_forward` takes numeric hidden states, native quantiles, physical leads, scale, and historical donor residual/support features. Current query outcomes must never enter that input dictionary. The exported index keeps loading identities and cutoffs and omits per-step losses, donor record lists and optimizer state.

## Development training

The original run used the following local input layout:

```text
artifacts/chronomem_sota/basic_forecast_data_20260922/v1/
artifacts/chronomem_sota/fixed_memory_20260924/v2/
artifacts/chronomem_sota/combined_reference_archive_20260924/v1/
data/chronomem_sota/model_cache/models--amazon--chronos-2/snapshots/
  29ec3766d36d6f73f0696f85560a422f50e8498c/
```

Those packages also refer to authenticated text/numeric caches and source/runtime pins. They must be prepared and audited in the current environment. Copying old absolute-path receipts or silently editing their hashes is insufficient.

With the required local packages prepared, the existing entry point is:

```bash
python scripts/run_fixed_evidence_once.py --output outputs/full-development
```

It uses the fixed settings recorded in `configs/full.json`: seed 17, one epoch, batch size 32, learning rate 0.0001, weight decay 0.01, width 64, four heads and a 256-token budget. The program requires a fresh output directory, freezes upstream modules and saves the last checkpoint without selecting on TUNE. `configs/ordinary_esm.json` records the matched baseline settings; `research/2026-09-24-one-hour-comparison/run_ordinary.py` is its original entry point.

`NO_A`, `NO_B` and `NO_C` exist in the model registry. The included frozen-weight probes do not constitute retrained ablations, and this release supplies no retrained ablation weights or independent final-test results. Auxiliary scoring helpers require explicitly supplied provider credentials; loading and testing the released model does not call an external scoring API.
