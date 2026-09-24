# TIMBRE: Teaching Time Series Forecasters to Read, Remember, and Reconcile

**Temporal Integration of Memory-Based Responses and Evidence**

TIMBRE combines a frozen Chronos-2 forecaster with textual evidence, historical response memory, and learned evidence fusion.

[Model weights](https://huggingface.co/XinyuGuan/TIMBRE) · [Reproduction notes](REPRODUCING.md)

## Release

This is the clean source release of the completed **2026-09-24 development experiment**. It contains model, training, evaluation and memory code; the selected experiment configuration; tests; and dependency pins. Datasets, predictions, intermediate results, logs, caches, optimizer states and weights are excluded from Git.

The released weights comprise the final FULL adapter, the matched ORDINARY_ESM adapter, and 17 FIT-prefix memory snapshots. FULL and ORDINARY_ESM were trained with seed 17 for one epoch on 13,793 FIT records; the development evaluation used 2,239 TUNE records. These are development checkpoints. Retrained ablations, multiple seeds and independent final-test evaluation are still outstanding. Recorded source-availability clocks and auxiliary scores have not been certified as publication-time or semantic ground truth.

## Install

Use Python 3.11:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The core model and tests use PyTorch on CPU. Some historical upstream preparation helpers have optional MLX or provider-client dependencies; they are not needed to load the published model or run the release tests.

## Load the trained adapter

Run this from the repository root after installing the requirements. The first call downloads the pinned base model and the small released adapter.

```python
import json
from pathlib import Path
from huggingface_hub import hf_hub_download
from chronos.chronos2.model import Chronos2Model
from timeline_v2.chronos2_patch_text_fusion import Chronos2PatchTextFusion
from timeline_v2.fixed_evidence.model import FixedEvidenceForecaster

repo_id = "XinyuGuan/TIMBRE"
variant = "full"  # or "ordinary_esm"
meta_path = hf_hub_download(repo_id, f"{variant}/adapter_config.json")
adapter_path = hf_hub_download(repo_id, f"{variant}/adapter.pt")
metadata = json.loads(Path(meta_path).read_text())

backbone = Chronos2Model.from_pretrained(
    "amazon/chronos-2",
    revision="29ec3766d36d6f73f0696f85560a422f50e8498c",
    use_safetensors=True,
).float().eval()
# Stable identity used by the published checkpoint, independent of cache location.
backbone.config._name_or_path = "amazon/chronos-2"
base = Chronos2PatchTextFusion(backbone, text_dim=1024, width=64, heads=4)
base.fixed_evidence_identity = metadata["numeric_identity"]
model = FixedEvidenceForecaster.load_adapter(base, adapter_path).eval()
```

The adapter is a custom TIMBRE checkpoint, not a Transformers `AutoModel` or PEFT adapter. `load_adapter` checks the frozen backbone, configuration, postprocessor and tensor membership and uses `torch.load(weights_only=True)`. Forecasting requires an `EvidenceBatch` and its matching `NumericCache`; see [REPRODUCING.md](REPRODUCING.md) for the input contract.

The original local checkpoint bound a machine-specific base-model path. For this release, only the adapter's configuration digest was recomputed using the stable `amazon/chronos-2` identity. Every parameter tensor is unchanged. Original and published hashes are recorded in the model repository's `WEIGHTS_MANIFEST.json`.

## Code map

| Path | Purpose |
|---|---|
| `timeline_v2/fixed_evidence/` | Evidence contracts, native-time mapping, A/B/C/F/U modules, training and evaluation |
| `timeline_v2/fixed_memory/` | FIT-prefix memory learning, causal retrieval, export and audit |
| `timeline_v2/chronos2_patch_text_fusion.py` | Frozen Chronos-2 interface |
| `scripts/run_fixed_evidence_once.py` | Fixed one-epoch FULL development run |
| `research/2026-09-24-one-hour-comparison/` | Matched ordinary fusion, simple baselines and frozen-weight diagnostics; Python source only |
| `scripts/prepare_fixed_evidence_*.py` | Input, target and text preparation helpers |
| `configs/` | Fixed experiment settings and released-weight identities |
| `tests/` | Contract, masking, chronology, training and checkpoint tests |

## Verify the source release

```bash
PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1   python -m unittest discover -s tests -v
PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1   python -m unittest discover -s research/2026-09-24-one-hour-comparison -p 'test_*.py' -v
```

Release verification ran 253 tests: 252 passed and one data-dependent integration test was skipped because datasets are not shipped. This is the scoped release suite, not a claim that all historical experiments or the original working tree passed. Both released adapters and all 17 memory snapshots were independently reloaded with this clean source tree.

`RELEASE.json` identifies the exact exported source files and the metadata-only portability edits and whitespace cleanup. The original experiment workspace and its historical Git branches are not part of this release.
