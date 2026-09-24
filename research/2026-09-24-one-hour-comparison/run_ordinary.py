#!/usr/bin/env python3
"""One matched ordinary-fusion run, with an absolute user-deadline cutoff."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import signal
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--deadline-utc', required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    deadline = datetime.fromisoformat(args.deadline_utc)
    if deadline.tzinfo is None:
        raise ValueError('deadline must include UTC offset')
    remaining = (deadline - datetime.now(timezone.utc)).total_seconds()
    if remaining <= 0:
        raise TimeoutError('deadline already passed; training was not started')

    def cutoff(_signum, _frame):
        raise TimeoutError('user one-hour budget: stop and preserve checkpoints')

    signal.signal(signal.SIGALRM, cutoff)
    signal.setitimer(signal.ITIMER_REAL, remaining)
    try:
        import torch
        from chronos.chronos2.model import Chronos2Model
        from timeline_v2.chronos2_patch_text_fusion import Chronos2PatchTextFusion
        from scripts.score_expert_references import CHECKPOINT, MODEL_HASHES
        from ordinary_one_shot import load_development, run_once, _file_sha
        torch.set_num_threads(4)
        art = ROOT / 'artifacts/chronomem_sota'
        parent = art / 'fixed_evidence_one_shot_20260924/v1/RUN.json'
        config = json.loads(parent.read_text())['config']
        if config['seed'] != 17 or config['epochs'] != 1 or config['device'] != 'cpu':
            raise ValueError('parent no longer matches the selected one-epoch CPU run')
        for name, expected in MODEL_HASHES.items():
            if _file_sha(CHECKPOINT / name) != expected:
                raise ValueError('numeric checkpoint changed: ' + name)
        provenance = json.loads((HERE / 'SOURCE_PROVENANCE.json').read_text())
        if _file_sha(provenance['source']) != provenance['source_sha256']:
            raise ValueError('parent source changed since control snapshot')
        data = load_development(art / 'basic_forecast_data_20260922/v1',
                                art / 'fixed_memory_20260924/v2',
                                art / 'combined_reference_archive_20260924/v1')
        data.pins.update({str(CHECKPOINT / name): h for name, h in MODEL_HASHES.items()})
        for path in [parent, Path(__file__).resolve(), HERE / 'ordinary_one_shot.py',
                     HERE / 'SOURCE_PROVENANCE.json']:
            data.pins[str(path)] = _file_sha(path)
        base = Chronos2PatchTextFusion(
            Chronos2Model.from_pretrained(CHECKPOINT, local_files_only=True,
                                         use_safetensors=True).float().eval(),
            text_dim=1024, width=64, heads=4)
        base.fixed_evidence_identity = dict(data.numeric)
        print(json.dumps(dict(stage='start_ordinary_control', deadline_utc=args.deadline_utc,
                              config=config, api_calls=0)), flush=True)
        result = run_once(data, base, config, args.output)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == '__main__':
    main()
