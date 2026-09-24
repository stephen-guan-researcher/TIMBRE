"""Build the local current-data frozen M component; never read TUNE outcomes."""
from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from timeline_v2.fixed_memory.source import load_sources
from timeline_v2.fixed_memory.features import prepare_features, load_features
from timeline_v2.fixed_memory.learn import fit_memory
from timeline_v2.fixed_memory.recovery import recover_features
from timeline_v2.fixed_memory.runtime import guard_runtime
from timeline_v2.fixed_memory.export import export_memory, audit_memory, load_snapshots


def require_runtime_receipt(output):
    output = Path(output)
    if not (output/'RUNTIME.json').exists() and any((output/name).exists() for name in
            ('TRAINING_PROTOCOL.json', 'SNAPSHOTS.json', 'MEMORY_MANIFEST.json', 'AUDIT.json')):
        raise ValueError('completed component runtime receipt is missing; recovery refused')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prepare', 'fit', 'export', 'audit', 'all'])
    parser.add_argument('--output', type=Path, default=ROOT/'artifacts/chronomem_sota/fixed_memory_20260924/v2')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output/'.build.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require_runtime_receipt(args.output)
        guard_runtime(ROOT, args.output)
        if args.stage == 'audit':
            result = audit_memory(args.output)
        else:
            source = load_sources(ROOT)
            if args.stage in ('all', 'prepare'):
                recovered = recover_features(args.output, source.records)
                if recovered:
                    print(json.dumps(dict(stage='recovery', retained_orphan_features=recovered)), flush=True)
                result = prepare_features(source, args.output)
            if args.stage in ('all', 'fit', 'export'):
                features = load_features(source, args.output)
                if args.stage in ('all', 'fit'):
                    result = fit_memory(source, features, args.output)
                if args.stage in ('all', 'export'):
                    _, snapshots = load_snapshots(source, args.output)
                    result = export_memory(source, features, snapshots, args.output)
            if args.stage == 'all':
                # Release large input objects before the independent disk reload.
                del source, features
                result = audit_memory(args.output)
        print(json.dumps({k: v for k, v in result.items() if k not in
              ('features', 'embedding_pins', 'checkpoint_replays')}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
