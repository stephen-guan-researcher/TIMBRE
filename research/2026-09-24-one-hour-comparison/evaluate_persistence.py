#!/usr/bin/env python3
"""Evaluate a no-training persistence baseline on exactly the saved TUNE panel."""
import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def predict(record, levels):
    output = []
    if len(record['context']) != len(record['context_mask']) or len(record['context']) != len(record['variable_ids']):
        raise ValueError('context dimensions differ')
    for values, mask in zip(record['context'], record['context_mask']):
        if len(values) != len(mask):
            raise ValueError('context mask length differs')
        valid = [x for x, present in zip(values, mask) if present]
        if not valid or any(not isinstance(x, (int, float)) or not math.isfinite(x) for x in valid):
            raise ValueError('finite visible numeric history is required')
        output.append([[float(valid[-1])] * len(record['target_times']) for _ in levels])
    return output


def main(full, basic, output):
    from timeline_v2.fixed_evidence.runner import _file_sha, _write_rows, _write_json
    from timeline_v2.fixed_evidence.data import _digest
    from timeline_v2.fixed_evidence.evaluation import evaluate_predictions
    if output.exists():
        raise FileExistsError(output)
    run = json.loads((full / 'RUN.json').read_text())
    source = (basic / 'TUNE.jsonl').resolve()
    if _file_sha(source) != run['pins'][str(source)]:
        raise ValueError('TUNE input identity differs from FULL')
    protocol = json.loads((full / 'native/PROTOCOL.json').read_text())
    if protocol['split'] != 'TUNE' or set(protocol['records']) != set(run['tune_ids']):
        raise ValueError('TUNE evaluation panel differs')
    records = {}
    with source.open() as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            record = row['record']
            if record['record_id'] in protocol['records']:
                if record['record_id'] in records:
                    raise ValueError('duplicate input record')
                records[record['record_id']] = record
    if set(records) != set(run['tune_ids']):
        raise ValueError('input record coverage differs')
    rule = dict(name='NAIVE_PERSISTENCE', training=False,
                method='Repeat last visible context observation at every target time.',
                probabilistic_limitation='All quantiles equal the point forecast; no calibrated intervals.',
                code_sha256=_file_sha(__file__), source_sha256=_file_sha(source), final_test_read=False)
    rule_sha = _digest(rule)
    predictions = []
    for rid in run['tune_ids']:
        r = records[rid]
        if r['input_sha256'] != protocol['records'][rid]['input_sha256']:
            raise ValueError('record identity differs: ' + rid)
        predictions.append(dict(record_id=rid, input_sha256=r['input_sha256'], checkpoint_sha256=rule_sha,
                                target_times=r['target_times'], variable_ids=r['variable_ids'],
                                quantiles=predict(r, protocol['levels'])))
    output.mkdir(parents=True)
    receipt = _write_rows(output / 'PREDICTIONS.jsonl', predictions)
    protocol = deepcopy(protocol)
    protocol['checkpoint_sha256'] = rule_sha
    protocol['predictions_sha256'] = receipt['sha256']
    _write_json(output / 'RULE.json', rule)
    _write_json(output / 'PROTOCOL.json', protocol)
    metrics = evaluate_predictions(output / 'PREDICTIONS.jsonl', full / 'TUNE_TARGETS.jsonl', protocol)
    _write_json(output / 'METRICS.json', metrics)
    _write_json(output / 'VERIFICATION.json', dict(status='verified_persistence_evaluation',
                records=len(predictions), train_updates=0, final_test_read=False,
                input_source_sha256=rule['source_sha256'], rule_sha256=rule_sha,
                predictions_sha256=receipt['sha256'], targets_sha256=protocol['targets_sha256'],
                panel_sha256=metrics['panel_sha256'], metrics_sha256=_file_sha(output / 'METRICS.json')))
    print(json.dumps(dict(status='completed', records=len(predictions),
                          mae={k:v['group_macro']['mae'] for k,v in metrics['by_task'].items()}),
                     ensure_ascii=False), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--full', type=Path, required=True)
    p.add_argument('--basic', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    main(args.full, args.basic, args.output)
