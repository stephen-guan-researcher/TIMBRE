#!/usr/bin/env python3
"""Exploratory simple baselines; retain both, independent of their results."""
import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
MODES = ('history_mean', 'seasonal_naive')
RULES = {
    'history_mean': 'Mean of every visible numeric observation in this input history; constant forecast.',
    'seasonal_naive': 'AULF: latest same UTC time of day. BTC: latest same weekly phase. '
                      'TimeMMD: annual month phase for monthly cadence, 52-week phase for weekly cadence, '
                      'weekly phase for daily cadence. NHC and absent matching phases: persistence.',
}


def stamp(value):
    result = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if result.tzinfo is None:
        raise ValueError('timezone-aware history and target clocks required')
    return result


def forecast(record, mode):
    if mode not in MODES:
        raise ValueError('unknown baseline')
    histories = [stamp(t) for t in record['history_times']]
    targets = [stamp(t) for t in record['target_times']]
    seconds = [t.timestamp() for t in histories]
    gaps = [b-a for a, b in zip(seconds, seconds[1:]) if b>a]
    cadence_days = statistics.median(gaps)/86400 if gaps else None
    family = record['family']
    period = 86400 if family == 'AULF' else 7*86400 if family == 'BTC' else None
    if family == 'TimeMMD' and cadence_days is not None:
        if 27 <= cadence_days <= 32:
            period = 'annual_month'
        elif 6 <= cadence_days <= 8:
            period = 52*7*86400
        elif .5 <= cadence_days <= 2:
            period = 7*86400
    output, fallback = [], 0
    for values, mask in zip(record['context'], record['context_mask']):
        if len(values) != len(histories) or len(mask) != len(histories):
            raise ValueError('history shape differs')
        valid = [(t, float(x)) for t, x, present in zip(histories, values, mask) if present]
        if not valid or any(not math.isfinite(x) for _, x in valid):
            raise ValueError('finite visible history required')
        if any(t >= min(targets) for t, _ in valid):
            raise ValueError('history overlaps the forecast target')
        if mode == 'history_mean':
            output.append([statistics.fmean(x for _, x in valid)] * len(targets))
            continue
        row = []
        for target in targets:
            if period == 'annual_month':
                candidates = [x for t, x in valid if t.month == target.month]
            elif period is not None:
                candidates = [x for t, x in valid if ((target-t).total_seconds() % period) == 0]
            else:
                candidates = []
            row.append(candidates[-1] if candidates else valid[-1][1])
            fallback += not bool(candidates)
        output.append(row)
    if len(output) != len(record['variable_ids']):
        raise ValueError('variable dimensions differ')
    return output, dict(family=family, period=period if mode == 'seasonal_naive' else None,
                        fallback_points=fallback, target_points=sum(map(len, output)))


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
    original_protocol = json.loads((full / 'native/PROTOCOL.json').read_text())
    records = {}
    with source.open() as stream:
        for line in stream:
            if line.strip():
                record = json.loads(line)['record']
                rid = record['record_id']
                if rid in original_protocol['records']:
                    if rid in records:
                        raise ValueError('duplicate input record')
                    records[rid] = record
    if set(records) != set(run['tune_ids']) or original_protocol['split'] != 'TUNE':
        raise ValueError('input panel differs')
    output.mkdir(parents=True)
    common = dict(training=False, final_test_read=False, source_sha256=_file_sha(source),
                  code_sha256=_file_sha(__file__), added_after_full_results_seen=True,
                  selection='Retain both predeclared simple baselines regardless of their results.',
                  interval_limit='All quantiles equal the point forecast; no calibrated uncertainty.')
    _write_json(output / 'FIXED_RULES.json', dict(**common, rules=RULES))
    for mode in MODES:
        folder = output / mode
        folder.mkdir()
        rule = dict(**common, name=mode, method=RULES[mode])
        rule_sha = _digest(rule)
        predictions, support = [], []
        for rid in run['tune_ids']:
            r = records[rid]
            meta = original_protocol['records'][rid]
            if r['input_sha256'] != meta['input_sha256'] or r['target_times'] != meta['target_times']:
                raise ValueError('record identity or target clock differs: ' + rid)
            points, provenance = forecast(r, mode)
            support.append(dict(record_id=rid, **provenance))
            predictions.append(dict(record_id=rid, input_sha256=r['input_sha256'], checkpoint_sha256=rule_sha,
                                    target_times=r['target_times'], variable_ids=r['variable_ids'],
                                    quantiles=[[list(row) for _ in original_protocol['levels']] for row in points]))
        receipt = _write_rows(folder / 'PREDICTIONS.jsonl', predictions)
        protocol = deepcopy(original_protocol)
        protocol.update(checkpoint_sha256=rule_sha, predictions_sha256=receipt['sha256'])
        _write_json(folder / 'RULE.json', rule)
        _write_json(folder / 'PROTOCOL.json', protocol)
        _write_rows(folder / 'SUPPORT.jsonl', support)
        metrics = evaluate_predictions(folder / 'PREDICTIONS.jsonl', full / 'TUNE_TARGETS.jsonl', protocol)
        _write_json(folder / 'METRICS.json', metrics)
        _write_json(folder / 'VERIFICATION.json', dict(status='verified_simple_baseline', records=len(predictions),
                    train_updates=0, final_test_read=False, rule_sha256=rule_sha,
                    predictions_sha256=receipt['sha256'], targets_sha256=protocol['targets_sha256'],
                    panel_sha256=metrics['panel_sha256'], metrics_sha256=_file_sha(folder / 'METRICS.json'),
                    fallback_points=sum(r['fallback_points'] for r in support)))
        print(json.dumps(dict(baseline=mode, status='completed', records=len(predictions),
                              mae={k:v['group_macro']['mae'] for k,v in metrics['by_task'].items()}),
                         ensure_ascii=False), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--full', type=Path, required=True)
    p.add_argument('--basic', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    main(args.full, args.basic, args.output)
