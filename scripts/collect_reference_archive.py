#!/usr/bin/env python3
"""Local, source-preserving companion to the basic FIT/TUNE data export.

This is an annotation archive and join index, NOT a new scoring campaign or a
training tensor adapter. No API client is invoked; no historical units, model
identities, masks, time horizons, or source versions are silently homogenized.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def parse(raw):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('duplicate JSON field: ' + key)
            result[key] = value
        return result
    value = json.loads(raw, object_pairs_hook=unique)
    canonical(value)  # Reject NaN/Infinity even when Python's JSON parser accepts them.
    return value


def git_blob(repo, oid):
    if re.fullmatch('[0-9a-f]{40}', oid) is None:
        raise ValueError('exact Git blob required')
    raw = subprocess.run(['git', '-C', str(repo), 'cat-file', 'blob', oid],
                         check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE).stdout
    actual = hashlib.sha1(b'blob ' + str(len(raw)).encode() + b'\0' + raw).hexdigest()
    if actual != oid:
        raise ValueError('Git blob identity mismatch')
    return raw


def source_rows(source, raw):
    if source['format'] == 'jsonl':
        return [parse(line) for line in io.StringIO(raw.decode()) if line.strip()]
    if source['format'] != 'json':
        raise ValueError('unsupported source format')
    return parse(raw)


def cohort_index(cohort):
    result = {}
    for row in cohort:
        if row.get('split') not in ('FIT', 'TUNE'):
            raise PermissionError('FIT/TUNE only')
        rid = row['record_id']
        if rid in result:
            raise ValueError('duplicate cohort record')
        if re.fullmatch('[0-9a-f]{64}', row['input_sha256']) is None:
            raise ValueError('cohort input hash required')
        result[rid] = row
    return result


def visible(value, present):
    if not present:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError('visible score must be finite')
    return value


def annotation(source, payload, position, cohort):
    kind = source['kind']
    row = dict(annotation_id=source['source_id'] + ':' + str(position), source_id=source['source_id'],
               source_row=position, payload_sha256=digest(canonical(payload).encode()),
               model_id=source.get('model_id'), grain=kind, status='legacy_annotation',
               quality='legacy_provenance_unverified', alignment='not_window_aligned',
               current_bindings=[], points=[], features=None, horizons=[],
               training_tensor_ready=False)
    if kind == 'article':
        key = payload.get('article_link') or payload.get('link')
        if not isinstance(key, str) or not key:
            raise ValueError('article exact link required')
        row.update(evidence_key='url:' + digest(key.encode()), source_key=key,
                   semantics='legacy_article_percent_estimate', units='original percentage_change string',
                   horizons=sorted(payload.get('impact_analysis', {})))
        return row
    if kind == 'daily':
        key = payload['date']
        row.update(evidence_key='daily:' + digest(canonical([key, payload['total_text']]).encode()),
                   source_key=key, semantics='legacy_daily_percent_estimate',
                   units='original percentage_change string', quality='legacy_normalization_unverified',
                   horizons=sorted(payload.get('impact_analysis', {})))
        return row
    if kind not in ('window', 'attempt'):
        raise ValueError('unsupported annotation kind')
    if payload.get('split') not in ('FIT', 'TUNE', 'train_fit', 'train_tune'):
        raise PermissionError('FIT/TUNE only')
    rid, sha = payload['record_id'], payload['input_sha256']
    row.update(evidence_key='window:' + digest(canonical([rid, sha]).encode()),
               source_key=str(payload['attempt_id']) if kind == 'attempt' else rid,
               record_id=rid, input_sha256=sha, status=payload['status'],
               semantics='reference_conditioned_opinion' if kind == 'attempt' else 'text_evidence_strength',
               units='dimensionless; not percentage change or calibrated probability',
               quality='recorded_validation_not_accuracy', alignment='record_not_in_current_cohort')
    if rid in cohort:
        current = cohort[rid]
        row['alignment'] = 'input_mismatch'
        split = {'train_fit': 'FIT', 'train_tune': 'TUNE'}.get(payload['split'], payload['split'])
        if current['split'] != split or current['family'] != payload['family']:
            raise ValueError('source family/split mismatch')
        if current['input_sha256'] == sha:
            row['alignment'] = 'exact_input_sha256'
            row['current_bindings'] = [{k: current[k] for k in ('record_id', 'split', 'family')}]
    if kind == 'window' and payload['status'] == 'scored':
        for scope, points in [('native', payload['score']['forecast_impacts']),
                              ('calendar', payload['score']['calendar_impacts'])]:
            for point in points:
                mask = point['status'] in ('supported', 'neutral')
                row['points'].append(dict(scope=scope, hour=point['offset_hours'], status=point['status'],
                                          mask=mask, value=visible(point['score'], mask)))
        features = payload['features']
        if (len(features['names']) != len(features['mask']) or len(features['values']) != len(features['mask'])
                or any(type(mask) is not bool for mask in features['mask'])):
            raise ValueError('feature mask shape mismatch')
        row['features'] = dict(features, values=[visible(v, m) for v, m in zip(features['values'], features['mask'])])
    if kind == 'attempt':
        row['model_id'] = payload['model_id']
        receipt = payload.get('receipt')
        row['usage_status'] = receipt.get('usage_status', 'unavailable') if receipt else 'unavailable'
        for point in (receipt or {}).get('opinion', {}).get('points', []):
            mask = payload['status'] == 'completed' and point['status'] == 'valid'
            value = None
            if mask:
                if point['direction'] not in ('up', 'down', 'neutral'):
                    raise ValueError('valid direction required')
                value = visible(point['strength'], True) * (-1 if point['direction'] == 'down' else 1)
                if point['direction'] == 'neutral' and value != 0:
                    raise ValueError('neutral strength must be zero')
            row['points'].append(dict(scope='native', hour=point['hour'], status=point['status'], mask=mask, value=value))
    return row


def compile_index(sources, cohort):
    current = cohort_index(cohort)
    index, source_stats, ids = [], {}, set()
    for source, raw in sources:
        sid = source['source_id']
        if not isinstance(sid, str) or re.fullmatch('[a-z0-9_-]+', sid) is None or sid in ids:
            raise ValueError('unsafe or duplicate source id')
        ids.add(sid)
        payloads = source_rows(source, raw)
        if source['kind'] == 'selection':
            source_stats[sid] = dict(kind='selection', selection_only=True,
                                    kept=len(payloads['kept']), dropped=len(payloads['dropped']),
                                    original_stats=payloads['stats'])
            continue
        if not isinstance(payloads, list):
            raise ValueError('annotation source must be a list')
        seen, rows = set(), []
        for position, payload in enumerate(payloads):
            row = annotation(source, payload, position, current)
            if row['source_key'] in seen:
                raise ValueError('duplicate source key: ' + sid)
            seen.add(row['source_key']); rows.append(row)
        source_stats[sid] = dict(kind=source['kind'], records=len(rows),
            status_counts=dict(Counter(r['status'] for r in rows)),
            alignment_counts=dict(Counter(r['alignment'] for r in rows)),
            point_status_counts=dict(Counter(p['status'] for r in rows for p in r['points'])),
            valid_points=sum(p['mask'] for r in rows for p in r['points']),
            records_with_valid_points=sum(any(p['mask'] for p in r['points']) for r in rows),
            exact_scored_records=sum(r['alignment'] == 'exact_input_sha256' and r['status'] == 'scored' for r in rows))
        index.extend(rows)
    by_record = defaultdict(list)
    for row in index:
        for binding in row['current_bindings']:
            by_record[binding['record_id']].append(row['annotation_id'])
    bindings = [dict(record_id=rid, split=current[rid]['split'], family=current[rid]['family'],
                     input_sha256=current[rid]['input_sha256'], annotation_ids=sorted(aids))
                for rid, aids in sorted(by_record.items())]
    completed = [r for r in index if r['grain'] == 'attempt' and r['status'] == 'completed']
    summary = dict(annotation_rows=len(index), source_stats=source_stats,
        article_unique_exact_urls=len({r['evidence_key'] for r in index if r['grain'] == 'article'}),
        selection_rows=sum(r.get('kept', 0) + r.get('dropped', 0) for r in source_stats.values()),
        bound_current_records=len(bindings), current_completed_replies=len(completed),
        current_completed_unique_records=len({r['record_id'] for r in completed}),
        current_records_with_valid_points=len({r['record_id'] for r in completed if any(p['mask'] for p in r['points'])}),
        independent_training_example_count=None)
    return index, bindings, summary


def lines(rows):
    return ''.join(canonical(row) + '\n' for row in rows).encode()


def publish(output, sources, cohort, *, provenance):
    output = Path(output)
    if output.exists():
        raise FileExistsError('archive output must be new')
    index, bindings, summary = compile_index(sources, cohort)
    output.mkdir(parents=True, exist_ok=False)
    files, descriptors = {}, []
    def write(name, raw):
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as stream:
            stream.write(raw)
        files[name] = digest(raw)
    for source, raw in sources:
        name = 'sources/' + source['source_id'] + '.' + source['format']
        write(name, raw)
        descriptors.append(dict(source, path=name, sha256=digest(raw), bytes=len(raw)))
    write('CURRENT_COHORT.jsonl', lines(cohort))
    write('ANNOTATIONS.jsonl', lines(index))
    write('CURRENT_BINDINGS.jsonl', lines(bindings))
    manifest = dict(schema='heterogeneous-reference-archive-v1', sources=descriptors, files=files,
        summary=summary, provenance=provenance, created_at=datetime.now(timezone.utc).isoformat(),
        new_paid_api_calls=0, final_test_values_read=False, full_training_ready=False,
        training_tensor_adapter_included=False, campaign_created=False,
        limitations=['Source-version rows are NOT independent training examples.',
            'Legacy article after-15-days is not renamed to cumulative 30-days.',
            'Legacy percentage strings are not converted to current ordinal reference scores.',
            'Daily/article annotations are retained but not joined on date or approximate text.',
            'Historical normalized neutral/zero values lack per-call raw receipt certification.',
            'Exact input alignment and provider validation do not prove semantic accuracy.',
            'Selection variants are provenance, not additional independent model votes.',
            'Failed, invalid, unknown and missing fields remain distinct from valid neutral.'])
    with (output / 'MANIFEST.json').open('x') as stream:
        stream.write(canonical(manifest) + '\n')
    verify(output)
    return manifest


def child(root, name):
    path = (root / name).resolve()
    if Path(name).is_absolute() or not path.is_relative_to(root.resolve()):
        raise ValueError('archive path escapes root')
    return path


def verify(output):
    output = Path(output).resolve()
    manifest = parse((output / 'MANIFEST.json').read_bytes())
    if (manifest['schema'] != 'heterogeneous-reference-archive-v1'
            or any(manifest.get(key) is not False for key in (
                'full_training_ready', 'final_test_values_read', 'campaign_created', 'training_tensor_adapter_included'))
            or type(manifest.get('new_paid_api_calls')) is not int or manifest['new_paid_api_calls'] != 0):
        raise ValueError('archive contract mismatch')
    required = {'CURRENT_COHORT.jsonl', 'ANNOTATIONS.jsonl', 'CURRENT_BINDINGS.jsonl'}
    if set(manifest['files']) != required | {s['path'] for s in manifest['sources']}:
        raise ValueError('archive file membership mismatch')
    for name, sha in manifest['files'].items():
        if digest(child(output, name).read_bytes()) != sha:
            raise ValueError('archive file hash mismatch: ' + name)
    sources = []
    for source in manifest['sources']:
        raw = child(output, source['path']).read_bytes()
        if (digest(raw) != source['sha256'] or source['sha256'] != manifest['files'].get(source['path'])
                or len(raw) != source['bytes']):
            raise ValueError('archive source hash mismatch')
        blob = source.get('provenance', {}).get('blob')
        if blob is not None:
            actual = hashlib.sha1(b'blob ' + str(len(raw)).encode() + b'\0' + raw).hexdigest()
            if blob != actual:
                raise ValueError('archive Git blob identity mismatch')
        sources.append((source, raw))
    cohort = source_rows({'format': 'jsonl'}, (output / 'CURRENT_COHORT.jsonl').read_bytes())
    index, bindings, summary = compile_index(sources, cohort)
    if ((output / 'ANNOTATIONS.jsonl').read_bytes() != lines(index)
            or (output / 'CURRENT_BINDINGS.jsonl').read_bytes() != lines(bindings)
            or summary != manifest['summary']):
        raise ValueError('archive recomputed index/bindings/summary mismatch')
    return manifest


def load_annotations(output, *, source_id=None, record_id=None):
    """Fully verify before returning original payloads plus typed join metadata."""
    output = Path(output)
    manifest = verify(output)
    sources = {s['source_id']: s for s in manifest['sources']}
    payloads = {}
    with (output / 'ANNOTATIONS.jsonl').open() as stream:
        for line in stream:
            row = parse(line)
            if source_id is not None and row['source_id'] != source_id:
                continue
            if record_id is not None and not any(b['record_id'] == record_id for b in row['current_bindings']):
                continue
            sid = row['source_id']
            if sid not in payloads:
                payloads[sid] = source_rows(sources[sid], child(output, sources[sid]['path']).read_bytes())
            yield dict(row, payload=payloads[sid][row['source_row']])


def snapshot_current(campaign):
    """Read a consistent, idle ledger without opening a writable Store or recovering jobs."""
    import fcntl
    import sqlite3
    from timeline_v2 import single_reference as single
    from timeline_v2.expert_reference.dataset import _receipt_opinion
    from timeline_v2.expert_reference.inputs import make_case
    from timeline_v2.expert_reference.store import file_sha256, job_for_case
    from scripts.forecast_prompt_search import digest as object_digest

    campaign = Path(campaign).resolve()
    pins = {}
    def pin(path, expected=None):
        path = Path(path).resolve()
        actual = file_sha256(path)
        if expected is not None and actual != expected:
            raise ValueError('source hash mismatch: ' + str(path))
        pins[str(path)] = actual
        return path
    manifest = parse(pin(campaign / 'CAMPAIGN.json').read_bytes())
    transition = parse(pin(campaign / 'SINGLE_MODEL_TRANSITION.json').read_bytes())
    if transition['parent_campaign_sha256'] != pins[str(campaign / 'CAMPAIGN.json')]:
        raise ValueError('transition parent hash mismatch')
    for contract in (manifest, transition):
        for name, expected in contract['code_identity'].items():
            pin(ROOT / name, expected)
    pin(transition['approval_path'], transition['approval_sha256'])
    refs_path = pin(campaign / 'REFERENCES.jsonl', manifest['references_sha256'])
    with refs_path.open() as stream:
        references = {r['record_id']: r for r in (parse(line) for line in stream if line.strip())}
    tables = [('metadata', 'id'), ('jobs', 'job_key'), ('attempts', 'id'),
              ('single_reference_metadata', 'id'), ('single_reference_jobs', 'job_key'),
              ('single_reference_attempts', 'id')]
    with (campaign / 'EXECUTION.lock').open('rb') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError('active scorer; snapshot must not overlap dispatch') from None
        db = sqlite3.connect((campaign / 'JOBS.sqlite3').as_uri() + '?mode=ro', uri=True)
        db.row_factory = sqlite3.Row
        try:
            db.execute('BEGIN')
            ledger, jobs, attempts = {}, {}, {}
            for table, order in tables:
                hasher, counts, n = hashlib.sha256(), Counter(), 0
                if table.endswith('jobs'):
                    jobs[table] = {}
                elif table.endswith('attempts'):
                    attempts[table] = []
                for raw in db.execute(f'SELECT * FROM {table} ORDER BY {order}'):
                    hasher.update((canonical(list(raw)) + '\n').encode()); n += 1
                    row = dict(raw)
                    if 'status' in row:
                        counts[row['status']] += 1
                    if table in jobs:
                        jobs[table][row['job_key']] = row
                    elif table in attempts:
                        attempts[table].append(row)
                if counts.get('reserved'):
                    raise ValueError('in-flight reservations must not be snapshotted')
                ledger[table] = dict(rows=n, sha256=hasher.hexdigest(), statuses=dict(counts))
            requested = {parse(jobs[jtable][a['job_key']]['identity'])['record_id']
                         for atable, jtable in [('attempts', 'jobs'), ('single_reference_attempts', 'single_reference_jobs')]
                         for a in attempts[atable]}
            cohort, selected_records = [], {}
            for split, source in manifest['sources'].items():
                if split not in ('FIT', 'TUNE'):
                    raise PermissionError('FIT/TUNE only')
                path = pin(source['path'], source['sha256']); count = 0
                with path.open() as stream:
                    for line in stream:
                        if not line.strip():
                            continue
                        record = parse(line); count += 1
                        if record['split'] != split or object_digest(record['request']) != record['input_sha256']:
                            raise ValueError('staged input/split mismatch')
                        cohort.append(dict(record_id=record['record_id'], input_sha256=record['input_sha256'],
                            family=record['family'], split=record['split'], origin=record['request']['origin']))
                        if record['record_id'] in requested:
                            selected_records[record['record_id']] = record
                if count != source['record_count']:
                    raise ValueError('staged record count mismatch')
            current = cohort_index(cohort)
            cases, rows, replayed = {}, [], 0
            for atable, jtable in [('attempts', 'jobs'), ('single_reference_attempts', 'single_reference_jobs')]:
                for attempt in attempts[atable]:
                    job = jobs[jtable][attempt['job_key']]; identity = parse(job['identity'])
                    rid = identity['record_id']; record = selected_records[rid]
                    if rid not in cases:
                        path = pin(campaign / 'cases' / (identity['reference_sha256'] + '.json'), job['case_sha256'])
                        case = parse(path.read_bytes())
                        if case != make_case(record, references[rid]):
                            raise ValueError('case differs from canonical staged input/reference')
                        cases[rid] = case
                    case = cases[rid]
                    case_path = campaign / 'cases' / (identity['reference_sha256'] + '.json')
                    if pins.get(str(case_path)) != job['case_sha256']:
                        raise ValueError('case hash differs across models')
                    if atable == 'attempts':
                        expected = job_for_case(case, identity['model_id'])
                        key, expected_identity = expected['job_key'], expected['identity']
                    else:
                        key, expected_identity = single.identity_for(case)
                        if (job['family'], job['split']) != (current[rid]['family'], current[rid]['split']):
                            raise ValueError('single ledger family/split mismatch')
                    if (key, expected_identity) != (job['job_key'], identity):
                        raise ValueError('ledger job identity mismatch')
                    receipt = None
                    if attempt['receipt_path']:
                        path = Path(attempt['receipt_path']).resolve()
                        if not path.is_relative_to(campaign):
                            raise ValueError('receipt outside campaign')
                        receipt = parse(pin(path, attempt['receipt_sha256']).read_bytes())
                        expected_fields = dict(job_key=key, job_identity=identity,
                                               attempt_id=attempt['id'], status=attempt['status'])
                        if any(receipt.get(k) != v for k, v in expected_fields.items()):
                            raise ValueError('receipt identity/status mismatch')
                    if atable == 'attempts':
                        _receipt_opinion(case, identity['model_id'], dict(model_id=identity['model_id'],
                            path=attempt['receipt_path'], sha256=attempt['receipt_sha256'],
                            attempt_id=attempt['id'], status=attempt['status']), manifest)
                    elif receipt:
                        if (receipt.get('transition_sha256') != object_digest(transition)
                                or receipt.get('payload_sha256') != object_digest(single.payload_for(case))):
                            raise ValueError('single receipt transition/payload mismatch')
                        rebuilt = single.interpret_saved(receipt, case)
                        for key in ('status', 'opinion', 'raw_content', 'raw_content_sha256'):
                            if key in rebuilt and receipt.get(key) != rebuilt[key]:
                                raise ValueError('single receipt replay mismatch')
                    elif attempt['status'] != 'uncertain':
                        raise ValueError('attempt is missing receipt')
                    replayed += bool(receipt and attempt['status'] == 'completed')
                    rows.append(dict(attempt_id=attempt['id'], ledger_table=atable,
                        record_id=rid, input_sha256=identity['input_sha256'], reference_sha256=identity['reference_sha256'],
                        family=current[rid]['family'], split=current[rid]['split'], model_id=identity['model_id'],
                        status=attempt['status'], job_status=job['status'], job_identity=identity,
                        receipt_path=attempt['receipt_path'], receipt_sha256=attempt['receipt_sha256'], receipt=receipt))
            db.rollback()
        finally:
            db.close()
            fcntl.flock(lock, fcntl.LOCK_UN)
    for path, expected in pins.items():
        if file_sha256(path) != expected:
            raise ValueError('source changed during snapshot: ' + path)
    return rows, cohort, dict(campaign=str(campaign), ledger=ledger, source_pins=pins,
                             completed_receipts_replayed=replayed, frozen_cases_checked=len(cases))


HISTORY = [
    ('btc_articles_raw', 'article', 'cc77a266e7af0242f6da76e227f605e044475766',
     'bitcoin_news_analysis_results.json', '2aa62282abab5989908a4f472cbfc03bd23a9438'),
    ('btc_articles_processed', 'article', '9510ccf49d7e0e273f174a3e69678ff141276817',
     'bitcoin_news_analysis_results_full_processed.json', '9183d3b8037dc0fafc4b1754b4c92f7b32bb05a7'),
    ('btc_filter_72b', 'selection', '4c7c78fec2fa2d71dfb6f859e61ae744ead9529f',
     'bitcoin_news_analysis_results_filtered-72b.json', '6886f14ee400a06ede95eb93e59329f3f736cfc7'),
    ('btc_filter_default', 'selection', '4c7c78fec2fa2d71dfb6f859e61ae744ead9529f',
     'bitcoin_news_analysis_results_filtered.json', '7f8206102ac682208cc7e51a33c132c3ac5a7789'),
    ('btc_daily_qwen36', 'daily', '9e14e7acb0ea718f8b0199c068f0ff4cd9ae6624',
     'dataset_qwen36plus_version/Bitcoin/bitcoin_total_text_analysis_qwen36plus.json',
     'bb402a283eb8366dd930ca60be407d9e356ad0ec'),
]


def build(output):
    from timeline_v2.expert_reference.store import file_sha256
    sources = []
    for sid, kind, commit, path, oid in HISTORY:
        actual = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', commit + ':' + path],
                                check=True, stdout=subprocess.PIPE).stdout.decode().strip()
        if actual != oid:
            raise ValueError('historical commit/blob mismatch')
        sources.append((dict(source_id=sid, kind=kind, format='json',
            model_id='qwen3.6-plus' if kind == 'daily' else None,
            provenance=dict(commit=commit, git_path=path, blob=oid,
                model_evidence='generator default and dataset version; no per-call receipts' if kind == 'daily'
                               else 'exact generating model not independently verified')),
            git_blob(ROOT, oid)))
    old = ROOT / 'artifacts/chronomem_sota/qwen_full_scoring_20260917_btc2000_timemmd4000/calendar_clean_v4'
    report_path = old / 'FULL_SCORING_REPORT.json'
    report = parse(report_path.read_bytes())
    path = old / 'scored_features/BTC_SCORES.jsonl'; raw = path.read_bytes()
    sources.append((dict(source_id='btc_windows_qwen38flash', kind='window', format='jsonl',
                         model_id='qwen3.8-flash', provenance=dict(path=str(path), sha256=digest(raw),
                         report_path=str(report_path), report_sha256=file_sha256(report_path),
                         report=report)), raw))
    campaign = ROOT / 'artifacts/chronomem_sota/multi_expert_reference_20260922/v1'
    rows, cohort, provenance = snapshot_current(campaign)
    sources.append((dict(source_id='current_reference_attempts', kind='attempt', format='jsonl',
                         model_id=None, provenance=dict(campaign=str(campaign), read_only_ledger_snapshot=True)), lines(rows)))
    if file_sha256(path) != digest(raw):
        raise ValueError('historical window source changed during snapshot')
    provenance.update(exporter_sha256=file_sha256(__file__), historical_scope='BTC only',
                      current_scope='all five families; original and single-model attempts',
                      approval='那个也都要了纳入进来', scoring_resumed=False)
    return publish(output, sources, cohort, provenance=provenance)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('build', 'verify'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = build(args.output) if args.action == 'build' else verify(args.output)
    print(json.dumps(result['summary'], indent=2, ensure_ascii=False))
