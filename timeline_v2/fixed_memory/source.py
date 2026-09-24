"""Authenticated input-only records, FIT-only outcomes and existing references."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from scripts.forecast_prompt_search import digest
from timeline_v2.expert_reference.inputs import validate_source, make_case
from timeline_v2.fixed_evidence.data import _masked, _source

FAMILIES = ('BTC', 'AULF', 'TimeMMD', 'NHC')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def verify_pins(pins):
    for path, expected in pins.items():
        if sha(path) != expected:
            raise ValueError('input hash mismatch: '+str(path))


def rows(path):
    with Path(path).open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def unique(rows_, key):
    out = {}
    for r in rows_:
        if r[key] in out:
            raise ValueError('duplicate identity: '+r[key])
        out[r[key]] = r
    return out


def write_json(path, value):
    """Atomic exclusive publication: an existing receipt must be identical."""
    path = Path(path)
    payload = json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)+'\n'
    if path.exists():
        if path.read_text() != payload:
            raise ValueError('immutable output differs: '+str(path))
        return
    tmp = path.with_suffix(path.suffix+'.partial')
    tmp.write_text(payload)
    tmp.rename(path)


def validate_fit_target(record, target):
    if record['split'] != 'FIT':
        raise ValueError('only FIT outcomes may be read by memory preparation')
    if (set(target) != {'record_id', 'target_times', 'values', 'mask'}
            or target['record_id'] != record['record_id']
            or target['target_times'] != record['target_times']):
        raise ValueError('target identity or geometry mismatch')
    if len(target['values']) != 1 or len(target['mask']) != 1:
        raise ValueError('one target variable required')
    if len(target['values'][0]) != len(record['target_times']):
        raise ValueError('target length mismatch')
    _masked(target['values'][0], target['mask'][0], 'FIT target')


@dataclass
class SourceData:
    root: Path
    records: list
    targets: dict
    sources: dict
    missing: set
    references: dict
    pins: dict
    text_root: Path
    text_config: dict
    units: dict


def load_sources(repo_root, families=FAMILIES):
    root = Path(repo_root).resolve()
    if not families or not set(families) <= set(FAMILIES):
        raise ValueError('unsupported family selection')
    art = root/'artifacts/chronomem_sota'
    basic_path = art/'basic_forecast_data_20260922/v1/BASIC_MANIFEST.json'
    basic = json.loads(basic_path.read_text())
    # Deliberately neither open nor hash the TUNE target file.
    pins = {p: h for p, h in basic['provenance'].items() if Path(p).name != 'TUNE_TARGETS.jsonl'}
    pins[str(basic_path)] = sha(basic_path)
    reference_path = art/'multi_expert_reference_20260922/v1/REFERENCES.jsonl'
    pins[str(reference_path)] = '1f2ed1636c0db50e8c47c3b4087d4b4db1d6d7814021cbb597299305f555a863'
    verify_pins(pins)
    record_rows = []
    for split, folder in [('FIT', 'fixed_evidence_training_staging_20260922/v2'),
                          ('TUNE', 'fixed_evidence_tune_staging_20260922/v1')]:
        for r in rows(art/folder/'RECORDS.jsonl'):
            if r['family'] in families:
                validate_source(r, split=split)
                record_rows.append(r)
    record_map = unique(record_rows, 'record_id')
    targets = unique((t for t in rows(art/'fixed_evidence_target_staging_20260922/v2/FIT_TARGETS.jsonl')
                      if t['record_id'] in record_map), 'record_id')
    if set(targets) != {r['record_id'] for r in record_rows if r['split'] == 'FIT'}:
        raise ValueError('FIT target membership differs')
    for rid, target in targets.items():
        validate_fit_target(record_map[rid], target)
    text_root = art/'fixed_evidence_text_20260922/v2'
    needed = {s['source_id'] for r in record_rows for s in r['request']['texts']}
    sources = unique((s for s in rows(text_root/'SOURCE_VIEWS.jsonl') if s['source_id'] in needed), 'source_id')
    if set(sources) != needed:
        raise ValueError('missing text source')
    text_config = basic['text']
    for s in sources.values():
        _source(s, {'text': text_config})
    for r in record_rows:
        for s in r['request']['texts']:
            actual = sources[s['source_id']]
            if any(s[k] != actual[k] for k in ('text', 'issued_at', 'available_at')):
                raise ValueError('source text or clock mismatch')
    quality = json.loads((root/'research/2026-09-22-data-to-comparison/fixed-text-evidence-profile-v1.json').read_text())
    missing = set(quality['literal_na_source_ids']) & needed
    references = unique((r for r in rows(reference_path) if r['record_id'] in record_map), 'record_id')
    if set(references) != set(record_map):
        raise ValueError('reference membership differs')
    for rid, r in record_map.items():
        make_case(r, references[rid])
    verify_pins(pins)
    return SourceData(root, record_rows, targets, sources, missing, references, pins,
                      text_root, text_config, basic['target_units'])


def code_pins(root, names):
    return {str(Path(root)/name): sha(Path(root)/name) for name in names}


def feature_protocol(source):
    names = ['timeline_v2/fixed_memory/'+s+'.py' for s in ('__init__', 'geometry', 'source', 'features')]
    names += ['scripts/score_expert_references.py', 'scripts/prepare_conditional_forecast.py',
        'scripts/forecast_prompt_search.py', 'scripts/forecast_case_memory.py',
        'scripts/grouped_case_support.py', 'timeline_v2/chronos2_patch_text_fusion.py',
        'timeline_v2/fixed_evidence/data.py', 'timeline_v2/fixed_evidence/native_time.py',
        'timeline_v2/fixed_evidence/cache.py', 'timeline_v2/expert_reference/inputs.py']
    return dict(schema='fixed-memory-features-v1', source_pins=source.pins,
        code_pins=code_pins(source.root, names), families=sorted({r['family'] for r in source.records}),
        records=len(source.records), text_key='mean_tokens_then_mean_sources_then_unit',
        numeric='native_cpu_float32_single_record_exact_median',
        tune_targets_read=False, final_test_read=False, paid_api_calls=0)
