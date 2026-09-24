"""Content-bound, as-of evidence loading. No scoring or retrieval is performed.

An accepted semantic receipt is a prerequisite, not something this loader can
infer from a well-formed JSON response. Targets live in separate files, opened
only by the development target loader for FIT/TUNE. Feature and target bytes
are checked against the frozen manifest at the moment they are consumed.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import re
from types import MappingProxyType

import numpy as np
import torch

from scripts.qwen_impact_protocol import validate_request
from .types import Bundle, EvidenceBatch, TrainTargets


FILES = ('RECORDS.jsonl', 'SOURCE_VIEWS.jsonl', 'SCORE_BINDINGS.jsonl',
         'MEMORY_BINDINGS.jsonl', 'SPLITS.json', 'VALIDATION.json')
SPLITS = ('FIT', 'TUNE', 'FINAL_TEST')
STATUS = {'missing': 0, 'unknown': 1, 'neutral': 2, 'inferred': 3}


def _freeze(value):
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(_freeze(v) for v in value)
    return value


def _plain(value):
    if isinstance(value, Mapping):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    return value


def _canonical(value):
    return json.dumps(_plain(value), sort_keys=True, ensure_ascii=False,
                      separators=(',', ':'), allow_nan=False).encode()


def _digest(value):
    return hashlib.sha256(_canonical(value)).hexdigest()


def _keys(value, keys, label):
    if not isinstance(value, Mapping) or set(value) != set(keys.split()):
        raise ValueError(f'{label}: exact schema fields required')


def _text(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{label}: nonempty string required')
    return value


def _hash(value, label):
    if not isinstance(value, str) or not re.fullmatch('[0-9a-f]{64}', value):
        raise ValueError(f'{label}: SHA256 required')


def _number(value, label, minimum=None, maximum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{label}: finite numeric value required')
    if (minimum is not None and value < minimum) or (maximum is not None and value > maximum):
        raise ValueError(f'{label}: numeric value outside bounds')
    return value


def _stamp(value):
    _text(value, 'timestamp')
    dt = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if dt.tzinfo is None:
        raise ValueError('timezone-aware timestamp required')
    return dt.astimezone(timezone.utc)


def _seconds(value):
    return _stamp(value).timestamp()


def _sequence(value, label, length=None):
    if not isinstance(value, (list, tuple)) or (length is not None and len(value) != length):
        raise ValueError(f'{label}: sequence length mismatch')
    return value


def _strings(value, label, *, nonempty=False):
    _sequence(value, label)
    for item in value:
        _text(item, label)
    if len(set(value)) != len(value) or (nonempty and not value):
        raise ValueError(f'{label}: unique identifiers required')


def _source_set(value, label):
    if value is not None:
        _strings(value, label, nonempty=True)


def _path(root, name):
    _text(name, 'path')
    relative = Path(name)
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError(f'path outside bundle: {name}')
    result = (root / relative).resolve()
    if not result.is_relative_to(root.resolve()):
        raise ValueError(f'path outside bundle: {name}')
    return result


def _unique(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f'duplicate JSON field: {key}')
        obj[key] = value
    return obj


def _json(raw):
    obj = json.loads(raw, object_pairs_hook=_unique)
    _canonical(obj)  # Also rejects NaN/Infinity, including unused fields.
    return obj


def _read(root, name, expected=None):
    raw = _path(root, name).read_bytes()
    if expected is not None and hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f'{name}: file hash mismatch')
    return raw


def _index(raw, field, label):
    result = {}
    for line in raw.splitlines():
        item = _json(line)
        key = item.get(field) if isinstance(item, dict) else None
        _text(key, label)
        if key in result:
            raise ValueError(f'{label}: duplicate {key}')
        result[key] = item
    return result


def load_bundle(root: Path, *, allowed_splits=('FIT', 'TUNE')) -> Bundle:
    root = Path(root).resolve()
    _strings(allowed_splits, 'allowed_splits', nonempty=True)
    if not set(allowed_splits) <= set(SPLITS):
        raise ValueError('unsupported allowed_splits')
    raw = _read(root, 'BUNDLE_MANIFEST.json')
    manifest = _json(raw)
    _keys(manifest, 'schema status files family_counts target_files text score memory numeric', 'manifest')
    if manifest['schema'] != 'fixed-evidence-bundle-v1' or manifest['status'] != 'accepted':
        raise ValueError('bundle is not accepted')
    _keys(manifest['files'], ' '.join(FILES), 'manifest files')
    contents = {}
    for name in FILES:
        _hash(manifest['files'][name], name)
        contents[name] = _read(root, name, manifest['files'][name])
    # Targets are deliberately not opened here, even for hash verification.
    bundle = Bundle(root, hashlib.sha256(raw).hexdigest(), _freeze(manifest),
        _freeze(_index(contents['RECORDS.jsonl'], 'record_id', 'records')),
        _freeze(_index(contents['SOURCE_VIEWS.jsonl'], 'source_id', 'sources')),
        _freeze(_index(contents['SCORE_BINDINGS.jsonl'], 'record_id', 'scores')),
        _freeze(_index(contents['MEMORY_BINDINGS.jsonl'], 'record_id', 'memories')),
        _freeze(_json(contents['SPLITS.json'])), _freeze(_json(contents['VALIDATION.json'])),
        tuple(allowed_splits))
    validate_bundle(bundle)
    return bundle


def _masked(values, masks, label, *, minimum=None):
    _sequence(values, label)
    _sequence(masks, label + ' mask', len(values))
    for value, mask in zip(values, masks):
        if type(mask) is not bool:
            raise ValueError(f'{label}: boolean mask required')
        if mask:
            _number(value, label, minimum)
        elif value is not None:
            raise ValueError(f'{label}: missing value must be null')


def _grid(record, origin):
    times = [_stamp(t) for t in record['history_times']]
    if not times or times != sorted(set(times)) or times[-1] > origin:
        raise ValueError('history grid must be sorted, unique and as-of')
    sampling = record['history_sampling']
    if sampling.get('kind') == 'fixed':
        _keys(sampling, 'kind step_hours', 'history_sampling')
        step = _number(sampling['step_hours'], 'step_hours', 0)
        if step <= 0 or any(not math.isclose((b-a).total_seconds(), step*3600, abs_tol=1e-6)
                            for a, b in zip(times, times[1:])):
            raise ValueError('regular history grid has a missing slot or invalid step')
    elif sampling.get('kind') == 'calendar':
        _keys(sampling, 'kind step_months anchor', 'history_sampling')
        step = sampling['step_months']
        if type(step) is not int or step <= 0 or sampling['anchor'] not in ('month_start', 'month_end'):
            raise ValueError('calendar grid requires positive step_months and anchor')
        import calendar
        for dt in times:
            day = 1 if sampling['anchor'] == 'month_start' else calendar.monthrange(dt.year, dt.month)[1]
            if dt.day != day or dt.time() != times[0].time():
                raise ValueError('calendar grid anchor mismatch')
        if any((b.year-a.year)*12+b.month-a.month != step for a, b in zip(times, times[1:])):
            raise ValueError('regular calendar grid has a missing slot')
    else:
        raise ValueError('explicit regular history_sampling required')
    return times


def _record(record):
    _keys(record, 'record_id input_sha256 family entity_id group_id split request variable_ids history_times '
          'history_sampling context context_mask context_available_at target_times', 'record')
    for key in ('record_id', 'family', 'entity_id', 'group_id'):
        _text(record[key], key)
    request = _plain(record['request'])
    validate_request(request)
    if request['record_id'] != record['record_id']:
        raise ValueError('request record_id mismatch')
    if _digest(request) != record['input_sha256']:
        raise ValueError('input_sha256 mismatch with original request')
    origin = _stamp(request['origin'])
    grid = _grid(record, origin)
    _strings(record['variable_ids'], 'variable_ids', nonempty=True)
    count = len(record['variable_ids'])
    for key in ('context', 'context_mask', 'context_available_at'):
        _sequence(record[key], key, count)
    reconstructed = []
    for v, (values, mask, available) in enumerate(zip(record['context'], record['context_mask'], record['context_available_at'])):
        _sequence(values, 'context', len(grid))
        _masked(values, mask, 'context')
        _sequence(available, 'context_available_at', len(grid))
        for t, (x, present, ready) in enumerate(zip(values, mask, available)):
            if present:
                if not grid[t] <= _stamp(ready) <= origin:
                    raise ValueError('context_available_at violates as-of')
                if v == 0:
                    reconstructed.append((grid[t], _stamp(ready), x))
            elif ready is not None:
                raise ValueError('missing context availability must be null')
    original = [(_stamp(x['time']), _stamp(x['available_at']), x['value']) for x in request['history']]
    if original != reconstructed:
        raise ValueError('context differs from original scoring request history')
    _sequence(record['target_times'], 'target_times', len(request['forecast_offsets_hours']))
    leads = [(_stamp(t)-origin).total_seconds()/3600 for t in record['target_times']]
    if leads != request['forecast_offsets_hours']:
        raise ValueError('target_times differ from native forecast offsets')


def _source(source, manifest):
    _keys(source, 'source_id text text_sha256 issued_at available_at availability_kind source_set encoding token_mask', 'source')
    _text(source['source_id'], 'source_id')
    _text(source['text'], 'text')
    if hashlib.sha256(source['text'].encode()).hexdigest() != source['text_sha256']:
        raise ValueError('text_sha256 mismatch')
    if _stamp(source['issued_at']) > _stamp(source['available_at']):
        raise ValueError('source available before issue')
    _source_set(source['source_set'], 'source_set')
    enc = source['encoding']
    _keys(enc, 'path sha256 shape dtype encoder_revision tokenizer_revision representation', 'encoding')
    for key in ('encoder_revision', 'tokenizer_revision', 'representation'):
        if enc[key] != manifest['text'][key]:
            raise ValueError(f'text {key} mismatch')
    _hash(enc['sha256'], 'encoding hash')
    _sequence(enc['shape'], 'encoding shape', 2)
    if any(type(n) is not int or n <= 0 for n in enc['shape']) or enc['shape'][1] != manifest['text']['dimension']:
        raise ValueError('encoding shape mismatch')
    if enc['dtype'] not in ('float16', 'float32', 'float64'):
        raise ValueError('encoding requires floating dtype')
    _sequence(source['token_mask'], 'token_mask', enc['shape'][0])
    if any(type(x) is not bool for x in source['token_mask']):
        raise ValueError('token_mask must be boolean')


def _score(score, record, manifest):
    _keys(score, 'record_id input_sha256 score_protocol model_revision reference_id binding_status source_set '
          'hours values status reference reference_mask', 'score')
    expected = dict(record_id=record['record_id'], input_sha256=record['input_sha256'],
        score_protocol=manifest['score']['protocol'], model_revision=manifest['score']['model_revision'],
        reference_id=manifest['score']['reference_id'], binding_status='accepted')
    for key, value in expected.items():
        if score[key] != value:
            raise ValueError(f'score {key} mismatch')
    _source_set(score['source_set'], 'score source_set')
    if score['hours'] != record['request']['forecast_offsets_hours']:
        raise ValueError('score hours mismatch with native forecast offsets')
    n = len(score['hours'])
    width = len(manifest['score']['fields'])
    _sequence(score['values'], 'score values', n)
    _sequence(score['status'], 'score status', n)
    for values, status in zip(score['values'], score['status']):
        _sequence(values, 'score fields', width)
        if status not in STATUS:
            raise ValueError('score status unsupported')
        if status == 'missing':
            if any(v is not None for v in values):
                raise ValueError('missing score must be null, not neutral')
        elif status == 'unknown':
            if values[0] is not None or any(v is not None for v in values[2:]) or values[1] not in (None, 0):
                raise ValueError('unknown score must have null score/bounds and absent or zero confidence')
            if isinstance(values[1], bool):
                raise ValueError('unknown confidence cannot be boolean')
        else:
            value, confidence = values[:2]
            _number(value, 'score', -1, 1)
            # Native point scores have no claimed interval and retain their
            # original confidence. The four-field estimate contract is intact.
            _number(confidence, 'confidence', 0, .8 if width == 4 else 1)
            if confidence <= 0:
                raise ValueError('supported confidence must be positive')
            if width == 4:
                _number(values[2], 'lower', -1, value)
                _number(values[3], 'upper', value, 1)
            if (status == 'neutral') != (value == 0):
                raise ValueError('neutral score must be zero; inferred score must be nonzero')
    _sequence(score['reference'], 'score reference', n)
    _masked(score['reference'], score['reference_mask'], 'score reference')


def _memory(memory, record, manifest):
    extra = ' reference reference_mask' if 'reference' in memory or 'reference_mask' in memory else ''
    _keys(memory, 'record_id input_sha256 memory_revision query_id query_sha256 reference_id response_units '
          'binding_status source_set hours values mask dispersion effective_count weights donors'+extra, 'memory')
    expected = dict(record_id=record['record_id'], input_sha256=record['input_sha256'],
        memory_revision=manifest['memory']['revision'], reference_id=manifest['memory']['reference_id'],
        query_id=record['record_id'], binding_status='accepted')
    for key, value in expected.items():
        if memory[key] != value:
            raise ValueError(f'memory {key} mismatch')
    _hash(memory['query_sha256'], 'memory query_sha256')
    _text(memory['response_units'], 'memory response_units')
    _source_set(memory['source_set'], 'memory source_set')
    hours = memory['hours']
    _sequence(hours, 'memory hours')
    for h in hours:
        _number(h, 'memory hours', 0)
    if list(hours) != sorted(set(hours)):
        raise ValueError('memory hours must be sorted and unique')
    for key in ('values', 'dispersion', 'effective_count'):
        _sequence(memory[key], key, len(hours))
        _masked(memory[key], memory['mask'], key, minimum=None if key == 'values' else 0)
    if extra:
        _sequence(memory['reference'], 'memory reference', len(hours))
        _masked(memory['reference'], memory['reference_mask'], 'memory reference')
    _sequence(memory['donors'], 'donors')
    _sequence(memory['weights'], 'weights', len(hours))
    for row in memory['weights']:
        _sequence(row, 'native per-horizon weights', len(memory['donors']))
        for weight in row:
            _number(weight, 'donor weight', 0)
    origin = _stamp(record['request']['origin'])
    donors = set()
    for donor in memory['donors']:
        _keys(donor, 'record_id origin source_available_at outcome_available_at', 'donor')
        _text(donor['record_id'], 'donor record_id')
        if donor['record_id'] == record['record_id'] or donor['record_id'] in donors:
            raise ValueError('self or duplicate donor')
        donors.add(donor['record_id'])
        if not _stamp(donor['origin']) < origin:
            raise ValueError('donor origin is not past')
        if _stamp(donor['source_available_at']) > origin or _stamp(donor['outcome_available_at']) > origin:
            raise ValueError('donor evidence/outcome unavailable at query origin')
        if _stamp(donor['outcome_available_at']) < _stamp(donor['origin']):
            raise ValueError('donor outcome cannot predate its case origin')
    if any(memory['mask']) and not donors:
        raise ValueError('supported memory has no donors')


def validate_bundle(bundle: Bundle) -> dict:
    """Validate metadata without reading target files or certifying semantics."""
    m = bundle.manifest
    _keys(m['text'], 'encoder_revision tokenizer_revision dimension representation', 'text manifest')
    _keys(m['score'], 'protocol model_revision reference_id fields', 'score manifest')
    _keys(m['memory'], 'revision reference_id', 'memory manifest')
    _keys(m['numeric'], 'model_revision adapter_revision postprocess_revision', 'numeric manifest')
    for section in ('text', 'score', 'memory', 'numeric'):
        for key, value in m[section].items():
            if key not in ('dimension', 'fields'):
                _text(value, f'{section} {key}')
    if type(m['text']['dimension']) is not int or m['text']['dimension'] <= 0 or m['text']['representation'] not in ('tokens', 'pooled'):
        raise ValueError('invalid text dimension/representation')
    if tuple(m['score']['fields']) not in (('score', 'confidence'), ('score', 'confidence', 'lower', 'upper')):
        raise ValueError('unsupported score fields: no implicit legacy/calendar conversion')
    _keys(m['target_files'], ' '.join(SPLITS), 'target files')
    for descriptor in m['target_files'].values():
        _keys(descriptor, 'path sha256', 'target descriptor')
        _path(bundle.root, descriptor['path'])
        _hash(descriptor['sha256'], 'target hash')
    v = bundle.validation
    _keys(v, 'status semantic_acceptance bound_files', 'validation')
    if v['status'] != 'accepted' or v['semantic_acceptance'] is not True:
        raise ValueError('semantic acceptance receipt missing or rejected')
    if dict(v['bound_files']) != {name: m['files'][name] for name in FILES[:-1]}:
        raise ValueError('validation receipt bound file hash mismatch')
    if not bundle.records or set(bundle.records) != set(bundle.scores) or set(bundle.records) != set(bundle.memories):
        raise ValueError('record/score/memory membership mismatch')
    if dict(Counter(r['family'] for r in bundle.records.values())) != dict(m['family_counts']):
        raise ValueError('family counts mismatch')
    for sid, source in bundle.sources.items():
        try:
            _source(source, m)
            _path(bundle.root, source['encoding']['path'])
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f'{sid}: {exc}') from exc
    for rid, record in bundle.records.items():
        try:
            _record(record)
            _score(bundle.scores[rid], record, m)
            _memory(bundle.memories[rid], record, m)
            origin = _stamp(record['request']['origin'])
            for source in record['request']['texts']:
                actual = bundle.sources[source['source_id']]
                for key in ('text', 'issued_at', 'available_at'):
                    if actual[key] != source[key]:
                        raise ValueError(f'{source["source_id"]}: original source {key} mismatch')
                if _stamp(actual['available_at']) > origin or actual['availability_kind'] != record['request']['source_kind']:
                    raise ValueError('source availability mismatch')
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f'{rid}: {exc}') from exc
    s = bundle.splits
    _keys(s, 'members group_disjoint_families exposure_ledger final_test_targets_sealed', 'splits')
    _keys(s['members'], ' '.join(SPLITS), 'split members')
    _strings(s['group_disjoint_families'], 'group_disjoint_families')
    _sequence(s['exposure_ledger'], 'exposure_ledger')
    if s['final_test_targets_sealed'] is not True:
        raise ValueError('final targets must remain sealed in development loader')
    seen = set()
    group_splits = {}
    entities = {}
    for split in SPLITS:
        _strings(s['members'][split], 'split members')
        for rid in s['members'][split]:
            if rid in seen or rid not in bundle.records or bundle.records[rid]['split'] != split:
                raise ValueError(f'{rid}: split membership mismatch/overlap')
            seen.add(rid)
            record = bundle.records[rid]
            group = (record['family'], record['group_id'])
            if record['family'] in s['group_disjoint_families']:
                if group in group_splits and group_splits[group] != split:
                    raise ValueError(f'{rid}: group crosses splits')
                group_splits[group] = split
            entities.setdefault((record['family'], record['entity_id']), {}).setdefault(split, []).append(record)
    if seen != set(bundle.records):
        raise ValueError('split membership incomplete')
    for entry in s['exposure_ledger']:
        _keys(entry, 'record_ids purpose', 'exposure ledger entry')
        _strings(entry['record_ids'], 'exposure record IDs', nonempty=True)
        _text(entry['purpose'], 'exposure purpose')
        if set(entry['record_ids']) & set(s['members']['FINAL_TEST']):
            raise ValueError('previously exposed records cannot enter FINAL_TEST')
    for groups in entities.values():
        available = [name for name in SPLITS if name in groups]
        for earlier, later in zip(available, available[1:]):
            end = max(_stamp(r['target_times'][-1]) for r in groups[earlier])
            start = min(_stamp(r['request']['origin']) for r in groups[later])
            if end >= start:
                raise ValueError(f'{groups[later][0]["record_id"]}: earlier split labels cross later origin')
    return dict(schema='fixed-evidence-data-receipt-v1', status='metadata_validated',
        bundle_manifest_sha256=bundle.manifest_sha256, bound_files=dict(m['files']),
        family_counts=dict(m['family_counts']), records=len(bundle.records),
        semantic_receipt_accepted=True, semantics_independently_rechecked=False,
        feature_files_checked=False, targets_read=False)


def _selected(bundle, ids):
    _strings(ids, 'batch record IDs', nonempty=True)
    records = []
    for rid in ids:
        if rid not in bundle.records:
            raise ValueError(f'{rid}: unknown record')
        r = bundle.records[rid]
        if r['split'] not in bundle.allowed_splits:
            raise PermissionError(f'{rid}: split access denied')
        records.append(r)
    # Keep native groups complete. Bucket different variable counts instead of
    # introducing fake channels into Chronos cross-variable attention.
    if len({len(r['variable_ids']) for r in records}) != 1:
        raise ValueError('batch requires equal variable counts; bucket complete groups')
    return records


def _encoding(bundle, source):
    enc = source['encoding']
    raw = _read(bundle.root, enc['path'], enc['sha256'])
    value = np.load(io.BytesIO(raw), allow_pickle=False)
    if not isinstance(value, np.ndarray) or tuple(value.shape) != tuple(enc['shape']) or str(value.dtype) != enc['dtype']:
        raise ValueError(f'{source["source_id"]}: encoding shape/dtype mismatch')
    mask = np.array(source['token_mask'], dtype=bool)
    if not np.isfinite(value[mask]).all():
        raise ValueError(f'{source["source_id"]}: nonfinite visible text encoding')
    safe = np.where(mask[:, None], value, 0).astype(np.float32)
    if not np.isfinite(safe).all():
        raise ValueError(f'{source["source_id"]}: nonfinite text after dtype conversion')
    return torch.from_numpy(safe)


def build_evidence(bundle: Bundle, ids: list[str]) -> EvidenceBatch:
    records = _selected(bundle, ids)
    b, v = len(records), len(records[0]['variable_ids'])
    l = max(len(r['history_times']) for r in records)
    t = max(len(r['target_times']) for r in records)
    n = max(1, max(sum(bundle.sources[s['source_id']]['encoding']['shape'][0]
                       for s in r['request']['texts']) for r in records))
    k = max(1, max(len(bundle.memories[r['record_id']]['hours']) for r in records))
    zeros = torch.zeros
    context, context_mask = zeros(b,v,l), zeros(b,v,l,dtype=torch.bool)
    history_times, history_mask = zeros(b,l,dtype=torch.float64), zeros(b,l,dtype=torch.bool)
    origins = torch.tensor([_seconds(r['request']['origin']) for r in records], dtype=torch.float64)
    target_times, target_mask = zeros(b,t,dtype=torch.float64), zeros(b,t,dtype=torch.bool)
    leads = zeros(b,t,dtype=torch.float64)
    text = zeros(b,n,bundle.manifest['text']['dimension'])
    text_mask, available_at = zeros(b,n,dtype=torch.bool), zeros(b,n,dtype=torch.float64)
    score_values, score_status = zeros(b,t,len(bundle.manifest['score']['fields'])), zeros(b,t,dtype=torch.long)
    reference, reference_mask = zeros(b,t), zeros(b,t,dtype=torch.bool)
    memory, memory_times = zeros(b,k), zeros(b,k,dtype=torch.float64)
    memory_mask, dispersion, effective_count = zeros(b,k,dtype=torch.bool), zeros(b,k), zeros(b,k)
    memory_reference, memory_reference_mask = zeros(b,k), zeros(b,k,dtype=torch.bool)
    documents, source_sets = [], []
    for i, r in enumerate(records):
        nl, nt = len(r['history_times']), len(r['target_times'])
        cm = torch.tensor(r['context_mask'], dtype=torch.bool)
        context[i,:,-nl:] = torch.tensor([[0 if x is None else x for x in row] for row in r['context']])
        context_mask[i,:,-nl:] = cm
        history_times[i,-nl:] = torch.tensor([_seconds(x) for x in r['history_times']], dtype=torch.float64)
        history_mask[i,-nl:] = True
        target_times[i,:nt] = torch.tensor([_seconds(x) for x in r['target_times']], dtype=torch.float64)
        target_mask[i,:nt] = True
        leads[i,:nt] = (target_times[i,:nt]-origins[i])/3600
        doc, sets, cursor = [None]*n, [None]*n, 0
        for src in r['request']['texts']:
            s = bundle.sources[src['source_id']]
            features = _encoding(bundle, s)
            size = features.shape[0]
            text[i,cursor:cursor+size] = features
            text_mask[i,cursor:cursor+size] = torch.tensor(s['token_mask'])
            available_at[i,cursor:cursor+size] = _seconds(s['available_at'])
            doc[cursor:cursor+size] = [s['source_id']]*size
            sets[cursor:cursor+size] = [s['source_set']]*size
            cursor += size
        documents.append(tuple(doc)); source_sets.append(tuple(sets))
        s = bundle.scores[r['record_id']]
        score_values[i,:nt] = torch.tensor([[0 if x is None else x for x in row] for row in s['values']])
        score_status[i,:nt] = torch.tensor([STATUS[x] for x in s['status']])
        reference[i,:nt] = torch.tensor([0 if x is None else x for x in s['reference']])
        reference_mask[i,:nt] = torch.tensor(s['reference_mask'])
        m = bundle.memories[r['record_id']]; nr = len(m['hours'])
        if nr:
            memory[i,:nr] = torch.tensor([0 if x is None else x for x in m['values']])
            memory_times[i,:nr] = torch.tensor(m['hours'], dtype=torch.float64)
            memory_mask[i,:nr] = torch.tensor(m['mask'])
            dispersion[i,:nr] = torch.tensor([0 if x is None else x for x in m['dispersion']])
            effective_count[i,:nr] = torch.tensor([0 if x is None else x for x in m['effective_count']])
            if 'reference' in m:
                memory_reference[i,:nr] = torch.tensor([0 if x is None else x for x in m['reference']])
                memory_reference_mask[i,:nr] = torch.tensor(m['reference_mask'])
    for name, tensor in [('context', context), ('score', score_values), ('reference', reference),
                         ('memory', memory), ('dispersion', dispersion), ('effective_count', effective_count),
                         ('memory_reference', memory_reference)]:
        if not torch.isfinite(tensor).all():
            raise ValueError(f'{ids}: nonfinite {name} after float32 conversion')
    identity = _freeze(dict(bundle_manifest_sha256=bundle.manifest_sha256,
        record_ids=list(ids), input_sha256=[r['input_sha256'] for r in records],
        text=bundle.manifest['text'], numeric=bundle.manifest['numeric']))
    return EvidenceBatch(tuple(ids), tuple(tuple(r['variable_ids']) for r in records),
        tuple(r['family'] for r in records), context, context_mask, history_times, history_mask,
        origins, target_times, target_mask, leads, torch.arange(b)[:,None].expand(b,v).clone(),
        text, text_mask, tuple(documents), tuple(source_sets), available_at,
        score_values, score_status, reference, reference_mask, tuple(bundle.scores[rid] for rid in ids),
        memory, memory_times, memory_mask, dispersion, effective_count,
        memory_reference, memory_reference_mask, tuple(bundle.memories[rid] for rid in ids), identity)


def build_batch(bundle: Bundle, ids: list[str]) -> tuple[EvidenceBatch, TrainTargets]:
    targets = TargetStore(bundle).get(ids)
    return build_evidence(bundle, ids), targets


class TargetStore:
    """Label-only FIT/TUNE snapshot; never passed to inference or numeric caches.

    Each accessed split is hash-checked and parsed once. Returned tensors are
    fresh, and the underlying rows are immutable. Call verify at checkpoint
    boundaries; get deliberately keeps its original bytes if disk files change.
    A new run/resume must create a new store from a freshly loaded bundle.
    """
    def __init__(self, bundle: Bundle, *, splits=('FIT','TUNE')):
        _strings(splits, 'target store splits', nonempty=True)
        if not set(splits) <= {'FIT','TUNE'}:
            raise PermissionError('FINAL_TEST targets are sealed; no development override')
        self.bundle = bundle
        self.splits = tuple(splits)
        self._rows = {}

    def get(self, ids: list[str]) -> TrainTargets:
        records = _selected(self.bundle, ids)
        if any(r['split'] not in self.splits for r in records):
            raise PermissionError('target store split access denied; FINAL_TEST remains sealed')
        for split in sorted(set(r['split'] for r in records)):
            if split not in self._rows:
                descriptor = self.bundle.manifest['target_files'][split]
                rows = _index(_read(self.bundle.root, descriptor['path'], descriptor['sha256']), 'record_id', 'targets')
                if set(rows) != set(self.bundle.splits['members'][split]):
                    raise ValueError(f'{split}: target membership mismatch')
                self._rows[split] = _freeze(rows)
        targets = {r['record_id']: self._rows[r['split']][r['record_id']] for r in records}
        return _target_tensors(records, targets, ids)

    def verify(self):
        """Recheck accessed files against the original manifest, without parsing."""
        for split in self._rows:
            descriptor = self.bundle.manifest['target_files'][split]
            _read(self.bundle.root, descriptor['path'], descriptor['sha256'])

    def rows(self, ids):
        """Validated copies in source precision for the independent evaluator."""
        self.get(ids)
        return [_plain(self._rows[self.bundle.records[rid]['split']][rid]) for rid in ids]


def _target_tensors(records, targets, ids):
    values = torch.zeros(len(records), len(records[0]['variable_ids']),
                         max(len(r['target_times']) for r in records))
    masks = torch.zeros_like(values, dtype=torch.bool)
    for i, record in enumerate(records):
        rid = record['record_id']; y = targets[rid]
        _keys(y, 'record_id target_times values mask', f'{rid} targets')
        if tuple(y['target_times']) != tuple(record['target_times']):
            raise ValueError(f'{rid}: target_times mismatch')
        _sequence(y['values'], f'{rid} targets', len(record['variable_ids']))
        _sequence(y['mask'], f'{rid} target mask', len(record['variable_ids']))
        nt = len(record['target_times'])
        for v, (row, mask) in enumerate(zip(y['values'], y['mask'])):
            _sequence(row, f'{rid} target values', nt)
            _masked(row, mask, f'{rid} targets')
            values[i,v,:nt] = torch.tensor([0 if x is None else x for x in row])
            masks[i,v,:nt] = torch.tensor(mask)
    if not torch.isfinite(values).all():
        raise ValueError(f'{ids}: nonfinite targets after float32 conversion')
    return TrainTargets(values, masks, tuple(ids))
