"""Target-free evaluation packages and explicit, fail-closed experiment contracts.

This module prepares experiments. It does not train a model, invoke a scorer,
deserialize outcome arrays, or grant permission to run a final evaluation.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import copy
import hashlib
import json
import math
from pathlib import Path


def dt(value):
    from datetime import datetime, timezone
    result = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if result.tzinfo is None:
        raise ValueError('timezone missing')
    return result.astimezone(timezone.utc)


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def jsonl(path):
    with Path(path).open() as stream:
        for line in stream:
            yield json.loads(line)


def validate_record(record):
    allowed = {'record_id', 'family', 'entity_id', 'group_id', 'split', 'origin',
               'target_times', 'target_available_at', 'history', 'text_refs',
               'source_kind', 'exposure', 'limitations', 'task_key'}
    if set(record) - allowed:
        raise ValueError('unexpected input field or label')
    for name in ('record_id', 'family', 'entity_id', 'group_id', 'source_kind', 'exposure'):
        if not isinstance(record.get(name), str) or not record[name]:
            raise ValueError('missing identity ' + name)
    if record['split'] not in ('FIT', 'TUNE', 'FINAL_TEST_CANDIDATE'):
        raise ValueError('unknown split')
    origin = dt(record['origin'])
    times = [dt(t) for t in record['target_times']]
    if not times or times != sorted(set(times)) or times[0] < origin:
        raise ValueError('invalid target grid')
    if dt(record['target_available_at']) < times[-1]:
        raise ValueError('target availability precedes target')
    history_times = []
    for item in record['history']:
        if set(item) != {'time', 'available_at', 'value'}:
            raise ValueError('unexpected history field or label')
        t, available = dt(item['time']), dt(item['available_at'])
        if t > available or available > origin or not math.isfinite(item['value']):
            raise ValueError('future or nonfinite history')
        history_times.append(t)
    if not history_times or history_times != sorted(set(history_times)):
        raise ValueError('empty or nonunique history')
    seen = set()
    for ref in record['text_refs']:
        if set(ref) != {'source_id', 'issued_at', 'available_at'}:
            raise ValueError('unexpected text reference field')
        if ref['source_id'] in seen:
            raise ValueError('duplicate source; duplicate probes must be separate')
        seen.add(ref['source_id'])
        if dt(ref['issued_at']) > dt(ref['available_at']) or dt(ref['available_at']) > origin:
            raise ValueError('future text')


def check_separation(train, evaluation):
    """Block target-window leakage, including renamed IDs and reused storms."""
    ids, groups, last_available, targets = set(), set(), {}, defaultdict(set)
    for r in train:
        ids.add(r['record_id'])
        key = (r['family'], r['entity_id'])
        groups.add((r['family'], r['group_id']))
        targets[key].update(r['target_times'])
        last_available[key] = max(last_available.get(key, dt(r['target_available_at'])), dt(r['target_available_at']))
    for r in evaluation:
        key = (r['family'], r['entity_id'])
        if r['record_id'] in ids:
            raise ValueError('record overlap ' + r['record_id'])
        if r['family'] in ('NHC', 'CAF') and (r['family'], r['group_id']) in groups:
            raise ValueError('storm/scenario group overlap ' + r['record_id'])
        if targets[key].intersection(r['target_times']) or (key in last_available and last_available[key] > dt(r['origin'])):
            raise ValueError('training target overlap ' + r['record_id'])


def compile_arms():
    names = ['NAIVE', 'CHRONOS2_NATIVE', 'SHARED_BASE', 'NUMERIC_STRONG', 'ORDINARY_ESM',
             'TIME_ESM', 'FULL', 'DOUBLECAST', 'NO_A', 'NO_B', 'NO_C', 'NO_U',
             'NO_TIME_QUERY', 'NO_E', 'NO_S', 'NO_M', 'SOURCE_BALANCED', 'AMPLITUDE_ONLY',
             'SIMPLE_RELIABILITY', 'DROP_ALL_NEW', 'DROP_E', 'MISMATCH_E', 'MISMATCH_S',
             'MISMATCH_M', 'DUPLICATE_VERIFIED', 'MISSINGNESS', 'PARAM_DIAGNOSTICS']
    probes = set(names[19:]); result = []
    for name in names:
        a = dict(arm_id=name, schema_version=1, views=dict(E=True, S=True, M=True),
                 modules=dict(A=True, B=True, C=True, F=True, U=True),
                 time_queries=True, physical_time_metadata=True, advice_loss=True,
                 legacy_postprocess=True, shared_quantile_ordering='median_anchored',
                 retrain=name not in probes | {'NAIVE', 'CHRONOS2_NATIVE', 'SHARED_BASE'},
                 seeds=[17, 29, 43], upstream='one_authenticated_fixed_E_S_M_snapshot',
                 initialization='fresh_common_base', selection_split='TUNE',
                 hyperparameters='INHERIT_SELECTED_FULL', status='AWAITING_MODEL_AND_BINDINGS')
        if name in {'NAIVE', 'CHRONOS2_NATIVE', 'NUMERIC_STRONG'}:
            a['views'] = dict(E=False, S=False, M=False)
            a['modules'] = dict.fromkeys('ABCFU', False)
            a.update(legacy_postprocess=False, advice_loss=False, time_queries=False)
        if name == 'SHARED_BASE':
            a['modules'] = dict.fromkeys('ABCFU', False)
            a.update(advice_loss=False, time_queries=False)
        if name in {'ORDINARY_ESM', 'TIME_ESM'}:
            for m in 'ABCU': a['modules'][m] = False
            a['advice_loss'] = False
            a['time_queries'] = name == 'TIME_ESM'
        if name in {'NO_A', 'NO_B', 'NO_C', 'NO_U'}:
            a['modules'][name[3:]] = False
        if name == 'NO_A': a['canonicalization'] = 'disabled_keep_source_metadata'
        if name == 'NO_B': a['response'] = dict(amplitude=1., time_warp='identity')
        if name == 'NO_C':
            a['modules']['U'] = False
            a.update(advice_loss=False, reliability='equal_r_zero_u')
        if name == 'NO_U': a['tail_scales'] = [1., 1.]
        if name == 'NO_TIME_QUERY': a['time_queries'] = False
        if name in {'NO_E', 'NO_S', 'NO_M'}: a['views'][name[-1]] = False
        if name == 'SOURCE_BALANCED': a['A_replacement'] = 'equal_verified_source_group_weights'
        if name == 'AMPLITUDE_ONLY': a['B_replacement'] = 'amplitude_only_identity_warp'
        if name == 'SIMPLE_RELIABILITY': a['C_U_replacement'] = 'H_only_gate_dual_tail_keep_advice'
        if name in probes:
            a.update(initialization='frozen_FULL_checkpoint', probe=name,
                     selection_split=None, hyperparameters='NONE_no_refit', minimum_gate='G4')
        else:
            a['minimum_gate'] = 'G2' if name in {'FULL', 'ORDINARY_ESM', 'NUMERIC_STRONG'} else 'G3'
        if not a['retrain'] and name not in probes:
            a.update(seeds=['deterministic'], initialization='fixed_reference', minimum_gate='G4')
        if name == 'DOUBLECAST':
            a.update(backend='external_author_code', modules=None, hyperparameters='EXTERNAL_MATCHED_PROTOCOL',
                     status='AWAITING_EXTERNAL_COMPATIBILITY_AUDIT', budget='separate')
        if name == 'DUPLICATE_VERIFIED': a['multiplicities'] = [1, 2, 4]
        if name == 'MISSINGNESS':
            a['conditions'] = ['E_missing', 'S_unknown', 'S_valid_neutral', 'M_unsupported']
        result.append(a)
    return result


def signature(r):
    return tuple(round((dt(t) - dt(r['origin'])).total_seconds()/3600, 6) for t in r['target_times'])


def probe_pairs(queries, donors):
    """Deterministic mismatches, with receiver metadata kept by the runtime.

    Single-series tasks may use an earlier, nonoverlapping event at least
    32 days old. Other families require a different storm/state/scenario.
    Missing donors are explicit exclusions, never implicit future fallbacks.
    """
    pools = defaultdict(list)
    for donor in donors:
        pools[(donor['family'], donor.get('task_key', donor['family']), signature(donor))].append(donor)
    pairs = []
    for q in queries:
        candidates = []
        query_sources = {t['source_id'] for t in q['text_refs']}
        for d in pools[(q['family'], q.get('task_key', q['family']), signature(q))]:
            if d['record_id'] == q['record_id'] or not q['text_refs'] or len(d['text_refs']) < len(q['text_refs']): continue
            if dt(d['target_available_at']) > dt(q['origin']): continue
            if d['group_id'] == q['group_id']:
                if q['family'] not in ('BTC', 'TimeMMD') or (dt(q['origin'])-dt(d['target_available_at'])).days < 32: continue
            if query_sources.intersection(t['source_id'] for t in d['text_refs']): continue
            if any(dt(t['available_at']) > dt(q['origin']) for t in d['text_refs']): continue
            candidates.append(d)
        candidates.sort(key=lambda d: hashlib.sha256((q['record_id']+'|'+d['record_id']).encode()).hexdigest())
        donor = candidates[0] if candidates else None
        pairs.append(dict(record_id=q['record_id'], donor_id=donor['record_id'] if donor else None,
                          status='input_pair_ready_binding_validation_pending' if donor else 'excluded_no_eligible_donor',
                          preserve=['receiver_timing', 'receiver_counts', 'receiver_masks'],
                          required_binding_check='S_M_support_and_shape_equal; no silent padding_or_broadcast'))
    return pairs


def payload_shape(value):
    if isinstance(value, list):return tuple(payload_shape(v) for v in value)
    if isinstance(value, dict):return {k:payload_shape(v) for k,v in value.items()}
    if value is None or type(value) in (str,bool,int,float):return 'scalar'
    raise ValueError('JSON payload required; adapt arrays/tensors explicitly before applying probes')


def apply_probe(state, name, *, donor=None, multiplicity=1, condition=None, neutral_score_payload=None):
    """Small runtime contract on already bound view payloads; never re-encodes."""
    out = copy.deepcopy(state)
    if name in ('DROP_ALL_NEW', 'DROP_E'):
        for view in ('E', 'S', 'M') if name == 'DROP_ALL_NEW' else ('E',):
            out['masks'][view] = [False] * len(out['masks'][view])
        if name == 'DROP_ALL_NEW':
            out['U_scales'] = [1., 1.]
            out['force_delta_H_zero'] = True
    elif name.startswith('MISMATCH_'):
        view = name[-1]
        if donor is None or donor['masks'][view] != out['masks'][view] or payload_shape(donor[view]) != payload_shape(out[view]):
            raise ValueError('mismatch requires authenticated donor and equal support/shape')
        out[view] = copy.deepcopy(donor[view])
    elif name == 'DUPLICATE_VERIFIED':
        if multiplicity not in (1, 2, 4) or 'verified_source_keys' not in out:
            raise ValueError('verified source keys and fixed multiplicity required')
        # Per-view keys include identity, representation, time and reference.
        for view in ('E', 'S', 'M'):
            keys = out['verified_source_keys'][view]
            if len(keys) != len(out[view]) or any(not k for k in keys):
                raise ValueError('unknown source identity cannot be treated as duplicate')
            out[view] *= multiplicity
            out['masks'][view] *= multiplicity
            out['verified_source_keys'][view] *= multiplicity
            if 'view_metadata' in out:
                if len(out['view_metadata'][view])*multiplicity != len(out[view]):
                    raise ValueError('unaligned duplicate metadata')
                out['view_metadata'][view] *= multiplicity
    elif name == 'MISSINGNESS':
        missing = {'E_missing':'E','S_unknown':'S','M_unsupported':'M'}
        if condition in missing:
            view=missing[condition];out['masks'][view]=[False]*len(out['masks'][view])
        elif condition == 'S_valid_neutral':
            if not any(out['masks']['S']):
                raise ValueError('neutral intervention requires existing valid S support')
            if neutral_score_payload is None or payload_shape(neutral_score_payload)!=payload_shape(out['S']):
                raise ValueError('neutral score requires separately bound neutral payload of same shape')
            out['S']=copy.deepcopy(neutral_score_payload)
        else:raise ValueError('unknown missingness condition')
    else:
        raise ValueError('probe requires model-specific implementation: ' + name)
    return out


def write_pack(output, records, sources, targets, dependencies, donors, notes):
    output = Path(output)
    if output.exists(): raise FileExistsError('refusing overwrite: ' + str(output))
    ids = [r['record_id'] for r in records]
    if len(ids) != len(set(ids)) or set(ids) != set(targets):
        raise ValueError('record/target identity mismatch')
    for r in records:
        validate_record(r)
        for ref in r['text_refs']:
            if ref['source_id'] not in sources: raise ValueError('missing text source')
    dependency_hashes = {str(Path(p).resolve()):sha(p) for p in sorted(set(map(Path, dependencies)))}
    targets = copy.deepcopy(targets)
    for locator in targets.values():
        if not locator.get('path'):
            raise ValueError('target source not authenticated')
        locator['path'] = str(Path(locator['path']).resolve())
        if locator['path'] not in dependency_hashes:
            raise ValueError('target source not authenticated')
    output.mkdir(parents=True)
    for name, items in [('RECORDS', records), ('SOURCES', [sources[k] for k in sorted(sources)]),
                        ('SEALED_TARGET_INDEX', [dict(record_id=k, **targets[k]) for k in ids]),
                        ('PROBE_PAIRS', probe_pairs(records, donors))]:
        with (output/(name+'.jsonl')).open('x') as stream:
            for item in items: stream.write(canonical(item)+'\n')
    (output/'arms').mkdir()
    for arm in compile_arms(): dump(output/'arms'/(arm['arm_id']+'.json'), arm)
    counts = Counter(r['family']+':'+r['split'] for r in records)
    manifest = dict(schema_version=1, status='PREPARED_INPUTS_NOT_APPROVED_FOR_FINAL_RUN',
                    records=len(records), counts=dict(sorted(counts.items())),
                    outcome_values_deserialized=False, model_training_started=False, api_calls=0,
                    final_test_status='candidate_requires_exposure_and_training_delivery_attestation',
                    dependencies=dependency_hashes, notes=notes,
                    outputs={str(p.relative_to(output)):sha(p) for p in sorted(output.rglob('*')) if p.is_file()})
    dump(output/'MANIFEST.json', manifest)
    return manifest


def verify_pack(output):
    output = Path(output); manifest = json.loads((output/'MANIFEST.json').read_text())
    for name, expected in manifest['outputs'].items():
        if sha(output/name) != expected: raise ValueError('output hash mismatch ' + name)
    for path, expected in manifest['dependencies'].items():
        if sha(path) != expected: raise ValueError('source hash mismatch ' + path)
    records = list(jsonl(output/'RECORDS.jsonl'))
    sources = {r['source_id'] for r in jsonl(output/'SOURCES.jsonl')}
    targets = list(jsonl(output/'SEALED_TARGET_INDEX.jsonl'))
    ids = [r['record_id'] for r in records]
    if len(set(ids)) != len(ids) or set(ids) != {r['record_id'] for r in targets} or len(targets) != len(ids):
        raise ValueError('record/target identity mismatch')
    for r in records:
        validate_record(r)
        if not {t['source_id'] for t in r['text_refs']} <= sources: raise ValueError('missing source')
    counts = dict(sorted(Counter(r['family']+':'+r['split'] for r in records).items()))
    if counts != manifest['counts'] or len(records) != manifest['records']:
        raise ValueError('manifest count mismatch')
    return dict(status='PASS', records=len(records), counts=counts,
                source_hashes=len(manifest['dependencies']), arm_configs=27, labels_loaded=False)


def preflight(manifest, arm, readiness):
    """Report missing prerequisites; a caller-supplied bool is never a run permit."""
    reasons = []
    for key, reason in [('G3_STRONG_DEV', 'G3_STRONG_DEV_missing'),
                        ('fixed_upstream_bindings', 'fixed_upstream_bindings_missing'),
                        ('model_backend', 'model_backend_missing')]:
        if not readiness.get(key): reasons.append(reason)
    if readiness.get('split') == 'FINAL_TEST':
        for key in ('ALL_ARMS_FROZEN', 'training_delivery_disjoint', 'exposure_attestation'):
            if not readiness.get(key): reasons.append(key+'_missing')
    # This preparer intentionally never dispatches a model job. Future runners
    # must authenticate all referenced receipts, not trust this display helper.
    reasons.append('execution_not_implemented_in_preparation_cli')
    return reasons
