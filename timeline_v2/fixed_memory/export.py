"""Current-schema memory bindings plus complete independent numerical audit."""
from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import numpy as np
import torch

from scripts.forecast_prompt_search import digest
from timeline_v2.fixed_evidence.data import _memory, _seconds
from .features import feature_path, load_features
from .geometry import align_curve, outcome_available_at, pool_key, prefix_split, source_available_at
from .learn import (grouped_records, prepare_group, snapshot_available, load_model,
                    memory_forward, tensor_batch, training_protocol)
from .source import code_pins, load_sources, rows, sha, unique, verify_pins, write_json
from .runtime import guard_runtime


def make_binding(record, feature, result, donors, *, revision, reference_id, query_hash):
    mask = np.asarray(result['mask'], bool)
    def masked(value):
        return [float(v) if valid else None for v, valid in zip(value, mask)]
    scale = float(feature['scale'])
    median = feature['base_q'][len(feature['base_q'])//2]
    return dict(record_id=record['record_id'], input_sha256=record['input_sha256'],
        memory_revision=revision, query_id=record['record_id'], query_sha256=query_hash,
        reference_id=reference_id, response_units='original_target_units', binding_status='accepted',
        source_set=sorted({s['source_id'] for s in record['request']['texts']}),
        hours=record['request']['forecast_offsets_hours'],
        values=masked(result['memory']*scale), mask=mask.tolist(),
        dispersion=masked(result['dispersion']*scale), effective_count=masked(result['effective_count']),
        weights=np.asarray(result['weights']).tolist(), donors=donors,
        reference=median.tolist(), reference_mask=[True]*len(mask))


def validate_weights(row):
    w = np.asarray(row['weights'], np.float64).reshape(len(row['mask']), len(row['donors']))
    m = np.asarray(row['mask'], bool)
    if not np.isfinite(w).all() or np.any(w < 0) or not np.allclose(w.sum(1), m.astype(float), rtol=0, atol=2e-6):
        raise ValueError('memory weight sum or finite/nonnegative constraint failed')


def donor_descriptor(r):
    return dict(record_id=r['record_id'], origin=r['request']['origin'],
                source_available_at=source_available_at(r), outcome_available_at=outcome_available_at(r))


def query_hash(record, snapshot, feature_receipt, donors, protocol_hash):
    return digest(dict(record=digest(record), checkpoint=snapshot.get('checkpoint_sha256'),
        available_at=snapshot['available_at'], feature=feature_receipt, donors=donors,
        training_protocol=protocol_hash))


def write_rows(path, values):
    path = Path(path); temp = path.with_suffix('.partial')
    with temp.open('w') as stream:
        for value in values:
            stream.write(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)+'\n')
    if path.exists():
        if sha(path) != sha(temp):
            raise ValueError('immutable output differs: '+str(path))
        temp.unlink()
    else:
        temp.rename(path)


def load_snapshots(source, output):
    output = Path(output)
    guard_runtime(source.root, output)
    protocol = json.loads((output/'TRAINING_PROTOCOL.json').read_text())
    if protocol != training_protocol(source, output, protocol['config']):
        raise ValueError('training protocol drift')
    saved = json.loads((output/'SNAPSHOTS.json').read_text())
    if saved['protocol_sha256'] != digest(protocol):
        raise ValueError('snapshot manifest protocol differs')
    snapshots = saved['snapshots']
    if set(snapshots) != set(grouped_records(source)):
        raise ValueError('snapshot membership differs')
    for group, snapshot in snapshots.items():
        if (snapshot['protocol_sha256'] != digest(protocol) or snapshot['group'] != group
                or snapshot != json.loads((output/'snapshots'/(digest(group)+'.json')).read_text())):
            raise ValueError('snapshot receipt differs')
        load_model(output, snapshot)
    return protocol, snapshots


def coverage_summary(bindings, coverage, source):
    records = {r['record_id']: r for r in source.records}
    totals = defaultdict(Counter)
    for row in bindings:
        r = records[row['record_id']]; key = r['family']+'/'+r['split']
        totals[key].update(records=1, supported_records=int(any(row['mask'])),
            fully_supported_records=int(all(row['mask'])), points=len(row['mask']), supported_points=sum(row['mask']))
    return dict(by_family_split={k: dict(v) for k, v in sorted(totals.items())},
                states=dict(Counter(r['state'] for r in coverage)))


def export_memory(source, features, snapshots, output):
    output = Path(output)
    protocol, checked = load_snapshots(source, output)
    if snapshots != checked:
        raise ValueError('unbound snapshots')
    config = protocol['config']; protocol_hash = digest(protocol)
    feature_manifest = json.loads((output/'FEATURES.json').read_text())
    reference_identity = next(iter(source.references.values()))['model_identity']
    revision = 'fixed-memory-20260924-v2-'+protocol_hash[:12]
    reference_id = 'chronos2-native-'+digest(reference_identity)[:24]
    manifest = dict(schema='fixed-memory-component-v1', memory=dict(revision=revision, reference_id=reference_id),
        status='EXPORTED_PENDING_INDEPENDENT_AUDIT', repo_root=str(source.root),
        family_counts=dict(Counter(r['family'] for r in source.records)),
        families=sorted({r['family'] for r in source.records}),
        records=len(source.records), tune_targets_read=False, final_test_read=False, paid_api_calls=0,
        publication_time_certified=False, outcome_availability='complete_target_grid_plus_one_native_interval_proxy',
        full_architecture_ready=False, score_component_accepted=False)
    bindings, coverage = [], []
    torch.set_num_threads(4)
    for group, records in grouped_records(source).items():
        snapshot = snapshots[group]
        packed, neighbors, _, _ = prepare_group(records, features, source.targets, config['top_k'])
        active = [i for i, r in enumerate(records) if snapshot_available(snapshot, r['request']['origin'])]
        model = load_model(output, snapshot)
        predictions = {}
        if active:
            with torch.inference_mode():
                for start in range(0, len(active), 64):
                    ids = active[start:start+64]
                    result = memory_forward(model, tensor_batch(packed, ids))
                    for j, i in enumerate(ids):
                        predictions[i] = {k: v[j].numpy().copy() for k, v in result.items()}
        for i, r in enumerate(records):
            rid = r['record_id']; f = features[rid]; h = len(f['hours'])
            if i in predictions:
                chosen = [int(c) for c in neighbors[i] if c >= 0]
                donors = [donor_descriptor(records[c]) for c in chosen]
                result = predictions[i]
                result['weights'] = result['weights'][:, :len(chosen)]
                state = ('missing_query_text' if not bool(f['text_present']) else
                         'supported' if result['mask'].any() else 'no_legal_supported_donors')
            else:
                donors = []
                result = dict(memory=np.zeros(h), dispersion=np.zeros(h), effective_count=np.zeros(h),
                              mask=np.zeros(h, bool), weights=np.zeros((h, 0)))
                state = ('warmup_model_not_yet_available' if snapshot['status'] == 'trained'
                         else 'snapshot_unavailable')
            qhash = query_hash(r, snapshot, feature_manifest['features'][rid], donors, protocol_hash)
            row = make_binding(r, f, result, donors, revision=revision, reference_id=reference_id, query_hash=qhash)
            _memory(row, r, manifest); validate_weights(row)
            bindings.append(row)
            coverage.append(dict(record_id=rid, family=r['family'], split=r['split'], group=group,
                state=state, snapshot_available_at=snapshot['available_at'],
                checkpoint_sha256=snapshot.get('checkpoint_sha256'),
                query_text_present=bool(f['text_present']), score_similarity_available=False,
                reference_sha256=source.references[rid]['reference_sha256'],
                supported_points=sum(row['mask']), points=h, donors=len(donors)))
        print(json.dumps(dict(stage='export', group=group, records=len(records), usable_snapshot_queries=len(active))), flush=True)
    bindings.sort(key=lambda r: r['record_id']); coverage.sort(key=lambda r: r['record_id'])
    write_rows(output/'MEMORY.jsonl', bindings); write_rows(output/'COVERAGE.jsonl', coverage)
    manifest['coverage'] = coverage_summary(bindings, coverage, source)
    manifest['files'] = {name: sha(output/name) for name in
        ('MEMORY.jsonl', 'COVERAGE.jsonl', 'INPUTS.json', 'FEATURES.json', 'RUNTIME.json', 'TRAINING_PROTOCOL.json', 'SNAPSHOTS.json')}
    manifest['export_code_pins'] = code_pins(source.root,
        ['timeline_v2/fixed_memory/export.py', 'timeline_v2/fixed_memory/recovery.py',
         'timeline_v2/fixed_memory/runtime.py', 'scripts/prepare_fixed_memory.py'])
    verify_pins(source.pins)
    write_json(output/'MEMORY_MANIFEST.json', manifest)
    return manifest


def audit_response(row, record, feature, record_map, features, targets, *, reduction_width=16):
    """Reconstruct physical means, dispersion and group ESS from saved weights."""
    h, k = len(row['hours']), len(row['donors'])
    w = np.asarray(row['weights'], np.float64).reshape(h, k)
    curves, supports, groups = [], [], []
    for donor in row['donors']:
        d = record_map[donor['record_id']]; df = features[d['record_id']]
        if (d['split'] != 'FIT' or pool_key(d) != pool_key(record) or not bool(df['text_present'])
                or d['family'] == 'NHC' and d['entity_id'] == record['entity_id']
                or donor != donor_descriptor(d)):
            raise ValueError('donor split/group/provenance mismatch')
        target = targets[d['record_id']]
        values = np.asarray([0 if v is None else v for v in target['values'][0]], np.float32)
        residual = (values-df['base_q'][len(df['base_q'])//2])/df['scale']
        curve, mask = align_curve(df['hours'], residual, target['mask'][0], row['hours'])
        curves.append(curve); supports.append(mask)
        groups.append(d['entity_id'] if d['family'] == 'NHC' else d['record_id'])
    m = np.asarray(row['mask'], bool)
    if not k:
        if m.any():
            raise ValueError('no supported donors')
        return
    support = np.asarray(supports).T
    if not np.array_equal(m, support.any(1)) or np.any(w[~support] != 0):
        raise ValueError('gap/extrapolation or donor support mismatch')
    # Reconstruct from saved donor outcomes and weights, using the declared
    # CPU float32 arithmetic of the existing memory. Float64 cancellation near
    # zero can disagree beyond a relative tolerance despite identical inputs.
    # Keep the original padded top-k reduction width for exact accumulation.
    width = reduction_width
    if width < k:
        raise ValueError('saved donors exceed original reduction width')
    values32 = torch.zeros((h, width), dtype=torch.float32)
    weights32 = torch.zeros_like(values32)
    values32[:, :k] = torch.tensor(np.asarray(curves).T, dtype=torch.float32)
    weights32[:, :k] = torch.tensor(w, dtype=torch.float32)
    mean32 = (weights32*values32).sum(1)
    variance32 = (weights32*(values32-mean32[:, None]).square()).sum(1)
    dispersion = ((variance32+1e-12).sqrt()-1e-6).numpy()*float(feature['scale'])
    mean = mean32.numpy()*float(feature['scale'])
    masses = np.stack([w[:, np.asarray(groups) == g].sum(1) for g in sorted(set(groups))], axis=1)
    count = 1/np.maximum((masses**2).sum(1), 1e-8)
    for name, expected in [('values', mean), ('dispersion', dispersion), ('effective_count', count)]:
        actual = np.asarray([np.nan if v is None else v for v in row[name]])
        if not np.allclose(actual[m], expected[m], rtol=8e-6, atol=1e-4):
            raise ValueError('reconstructed '+name+' differs: '+row['record_id'])


def audit_memory(output):
    output = Path(output)
    manifest = json.loads((output/'MEMORY_MANIFEST.json').read_text())
    verify_pins({str(output/name): h for name, h in manifest['files'].items()})
    verify_pins(manifest['export_code_pins'])
    source = load_sources(manifest['repo_root'], manifest['families'])
    features = load_features(source, output)
    fm = json.loads((output/'FEATURES.json').read_text())
    verify_pins(fm['embedding_pins'])
    from scripts.score_expert_references import CHECKPOINT, MODEL_HASHES
    verify_pins({str(CHECKPOINT/name): h for name, h in MODEL_HASHES.items()})
    protocol, snapshots = load_snapshots(source, output)
    saved = unique(rows(output/'MEMORY.jsonl'), 'record_id')
    coverage = unique(rows(output/'COVERAGE.jsonl'), 'record_id')
    record_map = {r['record_id']: r for r in source.records}
    if set(saved) != set(record_map) or set(coverage) != set(record_map):
        raise ValueError('export membership mismatch')
    replayed = []
    torch.set_num_threads(4)
    for group, records in grouped_records(source).items():
        snapshot = snapshots[group]
        packed, neighbors, residuals, masks = prepare_group(records, features, source.targets, protocol['config']['top_k'])
        prefix = prefix_split(records, protocol['config']['prefix_fraction'])
        eligible = [i for i in prefix if (masks[i] & packed['case_support'][i].any(0)).any()]
        expected_cutoff = max([outcome_available_at(records[i]) for i in prefix]
                             +[source_available_at(records[i]) for i in prefix], key=_seconds)
        if (snapshot['prefix_record_ids'] != [records[i]['record_id'] for i in prefix]
                or snapshot['train_record_ids'] != [records[i]['record_id'] for i in eligible]
                or snapshot['available_at'] != expected_cutoff
                or snapshot['train_donor_ids'] != sorted({records[j]['record_id'] for i in eligible for j in neighbors[i] if j >= 0})):
            raise ValueError('checkpoint training cohort or cutoff differs')
        if snapshot['status'] == 'trained' and (snapshot['updates'] != protocol['config']['steps'] or len(eligible) < 2):
            raise ValueError('invalid trained checkpoint')
        model = load_model(output, snapshot)
        replay_indices = []
        for split in ('FIT', 'TUNE'):
            ids = [i for i, r in enumerate(records) if r['split'] == split and any(saved[r['record_id']]['mask'])]
            if ids:
                replay_indices.extend([ids[0], ids[-1]])
        for i, r in enumerate(records):
            rid = r['record_id']; row = saved[rid]; f = features[rid]
            _memory(row, r, manifest); validate_weights(row)
            if (row['hours'] != r['request']['forecast_offsets_hours']
                    or row['reference'] != source.references[rid]['median']
                    or not all(row['reference_mask'])
                    or row['source_set'] != sorted({s['source_id'] for s in r['request']['texts']})
                    or row['response_units'] != 'original_target_units'):
                raise ValueError('query reference/geometry/units differ')
            available = snapshot_available(snapshot, r['request']['origin'])
            expected_donors = [donor_descriptor(records[j]) for j in neighbors[i] if j >= 0] if available else []
            if row['donors'] != expected_donors:
                raise ValueError('retrieval or warmup donor mismatch')
            if not available and any(row['mask']):
                raise ValueError('snapshot outcome leakage')
            if not bool(f['text_present']) and (any(row['mask']) or row['donors']):
                raise ValueError('missing query text cannot claim text-conditioned memory')
            expected_hash = query_hash(r, snapshot, fm['features'][rid], expected_donors, digest(protocol))
            if row['query_sha256'] != expected_hash:
                raise ValueError('query binding hash differs')
            audit_response(row, r, f, record_map, features, source.targets,
                           reduction_width=protocol['config']['top_k'])
            expected_state = ('missing_query_text' if not bool(f['text_present']) else
                              'supported' if any(row['mask']) else 'no_legal_supported_donors') if available else (
                'warmup_model_not_yet_available' if snapshot['status'] == 'trained' else 'snapshot_unavailable')
            c = coverage[rid]
            if (c['state'] != expected_state or c['supported_points'] != sum(row['mask'])
                    or c['reference_sha256'] != source.references[rid]['reference_sha256']
                    or c['query_text_present'] != bool(f['text_present'])
                    or c['snapshot_available_at'] != expected_cutoff):
                raise ValueError('coverage receipt mismatch')
            if i in replay_indices:
                with torch.inference_mode():
                    out = memory_forward(model, tensor_batch(packed, [i]))
                k = len(row['donors']); actual = out['weights'][0, :, :k].numpy()
                if not np.allclose(actual, row['weights'], rtol=1e-5, atol=2e-6):
                    raise ValueError('checkpoint replay differs')
                replayed.append(rid)
        print(json.dumps(dict(stage='audit', group=group, checked=len(records))), flush=True)
    summary = coverage_summary(list(saved.values()), list(coverage.values()), source)
    if summary != manifest['coverage']:
        raise ValueError('coverage totals differ')
    verify_pins(source.pins); verify_pins(manifest['export_code_pins'])
    report = dict(status='MEMORY_COMPONENT_AUDITED_FOR_DEVELOPMENT_UNDER_PROXY_CLOCKS',
        manifest_sha256=sha(output/'MEMORY_MANIFEST.json'), records_checked=len(saved),
        donor_links_checked=sum(len(r['donors']) for r in saved.values()),
        supported_points_checked=sum(sum(r['mask']) for r in saved.values()),
        checkpoint_replays=replayed, trained_groups=sum(s['status'] == 'trained' for s in snapshots.values()),
        coverage=summary, tune_targets_read=False, final_test_read=False, paid_api_calls=0,
        full_architecture_ready=False, publication_time_certified=False,
        checks=['source_and_code_hashes', 'all_feature_hashes', 'all_used_embedding_hashes',
                'native_reference_identity', 'fit_only_prefix_and_donors', 'snapshot_cutoff',
                'strict_donor_clocks', 'same_series_cross_storm', 'physical_lead_support',
                'all_weight_sums', 'all_physical_means_and_dispersion', 'group_effective_count',
                'original_memory_schema', 'checkpoint_replay', 'complete_record_membership'])
    write_json(output/'AUDIT.json', report)
    return report
