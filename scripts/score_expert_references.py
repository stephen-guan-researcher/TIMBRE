"""Prepare and execute a fixed-cohort, resumable expert reference campaign."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.forecast_prompt_search import canonical, digest
from timeline_v2.expert_reference import PROTOCOL, MODELS, GENERATION, ENDPOINT
from timeline_v2.expert_reference.inputs import (validate_source, build_reference, make_case,
    FrozenReferenceState, FrozenStateChangedError)
from timeline_v2.expert_reference.protocol import PROMPT_SHA256, strict_json
from timeline_v2.expert_reference.store import JobStore, file_sha256, job_for_case, write_receipt, write_bytes_immutable, now
from timeline_v2.expert_reference.client import (official_transport, dispatch_job, is_retryable_http,
    FatalProviderError, CAPACITY, make_payload, capacity_preflight)

FAMILIES = ('BTC', 'TimeMMD', 'CAF', 'AULF', 'NHC')
PLAN = ROOT/'docs/superpowers/plans/2026-09-22-multi-expert-reference-data.md'
PLAN_HASH = '87b0e3a302ad98680e082d417574f32ac35e58d23ebfae7542b8e41a380b4330'
PINNED = {
    'FIT': ('c7be94260194f4b1ac3057738d95056c5ae033df8ff0011f5420e92cdaab3b97', 14865),
    'TUNE': ('e141df1d88f7dbb244c1a6d9866802df2f751dda6df989df65eed2d821af21d8', 2506)}
REVISION = '29ec3766d36d6f73f0696f85560a422f50e8498c'
CHECKPOINT = ROOT/'data/chronomem_sota/model_cache/models--amazon--chronos-2/snapshots'/REVISION
MODEL_HASHES = {'config.json': 'ef1143bfdc9c0376d9a056eefca46cb4b1ec3d0ffacd541ff56feb40fb708031',
                'model.safetensors': 'ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42'}
KEY_FILE = None  # Optional scoring reads credentials from environment variables only.
OLD_LEDGERS = [ROOT/'artifacts/chronomem_sota/scoring_campaign_20260921/BUDGET.sqlite3',
               ROOT/'artifacts/chronomem_sota/scoring_campaign_20260921/event_grounding_iteration_20260922_v1/BUDGET.sqlite3']


def code_identity():
    files = [Path(__file__), *(ROOT/'timeline_v2/expert_reference').glob('*.py'),
             ROOT/'timeline_v2/fixed_evidence/data.py', ROOT/'timeline_v2/fixed_evidence/native_time.py',
             ROOT/'timeline_v2/fixed_evidence/cache.py', ROOT/'timeline_v2/chronos2_patch_text_fusion.py',
             ROOT/'scripts/qwen_impact_protocol.py', ROOT/'scripts/forecast_prompt_search.py']
    return {str(p.relative_to(ROOT)): file_sha256(p) for p in sorted(files)}


def replace_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.status-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            stream.write(canonical(value)+'\n'); stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


@contextmanager
def campaign_lock(root):
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    with (root/'EXECUTION.lock').open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError('campaign already has an active executor') from None
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def records(path):
    with Path(path).open() as stream:
        for line in stream:
            if line.strip():
                yield strict_json(line)


def select_pilot(rows):
    chosen = {family: [] for family in FAMILIES}
    key = lambda row: hashlib.sha256(('expert-reference-pilot-v1|'+row['record_id']).encode()).hexdigest()
    for row in rows:
        if row['family'] not in chosen:
            raise ValueError('unexpected input family')
        family = chosen[row['family']]; family.append(row); family.sort(key=key)
        del family[2:]
    if any(len(v) != 2 for v in chosen.values()):
        raise ValueError('two FIT pilot records per family required')
    return [r for family in FAMILIES for r in chosen[family]]


def load_reference_model():
    import torch
    from chronos import Chronos2Pipeline
    from timeline_v2.chronos2_patch_text_fusion import Chronos2PatchTextFusion
    for name, expected in MODEL_HASHES.items():
        if file_sha256(CHECKPOINT/name) != expected:
            raise ValueError('frozen checkpoint file hash mismatch')
    torch.set_num_threads(4)
    pipeline = Chronos2Pipeline.from_pretrained(str(CHECKPOINT), device_map='cpu',
                   torch_dtype=torch.float32, local_files_only=True, use_safetensors=True)
    model = Chronos2PatchTextFusion(pipeline.model, text_dim=1024, width=64, heads=4)
    model.requires_grad_(False).eval()
    identity = dict(model='amazon/chronos-2', revision=REVISION, files=MODEL_HASHES,
                    adapter='none', postprocess='native-median', device='cpu', dtype='float32')
    return model, identity


def native_pilot_check(record, reference, model):
    import torch
    from types import SimpleNamespace
    from timeline_v2.fixed_evidence.data import _seconds
    from timeline_v2.fixed_evidence.native_time import native_target_positions
    ht = torch.tensor([[_seconds(t) for t in record['history_times']]], dtype=torch.float64)
    tt = torch.tensor([[_seconds(t) for t in record['target_times']]], dtype=torch.float64)
    positions = native_target_positions(SimpleNamespace(history_times=ht, target_times=tt,
        history_mask=torch.ones_like(ht, dtype=torch.bool), target_mask=torch.ones_like(tt, dtype=torch.bool)))[0]
    patch = model.backbone.chronos_config.output_patch_size
    patches = (int(positions.max())+patch)//patch
    context = torch.tensor([[float('nan') if x is None else x for x in record['context'][0]]], dtype=torch.float32)
    mask = torch.tensor(record['context_mask'], dtype=torch.bool)
    with torch.inference_mode():
        direct = model.backbone(context=context, context_mask=mask, group_ids=torch.tensor([0]),
                                num_output_patches=patches).quantile_preds
    index = list(model.backbone.chronos_config.quantiles).index(.5)
    difference = float((direct[0, index, positions]-torch.tensor(reference['median'])).abs().max())
    if difference > 1e-5:
        raise ValueError('native reference decode mismatch')
    return dict(record_id=record['record_id'], input_sha256=record['input_sha256'],
                reference_sha256=reference['reference_sha256'], positions=positions.tolist(),
                observed_history=int(mask.sum()), native_history_slots=context.shape[-1],
                target_points=len(positions), direct_decode_max_difference=difference)


def _verify_approval(path):
    approval = strict_json(Path(path).read_text())
    expected = dict(schema='multi-expert-execution-approval-v1', plan_sha256=PLAN_HASH,
        models=list(MODELS), protocol=PROTOCOL, base_attempt_limit=52113, retry_attempt_limit=500,
        total_attempt_limit=52613, pilot_attempt_limit=30, enable_thinking=False, endpoint=ENDPOINT)
    if any(approval.get(k) != v for k, v in expected.items()) or file_sha256(PLAN) != PLAN_HASH:
        raise ValueError('execution approval/plan mismatch')
    if not approval.get('user_approval') or not approval.get('resource_statement'):
        raise ValueError('actual user approval/resource statement missing')
    return approval


def _legacy_lineage():
    result = []
    for path in OLD_LEDGERS:
        if path.exists():
            before = file_sha256(path)
            with sqlite3.connect(f'{path.as_uri()}?mode=ro', uri=True) as db:
                count = db.execute('SELECT count(*) FROM attempts').fetchone()[0]
            if file_sha256(path) != before:
                raise ValueError('legacy ledger changed during read-only audit')
            result.append(dict(path=str(path), sha256=before, attempts=count))
    return dict(ledgers=result, counts_may_overlap=True, summed_total=None)


def authorize_preparation_transition(output, previous, current, approval_path=None):
    """Append an explicitly approved pre-ledger code transition; never repin history."""
    output = Path(output); marker = output/'PERFORMANCE_TRANSITION.json'
    registered = strict_json(marker.read_text()) if marker.exists() else None
    if registered:
        if approval_path is not None and str(Path(approval_path).resolve()) != registered['approval_path']:
            raise ValueError('performance approval path changed')
        approval_path = registered['approval_path']
        if file_sha256(approval_path) != registered['approval_sha256']:
            raise ValueError('performance approval changed')
    elif approval_path is None:
        raise ValueError('explicit performance approval required for code transition')
    elif any((output/name).exists() for name in ('JOBS.sqlite3', 'CAMPAIGN_DRAFT.json', 'CAMPAIGN.json')):
        raise ValueError('performance transition cannot reset an existing campaign ledger')
    approval_path = Path(approval_path).resolve()
    approval = strict_json(approval_path.read_text())
    if (approval.get('schema') != 'expert-reference-performance-approval-v1'
            or not approval.get('user_request') or not approval.get('user_approval')
            or approval.get('base_preparation_sha256') != file_sha256(output/'PREPARATION.json')
            or approval.get('from_code_identity') != previous['code_identity']
            or approval.get('to_code_identity') != current['code_identity']
            or approval.get('default_full_workers') != 100 or approval.get('max_full_workers') != 200
            or approval.get('reference_verification') != 'session-hash-with-version-guards-and-final-full-audit'):
        raise ValueError('performance approval does not bind this code transition')
    if dict(current, code_identity=previous['code_identity']) != previous:
        raise ValueError('performance transition may not alter data or original authority')
    before, after = previous['code_identity'], current['code_identity']
    changed = {key for key in before if before[key] != after.get(key)}
    if set(before) != set(after) or not changed or not changed <= {
            'scripts/score_expert_references.py', 'timeline_v2/expert_reference/inputs.py'}:
        raise ValueError('performance transition includes unrelated code')
    result = dict(approval_path=str(approval_path), approval_sha256=file_sha256(approval_path),
                  preparation_sha256=file_sha256(output/'PREPARATION.json'),
                  default_full_workers=100, max_full_workers=200,
                  reference_verification=approval['reference_verification'])
    if registered:
        if registered != result:
            raise ValueError('registered performance transition changed')
    else:
        write_receipt(marker, result)
    return result


def publish_reference_chunk(pending, output, model, state_guard):
    """Only a fully audited session chunk may become resumable on disk."""
    if not pending:
        return
    try:
        state_guard.verify(model, full=True)
    except FrozenStateChangedError:
        write_receipt(Path(output)/'REFERENCE_STATE_REJECTED.json',
            dict(reason='chunk_full_state_audit_failed', detected_at=now()))
        raise
    for path, reference in pending:
        write_receipt(path, reference)


def prepare_campaign(fit: Path, tune: Path, output: Path, *, execution_approval: Path,
                     reference_builder=None, fixture_only=False, performance_approval=None) -> dict:
    output = Path(output).resolve(); _verify_approval(execution_approval)
    if bool(reference_builder is not None) != bool(fixture_only):
        raise ValueError('injected reference builders are fixture-only')
    sources = {}
    for split, path in [('FIT', fit), ('TUNE', tune)]:
        sources[split] = dict(path=str(Path(path).resolve()), sha256=file_sha256(path))
        if not fixture_only and sources[split]['sha256'] != PINNED[split][0]:
            raise ValueError('source hash differs from approved cohort')
    with campaign_lock(output):
        if (output/'REFERENCE_STATE_REJECTED.json').exists():
            raise ValueError('reference state audit rejected this preparation; explicit investigation required')
        if (output/'CAMPAIGN.json').exists():
            manifest = load_campaign(output)
            if any(manifest['sources'][s]['sha256'] != sources[s]['sha256'] for s in sources):
                raise ValueError('prepared source identity mismatch')
            return manifest
        meta = []; ids = set(); counts = Counter()
        for split, source in sources.items():
            split_count = 0
            for raw in records(source['path']):
                row = validate_source(raw, split=split)
                if row['record_id'] in ids or row['family'] not in FAMILIES:
                    raise ValueError('duplicate record id or unknown family')
                ids.add(row['record_id']); counts[row['family']] += 1; split_count += 1
                meta.append(dict(record_id=row['record_id'], input_sha256=row['input_sha256'],
                                 split=split, family=row['family']))
            if not fixture_only and split_count != PINNED[split][1]:
                raise ValueError('source count differs from approved cohort')
            source['record_count'] = split_count
        pilot = select_pilot(records(sources['FIT']['path']))
        pilot_ids = [r['record_id'] for r in pilot]
        scope = dict(sources=sources, code_identity=code_identity(), fixture_only=fixture_only,
                     execution_approval=dict(path=str(Path(execution_approval).resolve()), sha256=file_sha256(execution_approval)))
        transition = None
        if (output/'PREPARATION.json').exists():
            previous = strict_json((output/'PREPARATION.json').read_text())
            if previous != scope:
                transition = authorize_preparation_transition(output, previous, scope, performance_approval)
        else:
            write_receipt(output/'PREPARATION.json', scope)
        model = identity = state_guard = None
        if not fixture_only:
            model, identity = load_reference_model()
            state_guard = FrozenReferenceState(model)
            identity['state_sha256'] = state_guard.state_sha256
            def reference_builder(row):
                try:
                    return build_reference(row, model, model_identity=identity, state_guard=state_guard)
                except FrozenStateChangedError:
                    write_receipt(output/'REFERENCE_STATE_REJECTED.json',
                        dict(reason='session_state_changed', detected_at=now()))
                    raise
        references = []; native_checks = []; total = len(meta); capacity_maxima = Counter()
        pending_references = []
        for split, source in sources.items():
            for row in records(source['path']):
                path = output/'references'/(digest(row['record_id'])+'.json')
                if path.exists():
                    reference = strict_json(path.read_text())
                    if not fixture_only and any(reference['model_identity'].get(k) != v for k, v in identity.items()):
                        raise ValueError('cached reference model identity mismatch')
                else:
                    reference = reference_builder(row)
                    if not fixture_only and reference['model_identity'].get('fixture_only'):
                        raise ValueError('fixture reference rejected')
                    make_case(row, reference)
                    if fixture_only:
                        write_receipt(path, reference)
                    else:
                        pending_references.append((path, reference))
                case = make_case(row, reference); references.append(reference)
                for model_id in MODELS:
                    check = capacity_preflight(make_payload(case, model_id))
                    capacity_maxima[model_id] = max(capacity_maxima[model_id], check['byte_proxy'])
                if row['record_id'] in pilot_ids and not fixture_only:
                    native_checks.append(native_pilot_check(row, reference, model))
                if len(references) % 100 == 0:
                    publish_reference_chunk(pending_references, output, model, state_guard)
                    pending_references.clear()
                    progress = dict(stage='local_reference_preparation', completed=len(references), total=total, updated_at=now())
                    replace_json(output/'PREP_PROGRESS.json', progress)
                    print(canonical(progress), flush=True)
        publish_reference_chunk(pending_references, output, model, state_guard)
        for source in sources.values():
            if file_sha256(source['path']) != source['sha256']:
                raise ValueError('source changed during preparation')
        if not fixture_only:
            try:
                state_guard.verify(model, full=True)
            except FrozenStateChangedError:
                write_receipt(output/'REFERENCE_STATE_REJECTED.json',
                    dict(reason='final_full_state_audit_failed', detected_at=now()))
                raise
            for name, expected in MODEL_HASHES.items():
                if file_sha256(CHECKPOINT/name) != expected:
                    raise ValueError('checkpoint changed during preparation')
        refpath = output/'REFERENCES.jsonl'
        refbytes = ''.join(canonical(r)+'\n' for r in references)
        if refpath.exists():
            if refpath.read_text() != refbytes:
                raise ValueError('reference snapshot mismatch')
        else:
            write_bytes_immutable(refpath, refbytes.encode())
        manifest = dict(schema='expert-reference-campaign-v1', protocol=PROTOCOL, models=list(MODELS),
            generation=GENERATION.copy(), endpoint=ENDPOINT, prompt_sha256=PROMPT_SHA256,
            sources=sources, references_sha256=file_sha256(refpath), execution_plan_sha256=PLAN_HASH,
            base_attempt_limit=len(meta)*3, retry_attempt_limit=500, pilot_attempt_limit=30,
            fixture_only=fixture_only, record_count=total, family_counts=dict(counts), pilot_ids=pilot_ids,
            code_identity=scope['code_identity'], execution_approval=scope['execution_approval'],
            legacy_lineage={} if fixture_only else _legacy_lineage(), created_at=now(),
            capacity_contract=dict(checked_at='2026-09-23', limits=CAPACITY,
                method='utf8-bytes-plus-8192-with-twofold-margin', maxima=dict(capacity_maxima), exact_input_tokens=None))
        if transition:
            manifest['performance_transition'] = transition
        draft = output/'CAMPAIGN_DRAFT.json'
        if draft.exists():
            previous = strict_json(draft.read_text())
            manifest['created_at'] = previous['created_at']
            if manifest != previous:
                raise ValueError('stable draft campaign identity mismatch')
        else:
            write_receipt(draft, manifest)
        store = JobStore(output/'JOBS.sqlite3', campaign=manifest)
        try:
            refs = {r['record_id']: r for r in references}
            for source in sources.values():
                for row in records(source['path']):
                    case = make_case(row, refs[row['record_id']])
                    store.add_jobs([job_for_case(case, model_id) for model_id in MODELS])
        finally:
            store.close()
        native_receipt = dict(fixture_only=fixture_only, records=native_checks,
                             future_label_files_opened=0, network_requests=0, parameter_updates=0)
        native_path = output/'NATIVE_PILOT_VALIDATION.json'
        if native_path.exists():
            if strict_json(native_path.read_text()) != native_receipt:
                raise ValueError('native validation changed on resume')
        else:
            write_receipt(native_path, native_receipt)
        write_receipt(output/'CAMPAIGN.json', manifest)
        replace_json(output/'PREP_PROGRESS.json', dict(stage='prepared', completed=total, total=total, updated_at=now()))
        return manifest


def load_campaign(root):
    root = Path(root); manifest = strict_json((root/'CAMPAIGN.json').read_text())
    if manifest['code_identity'] != code_identity():
        raise ValueError('campaign code identity changed')
    if manifest.get('performance_transition'):
        previous = strict_json((root/'PREPARATION.json').read_text())
        current = dict(previous, code_identity=manifest['code_identity'])
        if authorize_preparation_transition(root, previous, current) != manifest['performance_transition']:
            raise ValueError('campaign performance transition changed')
    _verify_approval(manifest['execution_approval']['path'])
    if file_sha256(manifest['execution_approval']['path']) != manifest['execution_approval']['sha256']:
        raise ValueError('campaign approval changed')
    for source in manifest['sources'].values():
        if file_sha256(source['path']) != source['sha256']:
            raise ValueError('campaign input hash changed')
    if file_sha256(root/'REFERENCES.jsonl') != manifest['references_sha256']:
        raise ValueError('campaign reference snapshot changed')
    return manifest


def iter_cases(root, manifest, selected=None):
    references = {r['record_id']: r for r in records(Path(root)/'REFERENCES.jsonl')}
    for source in manifest['sources'].values():
        for row in records(source['path']):
            if selected is None or row['record_id'] in selected:
                yield make_case(row, references[row['record_id']])


def inspect_campaign(root: Path) -> dict:
    root = Path(root)
    if not (root/'CAMPAIGN.json').exists():
        progress = root/'PREP_PROGRESS.json'
        return dict(status='preparing_or_not_started', progress=strict_json(progress.read_text()) if progress.exists() else None)
    manifest = strict_json((root/'CAMPAIGN.json').read_text())
    with sqlite3.connect(f'{(root/"JOBS.sqlite3").resolve().as_uri()}?mode=ro', uri=True) as db:
        jobs = dict(db.execute('SELECT status,count(*) FROM jobs GROUP BY status').fetchall())
        attempts = dict(db.execute('SELECT status,count(*) FROM attempts GROUP BY status').fetchall())
        retries = db.execute('SELECT count(*) FROM attempts WHERE retry=1').fetchone()[0]
    return dict(record_count=manifest['record_count'], job_count=sum(jobs.values()), jobs_by_status=jobs,
                attempt_count=sum(attempts.values()), attempts_by_status=attempts, retry_attempt_count=retries,
                full_training_ready=False, process_liveness='not_inferred_from_ledger')


def _pilot_check(root, manifest, store):
    completed = Counter(); valid_points = 0; fatal = False
    for case in iter_cases(root, manifest, set(manifest['pilot_ids'])):
        for model_id in MODELS:
            job = store.get_job(job_for_case(case, model_id)['job_key'])
            receipt = store.read_job_receipt(job['job_key'])
            if job['status'] in ('fatal', 'uncertain', 'reserved', 'pending'):
                fatal = True
            if receipt and receipt['status'] == 'completed':
                completed[model_id] += 1
                valid_points += sum(p['status'] == 'valid' for p in receipt['opinion']['points'])
    ready = not fatal and all(completed[m] for m in MODELS) and valid_points > 0
    reason = 'ready' if ready else ('no_scoring_signal' if not valid_points else 'engineering_gate_failed')
    return dict(pilot_ready=ready, pilot_reason=reason, model_completed=dict(completed), valid_points=valid_points)


def run_campaign(root: Path, *, phase: str, allow_network: bool = False, transport_factory=None,
                 workers=None) -> dict:
    root = Path(root).resolve()
    if phase not in ('pilot', 'full'):
        raise ValueError('pilot/full phase required')
    manifest = load_campaign(root)
    policy = manifest.get('performance_transition', {})
    requested = policy.get('default_full_workers', 6) if workers is None else workers
    ceiling = 200 if manifest['fixture_only'] else policy.get('max_full_workers', 6)
    if type(requested) is not int or not 1 <= requested <= ceiling:
        raise ValueError('workers exceeds the authorized concurrency limit')
    concurrency = 1 if phase == 'pilot' else requested
    per_model = (concurrency+len(MODELS)-1)//len(MODELS)
    if not allow_network:
        return dict(inspect_campaign(root), new_attempts=0, phase=phase, dry_run=True)
    if manifest['fixture_only'] and transport_factory is None:
        raise ValueError('fixture campaign cannot instantiate real transport')
    with campaign_lock(root):
        store = JobStore(root/'JOBS.sqlite3', campaign=manifest)
        try:
            store.recover(root/'receipts'); before = store.summary()['attempt_count']
            if phase == 'full' and not _pilot_check(root, manifest, store)['pilot_ready']:
                raise ValueError('full dispatch requires a matching ready pilot')
            if store.summary()['jobs_by_status'].get('fatal', 0):
                raise ValueError('campaign contains a fatal provider stop')
            if transport_factory is None:
                from scripts.run_qwen_impact_api import credential
                key = credential(KEY_FILE)
                transport_factory = lambda model: official_transport(key)
            transports = {m: transport_factory(m) for m in MODELS}
            stop = threading.Event(); limits = {m: threading.Semaphore(per_model) for m in MODELS}
            selected = set(manifest['pilot_ids']) if phase == 'pilot' else None

            def jobs():
                for case in iter_cases(root, manifest, selected):
                    for model_id in MODELS:
                        job = job_for_case(case, model_id); current = store.get_job(job['job_key'])
                        if not case['request']['texts']:
                            store.mark_no_evidence(job['job_key']); continue
                        retry = phase == 'full' and store.retry_eligible(job['job_key'])
                        if current['status'] == 'pending' or retry:
                            yield case, model_id, retry

            def execute(item):
                case, model_id, retry = item
                with limits[model_id]:
                    if stop.is_set():
                        return None
                    try:
                        result = dispatch_job(case, model_id, store, root, transport=transports[model_id], phase=phase, retry=retry)
                        if not retry and is_retryable_http(result.get('http_status'), phase=phase):
                            stop.wait(result.get('retry_after') if result.get('retry_after') is not None else 1.)
                            if not stop.is_set():
                                result = dispatch_job(case, model_id, store, root, transport=transports[model_id], phase=phase, retry=True)
                        return result
                    except FatalProviderError:
                        stop.set(); raise

            terminal_reason = None; completed_jobs = 0; consecutive_transient = 0
            iterator = iter(jobs()); pending = set(); exhausted = False
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                while pending or not exhausted:
                    while not exhausted and not stop.is_set() and len(pending) < concurrency:
                        item = next(iterator, None)
                        if item is None:
                            exhausted = True; break
                        pending.add(pool.submit(execute, item))
                    if not pending:
                        break
                    finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for future in finished:
                        try:
                            result = future.result()
                        except FatalProviderError as error:
                            terminal_reason = error.reason; stop.set(); continue
                        except Exception:
                            terminal_reason = 'local_io_or_execution_failure'; stop.set(); continue
                        if result is None:
                            continue
                        if result.get('reused'):
                            continue
                        completed_jobs += 1
                        if result['status'] == 'uncertain' or is_retryable_http(result.get('http_status'), phase='full'):
                            consecutive_transient += 1
                        else:
                            consecutive_transient = 0
                        if consecutive_transient >= 3:
                            terminal_reason = 'sustained_provider_failure'; stop.set()
                        if result['status'] == 'uncertain' and phase == 'pilot':
                            terminal_reason = 'pilot_uncertain'; stop.set()
                        if completed_jobs % 10 == 0 or phase == 'pilot':
                            progress = dict(store.summary(), phase=phase, updated_at=now(), terminal_reason=terminal_reason)
                            replace_json(root/'RUN_STATUS.json', progress)
                            if not manifest['fixture_only']:
                                print(canonical(progress), flush=True)
                    if stop.is_set():
                        exhausted = True
            result = dict(store.summary(), phase=phase, new_attempts=store.summary()['attempt_count']-before,
                          terminal_reason=terminal_reason, workers=concurrency, per_model_limit=per_model,
                          **_pilot_check(root, manifest, store))
            replace_json(root/'RUN_STATUS.json', dict(result, updated_at=now()))
            return result
        finally:
            store.close()


def main():
    parser = argparse.ArgumentParser(__doc__); sub = parser.add_subparsers(dest='command', required=True)
    prepare = sub.add_parser('prepare')
    for name in ('fit', 'tune', 'output', 'execution-approval'):
        prepare.add_argument('--'+name, type=Path, required=True)
    prepare.add_argument('--performance-approval', type=Path)
    for name in ('pilot', 'full', 'status', 'export'):
        cmd = sub.add_parser(name); cmd.add_argument('--campaign', type=Path, required=True)
        if name in ('pilot', 'full'):
            cmd.add_argument('--allow-network', action='store_true')
            cmd.add_argument('--workers', type=int)
        if name == 'export':
            cmd.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'prepare':
        result = prepare_campaign(args.fit, args.tune, args.output, execution_approval=args.execution_approval,
                                  performance_approval=args.performance_approval)
    elif args.command == 'status':
        result = inspect_campaign(args.campaign)
    elif args.command == 'export':
        from timeline_v2.expert_reference.dataset import export_team_dataset
        result = export_team_dataset(args.campaign, args.output)
    else:
        result = run_campaign(args.campaign, phase=args.command, allow_network=args.allow_network, workers=args.workers)
    print(canonical(result), flush=True)


if __name__ == '__main__':
    main()
