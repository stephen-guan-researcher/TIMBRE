"""Audited single-Qwen cutover in the ORIGINAL campaign and SQLite ledger.

The old three-expert implementation, rows and receipts remain immutable. New
tables account for the user-requested replacement model; they are not a new
campaign or a reset of the original request allowance. No automatic resends.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sqlite3
import threading
import time

from scripts import score_expert_references as parent
from scripts.forecast_prompt_search import canonical, digest
from timeline_v2.expert_reference import MODELS, ENDPOINT, GENERATION
from timeline_v2.expert_reference.client import (
    make_payload as parent_payload, _interpret, official_transport, FatalProviderError)
from timeline_v2.expert_reference.protocol import missing_opinion, strict_json
from timeline_v2.expert_reference.store import (
    file_sha256, job_for_case, write_receipt, safe_receipt_path, now, TERMINAL, RETRYABLE)

MODEL = 'qwen3.7-plus-2026-05-26'
DIRECTORY = 'single_qwen37'
TRANSITION = 'SINGLE_MODEL_TRANSITION.json'
CAPACITY = dict(max_input=991808, context=1000000, max_output=131072,
                source='https://help.aliyun.com/zh/model-studio/qwen3-7-plus', checked_at='2026-09-24')


def code_identity():
    paths = [Path(__file__), parent.ROOT/'scripts/score_single_reference.py']
    return {str(p.relative_to(parent.ROOT)): file_sha256(p) for p in paths}


def payload_for(case):
    # Reuse the unchanged as-of, geometry, prompt and capacity checks. The two
    # Qwen snapshots have identical documented context/output capacity limits.
    payload = parent_payload(case, MODELS[0])
    payload['model'] = MODEL
    return payload


def identity_for(case):
    identity = dict(job_for_case(case, MODELS[0])['identity'], model_id=MODEL)
    return digest(identity), identity


def legacy_state(db):
    hashes = {}
    for table, order in [('metadata', 'id'), ('jobs', 'job_key'), ('attempts', 'id')]:
        h = hashlib.sha256()
        for row in db.execute(f'SELECT * FROM {table} ORDER BY {order}'):
            h.update((canonical(list(row))+'\n').encode())
        hashes[table] = h.hexdigest()
    return dict(table_hashes=hashes,
                attempts=db.execute('SELECT count(*) FROM attempts').fetchone()[0],
                retries=db.execute('SELECT count(*) FROM attempts WHERE retry=1').fetchone()[0],
                max_id=db.execute('SELECT coalesce(max(id),0) FROM attempts').fetchone()[0])


def connect(root, readonly=False):
    path = (Path(root)/'JOBS.sqlite3').resolve()
    db = sqlite3.connect(path.as_uri()+('?mode=ro' if readonly else '?mode=rw'),
                         uri=True, timeout=30, isolation_level=None, check_same_thread=False)
    db.row_factory = sqlite3.Row
    if not readonly:
        db.execute('PRAGMA journal_mode=WAL'); db.execute('PRAGMA synchronous=FULL')
        db.execute('PRAGMA foreign_keys=ON')
    return db


def prepare(root, approval_path):
    root, approval_path = Path(root).resolve(), Path(approval_path).resolve()
    with parent.campaign_lock(root):
        original = parent.load_campaign(root)
        approval = strict_json(approval_path.read_text())
        expected = dict(schema='single-expert-switch-approval-v1', model=MODEL,
                        workers=150, enable_thinking=False,
                        parent_campaign_sha256=file_sha256(root/'CAMPAIGN.json'),
                        code_identity=code_identity())
        if any(approval.get(k) != v for k, v in expected.items()) or not all(
                approval.get(k) for k in ('user_request', 'user_approval')):
            raise ValueError('single-model approval does not bind this cutover')
        db = connect(root)
        try:
            if db.execute("SELECT count(*) FROM attempts WHERE status='reserved'").fetchone()[0]:
                raise ValueError('old executor must be completely drained')
            state = legacy_state(db)
            if approval.get('legacy_state') != state:
                raise ValueError('approval does not bind the preserved original ledger')
            manifest = dict(schema='single-reference-transition-v1', model=MODEL,
                workers=150, generation=GENERATION.copy(), endpoint=ENDPOINT,
                parent_campaign_sha256=expected['parent_campaign_sha256'],
                approval_path=str(approval_path), approval_sha256=file_sha256(approval_path),
                code_identity=code_identity(), legacy_state=state,
                initial_attempt_limit=original['record_count'], pilot_attempt_limit=10,
                global_initial_limit=original['base_attempt_limit'],
                global_retry_limit=original['retry_attempt_limit'], automatic_retries=0,
                record_count=original['record_count'], pilot_ids=original['pilot_ids'],
                retired_models=list(MODELS), fixture_only=original['fixture_only'],
                capacity_contract=CAPACITY, error_policy='unchanged-original-hard-stops',
                full_training_ready=False)
            marker = root/TRANSITION
            if marker.exists():
                if strict_json(marker.read_text()) != manifest:
                    raise ValueError('immutable single-model transition changed')
            else:
                write_receipt(marker, manifest)
            db.executescript('''
                CREATE TABLE IF NOT EXISTS single_reference_metadata
                    (id INTEGER PRIMARY KEY CHECK(id=1), manifest TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS single_reference_jobs
                    (job_key TEXT PRIMARY KEY, identity TEXT NOT NULL, case_sha256 TEXT NOT NULL,
                     family TEXT NOT NULL, split TEXT NOT NULL, status TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS single_reference_attempts
                    (id INTEGER PRIMARY KEY, job_key TEXT UNIQUE NOT NULL REFERENCES single_reference_jobs(job_key),
                     phase TEXT NOT NULL, status TEXT NOT NULL, receipt_path TEXT, receipt_sha256 TEXT,
                     created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
            ''')
            db.execute('INSERT OR IGNORE INTO single_reference_metadata VALUES(1,?)', (canonical(manifest),))
            if db.execute('SELECT manifest FROM single_reference_metadata WHERE id=1').fetchone()[0] != canonical(manifest):
                raise ValueError('single ledger transition drift')
            references = {r['record_id']: r for r in parent.records(root/'REFERENCES.jsonl')}
            db.execute('BEGIN IMMEDIATE')
            try:
                count = 0
                for source in original['sources'].values():
                    for record in parent.records(source['path']):
                        case = parent.make_case(record, references[record['record_id']])
                        key, identity = identity_for(case); payload_for(case)
                        old_key = job_for_case(case, MODELS[0])['job_key']
                        old_case = db.execute('SELECT case_sha256 FROM jobs WHERE job_key=?', (old_key,)).fetchone()
                        case_path = root/'cases'/(case['reference']['reference_sha256']+'.json')
                        case_hash = hashlib.sha256((canonical(case)+'\n').encode()).hexdigest()
                        if old_case is None or old_case[0] != case_hash or file_sha256(case_path) != case_hash:
                            raise ValueError('parent source/case provenance mismatch')
                        values = (key, canonical(identity), case_hash, record['family'], record['split'])
                        existing = db.execute('SELECT job_key,identity,case_sha256,family,split FROM single_reference_jobs WHERE job_key=?', (key,)).fetchone()
                        if existing and tuple(existing) != values:
                            raise ValueError('single job identity changed')
                        db.execute('INSERT OR IGNORE INTO single_reference_jobs VALUES(?,?,?,?,?,?)', (*values, 'pending'))
                        count += 1
                if count != manifest['record_count'] or db.execute('SELECT count(*) FROM single_reference_jobs').fetchone()[0] != count:
                    raise ValueError('single cohort differs from the original records')
                db.execute('COMMIT')
            except BaseException:
                db.execute('ROLLBACK'); raise
        finally:
            db.close()
    return manifest


class Store:
    def __init__(self, root, manifest):
        self.root, self.manifest = Path(root).resolve(), manifest
        self.db = connect(self.root); self.lock = threading.RLock()
        if self.db.execute('SELECT manifest FROM single_reference_metadata WHERE id=1').fetchone()[0] != canonical(manifest):
            self.db.close(); raise ValueError('single ledger identity mismatch')

    @contextmanager
    def transaction(self):
        with self.lock:
            self.db.execute('BEGIN IMMEDIATE')
            try:
                yield; self.db.execute('COMMIT')
            except BaseException:
                self.db.execute('ROLLBACK'); raise

    def jobs(self):
        with self.lock:
            return [dict(r) for r in self.db.execute('SELECT * FROM single_reference_jobs ORDER BY rowid')]

    def case(self, job):
        identity = strict_json(job['identity'])
        path = self.root/'cases'/(identity['reference_sha256']+'.json')
        if file_sha256(path) != job['case_sha256']:
            raise ValueError('single case hash drift')
        case = strict_json(path.read_text())
        if identity_for(case) != (job['job_key'], identity):
            raise ValueError('single case identity drift')
        payload_for(case)
        return case

    def claim(self, key, phase):
        with self.transaction():
            job = self.db.execute('SELECT status FROM single_reference_jobs WHERE job_key=?', (key,)).fetchone()
            if job is None: raise ValueError('unknown single job')
            if job[0] != 'pending': return None
            n = self.db.execute('SELECT count(*) FROM single_reference_attempts').fetchone()[0]
            old = self.db.execute('SELECT count(*) FROM attempts WHERE retry=0').fetchone()[0]
            if n >= self.manifest['initial_attempt_limit'] or n+old >= self.manifest['global_initial_limit']:
                raise ValueError('cumulative initial attempt allowance exhausted')
            if phase == 'pilot' and self.db.execute("SELECT count(*) FROM single_reference_attempts WHERE phase='pilot'").fetchone()[0] >= 10:
                return None
            number = max(self.manifest['legacy_state']['max_id'], self.db.execute('SELECT coalesce(max(id),0) FROM single_reference_attempts').fetchone()[0])+1
            stamp = now()
            self.db.execute('INSERT INTO single_reference_attempts VALUES(?,?,?,?,?,?,?,?)',
                            (number,key,phase,'reserved',None,None,stamp,stamp))
            self.db.execute("UPDATE single_reference_jobs SET status='reserved' WHERE job_key=?", (key,))
            return number

    def receipt(self, attempt, path=None):
        expected = safe_receipt_path(self.root/DIRECTORY/'receipts', attempt['job_key'], attempt['id'])
        path = Path(path or attempt['receipt_path']).resolve()
        if path != expected or (attempt['receipt_sha256'] and file_sha256(path) != attempt['receipt_sha256']):
            raise ValueError('single receipt path/hash mismatch')
        receipt = strict_json(path.read_text())
        job = dict(self.db.execute('SELECT * FROM single_reference_jobs WHERE job_key=?', (attempt['job_key'],)).fetchone())
        case = self.case(job)
        expected_fields = dict(schema='single-reference-receipt-v1', transition_sha256=digest(self.manifest),
            job_key=job['job_key'], job_identity=strict_json(job['identity']), attempt_id=attempt['id'],
            payload_sha256=digest(payload_for(case)), requested_model=MODEL)
        if any(receipt.get(k) != v for k,v in expected_fields.items()) or receipt.get('status') not in TERMINAL:
            raise ValueError('single receipt identity mismatch')
        rebuilt = interpret_saved(receipt, case)
        if rebuilt['status'] != receipt['status'] or rebuilt['opinion'] != receipt.get('opinion'):
            raise ValueError('single receipt normalization drift')
        for key in ('raw_content', 'raw_content_sha256', 'usage', 'usage_status', 'reasoning_usage_status', 'returned_model'):
            if key in rebuilt and receipt.get(key) != rebuilt[key]:
                raise ValueError('single receipt provider field drift')
        return receipt

    def finish(self, number, path):
        with self.transaction():
            attempt = self.db.execute('SELECT * FROM single_reference_attempts WHERE id=?', (number,)).fetchone()
            if attempt is None or attempt['status'] != 'reserved': raise ValueError('terminal attempt cannot be rewritten')
            receipt = self.receipt(attempt, path)
            self.db.execute('UPDATE single_reference_attempts SET status=?,receipt_path=?,receipt_sha256=?,updated_at=? WHERE id=?',
                            (receipt['status'],str(path),file_sha256(path),now(),number))
            self.db.execute('UPDATE single_reference_jobs SET status=? WHERE job_key=?', (receipt['status'],attempt['job_key']))

    def recover(self):
        # Caller owns the shared ORIGINAL campaign lock, so no worker is live.
        inconsistent = self.db.execute('''SELECT count(*) FROM single_reference_jobs j
            LEFT JOIN single_reference_attempts a ON a.job_key=j.job_key
            WHERE (a.id IS NULL AND j.status!='pending')
               OR (a.id IS NOT NULL AND j.status!=a.status)''').fetchone()[0]
        if inconsistent:
            raise ValueError('single job/attempt status drift')
        for attempt in self.db.execute('SELECT * FROM single_reference_attempts ORDER BY id').fetchall():
            path = safe_receipt_path(self.root/DIRECTORY/'receipts', attempt['job_key'], attempt['id'])
            if attempt['status'] == 'reserved':
                if path.exists(): self.finish(attempt['id'], path)
                else:
                    with self.transaction():
                        self.db.execute("UPDATE single_reference_attempts SET status='uncertain',updated_at=? WHERE id=?", (now(),attempt['id']))
                        self.db.execute("UPDATE single_reference_jobs SET status='uncertain' WHERE job_key=?", (attempt['job_key'],))
            elif attempt['receipt_path']:
                if self.receipt(attempt)['status'] != attempt['status']:
                    raise ValueError('single attempt status drift')
            elif attempt['status'] != 'uncertain':
                raise ValueError('terminal response receipt missing')

    def summary(self):
        with self.lock:
            jobs = dict(self.db.execute('SELECT status,count(*) FROM single_reference_jobs GROUP BY status'))
            attempts = dict(self.db.execute('SELECT status,count(*) FROM single_reference_attempts GROUP BY status'))
            old = self.db.execute('SELECT count(*) FROM attempts').fetchone()[0]
            return dict(model=MODEL, record_count=sum(jobs.values()), jobs_by_status=jobs,
                attempts_by_status=attempts, attempt_count=sum(attempts.values()),
                legacy_attempt_count=old, combined_attempt_count=old+sum(attempts.values()),
                retry_attempt_count=0, full_training_ready=False)

    def close(self): self.db.close()


def interpret_saved(receipt, case):
    if 'raw_response' in receipt:
        if digest(receipt['raw_response']) != receipt.get('raw_response_sha256'):
            raise ValueError('single raw response hash mismatch')
        try: return _interpret(dict(http_status=200,body=receipt['raw_response']), case, MODEL)
        except FatalProviderError as error:
            return dict(status='fatal', opinion=missing_opinion(case,status='call_failed',reason=error.reason))
    if receipt['status'] == 'http_error':
        return _interpret(dict(http_status=receipt.get('http_status'),body=None), case, MODEL)
    if receipt['status'] == 'uncertain':
        return dict(status='uncertain',opinion=missing_opinion(case,status='call_failed',reason='uncertain'))
    if receipt['status'] == 'fatal':
        from timeline_v2.expert_reference.client import FATAL_REASONS
        if receipt.get('reason') in FATAL_REASONS:
            return dict(status='fatal',opinion=missing_opinion(case,status='call_failed',reason=receipt['reason']))
    raise ValueError('single completed/invalid response requires retained raw body')


def verify(root):
    root = Path(root).resolve(); original = parent.load_campaign(root)
    manifest = strict_json((root/TRANSITION).read_text())
    if (manifest['code_identity'] != code_identity() or manifest['model'] != MODEL
            or file_sha256(root/'CAMPAIGN.json') != manifest['parent_campaign_sha256']
            or file_sha256(manifest['approval_path']) != manifest['approval_sha256']):
        raise ValueError('single transition code/approval/parent identity drift')
    approval = strict_json(Path(manifest['approval_path']).read_text())
    approved = dict(schema='single-expert-switch-approval-v1', model=MODEL,workers=150,
                    enable_thinking=False,parent_campaign_sha256=manifest['parent_campaign_sha256'],
                    code_identity=code_identity(),legacy_state=manifest['legacy_state'])
    if any(approval.get(k)!=v for k,v in approved.items()) or not all(
            approval.get(k) for k in ('user_request','user_approval')):
        raise ValueError('single approval contract drift')
    policy = dict(schema='single-reference-transition-v1',workers=150,generation=GENERATION.copy(),
        endpoint=ENDPOINT,initial_attempt_limit=original['record_count'],pilot_attempt_limit=10,
        global_initial_limit=original['base_attempt_limit'],global_retry_limit=original['retry_attempt_limit'],
        automatic_retries=0,record_count=original['record_count'],pilot_ids=original['pilot_ids'],
        retired_models=list(MODELS),fixture_only=original['fixture_only'],capacity_contract=CAPACITY,
        error_policy='unchanged-original-hard-stops',full_training_ready=False)
    if any(manifest.get(k)!=v for k,v in policy.items()):
        raise ValueError('single transition exceeds its fixed authorization')
    store = Store(root, manifest)
    try:
        if legacy_state(store.db) != manifest['legacy_state']:
            raise ValueError('retired campaign history changed')
        jobs = store.jobs()
        if len(jobs) != original['record_count']: raise ValueError('single preparation incomplete')
        provenance = {r['record_id']:(r['family'],r['split'])
                      for source in original['sources'].values() for r in parent.records(source['path'])}
        seen = set()
        for job in jobs:
            case = store.case(job); record_id = case['record_id']
            if record_id in seen or provenance.get(record_id) != (job['family'],job['split']):
                raise ValueError('single source family/split provenance drift')
            seen.add(record_id)
        if seen != set(provenance): raise ValueError('single source cohort drift')
    finally: store.close()
    return manifest


def dispatch(store, job, phase, transport):
    case = store.case(job); payload = payload_for(case)
    number = store.claim(job['job_key'], phase)
    if number is None: return None
    tick, started = time.monotonic(), now(); reply = None; fatal = None
    try:
        reply = transport(payload); parsed = _interpret(reply,case,MODEL)
    except FatalProviderError as error:
        fatal = error.reason
        parsed = dict(status='fatal',reason=fatal,opinion=missing_opinion(case,status='call_failed',reason=fatal))
    except Exception:
        parsed = dict(status='uncertain',reason='transport_or_unknown_outcome',
                      opinion=missing_opinion(case,status='call_failed',reason='uncertain'))
    receipt = dict(schema='single-reference-receipt-v1', transition_sha256=digest(store.manifest),
        job_key=job['job_key'], job_identity=strict_json(job['identity']), attempt_id=number,
        requested_model=MODEL,payload_sha256=digest(payload),started_at=started,finished_at=now(),
        latency_seconds=time.monotonic()-tick,**parsed)
    if isinstance(reply,dict) and reply.get('http_status') == 200:
        receipt.update(raw_response=reply.get('body'),raw_response_sha256=digest(reply.get('body')))
    path = safe_receipt_path(store.root/DIRECTORY/'receipts',job['job_key'],number)
    write_receipt(path,receipt); store.finish(number,path)
    if fatal: raise FatalProviderError(fatal)
    return receipt


def pilot_ready(store):
    states = [] ; valid = 0
    for job in store.jobs():
        if strict_json(job['identity'])['record_id'] not in store.manifest['pilot_ids']: continue
        states.append(job['status'])
        attempt = store.db.execute('SELECT * FROM single_reference_attempts WHERE job_key=?',(job['job_key'],)).fetchone()
        if attempt and attempt['receipt_path']:
            valid += sum(p['status']=='valid' for p in store.receipt(attempt)['opinion']['points'])
    return len(states)==10 and all(s=='completed' for s in states) and valid>0


def run(root, *, phase, workers=150, allow_network=False, transport=None):
    if phase not in ('pilot','full') or type(workers) is not int or not 1<=workers<=150:
        raise ValueError('invalid single scoring phase/concurrency')
    root = Path(root).resolve()
    with parent.campaign_lock(root):
        manifest = verify(root); store = Store(root,manifest)
        try:
            store.recover(); before=store.summary()['attempt_count']
            if not allow_network: return dict(store.summary(),new_attempts=0,dry_run=True)
            if manifest['fixture_only'] and transport is None:
                raise ValueError('fixture must not read credentials or send real traffic')
            if store.summary()['jobs_by_status'].get('fatal'):
                raise ValueError('single-model fatal stop requires explicit review')
            if phase=='full' and not pilot_ready(store): raise ValueError('single-model ready pilot required')
            if transport is None:
                from scripts.run_qwen_impact_api import credential
                transport=official_transport(credential(parent.KEY_FILE))
            concurrency=1 if phase=='pilot' else workers
            jobs=[j for j in store.jobs() if j['status']=='pending' and (phase=='full' or
                  strict_json(j['identity'])['record_id'] in manifest['pilot_ids'])]
            iterator=iter(jobs); pending=set(); stop=threading.Event(); reason=None; failures=0
            start=time.monotonic(); completed=0
            def execute(job):
                if not stop.is_set():
                    try: return dispatch(store,job,phase,transport)
                    except FatalProviderError:
                        stop.set(); raise
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                exhausted=False
                while pending or not exhausted:
                    while not exhausted and not stop.is_set() and len(pending)<concurrency:
                        job=next(iterator,None)
                        if job is None: exhausted=True; break
                        pending.add(pool.submit(execute,job))
                    if not pending: break
                    done,pending=wait(pending,return_when=FIRST_COMPLETED)
                    for future in done:
                        try: result=future.result()
                        except FatalProviderError as error:
                            reason=error.reason; stop.set(); continue
                        except Exception:
                            reason='local_io_or_execution_failure'; stop.set(); continue
                        if result is None: continue
                        completed+=1
                        bad=result['status']=='uncertain' or result.get('http_status') in RETRYABLE
                        failures=failures+1 if bad else 0
                        if failures>=3 or (phase=='pilot' and bad):
                            reason='sustained_provider_failure'; stop.set()
                        if completed%25==0 or phase=='pilot':
                            elapsed=time.monotonic()-start; summary=store.summary()
                            summary.update(phase=phase,workers=concurrency,terminal_reason=reason,
                                elapsed_seconds=elapsed,session_terminal_count=completed,
                                session_terminal_per_minute=completed/max(elapsed,1)*60,updated_at=now())
                            parent.replace_json(root/DIRECTORY/'RUN_STATUS.json',summary)
                            if not manifest['fixture_only']: print(canonical(summary),flush=True)
                    if stop.is_set(): exhausted=True
            result=dict(store.summary(),phase=phase,workers=concurrency,terminal_reason=reason,
                        new_attempts=store.summary()['attempt_count']-before,pilot_ready=pilot_ready(store),
                        elapsed_seconds=time.monotonic()-start,updated_at=now())
            parent.replace_json(root/DIRECTORY/'RUN_STATUS.json',result)
            return result
        finally: store.close()


def status(root):
    root=Path(root).resolve(); manifest=strict_json((root/TRANSITION).read_text())
    db=connect(root,readonly=True)
    try:
        jobs=dict(db.execute('SELECT status,count(*) FROM single_reference_jobs GROUP BY status'))
        attempts=dict(db.execute('SELECT status,count(*) FROM single_reference_attempts GROUP BY status'))
        old=db.execute('SELECT count(*) FROM attempts').fetchone()[0]
        return dict(model=manifest['model'],jobs_by_status=jobs,attempts_by_status=attempts,
                    attempt_count=sum(attempts.values()),combined_attempt_count=old+sum(attempts.values()))
    finally: db.close()


def _row(store,job):
    case=store.case(job)
    attempt=store.db.execute('SELECT * FROM single_reference_attempts WHERE job_key=?',(job['job_key'],)).fetchone()
    receipt=store.receipt(attempt) if attempt and attempt['receipt_path'] else None
    opinion=receipt['opinion'] if receipt else missing_opinion(case,status='call_failed',reason=job['status'])
    points=[]
    for p in opinion['points']:
        valid=p['status']=='valid'
        score=p['strength']*(-1 if p['direction']=='down' else 1) if valid else None
        points.append(dict(p,score=score,mask=valid))
    return dict(record_id=case['record_id'],family=job['family'],split=job['split'],model=MODEL,
        input_sha256=case['input_sha256'],reference_sha256=case['reference']['reference_sha256'],
        source_ids=[t['source_id'] for t in case['request']['texts']],points=points,
        job_key=job['job_key'],attempt_status=job['status'],
        usage_status=receipt.get('usage_status','unavailable') if receipt else 'unavailable',
        receipt_path=attempt['receipt_path'] if attempt else None,
        receipt_sha256=attempt['receipt_sha256'] if attempt else None)


def export(root,output):
    root,output=Path(root).resolve(),Path(output).resolve()
    with parent.campaign_lock(root):
        manifest=verify(root); store=Store(root,manifest)
        try:
            store.recover(); summary=store.summary()
            if any(summary['jobs_by_status'].get(k) for k in ('pending','reserved')):
                raise ValueError('single export requires every record terminal')
            output.mkdir(parents=True,exist_ok=False)
            counts=Counter(); strata=defaultdict(Counter); record_strata=defaultdict(Counter); usage_missing=0; n=0
            with (output/'SINGLE_BINDINGS.jsonl').open('w') as stream:
                for job in store.jobs():
                    row=_row(store,job); stream.write(canonical(row)+'\n'); n+=1
                    usage_missing+=row['usage_status']!='available'
                    group=row['family']+'/'+row['split']
                    record_strata[group]['records']+=1
                    record_strata[group][row['attempt_status']]+=1
                    record_strata[group]['usage_missing']+=row['usage_status']!='available'
                    for point in row['points']:
                        counts[point['status']]+=1; strata[row['family']+'/'+row['split']][point['status']]+=1
            result=dict(schema='single-reference-export-v1',campaign=str(root),model=MODEL,
                transition_sha256=file_sha256(root/TRANSITION),record_count=n,
                point_status_counts=dict(counts),family_split_point_counts={k:dict(v) for k,v in strata.items()},
                family_split_record_counts={k:dict(v) for k,v in record_strata.items()},
                usage_missing_records=usage_missing,usage_denominator_records=n,
                bindings_sha256=file_sha256(output/'SINGLE_BINDINGS.jsonl'),
                full_training_ready=False,**{k:v for k,v in summary.items() if k not in ('model','record_count','full_training_ready')})
            write_receipt(output/'MANIFEST.json',result)
            return result
        finally: store.close()


def load_export(output):
    output=Path(output).resolve(); manifest=strict_json((output/'MANIFEST.json').read_text())
    root=Path(manifest['campaign'])
    if file_sha256(output/'SINGLE_BINDINGS.jsonl')!=manifest['bindings_sha256'] or file_sha256(root/TRANSITION)!=manifest['transition_sha256']:
        raise ValueError('single export hash mismatch')
    transition=verify(root); store=Store(root,transition)
    try:
        store.recover(); jobs={j['job_key']:j for j in store.jobs()}; seen=set()
        for row in parent.records(output/'SINGLE_BINDINGS.jsonl'):
            key=row['job_key']
            if key in seen or key not in jobs or row!=_row(store,jobs[key]):
                raise ValueError('single exported score/provenance mismatch')
            seen.add(key); yield row
        if len(seen)!=manifest['record_count'] or len(seen)!=len(jobs):
            raise ValueError('single export cohort incomplete')
    finally: store.close()
