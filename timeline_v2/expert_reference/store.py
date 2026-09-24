"""Durable attempts: reservation before send, immutable receipts before completion."""
from __future__ import annotations

from contextlib import contextmanager
import copy
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import sqlite3
import tempfile
import threading

from scripts.forecast_prompt_search import canonical, digest
from timeline_v2.fixed_evidence.data import _hash
from . import PROTOCOL, MODELS, GENERATION
from .protocol import PROMPT_SHA256, strict_json

TERMINAL = ('completed', 'invalid', 'http_error', 'fatal', 'uncertain')
RETRYABLE = (429, 500, 502, 503, 504)


def now():
    return datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z')


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def job_for_case(case, model_id):
    if model_id not in MODELS:
        raise ValueError('unconfigured model')
    identity = dict(protocol=PROTOCOL, record_id=case['record_id'], input_sha256=case['input_sha256'],
        geometry_sha256=case['reference']['geometry_sha256'],
        reference_sha256=case['reference']['reference_sha256'], model_id=model_id,
        prompt_sha256=PROMPT_SHA256, generation=copy.deepcopy(GENERATION))
    return dict(job_key=digest(identity), identity=identity, case=case)


def safe_receipt_path(root: Path, job_key: str, attempt_id: int) -> Path:
    _hash(job_key, 'job_key')
    if type(attempt_id) is not int or attempt_id <= 0:
        raise ValueError('positive integer attempt id required')
    root = Path(root).resolve()
    path = root / job_key / f'{attempt_id}.json'
    if not path.resolve().is_relative_to(root):
        raise ValueError('receipt path escapes root')
    return path


def write_receipt(path: Path, receipt: dict):
    """Publish without replacement, fsync file and directory before DB commit."""
    data = (canonical(receipt) + '\n').encode()
    write_bytes_immutable(path, data)


def write_bytes_immutable(path: Path, data: bytes):
    """Publish a complete file atomically; never expose a partial final path."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix='.pending-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(data); stream.flush(); os.fsync(stream.fileno())
        os.link(temp, path)  # Atomic and refuses an existing receipt.
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        os.unlink(temp)


class JobStore:
    def __init__(self, path: Path, *, campaign: dict):
        required = {'schema', 'protocol', 'models', 'sources', 'references_sha256', 'prompt_sha256',
                    'generation', 'execution_plan_sha256', 'base_attempt_limit', 'retry_attempt_limit',
                    'pilot_attempt_limit', 'endpoint'}
        if not required <= set(campaign) or campaign['protocol'] != PROTOCOL or campaign['models'] != list(MODELS):
            raise ValueError('campaign identity missing or unsupported')
        for key in ('references_sha256', 'prompt_sha256', 'execution_plan_sha256'):
            _hash(campaign[key], key)
        for key in ('base_attempt_limit', 'retry_attempt_limit', 'pilot_attempt_limit'):
            if type(campaign[key]) is not int or campaign[key] < 0:
                raise ValueError('finite integer campaign limits required')
        self.path = Path(path).resolve(); self.path.parent.mkdir(parents=True, exist_ok=True)
        self.campaign = copy.deepcopy(campaign); self.campaign_sha256 = digest(campaign)
        self.lock = threading.RLock()
        self.db = sqlite3.connect(self.path, timeout=30, isolation_level=None, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute('PRAGMA journal_mode=WAL'); self.db.execute('PRAGMA synchronous=FULL')
        self.db.execute('PRAGMA foreign_keys=ON')
        self.db.executescript('''
            CREATE TABLE IF NOT EXISTS metadata (id INTEGER PRIMARY KEY CHECK(id=1), campaign TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS jobs (job_key TEXT PRIMARY KEY, identity TEXT NOT NULL, status TEXT NOT NULL, case_sha256 TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS attempts (
                id INTEGER PRIMARY KEY AUTOINCREMENT, job_key TEXT NOT NULL REFERENCES jobs(job_key),
                ordinal INTEGER NOT NULL, phase TEXT NOT NULL, retry INTEGER NOT NULL,
                status TEXT NOT NULL, receipt_path TEXT, receipt_sha256 TEXT, created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL, UNIQUE(job_key, ordinal));
            CREATE INDEX IF NOT EXISTS attempts_job ON attempts(job_key, id);
        ''')
        try:
            with self.transaction():
                row = self.db.execute('SELECT campaign FROM metadata WHERE id=1').fetchone()
                if row and row[0] != canonical(campaign):
                    raise ValueError('campaign identity drift')
                self.db.execute('INSERT OR IGNORE INTO metadata VALUES(1,?)', (canonical(campaign),))
        except BaseException:
            self.db.close(); raise

    @contextmanager
    def transaction(self):
        with self.lock:
            self.db.execute('BEGIN IMMEDIATE')
            try:
                yield
                self.db.execute('COMMIT')
            except BaseException:
                self.db.execute('ROLLBACK'); raise

    def add_jobs(self, jobs: list[dict]):
        with self.transaction():
            for job in jobs:
                key, identity = job['job_key'], job['identity']
                _hash(key, 'job_key')
                if digest(identity) != key or identity.get('model_id') not in self.campaign['models']:
                    raise ValueError('job identity mismatch')
                for name in ('protocol', 'prompt_sha256', 'generation'):
                    if identity.get(name) != self.campaign[name]:
                        raise ValueError('job/campaign identity mismatch')
                raw = canonical(identity)
                case = job['case']
                if job_for_case(case, identity['model_id'])['identity'] != identity:
                    raise ValueError('job case binding mismatch')
                case_path = self.path.parent/'cases'/(identity['reference_sha256']+'.json')
                case_bytes = (canonical(case)+'\n').encode()
                if case_path.exists():
                    if case_path.read_bytes() != case_bytes:
                        raise ValueError('immutable job case changed')
                else:
                    write_bytes_immutable(case_path, case_bytes)
                case_sha = hashlib.sha256(case_bytes).hexdigest()
                old = self.db.execute('SELECT identity FROM jobs WHERE job_key=?', (key,)).fetchone()
                if old and old[0] != raw:
                    raise ValueError('job identity drift')
                self.db.execute('INSERT OR IGNORE INTO jobs VALUES(?,?,?,?)', (key, raw, 'pending', case_sha))
            count = self.db.execute('SELECT count(*) FROM jobs').fetchone()[0]
            if count > self.campaign['base_attempt_limit']:
                raise ValueError('job count exceeds initial attempt authorization')

    def claim(self, job_key: str, *, phase: str, retry: bool = False) -> int | None:
        if phase not in ('pilot', 'full') or type(retry) is not bool:
            raise ValueError('invalid dispatch phase')
        with self.transaction():
            job = self.db.execute('SELECT * FROM jobs WHERE job_key=?', (job_key,)).fetchone()
            if job is None:
                raise ValueError('unknown job')
            previous = self.db.execute('SELECT * FROM attempts WHERE job_key=? ORDER BY ordinal DESC LIMIT 1', (job_key,)).fetchone()
            if retry:
                if phase != 'full' or previous is None or previous['ordinal'] != 1 or previous['status'] != 'http_error':
                    return None
                receipt = self._read_receipt(previous, previous['receipt_path'], previous['receipt_sha256'])
                if receipt.get('http_status') not in RETRYABLE:
                    return None
            elif previous is not None or job['status'] != 'pending':
                return None
            kind_count = self.db.execute('SELECT count(*) FROM attempts WHERE retry=?', (int(retry),)).fetchone()[0]
            limit = self.campaign['retry_attempt_limit' if retry else 'base_attempt_limit']
            if kind_count >= limit:
                return None
            if phase == 'pilot' and self.db.execute("SELECT count(*) FROM attempts WHERE phase='pilot'").fetchone()[0] >= self.campaign['pilot_attempt_limit']:
                return None
            stamp = now()
            cursor = self.db.execute('INSERT INTO attempts(job_key,ordinal,phase,retry,status,created_at,updated_at) VALUES(?,?,?,?,?,?,?)',
                                     (job_key, 2 if retry else 1, phase, int(retry), 'reserved', stamp, stamp))
            self.db.execute("UPDATE jobs SET status='reserved' WHERE job_key=?", (job_key,))
            return cursor.lastrowid

    def _read_receipt(self, attempt, path, expected_hash=None):
        expected_path = safe_receipt_path(self.path.parent/'receipts', attempt['job_key'], attempt['id'])
        if path is None or Path(path).resolve() != expected_path.resolve():
            raise ValueError('receipt path mismatch')
        actual_hash = file_sha256(path)
        if expected_hash is not None and actual_hash != expected_hash:
            raise ValueError('receipt hash mismatch')
        receipt = strict_json(Path(path).read_text())
        identity = strict_json(self.db.execute('SELECT identity FROM jobs WHERE job_key=?', (attempt['job_key'],)).fetchone()[0])
        if (receipt.get('schema') != 'expert-reference-receipt-v1' or receipt.get('campaign_sha256') != self.campaign_sha256
                or receipt.get('job_key') != attempt['job_key'] or type(receipt.get('attempt_id')) is not int
                or receipt['attempt_id'] != attempt['id'] or receipt.get('job_identity') != identity
                or receipt.get('status') not in TERMINAL):
            raise ValueError('receipt identity/status mismatch')
        from .client import validate_receipt_content
        validate_receipt_content(receipt, self.read_case(attempt['job_key']), identity['model_id'])
        return receipt

    def read_case(self, key):
        with self.lock:
            row = self.db.execute('SELECT identity,case_sha256 FROM jobs WHERE job_key=?', (key,)).fetchone()
            if row is None:
                raise ValueError('unknown case job')
            identity = strict_json(row['identity'])
            path = self.path.parent/'cases'/(identity['reference_sha256']+'.json')
            if file_sha256(path) != row['case_sha256']:
                raise ValueError('registered case hash mismatch')
            case = strict_json(path.read_text())
            if job_for_case(case, identity['model_id'])['identity'] != identity:
                raise ValueError('registered case identity mismatch')
            return case

    def retry_eligible(self, key):
        with self.lock:
            job = self.get_job(key); attempt = job['attempt']
            if attempt is None or attempt['ordinal'] != 1 or attempt['status'] != 'http_error':
                return False
            if self.summary()['retry_attempt_count'] >= self.campaign['retry_attempt_limit']:
                return False
            receipt = self._read_receipt(attempt, attempt['receipt_path'], attempt['receipt_sha256'])
            return receipt.get('http_status') in RETRYABLE

    def finish(self, attempt_id: int, *, status: str, receipt_path: str | None, receipt_sha256: str | None):
        if status not in TERMINAL:
            raise ValueError('terminal attempt status required')
        _hash(receipt_sha256, 'receipt_sha256')
        with self.transaction():
            attempt = self.db.execute('SELECT * FROM attempts WHERE id=?', (attempt_id,)).fetchone()
            if attempt is None:
                raise ValueError('unknown attempt')
            receipt = self._read_receipt(attempt, receipt_path, receipt_sha256)
            if receipt['status'] != status:
                raise ValueError('receipt status mismatch')
            if attempt['status'] != 'reserved':
                if (attempt['status'], attempt['receipt_path'], attempt['receipt_sha256']) == (status, str(Path(receipt_path).resolve()), receipt_sha256):
                    return
                raise ValueError('cannot rewrite terminal attempt')
            self.db.execute('UPDATE attempts SET status=?,receipt_path=?,receipt_sha256=?,updated_at=? WHERE id=?',
                            (status, str(Path(receipt_path).resolve()), receipt_sha256, now(), attempt_id))
            self.db.execute('UPDATE jobs SET status=? WHERE job_key=?', (status, attempt['job_key']))

    def recover(self, receipt_root: Path) -> dict:
        # Caller must hold the campaign execution lock so no worker is in flight.
        if Path(receipt_root).resolve() != (self.path.parent/'receipts').resolve():
            raise ValueError('unexpected receipt root')
        with self.transaction():
            for attempt in self.db.execute('SELECT * FROM attempts ORDER BY id').fetchall():
                path = safe_receipt_path(receipt_root, attempt['job_key'], attempt['id'])
                if attempt['status'] == 'reserved':
                    if path.exists():
                        receipt = self._read_receipt(attempt, path)
                        status, receipt_path, sha = receipt['status'], str(path), file_sha256(path)
                    else:
                        status, receipt_path, sha = 'uncertain', None, None
                    self.db.execute('UPDATE attempts SET status=?,receipt_path=?,receipt_sha256=?,updated_at=? WHERE id=?',
                                    (status, receipt_path, sha, now(), attempt['id']))
                    self.db.execute('UPDATE jobs SET status=? WHERE job_key=?', (status, attempt['job_key']))
                elif attempt['receipt_path']:
                    receipt = self._read_receipt(attempt, attempt['receipt_path'], attempt['receipt_sha256'])
                    if receipt['status'] != attempt['status']:
                        raise ValueError('stored receipt status drift')
        return self.summary()

    def get_job(self, key):
        with self.lock:
            row = self.db.execute('SELECT * FROM jobs WHERE job_key=?', (key,)).fetchone()
            if row is None:
                raise ValueError('unknown job')
            attempt = self.db.execute('SELECT * FROM attempts WHERE job_key=? ORDER BY ordinal DESC LIMIT 1', (key,)).fetchone()
            return dict(job_key=key, identity=strict_json(row['identity']), status=row['status'],
                        attempt=dict(attempt) if attempt else None)

    def read_job_receipt(self, key):
        with self.lock:
            attempt = self.get_job(key)['attempt']
            if attempt is None or not attempt['receipt_path']:
                return None
            return self._read_receipt(attempt, attempt['receipt_path'], attempt['receipt_sha256'])

    def mark_no_evidence(self, key):
        with self.transaction():
            job = self.db.execute('SELECT status FROM jobs WHERE job_key=?', (key,)).fetchone()
            if job is None or job['status'] not in ('pending', 'no_evidence'):
                raise ValueError('cannot rewrite an attempted job as no evidence')
            self.db.execute("UPDATE jobs SET status='no_evidence' WHERE job_key=?", (key,))

    def summary(self) -> dict:
        with self.lock:
            jobs = dict(self.db.execute('SELECT status,count(*) FROM jobs GROUP BY status').fetchall())
            attempts = dict(self.db.execute('SELECT status,count(*) FROM attempts GROUP BY status').fetchall())
            return dict(job_count=sum(jobs.values()), jobs_by_status=jobs, attempts_by_status=attempts,
                        attempt_count=sum(attempts.values()), uncertain_jobs=jobs.get('uncertain', 0),
                        retry_attempt_count=self.db.execute('SELECT count(*) FROM attempts WHERE retry=1').fetchone()[0])

    def close(self):
        self.db.close()
