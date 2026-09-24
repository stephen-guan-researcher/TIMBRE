"""Explicit team feature snapshots. This is S, not a completed S+M training bundle."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path

import torch

from scripts.forecast_prompt_search import canonical, digest
from . import MODELS, PROTOCOL
from .aggregate import aggregate_record
from .client import make_payload, validate_receipt_content
from .inputs import make_case
from .protocol import missing_opinion, strict_json
from .store import JobStore, file_sha256, job_for_case, now

FIELDS = ('expert0', 'expert1', 'expert2', 'consensus', 'agreement', 'dispersion', 'coverage')
STATUS = dict(not_dispatched=0, call_failed=1, invalid=2, abstain=3, neutral=4, up=5, down=6)
FILES = ('TEAM_BINDINGS.jsonl', 'SOURCE_LINEAGE.jsonl', 'FAILURES.jsonl', 'VALIDATION.json')


@dataclass(frozen=True)
class TeamBatch:
    values: torch.Tensor
    mask: torch.Tensor
    status: torch.Tensor
    hours: torch.Tensor
    target_mask: torch.Tensor
    reference: torch.Tensor
    reference_mask: torch.Tensor
    record_ids: tuple[str, ...]
    model_ids: tuple[str, ...]
    receipts: tuple


def _features(aggregate):
    return dict(aggregate, points=[{k: v for k, v in point.items() if k != 'experts'}
                                   for point in aggregate['points']])


def _receipt_opinion(case, model, descriptor, campaign):
    if descriptor['model_id'] != model:
        raise ValueError('receipt model order mismatch')
    path = descriptor.get('path')
    if path is None:
        state = descriptor['status']
        if state not in ('pending', 'no_evidence', 'uncertain'):
            raise ValueError('attempted expert state is missing its receipt')
        return missing_opinion(case, status='call_failed' if state == 'uncertain' else 'not_dispatched',
                               reason='no_evidence' if state == 'no_evidence' else state)
    if file_sha256(path) != descriptor['sha256']:
        raise ValueError('raw expert receipt hash mismatch')
    receipt = strict_json(Path(path).read_text()); job = job_for_case(case, model)
    if (receipt.get('campaign_sha256') != digest(campaign) or receipt.get('job_key') != job['job_key']
            or receipt.get('job_identity') != job['identity'] or receipt.get('attempt_id') != descriptor['attempt_id']
            or receipt.get('status') != descriptor['status']
            or receipt.get('payload_sha256') != digest(make_payload(case, model))):
        raise ValueError('raw expert receipt identity mismatch')
    return validate_receipt_content(receipt, case, model)


def _source_rows(path):
    with Path(path).open('rb') as stream:
        line_number = 0
        while True:
            offset = stream.tell(); line = stream.readline()
            if not line:
                return
            line_number += 1
            if line.strip():
                yield strict_json(line), dict(path=str(Path(path).resolve()), byte_offset=offset,
                    byte_length=len(line), line_number=line_number, sha256=hashlib.sha256(line).hexdigest())


def export_team_dataset(campaign: Path, output: Path) -> dict:
    from scripts.score_expert_references import load_campaign, campaign_lock, records
    campaign, output = Path(campaign).resolve(), Path(output).resolve()
    manifest = load_campaign(campaign)
    with campaign_lock(campaign):
        output.mkdir(parents=True, exist_ok=False)
        store = JobStore(campaign/'JOBS.sqlite3', campaign=manifest)
        try:
            store.recover(campaign/'receipts')
            refs = {r['record_id']: r for r in records(campaign/'REFERENCES.jsonl')}
            status_counts = Counter(); strata = defaultdict(Counter); record_count = point_count = consensus_count = 0
            with (output/'TEAM_BINDINGS.jsonl').open('w') as bindings, (output/'SOURCE_LINEAGE.jsonl').open('w') as lineage, (output/'FAILURES.jsonl').open('w') as failures:
                for split, source in manifest['sources'].items():
                    for record, source_receipt in _source_rows(source['path']):
                        case = make_case(record, refs[record['record_id']]); opinions = {}; receipts = []
                        for model in MODELS:
                            job = store.get_job(job_for_case(case, model)['job_key']); attempt = job['attempt']
                            descriptor = dict(model_id=model, status=job['status'], attempt_id=attempt['id'] if attempt else None,
                                path=attempt['receipt_path'] if attempt else None, sha256=attempt['receipt_sha256'] if attempt else None)
                            opinion = _receipt_opinion(case, model, descriptor, manifest)
                            opinions[model] = opinion; receipts.append(descriptor)
                            for point in opinion['points']:
                                state = point['direction'] if point['status'] == 'valid' else point['status']
                                status_counts[state] += 1; strata[f'{split}/{record["family"]}'][state] += 1
                                if point['status'] not in ('valid', 'abstain'):
                                    failures.write(canonical(dict(record_id=record['record_id'], model_id=model,
                                        hour=point['hour'], status=point['status'], reason=point['reason']))+'\n')
                        aggregate = aggregate_record(case, opinions)
                        record_count += 1; point_count += len(aggregate['points'])
                        consensus_count += sum(p['consensus_score'] is not None for p in aggregate['points'])
                        binding = dict(record_id=record['record_id'], input_sha256=record['input_sha256'],
                                       reference=case['reference'], features=_features(aggregate), receipts=receipts)
                        bindings.write(canonical(binding)+'\n')
                        lineage.write(canonical(dict(record_id=record['record_id'], input_sha256=record['input_sha256'],
                            split=split, family=record['family'], source_record=source_receipt))+'\n')
                for stream in (bindings, lineage, failures):
                    stream.flush(); os.fsync(stream.fileno())
            if record_count != manifest['record_count'] or record_count*3 != store.summary()['job_count']:
                raise ValueError('export does not cover every configured record/expert slot')
            valid_count = sum(status_counts[k] for k in ('up', 'down', 'neutral'))
            unfinished = sum(store.summary()['jobs_by_status'].get(s, 0) for s in ('pending', 'reserved'))
            validation = dict(record_count=record_count, configured_expert_slots=record_count*3,
                target_points=point_count, opinion_points=point_count*3, status_counts=dict(status_counts),
                by_split_family={k: dict(v) for k, v in strata.items()}, mean_coverage=valid_count/(point_count*3),
                consensus_points=consensus_count, consensus_coverage=consensus_count/point_count,
                valid_opinion_points=valid_count, unfinished_jobs=unfinished, ledger=store.summary(),
                no_scoring_signal=not bool(valid_count), full_training_ready=False)
            (output/'VALIDATION.json').write_text(canonical(validation)+'\n')
            result = dict(schema='expert-team-dataset-v1', protocol=PROTOCOL, model_ids=list(MODELS),
                fields=list(FIELDS), status_codes=STATUS, record_count=record_count,
                files={name: file_sha256(output/name) for name in FILES},
                campaign_manifest=dict(path=str(campaign/'CAMPAIGN.json'), sha256=file_sha256(campaign/'CAMPAIGN.json')),
                score_component_ready=bool(valid_count) and not unfinished and not store.summary()['jobs_by_status'].get('fatal', 0),
                full_training_ready=False, fixture_only=manifest['fixture_only'], created_at=now())
            (output/'TEAM_MANIFEST.json').write_text(canonical(result)+'\n')
            return result
        finally:
            store.close()


class TeamReferenceDataset:
    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        manifest = strict_json((self.root/'TEAM_MANIFEST.json').read_text()); self.manifest = manifest
        if (manifest.get('schema') != 'expert-team-dataset-v1' or manifest.get('protocol') != PROTOCOL
                or manifest.get('model_ids') != list(MODELS) or manifest.get('fields') != list(FIELDS)
                or manifest.get('status_codes') != STATUS or manifest.get('full_training_ready') is not False
                or set(manifest.get('files', {})) != set(FILES)):
            raise ValueError('team dataset schema/model/field identity mismatch')
        for name in FILES:
            if file_sha256(self.root/name) != manifest['files'][name]:
                raise ValueError('team dataset file hash mismatch')
        cp = manifest['campaign_manifest']
        if file_sha256(cp['path']) != cp['sha256']:
            raise ValueError('campaign manifest drift')
        self.campaign = strict_json(Path(cp['path']).read_text())
        reference_path = Path(cp['path']).parent/'REFERENCES.jsonl'
        if file_sha256(reference_path) != self.campaign['references_sha256']:
            raise ValueError('canonical reference snapshot hash mismatch')
        self.references = {}
        with reference_path.open() as stream:
            for line in stream:
                reference = strict_json(line); rid = reference['record_id']
                if rid in self.references:
                    raise ValueError('duplicate canonical reference')
                self.references[rid] = reference
        for source in self.campaign['sources'].values():
            if file_sha256(source['path']) != source['sha256']:
                raise ValueError('dataset source file drift')
        self.index = {}
        with (self.root/'TEAM_BINDINGS.jsonl').open('rb') as stream:
            while True:
                position = stream.tell(); raw = stream.readline()
                if not raw:
                    break
                row = strict_json(raw); rid = row['record_id']
                if rid in self.index:
                    raise ValueError('duplicate binding record')
                self.index[rid] = (position, len(raw), hashlib.sha256(raw).hexdigest())
        self.lineage = {}
        for line in (self.root/'SOURCE_LINEAGE.jsonl').read_text().splitlines():
            row = strict_json(line)
            if row['record_id'] in self.lineage:
                raise ValueError('duplicate lineage record')
            self.lineage[row['record_id']] = row
        if len(self.index) != manifest['record_count'] or set(self.index) != set(self.lineage):
            raise ValueError('dataset record count/lineage mismatch')

    def _row(self, rid):
        if rid not in self.index:
            raise ValueError('unknown team record id')
        offset, length, sha = self.index[rid]
        with (self.root/'TEAM_BINDINGS.jsonl').open('rb') as stream:
            stream.seek(offset); raw = stream.read(length)
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError('binding changed after loading')
        binding = strict_json(raw); lineage = self.lineage[rid]; source = lineage['source_record']
        if binding['reference'] != self.references.get(rid):
            raise ValueError('binding reference differs from canonical campaign snapshot')
        expected_path = self.campaign['sources'][lineage['split']]['path']
        if source['path'] != expected_path:
            raise ValueError('lineage source path mismatch')
        with Path(source['path']).open('rb') as stream:
            stream.seek(source['byte_offset']); raw = stream.read(source['byte_length'])
        if hashlib.sha256(raw).hexdigest() != source['sha256']:
            raise ValueError('source record changed')
        record = strict_json(raw); case = make_case(record, binding['reference'])
        if binding['record_id'] != case['record_id'] or binding['input_sha256'] != case['input_sha256']:
            raise ValueError('binding input identity mismatch')
        if len(binding['receipts']) != 3:
            raise ValueError('exactly three expert receipt states required')
        opinions = {model: _receipt_opinion(case, model, receipt, self.campaign)
                    for model, receipt in zip(MODELS, binding['receipts'])}
        aggregate = aggregate_record(case, opinions)
        if canonical(_features(aggregate)) != canonical(binding['features']):
            raise ValueError('team aggregation does not match raw opinions')
        return case, aggregate, binding['receipts']

    def batch(self, record_ids: list[str]) -> TeamBatch:
        if not record_ids or len(record_ids) != len(set(record_ids)):
            raise ValueError('nonempty unique record IDs required')
        rows = [self._row(rid) for rid in record_ids]
        batch_size = len(rows); horizon = max(len(row[1]['points']) for row in rows)
        values = torch.zeros(batch_size, horizon, 7); mask = torch.zeros_like(values, dtype=torch.bool)
        status = torch.zeros(batch_size, horizon, 3, dtype=torch.long)
        hours = torch.zeros(batch_size, horizon, dtype=torch.float64)
        target_mask = torch.zeros(batch_size, horizon, dtype=torch.bool)
        reference = torch.zeros(batch_size, horizon); reference_mask = torch.zeros_like(target_mask)
        for b, (case, aggregate, receipts) in enumerate(rows):
            length = len(aggregate['points']); target_mask[b, :length] = True
            hours[b, :length] = torch.tensor(case['request']['forecast_offsets_hours'], dtype=torch.float64)
            reference[b, :length] = torch.tensor(case['reference']['median'])
            reference_mask[b, :length] = torch.tensor(case['reference']['mask'])
            for t, point in enumerate(aggregate['points']):
                features = [*point['expert_scores'], point['consensus_score'], point['agreement'], point['dispersion'], point['coverage']]
                for f, value in enumerate(features):
                    if value is not None:
                        values[b, t, f] = value; mask[b, t, f] = True
                for m, opinion in enumerate(point['experts']):
                    name = opinion['direction'] if opinion['status'] == 'valid' else opinion['status']
                    status[b, t, m] = STATUS[name]
        if not torch.isfinite(values).all() or not torch.isfinite(reference[reference_mask]).all():
            raise ValueError('nonfinite team tensor')
        return TeamBatch(values, mask, status, hours, target_mask, reference, reference_mask,
                         tuple(record_ids), MODELS, tuple(row[2] for row in rows))
