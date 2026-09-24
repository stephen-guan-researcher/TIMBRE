#!/usr/bin/env python3
"""Losslessly adapt already-exposed TUNE inputs, with no scoring or labels."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime,timedelta,timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.prepare_fixed_evidence_training import history_grid,iso,rows,sha,index
from scripts.fixed_evidence_eval import check_separation,validate_record
from timeline_v2.fixed_evidence.data import _canonical,_digest,_record,_stamp


def template_key(record):
    family=record['family']
    domain=('NHC' if family=='NHC' else record['entity_id'].split(':')[0] if family=='CAF'
            else record['entity_id'])
    return family,domain


def convert_tune(record,documents,template):
    if record['split']!='TUNE':raise PermissionError('this adapter accepts already-exposed TUNE only')
    validate_record(record)
    texts=[]
    for ref in record['text_refs']:
        source=documents.get(ref['source_id'])
        if source is None or source['source_id']!=ref['source_id']:raise ValueError('missing source identity')
        texts.append(dict(**ref,text=source['text']))
    origin=_stamp(record['origin']);sampling=template['history_sampling']
    if record['family']=='NHC':
        end=datetime.fromtimestamp(int(origin.timestamp())//10800*10800,timezone.utc)
    elif record['family']=='CAF':end=origin
    elif sampling['kind']=='calendar':end=(origin.replace(day=1)-timedelta(days=1)).replace(day=1)
    else:end=origin-timedelta(hours=sampling['step_hours'])
    times=history_grid(iso(end),template['history_length'],sampling)
    positions={_stamp(t):i for i,t in enumerate(times)}
    values=[None]*len(times);mask=[False]*len(times);available=[None]*len(times)
    for point in record['history']:
        t=_stamp(point['time'])
        if t not in positions:raise ValueError('TUNE observation outside native grid')
        i=positions[t]
        if mask[i]:raise ValueError('duplicate TUNE observation')
        values[i]=point['value'];mask[i]=True;available[i]=point['available_at']
    if len(template['variable_ids'])!=1:raise ValueError('unbound extra TUNE variables')
    request=dict(record_id=record['record_id'],domain=template['domain'],target=template['target'],
        origin=record['origin'],history=deepcopy(record['history']),texts=texts,
        forecast_offsets_hours=[(_stamp(t)-origin).total_seconds()/3600 for t in record['target_times']],
        split='development',source_kind=record['source_kind'])
    result=dict(record_id=record['record_id'],input_sha256=_digest(request),family=record['family'],
        entity_id=record['entity_id'],group_id=record['group_id'],split='TUNE',request=request,
        variable_ids=list(template['variable_ids']),history_times=times,history_sampling=dict(sampling),
        context=[values],context_mask=[mask],context_available_at=[available],target_times=list(record['target_times']))
    _record(result)
    return result


def publish_tune(records,documents,templates,fit_members,final_metadata,source_hashes,output,*,expected_counts):
    output=Path(output)
    if output.exists():raise FileExistsError('new TUNE output directory required')
    if any(r['split']!='TUNE' for r in records):raise PermissionError('only TUNE input staging is allowed')
    if dict(Counter(r['family'] for r in records))!=expected_counts:raise ValueError('fixed TUNE counts differ')
    index(records)
    check_separation(fit_members,records)
    check_separation(records,final_metadata)
    def verify():
        for path,expected in source_hashes.items():
            if sha(path)!=expected:raise ValueError('source hash mismatch: '+path)
    verify()
    converted=[];sources={};stats={f:Counter() for f in expected_counts}
    for original in records:
        result=convert_tune(original,documents,templates[template_key(original)])
        converted.append(result);request=result['request'];c=stats[result['family']]
        c['records']+=1;c['history_slots']+=len(result['history_times']);c['observations']+=len(request['history'])
        c['missing_history_slots']+=len(result['history_times'])-len(request['history']);c['empty_text_records']+=not request['texts']
        for s in request['texts']:
            payload=dict(**s,text_sha256=hashlib.sha256(s['text'].encode()).hexdigest(),
                         availability_kind=request['source_kind'],source_set=[s['source_id']],
                         encoding_status='pending_fixed_encoder_binding')
            sid=s['source_id']
            if sid in sources and sources[sid]!=payload:raise ValueError('TUNE source identity conflict: '+sid)
            sources[sid]=payload
    verify()
    output.mkdir(parents=True,exist_ok=False)
    try:
        streams={'RECORDS.jsonl':converted,'REQUESTS.jsonl':[r['request'] for r in converted],
                 'SOURCE_VIEWS_PENDING.jsonl':[sources[k] for k in sorted(sources)],
                 'INPUT_IDENTITIES.jsonl':[dict(record_id=r['record_id'],input_sha256=r['input_sha256']) for r in converted]}
        for name,items in streams.items():
            with (output/name).open('xb') as stream:
                for item in items:stream.write(_canonical(item)+b'\n')
        verify()
        manifest=dict(schema='fixed-evidence-tune-input-staging-v1',status='TUNE_INPUTS_STAGED_NOT_TRAINING_READY',
            records=len(records),families={k:dict(v) for k,v in stats.items()},source_views=len(sources),
            source_hashes=source_hashes,outputs={name:sha(output/name) for name in streams},
            training_allowed=False,semantic_acceptance=False,model_calls=0,future_target_values_read=False,
            new_api_authorization=False,original_evaluation_records_changed=0,
            scope='exact already-exposed TUNE membership/history/source bytes; source kinds retained from evaluation metadata',
            request_metadata='domain/target/native history schema inherited from FIT; NHC scope says validation, never TRAIN',
            pending=['fixed full-token encoding','accepted fixed score and memory bindings','complete G0 acceptance'])
        with (output/'TUNE_STAGING_MANIFEST.json').open('xb') as stream:stream.write(_canonical(manifest)+b'\n')
        return manifest
    except Exception as exc:
        with (output/'FAILED.json').open('xb') as stream:stream.write(_canonical(dict(error=str(exc),training_allowed=False))+b'\n')
        raise


def prepare(fit_staging,evaluation_pack,output):
    pinned={}
    def pin(path,expected=None):
        path=Path(path).resolve();actual=sha(path)
        if expected is not None and actual!=expected:raise ValueError('source hash mismatch: '+str(path))
        pinned[str(path)]=actual;return path
    s=json.loads(pin(fit_staging/'STAGING_MANIFEST.json').read_text())
    e=json.loads(pin(evaluation_pack/'MANIFEST.json').read_text())
    if s['records']!=14865:raise ValueError('complete fixed FIT staging required')
    for path,expected in s['source_hashes'].items():pin(path,expected)
    templates={};fit_ids=set()
    for r in rows(pin(fit_staging/'RECORDS.jsonl',s['outputs']['RECORDS.jsonl'])):
        _record(r);key=template_key(r);fit_ids.add(r['record_id'])
        template=dict(domain=r['request']['domain'],target=r['request']['target'],
            history_length=len(r['history_times']),history_sampling=r['history_sampling'],variable_ids=r['variable_ids'])
        if r['family']=='NHC':template['domain']=template['domain'].replace('archived accepted TRAIN inputs','already-exposed validation inputs')
        if key in templates and templates[key]!=template:raise ValueError('FIT template is not fixed for '+str(key))
        templates[key]=template
    fit=list(rows(pin(evaluation_pack/'TRAINING_EXCLUSION.jsonl',e['outputs']['TRAINING_EXCLUSION.jsonl'])))
    if fit_ids!=set(index(fit)):raise ValueError('FIT identities differ from evaluation exclusion')
    evaluation=list(rows(pin(evaluation_pack/'RECORDS.jsonl',e['outputs']['RECORDS.jsonl'])))
    documents={}
    for source in rows(pin(evaluation_pack/'SOURCES.jsonl',e['outputs']['SOURCES.jsonl'])):
        if source['source_id'] in documents:raise ValueError('duplicate evaluation source')
        documents[source['source_id']]=source
    tune=[r for r in evaluation if r['split']=='TUNE']
    final=[r for r in evaluation if r['split']=='FINAL_TEST_CANDIDATE']
    for path in (Path(__file__),ROOT/'scripts/qwen_impact_protocol.py',ROOT/'scripts/forecast_prompt_search.py'):
        pin(path)
    return publish_tune(tune,documents,templates,fit,final,pinned,output,
        expected_counts={'BTC':128,'AULF':705,'NHC':807,'TimeMMD':599,'CAF':267})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('fit-staging','evaluation-pack','output'):parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(prepare(args.fit_staging.resolve(),args.evaluation_pack.resolve(),args.output.resolve()),indent=2))
