#!/usr/bin/env python3
"""Stage lossless fixed-cohort inputs, not an accepted E/S/M training bundle.

Reads original scoring inputs and timestamp-only metadata. It reconstructs
declared native history slots but never imputes observations, changes scorer
inputs, opens future label arrays, selects a teacher or computes memory.
"""
from __future__ import annotations

import argparse
import calendar
from collections import Counter
from copy import deepcopy
from datetime import datetime,timedelta,timezone
import hashlib
import json
from pathlib import Path
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.fixed_evidence_eval import check_separation
from timeline_v2.fixed_evidence.data import _canonical,_digest,_json,_record,_stamp


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def rows(path):
    with Path(path).open(encoding='utf-8') as stream:
        # Only physical newlines separate JSONL. Unicode text line separators
        # inside an original article must not manufacture additional records.
        for line in stream:
            if line.strip():yield _json(line)


def index(items):
    result={}
    for item in items:
        rid=item['record_id']
        if rid in result:raise ValueError('duplicate record identity: '+rid)
        result[rid]=item
    return result


def iso(t):return t.isoformat().replace('+00:00','Z')


def history_grid(end,count,sampling):
    if type(count) is not int or count<1:raise ValueError('positive native history length required')
    end=_stamp(end)
    if sampling['kind']=='fixed':
        step=sampling['step_hours']
        if type(step) not in (int,float) or not 0<step<float('inf'):raise ValueError('finite positive native step required')
        return [iso(end-timedelta(hours=step*i)) for i in range(count-1,-1,-1)]
    if sampling['kind']!='calendar':raise ValueError('unsupported history sampling')
    step=sampling['step_months'];anchor=sampling['anchor']
    if type(step) is not int or step<1 or anchor not in ('month_start','month_end'):
        raise ValueError('explicit positive calendar step and anchor required')
    result=[]
    for i in range(count-1,-1,-1):
        year,month=divmod(end.year*12+end.month-1-step*i,12);month+=1
        day=1 if anchor=='month_start' else calendar.monthrange(year,month)[1]
        result.append(iso(end.replace(year=year,month=month,day=day)))
    if _stamp(result[-1])!=end:raise ValueError('native calendar endpoint does not match anchor')
    return result


def caf_history_times(native,count):
    # CAF explicitly declares UTC as a logical replay clock, not publication
    # evidence. Reuse the original source adapter rather than relax _stamp.
    from scripts.prepare_qwen_full_scoring import day_time
    times=[iso(day_time(t)) for t in native['past_timestamp'][-count:]]
    if len(times)!=count:raise ValueError('CAF native history metadata too short')
    return times


def convert_record(request,horizon,membership,geometry):
    """An exact original request plus a separately supplied native grid."""
    if request.get('split')!='train_fit' or membership.get('split')!='FIT':
        raise PermissionError('staging is restricted to the fixed FIT cohort')
    rid=request['record_id']
    if horizon['record_id']!=rid or membership['record_id']!=rid or horizon['family']!=membership['family']:
        raise ValueError('membership/horizon identity differs: '+rid)
    if membership['origin']!=request['origin']:raise ValueError('membership origin differs: '+rid)
    times=list(geometry['history_times']);lookup={_stamp(t):i for i,t in enumerate(times)}
    if len(lookup)!=len(times):raise ValueError('duplicate history grid slots')
    values=[None]*len(times);masks=[False]*len(times);available=[None]*len(times)
    for point in request['history']:
        time=_stamp(point['time'])
        if time not in lookup:raise ValueError('observed history outside declared native grid: '+rid)
        i=lookup[time]
        if masks[i]:raise ValueError('duplicate history observation: '+rid)
        values[i]=point['value'];masks[i]=True;available[i]=point['available_at']
    if len(geometry['variable_ids'])!=1:
        raise ValueError('scalar scoring request cannot create unbound additional variable histories')
    result=dict(record_id=rid,input_sha256=_digest(request),family=membership['family'],
        entity_id=membership['entity_id'],group_id=membership['group_id'],split='FIT',request=deepcopy(request),
        variable_ids=list(geometry['variable_ids']),history_times=times,history_sampling=dict(geometry['history_sampling']),
        context=[values],context_mask=[masks],context_available_at=[available],
        target_times=list(horizon['native_target_timestamps']))
    if 'target_times' in membership and result['target_times']!=membership['target_times']:
        raise ValueError('membership target clocks differ: '+rid)
    if 'text_refs' in membership and membership['text_refs']!=[
            {k:s[k] for k in ('source_id','issued_at','available_at')} for s in request['texts']]:
        raise ValueError('membership source clocks/IDs differ: '+rid)
    _record(result)
    return result


def stage_inputs(request_paths,horizons,memberships,geometry,output,*,expected_counts,source_hashes,evaluation=()):
    output=Path(output)
    if output.exists():raise FileExistsError('staging output must be new: '+str(output))
    if set(request_paths)!=set(expected_counts) or any(type(n) is not int or n<1 for n in expected_counts.values()):
        raise ValueError('explicit nonempty family counts required')
    if not set(str(Path(p).resolve()) for p in request_paths.values())<=set(source_hashes):
        raise ValueError('request paths must have pinned source hashes')
    def verify_sources():
        for path,expected in source_hashes.items():
            if sha(path)!=expected:raise ValueError('source hash mismatch: '+str(path))
    verify_sources()
    if not set(horizons)==set(memberships)==set(geometry) or len(memberships)!=sum(expected_counts.values()):
        raise ValueError('complete horizon/membership/geometry panel required')
    check_separation(list(memberships.values()),list(evaluation))
    output.mkdir(parents=True,exist_ok=False)
    sources={};counts={f:Counter() for f in expected_counts};seen=set();identities=[]
    try:
        with (output/'RECORDS.jsonl').open('xb') as records_file:
            for family,path in request_paths.items():
                for request in rows(path):
                    rid=request['record_id']
                    if rid in seen or rid not in memberships:raise ValueError('duplicate/unknown membership: '+rid)
                    if memberships[rid]['family']!=family:raise ValueError('record family differs: '+rid)
                    record=convert_record(request,horizons[rid],memberships[rid],geometry[rid])
                    seen.add(rid);identities.append([rid,record['input_sha256']])
                    c=counts[family];c['records']+=1;c['original_observations']+=len(request['history'])
                    c['history_slots']+=len(record['history_times']);missing=len(record['history_times'])-len(request['history'])
                    c['masked_history_slots']+=missing;c['records_with_missing_history']+=bool(missing)
                    c['empty_text_records']+=not request['texts'];c['source_occurrences']+=len(request['texts'])
                    for s in request['texts']:
                        source=dict(**s,text_sha256=hashlib.sha256(s['text'].encode()).hexdigest(),
                            availability_kind=request['source_kind'],source_set=[s['source_id']],
                            encoding_status='pending_fixed_encoder_binding')
                        sid=s['source_id']
                        if sid in sources and sources[sid]!=source:raise ValueError('source identity conflict: '+sid)
                        sources[sid]=source
                    records_file.write(_canonical(record)+b'\n')
        if seen!=set(memberships) or {f:c['records'] for f,c in counts.items()}!=expected_counts:
            raise ValueError('staged cohort membership/count differs')
        with (output/'SOURCE_VIEWS_PENDING.jsonl').open('xb') as stream:
            for sid in sorted(sources):stream.write(_canonical(sources[sid])+b'\n')
        with (output/'INPUT_IDENTITIES.jsonl').open('xb') as stream:
            for rid,input_sha in identities:stream.write(_canonical(dict(record_id=rid,input_sha256=input_sha))+b'\n')
        verify_sources()
        result=dict(schema='fixed-evidence-input-staging-v1',status='INPUTS_STAGED_NOT_TRAINING_READY',
            records=len(seen),families={f:dict(c) for f,c in counts.items()},source_views=len(sources),
            source_hashes=source_hashes,identity_sha256=_digest(identities),
            outputs={name:sha(output/name) for name in ('RECORDS.jsonl','SOURCE_VIEWS_PENDING.jsonl','INPUT_IDENTITIES.jsonl')},
            training_allowed=False,semantic_acceptance=False,future_target_values_read=False,
            original_scoring_requests_changed=0,model_calls=0,accepted_training_records=0,
            evaluation_records_checked=len(evaluation),
            pending=['accepted fixed scoring protocol and native score bindings',
                'fixed Qwen revision/tokenizer/token representations for these exact source bytes',
                'fixed memory/query/donor/reference/weights and as-of receipts',
                'separate FIT/TUNE target values and exact native-unit/mask bindings',
                'TUNE fixed E/S/M bindings and final exposure attestation'],
            scope='lossless FIT input staging only; no fabricated zero scores/memory/encodings; not an accepted bundle')
        with (output/'STAGING_MANIFEST.json').open('xb') as stream:stream.write(_canonical(result)+b'\n')
        return result
    except Exception as error:
        with (output/'FAILED.json').open('xb') as stream:
            stream.write(_canonical(dict(error=str(error),training_allowed=False,staged_rows=len(seen)))+b'\n')
        raise


def prepare(campaign,cohort,evaluation_pack,output):
    """Resolve only explicit known source artifacts, never newest-directory scans."""
    campaign,cohort,evaluation_pack=map(Path,(campaign,cohort,evaluation_pack))
    pinned={}
    def read_json(path,expected=None):
        actual=sha(path)
        if expected is not None and actual!=expected:raise ValueError('metadata hash mismatch: '+str(path))
        pinned[str(path.resolve())]=actual
        return _json(path.read_bytes())
    c=read_json(campaign/'MANIFEST.json');h=read_json(cohort/'REQUEST_COHORT.json');e=read_json(evaluation_pack/'MANIFEST.json')
    def read_rows(path,expected):
        actual=sha(path)
        if actual!=expected:raise ValueError('metadata hash mismatch: '+str(path))
        pinned[str(path.resolve())]=actual
        return list(rows(path))
    requests={Path(path).name[:-len('_REQUESTS.jsonl')]:Path(path)
        for path in c['source_files'] if path.endswith('_REQUESTS.jsonl')}
    if set(requests)!=set(c['by_family']):raise ValueError('campaign request family membership differs')
    for path in requests.values():pinned[str(path.resolve())]=c['source_files'][str(path)]
    horizons=index(read_rows(cohort/'HORIZON_METADATA.jsonl',h['outputs']['HORIZON_METADATA.jsonl']['sha256']))
    joins=index(read_json(cohort/'JOIN_MAP.json',h['join_map_sha256']))
    membership=index(read_rows(evaluation_pack/'TRAINING_EXCLUSION.jsonl',e['outputs']['TRAINING_EXCLUSION.jsonl']))
    evaluation=read_rows(evaluation_pack/'RECORDS.jsonl',e['outputs']['RECORDS.jsonl'])
    if set(horizons)!=set(joins) or set(horizons)!=set(membership):raise ValueError('original cohort membership differs')
    from scripts.doublecast_all_domain_quick import SETTINGS
    geometry={};caf={};headers={}
    for rid,meta in horizons.items():
        family=meta['family'];domain=meta['domain'];origin=_stamp(membership[rid]['origin'])
        if family=='CAF':
            text_path=Path(joins[rid]['source_text_file'])
            if text_path not in caf:
                caf[text_path]={r['entity_id']:r for r in read_json(text_path,h['source_files'][str(text_path)])}
            native=caf[text_path][rid]['source_metadata']
            numeric=(ROOT/'artifacts/chronomem_sota/feedback_fixed_text_panel_20260914/m4_monthly/train.npz'
                     if domain=='m4_monthly' else text_path.parent/'fit.npz')
            if numeric not in headers:
                expected=h['source_files'][str(numeric)]
                if sha(numeric)!=expected:raise ValueError('CAF numeric source hash mismatch')
                pinned[str(numeric.resolve())]=expected
                from numpy.lib.format import read_magic,read_array_header_1_0,read_array_header_2_0
                with zipfile.ZipFile(numeric) as archive,archive.open('x.npy') as stream:
                    version=read_magic(stream)
                    if version not in ((1,0),(2,0)):raise ValueError('unsupported native input header')
                    shape,_,dtype={(1,0):read_array_header_1_0,(2,0):read_array_header_2_0}[version](stream)
                if len(shape)!=2 or dtype.hasobject:raise ValueError('CAF scalar input shape/dtype differs')
                headers[numeric]=shape[1]
            times=caf_history_times(native,headers[numeric])
            sampling=(dict(kind='calendar',step_months=1,anchor='month_end') if domain=='m4_monthly'
                      else dict(kind='fixed',step_hours=168 if domain=='m4_weekly' else 1))
            variable=native['target_column']
        else:
            if family in ('BTC','TimeMMD'):
                freq,count,*_=SETTINGS[domain]
                if freq=='M':
                    sampling=dict(kind='calendar',step_months=1,anchor='month_start')
                    end=(origin.replace(day=1)-timedelta(days=1)).replace(day=1)
                else:
                    step=168 if freq=='W' else 24;sampling=dict(kind='fixed',step_hours=step);end=origin-timedelta(hours=step)
                variable='price' if family=='BTC' else 'OT'
            elif family=='AULF':
                count=336;sampling=dict(kind='fixed',step_hours=.5);end=origin-timedelta(minutes=30);variable='TOTALDEMAND'
            elif family=='NHC':
                count=64;sampling=dict(kind='fixed',step_hours=3)
                end=datetime.fromtimestamp(int(origin.timestamp())//10800*10800,timezone.utc);variable='vmax_kt'
            else:raise ValueError('unsupported native source family')
            times=history_grid(iso(end),count,sampling)
        geometry[rid]=dict(history_times=times,history_sampling=sampling,variable_ids=[variable])
    # Dependencies cover both the input adapter and the original native geometry
    # constructors. Historical frozen scores/requests themselves are not edited.
    for path in (Path(__file__),ROOT/'scripts/prepare_qwen_full_scoring.py',ROOT/'scripts/doublecast_all_domain_quick.py',
                 ROOT/'scripts/fixed_evidence_eval.py',ROOT/'timeline_v2/fixed_evidence/data.py'):
        pinned[str(path.resolve())]=sha(path)
    return stage_inputs(requests,horizons,membership,geometry,output,
        expected_counts=c['by_family'],source_hashes=pinned,evaluation=evaluation)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('campaign','cohort','evaluation-pack','output'):parser.add_argument('--'+name,required=True,type=Path)
    args=parser.parse_args()
    print(json.dumps(prepare(args.campaign.resolve(),args.cohort.resolve(),args.evaluation_pack.resolve(),args.output.resolve()),
                     ensure_ascii=False,indent=2))
