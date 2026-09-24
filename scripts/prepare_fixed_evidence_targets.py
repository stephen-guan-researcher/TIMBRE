#!/usr/bin/env python3
"""Bind native-unit FIT/TUNE labels separately, without accepting E/S/M.

Final-test locators are never submitted to the reader. Mixed raw CSV files are
hashed/read as bytes and row strings, but only selected development target cells
are converted to numbers. Only named development members are opened from NPZs.
"""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
import csv
from datetime import datetime,timedelta,timezone
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.prepare_fixed_evidence_training import sha,rows,index,iso
from scripts.fixed_evidence_eval import check_separation


def stamp(value):
    """The source CSV/CAF convention; output clocks are explicitly UTC."""
    t=datetime.fromisoformat(value.replace('Z','+00:00'))
    return t.replace(tzinfo=timezone.utc) if t.tzinfo is None else t.astimezone(timezone.utc)


def period_end(value,frequency):
    t=stamp(value)
    if frequency=='instant':return t
    if frequency=='M':return t.replace(year=t.year+(t.month==12),month=t.month%12+1,day=1)
    if frequency not in ('D','W'):raise ValueError('unknown native frequency')
    return t+timedelta(days=1 if frequency=='D' else 7)


def verify_sources(source_hashes):
    for path,expected in source_hashes.items():
        if sha(path)!=expected:raise ValueError('source hash mismatch: '+str(path))


def target_row(record,values,mask):
    values=np.asarray(values);mask=np.asarray(mask)
    if values.ndim!=1 or mask.shape!=values.shape or len(values)!=len(record['target_times']):
        raise ValueError('native target shape mismatch: '+record['record_id'])
    if values.dtype.kind not in 'fiu' or mask.dtype.kind not in 'bui' or not np.isin(mask,[0,1]).all():
        raise ValueError('numeric targets and binary mask required')
    if np.isinf(values).any() or not np.isfinite(values[mask.astype(bool)]).all():
        raise ValueError('nonfinite valid target')
    return dict(record_id=record['record_id'],target_times=list(record['target_times']),
                values=[[float(v) if m else None for v,m in zip(values,mask)]],mask=[mask.astype(bool).tolist()])


def read_targets(records,locators,source_hashes):
    # Permission checks precede hashing, opening files or decoding any array.
    if any(r['split'] not in ('FIT','TUNE') for r in records):
        raise PermissionError('only FIT/TUNE targets may be opened by this adapter')
    record_map=index(records)
    if set(record_map)!=set(locators):raise ValueError('target membership differs')
    groups=defaultdict(list)
    for rid,loc in locators.items():
        if loc.get('record_id')!=rid:raise ValueError('target locator identity differs')
        if loc.get('value_transform','identity')!='identity':raise ValueError('unsupported target transform')
        if loc['path'] not in source_hashes:raise ValueError('target source hash not pinned')
        groups[(loc['path'],loc['format'])].append((record_map[rid],loc))
    verify_sources(source_hashes)
    result={}
    for (path,kind),items in groups.items():
        if kind=='csv_rows':
            wanted=set()
            for record,loc in items:
                if len(loc['rows'])!=len(record['target_times']) or any(type(i) is not int or i<0 for i in loc['rows']):
                    raise ValueError('native CSV target indices differ')
                wanted.update(loc['rows'])
            selected={};last_row=max(wanted,default=-1)
            with Path(path).open(newline='') as stream:
                for i,raw in enumerate(csv.DictReader(stream)):
                    if i in wanted:selected[i]=raw
                    if i>=last_row:break
            if set(selected)!=wanted:raise ValueError('native CSV target rows missing')
            for record,loc in items:
                values=[]
                for i,expected_time in zip(loc['rows'],record['target_times']):
                    raw=selected[i]
                    if any(raw[k]!=v for k,v in loc['selector'].items()):raise ValueError('CSV target entity mismatch')
                    if period_end(raw[loc['time_column']],loc['frequency'])!=stamp(expected_time):
                        raise ValueError('CSV native target clock mismatch')
                    text=raw[loc['column']].strip()
                    value=float('nan') if text in ('','NA','N/A','null') else float(text)
                    values.append(value)
                result[record['record_id']]=target_row(record,values,np.isfinite(values))
        elif kind=='npz_row':
            with np.load(path,allow_pickle=False) as archive:
                arrays={}
                def array(key):
                    if key not in arrays:arrays[key]=archive[key]
                    return arrays[key]
                for record,loc in items:
                    i=loc['row']
                    if type(i) is not int or i<0:raise ValueError('invalid NPZ row index')
                    ids=array(loc['id_member'])
                    if ids.ndim!=1 or i>=len(ids) or str(ids[i])!=loc['expected_id']:
                        raise ValueError('NPZ target identity mismatch')
                    if loc['timestamps']!=record['target_times']:raise ValueError('NPZ target clock mismatch')
                    values,mask=array(loc['member']),array(loc['mask_member'])
                    if values.ndim!=2 or len(values)!=len(ids) or mask.shape!=values.shape:
                        raise ValueError('NPZ target shape differs')
                    result[record['record_id']]=target_row(record,values[i],mask[i])
        else:raise ValueError('unsupported development target source')
    verify_sources(source_hashes)
    return [result[r['record_id']] for r in records]


def publish_targets(records,locators,source_hashes,output,*,expected_counts):
    output=Path(output)
    if output.exists():raise FileExistsError('target output must be new: '+str(output))
    counts=dict(Counter(r['split']+':'+r['family'] for r in records))
    if counts!=expected_counts:raise ValueError('complete development target counts required')
    targets=read_targets(records,locators,source_hashes)
    coverage={key:Counter() for key in counts}
    output.mkdir(parents=True,exist_ok=False)
    try:
        for split in ('FIT','TUNE'):
            with (output/(split+'_TARGETS.jsonl')).open('x') as stream:
                for record,row in zip(records,targets):
                    if record['split']!=split:continue
                    stream.write(json.dumps(row,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
                    c=coverage[split+':'+record['family']];c['records']+=1
                    c['target_slots']+=len(row['mask'][0]);c['observed_targets']+=sum(row['mask'][0])
                    c['unlabelled_records']+=not any(row['mask'][0])
        with (output/'TARGET_BINDINGS.jsonl').open('x') as stream:
            for r in records:
                stream.write(json.dumps(dict(split=r['split'],family=r['family'],**locators[r['record_id']]),
                                        ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
        verify_sources(source_hashes)
        result=dict(schema='fixed-evidence-development-targets-v1',status='TARGETS_STAGED_NOT_TRAINING_READY',
            counts=counts,coverage={k:dict(v) for k,v in coverage.items()},source_hashes=source_hashes,
            outputs={name:sha(output/name) for name in ('FIT_TARGETS.jsonl','TUNE_TARGETS.jsonl','TARGET_BINDINGS.jsonl')},
            training_allowed=False,semantic_acceptance=False,final_test_values_deserialized=False,model_calls=0,
            value_units='original source/history units; no normalization or forecast-relative residuals',
            masks='original NPZ evaluation mask or CSV finite mask; no row dropping or zero-filled missing labels',
            pending=['accepted fixed E/S/M features and protocol','complete bundle acceptance and real G1/G2'])
        with (output/'TARGET_STAGING_MANIFEST.json').open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False)
        return result
    except Exception as exc:
        with (output/'FAILED.json').open('x') as stream:json.dump(dict(error=str(exc),training_allowed=False),stream)
        raise


def prepare(staging,cohort,evaluation_pack,output):
    """Resolve the fixed real cohort and already-exposed TUNE, not new splits."""
    pinned={}
    def pin(path,expected=None):
        path=Path(path).resolve()
        if str(path) in pinned:
            if expected is not None and expected!=pinned[str(path)]:raise ValueError('conflicting source hash binding')
            return path
        actual=sha(path)
        if expected is not None and expected!=actual:raise ValueError('metadata/source hash mismatch: '+str(path))
        pinned[str(path)]=actual;return path
    def document(path,expected=None):return json.loads(pin(path,expected).read_text())
    s=document(staging/'STAGING_MANIFEST.json');h=document(cohort/'REQUEST_COHORT.json');e=document(evaluation_pack/'MANIFEST.json')
    if s['records']!=14865 or s['status']!='INPUTS_STAGED_NOT_TRAINING_READY':raise ValueError('original FIT staging required')
    for path,expected in s['source_hashes'].items():pin(path,expected)
    members=list(rows(pin(evaluation_pack/'TRAINING_EXCLUSION.jsonl',e['outputs']['TRAINING_EXCLUSION.jsonl'])))
    evaluation=list(rows(pin(evaluation_pack/'RECORDS.jsonl',e['outputs']['RECORDS.jsonl'])))
    check_separation(members,evaluation)
    tune=[r for r in evaluation if r['split']=='TUNE'];final=[r for r in evaluation if r['split']=='FINAL_TEST_CANDIDATE']
    check_separation(tune,final)
    horizons=index(rows(pin(cohort/'HORIZON_METADATA.jsonl',h['outputs']['HORIZON_METADATA.jsonl']['sha256'])))
    joins=index(document(cohort/'JOIN_MAP.json',h['join_map_sha256']))
    fit=index(members)
    if set(fit)!=set(horizons) or set(fit)!=set(joins):raise ValueError('original FIT membership differs')
    # Recheck the actual staged input identities, not only counts in a manifest.
    identity=index(rows(pin(staging/'INPUT_IDENTITIES.jsonl',s['outputs']['INPUT_IDENTITIES.jsonl'])))
    staged_path=pin(staging/'RECORDS.jsonl',s['outputs']['RECORDS.jsonl'])
    from timeline_v2.fixed_evidence.data import _digest
    seen=set()
    for r in rows(staged_path):
        rid=r['record_id']
        if rid in seen or rid not in fit:raise ValueError('staged FIT identity differs')
        seen.add(rid)
        if r['input_sha256']!=identity[rid]['input_sha256'] or _digest(r['request'])!=r['input_sha256']:
            raise ValueError('original input hash mismatch')
        if r['target_times']!=fit[rid]['target_times'] or r['target_times']!=horizons[rid]['native_target_timestamps']:
            raise ValueError('original FIT target clocks differ')
    if seen!=set(fit) or seen!=set(identity):raise ValueError('staged FIT membership incomplete')
    records=members+tune;locators={};csv_specs={};caf_text={};npz_ids={}
    from scripts.doublecast_all_domain_quick import SETTINGS
    def csv_spec(r,domain):
        family=r['family']
        if family=='AULF':
            matches=[p for p in e['dependencies'] if p.endswith('/weather_load_2019-2022.csv')]
            column,time_column,frequency,selector='TOTALDEMAND','SETTLEMENTDATE','instant',{'State':r['entity_id']}
            sources=e['dependencies']
        else:
            suffix='/bitcoin_daily.csv' if family=='BTC' else '/numerical/'+domain+'/'+domain+'.csv'
            matches=[p for p in h['source_files'] if p.endswith(suffix)]
            column,time_column,frequency,selector=('VALUE','TIME',SETTINGS[domain][0],{'ID':'price'}) if family=='BTC' else ('OT','date',SETTINGS[domain][0],{})
            sources=h['source_files']
        if len(matches)!=1:raise ValueError('ambiguous native CSV source')
        path=str(pin(matches[0],sources[matches[0]]))
        return dict(path=path,column=column,time_column=time_column,frequency=frequency,selector=selector)
    nhc=ROOT/'data/chronomem_nhc/model_inputs_20260907'
    nhc_manifest=document(nhc/'manifest.json')
    def npz_spec(r,split,join=None):
        family=r['family'];rid=r['record_id']
        if family=='NHC':
            native_split='train' if split=='FIT' else 'validation'
            label=nhc/(native_split+'_labels.npz');text_path=nhc/(native_split+'_text.jsonl')
            pin(label,nhc_manifest['outputs'][native_split][label.name]['sha256'])
            if text_path not in caf_text:
                caf_text[text_path]=list(rows(pin(text_path,nhc_manifest['outputs'][native_split][text_path.name]['sha256'])))
            expected_id=rid.removeprefix('NHC:').removesuffix(':tune')
            id_member,member,mask_member='sample_id','y_target_intensity_kt','evaluation_mask'
        else:
            domain=horizons[rid]['domain'] if split=='FIT' else r['task_key']
            directory=ROOT/'artifacts/chronomem_sota/conditional_forecast_20260916/data_caf_adapted_text_aligned'/domain
            name='fit' if split=='FIT' else 'search';label=directory/(name+'.npz');text_path=directory/(name+'_texts.json')
            sources=h['source_files'] if split=='FIT' else e['dependencies']
            pin(label,sources[str(label)])
            if text_path not in caf_text:caf_text[text_path]={x['entity_id']:x for x in document(text_path,sources[str(text_path)])}
            expected_id=r['entity_id'];id_member,member,mask_member='ids','y','target_mask'
        key=(label,id_member)
        if key not in npz_ids:
            with np.load(label,allow_pickle=False) as z:ids=z[id_member].astype(str).tolist()
            if len(ids)!=len(set(ids)):raise ValueError('duplicate native NPZ identities')
            npz_ids[key]={v:i for i,v in enumerate(ids)}
        i=npz_ids[key][expected_id]
        if family=='NHC':
            meta=caf_text[text_path][i]
            if expected_id!=str(meta['storm_id'])+':'+str(meta['advisory_number']) or stamp(meta['origin_issue_time'])!=stamp(r['origin']):
                raise ValueError('NHC label/input identity or origin mismatch')
            if meta['split']!=native_split:raise ValueError('NHC native split mismatch')
            anchor=datetime.fromtimestamp(int(stamp(r['origin']).timestamp())//10800*10800,timezone.utc)
            times=[iso(anchor+timedelta(hours=3*j)) for j in range(1,41)]
            if join is not None and join['source_row']!=i:raise ValueError('NHC original source row mismatch')
        else:
            meta=caf_text[text_path][expected_id]['source_metadata']
            times=[iso(stamp(t)) for t in meta['future_timestamp'][:len(r['target_times'])]]
        if times!=r['target_times']:raise ValueError('native NPZ metadata target clocks differ')
        return dict(record_id=rid,path=str(label),format='npz_row',row=i,id_member=id_member,
                    expected_id=expected_id,member=member,mask_member=mask_member,timestamps=times,value_transform='identity')
    # FIT CSV row selection uses only source identities and clocks. Values are
    # decoded later, by the same checked reader used for the frozen TUNE index.
    csv_groups=defaultdict(list)
    for r in members:
        rid=r['record_id'];family=r['family']
        if family in ('NHC','CAF'):locators[rid]=npz_spec(r,'FIT',joins[rid]);continue
        spec=csv_spec(r,joins[rid]['domain']);csv_specs[rid]=spec;csv_groups[spec['path']].append(r)
    for path,group in csv_groups.items():
        wanted=defaultdict(set)
        for r in group:
            spec=csv_specs[r['record_id']];key=tuple(sorted(spec['selector'].items()))
            wanted[key].update(r['target_times'])
        spec=csv_specs[group[0]['record_id']];found={}
        with Path(path).open(newline='') as stream:
            for i,raw in enumerate(csv.DictReader(stream)):
                key=tuple((k,raw[k]) for k in sorted(spec['selector']))
                if key not in wanted:continue
                time=iso(period_end(raw[spec['time_column']],spec['frequency']))
                if time not in wanted[key]:continue
                identity_key=(key,time)
                if identity_key in found and group[0]['family']=='AULF':raise ValueError('duplicate AULF target clock')
                found[identity_key]=i  # BTC/TimeMMD retain their original last-row-wins policy.
        for r in group:
            spec=csv_specs[r['record_id']];key=tuple(sorted(spec['selector'].items()))
            locators[r['record_id']]=dict(record_id=r['record_id'],format='csv_rows',**spec,
                rows=[found[(key,t)] for t in r['target_times']],value_transform='identity')
    target_index=index(rows(pin(evaluation_pack/'SEALED_TARGET_INDEX.jsonl',e['outputs']['SEALED_TARGET_INDEX.jsonl'])))
    if set(target_index)!=set(r['record_id'] for r in evaluation):raise ValueError('evaluation target metadata membership differs')
    for r in tune:
        rid=r['record_id'];original=target_index[rid]
        if r['family'] in ('NHC','CAF'):
            loc=npz_spec(r,'TUNE')
            for key in ('path','row','id_member','expected_id','member','mask_member','format'):
                if loc[key]!=original[key]:raise ValueError('frozen TUNE locator differs: '+rid)
        else:
            spec=csv_spec(r,r['task_key'])
            if spec['path']!=original['path'] or original['timestamps']!=r['target_times']:
                raise ValueError('frozen TUNE CSV locator differs')
            loc=dict(record_id=rid,format='csv_rows',**spec,rows=original['rows'],value_transform='identity')
        locators[rid]=loc
    for p in (Path(__file__),ROOT/'scripts/prepare_aulf_text_screen.py',ROOT/'scripts/prepare_conditional_forecast.py',
              ROOT/'scripts/prepare_adapted_conditional_caf_panel.py',ROOT/'scripts/prepare_caf_text_aligned_panels.py',
              ROOT/'timeline_v2/chronomem_nhc_model_inputs.py'):pin(p)
    expected={'FIT:BTC':2000,'FIT:AULF':2805,'FIT:TimeMMD':4000,'FIT:NHC':4999,'FIT:CAF':1061,
              'TUNE:BTC':128,'TUNE:AULF':705,'TUNE:TimeMMD':599,'TUNE:NHC':807,'TUNE:CAF':267}
    return publish_targets(records,locators,pinned,output,expected_counts=expected)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('staging','cohort','evaluation-pack','output'):parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    result=prepare(args.staging.resolve(),args.cohort.resolve(),args.evaluation_pack.resolve(),args.output.resolve())
    print(json.dumps(result,indent=2,ensure_ascii=False))
