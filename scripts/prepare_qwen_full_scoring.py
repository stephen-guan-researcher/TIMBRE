"""Prepare expanded, as-of-only scoring sidecars; never modify source data."""
from __future__ import annotations

import argparse
import bisect
from collections import Counter, defaultdict
import csv
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.forecast_prompt_search import canonical,digest,file_digest,stamp,write_json
from scripts.qwen_impact_protocol import validate_request
from scripts.doublecast_all_domain_quick import SETTINGS,SNAP,BTC,end_of,fact_allowed,clean_btc_date

ART=ROOT/'artifacts/chronomem_sota'
OUT=ART/'qwen_full_scoring_20260917_btc2000_timemmd4000'
EXT=ROOT/'data/chronomem_sota/btc_news_extension_hf_b436ba3_20260917'
PROMPT=ROOT/'research/2026-09-17-qwen-impact-autoresearch/FROZEN_PROMPT.json'
STATE_NAMES={'NSW':'New South Wales','QLD':'Queensland','SA':'South Australia','TAS':'Tasmania','VIC':'Victoria'}
ELECTRIC=re.compile(r'electricity|power grid|power station|power plant|power outage|blackout|energy prices|energy demand|energy consumption|air condition|coal.fired|renewable energy',re.I)
WEATHER=re.compile(r'heatwave|heat wave|extreme heat|hot weather|cold snap|bushfire|severe storm|flood|temperature',re.I)


def iso(t):return t.isoformat().replace('+00:00','Z')
def day_time(value):
    t=datetime.fromisoformat(value.replace('Z','+00:00'))
    return t.replace(tzinfo=timezone.utc) if t.tzinfo is None else t.astimezone(timezone.utc)


def balanced_counts(capacities,total):
    if total<0 or total>sum(capacities.values()):raise ValueError('insufficient distinct training windows')
    counts={name:0 for name in capacities}
    while total:
        for name in counts:
            if total and counts[name]<capacities[name]:counts[name]+=1;total-=1
    return counts


def native_train_eligible(origin,freq,horizon,boundary):
    for _ in range(horizon):origin=end_of(origin,freq)
    return origin<=boundary


def evenly(rows,count):
    if len(rows)<count:raise ValueError('not enough distinct rows; do not pad or duplicate')
    return [rows[int(i)] for i in np.linspace(0,len(rows)-1,count,dtype=int)] if count else []


def excerpt(text,limit=12000):
    if len(text)<=limit:return text
    cut=max(text.rfind('\n',0,limit),text.rfind('. ',0,limit))
    return text[:cut+1 if cut>=limit//2 else limit]


def request(record_id,domain,target,origin,history,texts,leads,kind):
    row=dict(record_id=record_id,domain=domain,target=target,origin=origin,history=history,
             texts=texts,forecast_offsets_hours=leads,split='train_fit',source_kind=kind)
    validate_request(row)
    return row


def caf_request(record,x,horizon):
    m=record['source_metadata'];rid=record['entity_id']
    if rid!=f"{m['dataset_name']}:{m['series_idx']}:{m['target_column']}":raise ValueError('CAF entity mismatch')
    past=[day_time(t) for t in m['past_timestamp']][-len(x):]
    future=[day_time(t) for t in m['future_timestamp']][:horizon]
    if len(past)!=len(x) or len(future)!=horizon or not future[0]>past[-1]:raise ValueError('CAF clock mismatch')
    origin=past[-1];text=record['text']
    history=[dict(time=iso(t),available_at=iso(t),value=float(v)) for t,v in zip(past,x) if np.isfinite(v)]
    texts=[dict(source_id='caf_scenario:'+digest({'id':rid,'text':text}),issued_at=iso(origin),available_at=iso(origin),text=text)]
    return request(rid,'CAF-7M / '+m['dataset_name']+' / author-provided conditional scenario; UTC is a logical replay clock, not a publication claim',
                   'The numeric target described by the supplied scenario, in the original history units; target column '+m['target_column'],
                   iso(origin),history,texts,[(t-origin).total_seconds()/3600 for t in future],'synthetic_scenario')


def nhc_request(record,rid,x,mask):
    origin=stamp(record['origin_issue_time']);anchor=datetime.fromtimestamp(int(origin.timestamp())//10800*10800,timezone.utc)
    if record['split']!='train' or rid!=f"{record['storm_id']}:{record['advisory_number']}" or origin.year>2018:raise ValueError('NHC TRAIN identity differs')
    if len(x)!=64 or len(mask)!=64:raise ValueError('NHC grid length differs')
    history=[dict(time=iso(anchor-timedelta(hours=3*(63-j))),available_at=iso(origin),value=float(x[j])) for j in range(64) if mask[j]]
    texts=[]
    for source in record['texts']:
        issued=stamp(source['issue_time'])
        if issued>origin or abs((origin-issued).total_seconds()/3600-float(source['age_hours']))>1e-6:raise ValueError('NHC text timing mismatch')
        texts.append(dict(source_id=source['source_body_sha256'],issued_at=iso(issued),available_at=iso(issued),text=source['sanitized_rationale_full']))
    return request('NHC:'+rid,'NHC tropical cyclone / archived accepted TRAIN inputs; numeric placeholders in source must remain unknown',
                   'Maximum sustained cyclone wind intensity in knots; higher means stronger',iso(origin),history,
                   sorted(texts,key=lambda s:(s['issued_at'],s['source_id'])),list(range(3,121,3)),'dataset_publication_proxy')


def select_aulf_articles(articles,origin_day,state):
    origin=day_time(origin_day);ranked=[]
    for item in articles:
        age=(origin-day_time(item['day'])).days
        if not 1<=age<=7:continue
        body=item['text'];region=bool(re.search(r'\b'+state+r'\b|'+STATE_NAMES[state],body,re.I))
        electric=len(ELECTRIC.findall(body));weather=len(WEATHER.findall(body))
        national=bool(re.search(r'australia|national electricity|national energy',body,re.I))
        if not electric and not (weather and (region or national)):continue
        relevance=8*min(electric,3)+2*min(weather,3)+6*region+2*national
        ranked.append(((-relevance,age,item['source_id']),item))
    result=[];chars=0
    for _,item in sorted(ranked,key=lambda r:r[0]):
        if len(result)>=8:break
        if chars+len(item['text'])>48000:continue
        result.append(item);chars+=len(item['text'])
    return result


def aulf_request(state,origin_day,values,articles):
    origin=day_time(origin_day)
    if len(values)!=336:raise ValueError('AULF requires seven days of original half-hour history')
    history=[]
    for j,v in enumerate(values):
        t=origin-timedelta(minutes=30*(336-j))
        history.append(dict(time=iso(t),available_at=iso(t+timedelta(minutes=30)),value=float(v)))
    texts=[dict(source_id=a['source_id'],issued_at=iso(day_time(a['day'])),
                available_at=iso(day_time(a['day'])+timedelta(days=1)),text=a['text']) for a in articles]
    return request('AULF:'+state+':'+origin_day,'AULF / '+STATE_NAMES[state]+' / source calendar dates serialized with Z, timezone and revisions not certified',
                   STATE_NAMES[state]+' electricity TOTALDEMAND in MW at the original half-hour timestamps',
                   iso(origin),history,texts,[i*.5 for i in range(48)],'calendar_day_publication_proxy')


class Builder:
    def __init__(self):self.sources={};self.members={};self.joins=[];self.audit={}
    def remember(self,path):
        path=Path(path)
        if str(path) not in self.sources:self.sources[str(path)]=file_digest(path)
        return path
    def json(self,path):return json.loads(self.remember(path).read_text())
    def arrays(self,path,keys):
        path=self.remember(path);self.members[str(path)]=list(keys)
        with np.load(path,allow_pickle=False) as z:return {k:z[k].copy() for k in keys}
    def add(self,row,family,**metadata):
        self.joins.append(dict(record_id=row['record_id'],family=family,input_sha256=digest(row),**metadata))
        return row

    def load_series(self,domain,boundary):
        freq,L,_,lookback,target=SETTINGS[domain]
        path=BTC/'raw_time_series_data/bitcoin_daily.csv' if domain=='BTC' else SNAP/'numerical'/domain/f'{domain}.csv'
        self.remember(path);by_date={}
        with path.open() as f:
            for r in csv.DictReader(f):
                if domain=='BTC' and r['ID']!='price':continue
                t=day_time(r['TIME'] if domain=='BTC' else r['date'])
                # Later numeric cells are not parsed or copied into the request builder.
                if t>=boundary:continue
                try:v=float(r['VALUE'] if domain=='BTC' else r['OT'])
                except (TypeError,ValueError):v=float('nan')
                by_date[t]=v
        dates=sorted(by_date);values=np.asarray([by_date[t] for t in dates]);docs=[];counts=Counter()
        if domain=='BTC':
            path=BTC/'raw_news_data/bitcoin_news.json'
            for i,r in enumerate(self.json(path)):
                times=clean_btc_date(r);title=r.get('title','').strip()
                if not times or not re.search(r'bitcoin|\bbtc\b',title,re.I):continue
                issued,available=times
                if available>=boundary:continue
                docs.append(dict(source_id=f'BTC:fntf:{i}',issued_at=iso(issued),available_at=iso(available),text=title,
                                 source_file=str(path),source_row=i,original_text_sha256=digest(title),body_policy='original title only'))
            path=self.remember(EXT/'BTC_match_title.csv');self.json(EXT/'PROVENANCE.json')
            with path.open() as f:
                for i,r in enumerate(csv.DictReader(f)):
                    issued=day_time(r['date_time']);title=r.get('title','').strip()
                    if issued>=boundary or not re.search(r'bitcoin|\bbtc\b',title,re.I):continue
                    if abs(issued.timestamp()-float(r['time_unix']))>1:counts['timestamp_mismatch']+=1;continue
                    if not fact_allowed(title,iso(issued)):counts['headline_future_year']+=1;continue
                    available=issued.replace(hour=0,minute=0,second=0,microsecond=0)+timedelta(days=1)
                    body=r.get('article_text','').strip()
                    safe_body=bool(body and fact_allowed(body,iso(issued)))
                    original=title+'\n'+body if safe_body else title
                    text=excerpt(original,8000)
                    docs.append(dict(source_id=f'BTC:hf_b436ba3:{i}',issued_at=iso(issued),available_at=iso(available),text=text,
                                     source_file=str(path),source_row=i,link=r['url'],original_text_sha256=digest(original),
                                     body_policy='title and original article prefix' if safe_body else 'title only; body missing or future-year conflict',
                                     excerpt_characters=len(text),original_characters=len(original)))
        else:
            for path in sorted((SNAP/'textual'/domain).glob('*.csv')):
                self.remember(path)
                with path.open() as f:
                    for i,r in enumerate(csv.DictReader(f)):
                        body=r.get('fact','').strip()
                        if body.lower() in ('','na','nan'):continue
                        try:start,end=day_time(r['start_date']),day_time(r['end_date'])
                        except ValueError:continue
                        if start>end or end>=boundary or not fact_allowed(body,iso(end)):continue
                        docs.append(dict(source_id=f'{domain}:{path.stem}:{i}',issued_at=iso(start),available_at=iso(end),text=body,
                                         source_file=str(path),source_row=i,original_text_sha256=digest(body)))
        unique={}
        for d in sorted(docs,key=lambda d:(d['available_at'],d['issued_at'],d['source_id'])):
            key=' '.join(d['text'].split())
            unique.setdefault(key,d)
        docs=sorted(unique.values(),key=lambda d:(d['available_at'],d['issued_at'],d['source_id']))
        ends=[stamp(d['available_at']) for d in docs];eligible=[]
        for i in range(L,len(dates)-5):
            origin=dates[i]
            if not native_train_eligible(origin,freq,6,boundary):continue
            if not np.isfinite(values[i-L:i]).all():continue
            if not all(end_of(dates[j],freq)==dates[j+1] for j in range(i-L,i+5)):continue
            j=bisect.bisect_left(ends,origin)-1
            if j<0 or (origin-ends[j]).total_seconds()>lookback*86400:continue
            eligible.append((i,j))
        self.audit[domain]=dict(eligible_train=len(eligible),accepted_documents=len(docs),train_boundary=iso(boundary),filter_counts=dict(counts))
        return dates,values,docs,eligible

    def series_rows(self,domain,source,count):
        dates,values,docs,eligible=source;freq,L,_,lookback,target=SETTINGS[domain];rows=[]
        for i,j in evenly(eligible,count):
            origin=dates[i];selected=[docs[j]]
            # Keep distinct latest BTC reports; each remains individually timestamped.
            if domain=='BTC':
                titles={docs[j]['text'].split('\n',1)[0].lower()}
                for other in reversed(docs[max(0,j-40):j]):
                    if len(selected)>=4:break
                    title=other['text'].split('\n',1)[0].lower()
                    if title in titles or (origin-stamp(other['available_at'])).days>lookback:continue
                    titles.add(title);selected.append(other)
            history=[dict(time=iso(t),available_at=iso(end_of(t,freq)),value=float(v)) for t,v in zip(dates[i-L:i],values[i-L:i])]
            texts=[{k:d[k] for k in ['source_id','issued_at','available_at','text']} for d in selected]
            row=request(f'{domain}:{origin.date()}:fit',domain if domain=='BTC' else 'Time-MMD / '+domain,
                        target,iso(origin),history,texts,[(end_of(t,freq)-origin).total_seconds()/3600 for t in dates[i:i+6]],
                        'dataset_publication_proxy' if domain=='BTC' else 'dataset_interval_asof')
            rows.append(self.add(row,'BTC' if domain=='BTC' else 'TimeMMD',domain=domain,source_numeric_index=i,
                                 native_target_period_ends=[iso(end_of(t,freq)) for t in dates[i:i+6]],sources=selected))
        return rows

    def caf(self):
        result=[];base=ART/'conditional_forecast_20260916/data_caf_adapted_text_aligned'
        history=self.arrays(ART/'feedback_fixed_text_panel_20260914/m4_monthly/train.npz',['entity_ids','x'])
        lookup={str(r):i for i,r in enumerate(history['entity_ids'])}
        for family in ['m4_monthly','m4_weekly','mexico_city_bikes']:
            keys=['ids','lead_days']+([] if family=='m4_monthly' else ['x'])
            arrays=self.arrays(base/family/'fit.npz',keys)
            text_path=base/family/'fit_texts.json';records={r['entity_id']:r for r in self.json(text_path)}
            for i,rid in enumerate(arrays['ids'].astype(str)):
                x=history['x'][lookup[rid]] if family=='m4_monthly' else arrays['x'][i]
                row=caf_request(records[rid],x,arrays['lead_days'].shape[1])
                result.append(self.add(row,'CAF',domain=family,source_text_file=str(text_path),source_row=records[rid]['source_row']))
        return result

    def nhc(self):
        base=ROOT/'data/chronomem_nhc/model_inputs_20260907'
        data=self.arrays(base/'train_inputs.npz',['sample_id','x_initial_intensity_kt','x_observed_mask'])
        text_path=self.remember(base/'train_text.jsonl');records=[json.loads(line) for line in text_path.open()];result=[]
        if len(records)!=len(data['sample_id']):raise ValueError('NHC row count mismatch')
        for i,r in enumerate(records):
            row=nhc_request(r,str(data['sample_id'][i]),data['x_initial_intensity_kt'][i],data['x_observed_mask'][i])
            result.append(self.add(row,'NHC',domain=r['storm_id'],source_text_file=str(text_path),source_row=i,
                                   text_semantics='Original accepted sanitized_rationale_full; NUM placeholders are not reconstructed',
                                   numeric_availability='Archived history observed mask; historical real-time revision availability not certified'))
        return result

    def aulf(self):
        base=ART/'aulf_text_screen_20260908/prepared';self.json(base/'MANIFEST.json')
        data={state:self.arrays(base/f'{state}.npz',['mean','std','train_numeric','train_origin']) for state in STATE_NAMES}
        first=data['NSW']['train_origin'][0];last=data['NSW']['train_origin'][-1]
        path=self.remember(ROOT/'data/chronomem_sota/aulf_daybucket_train_20260908/clean_news_2019_2020.jsonl')
        news=defaultdict(list);seen=set();counts=Counter()
        with path.open() as f:
            for index,line in enumerate(f):
                r=json.loads(line);day=r['publication_time'][:10]
                if not day_time(first)-timedelta(days=7)<=day_time(day)<day_time(last):continue
                original='\n'.join(r.get(k,'') for k in ['title','summary','full_article'])
                if not ELECTRIC.search(original) and not WEATHER.search(original):continue
                signature=digest(' '.join(original.split()))
                if signature in seen:continue
                seen.add(signature);text=excerpt(original,12000)
                news[day].append(dict(source_id=f'AULF:news:{index}:{signature[:12]}',day=day,text=text,
                                      source_row=index,source_file=str(path),link=r.get('link'),
                                      original_text_sha256=signature,original_characters=len(original),excerpt_characters=len(text)))
                counts['lexically_eligible_articles']+=1
        result=[];selected_unique=set()
        for state,arrays in data.items():
            if not np.array_equal(arrays['train_origin'],data['NSW']['train_origin']):raise ValueError('AULF states have different date splits')
            for i,origin in enumerate(arrays['train_origin'].astype(str)):
                available=[]
                for lag in range(1,8):available+=news[(day_time(origin)-timedelta(days=lag)).date().isoformat()]
                selected=select_aulf_articles(available,origin,state)
                values=arrays['train_numeric'][i,:336]*float(arrays['std'])+float(arrays['mean'])
                row=aulf_request(state,origin,values,selected)
                selected_unique.update(r['source_id'] for r in selected)
                counts['no_selected_text_windows']+=not selected
                result.append(self.add(row,'AULF',domain=state,source_numeric_file=str(base/f'{state}.npz'),source_row=i,
                                       selected_sources=selected,available_lexical_article_count=len(available)))
        self.audit['AULF']=dict(counts,selected_unique_articles=len(selected_unique),news_policy='D-7 through D-1; deterministic electricity/weather/region lexical rank; max8, 48000 characters; exact source prefixes up to12000 characters; no target-based choice')
        return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,default=OUT)
    args=parser.parse_args();csv.field_size_limit(10**7)
    if (args.output/'REQUEST_COHORT.json').exists():raise ValueError('request cohort already frozen; use existing files')
    builder=Builder();boundaries=builder.json(ART/'doublecast_all_domain_quick_20260917/SOURCE_AUDIT.json')
    source={}
    for domain in SETTINGS:
        source[domain]=builder.load_series(domain,stamp(boundaries[domain]['fit_boundary']))
        print(canonical({'phase':'eligible','domain':domain,**builder.audit[domain]}),flush=True)
    quotas=balanced_counts({d:len(source[d][3]) for d in SETTINGS if d!='BTC'},4000)
    groups={'BTC':builder.series_rows('BTC',source['BTC'],2000),'TimeMMD':[]}
    for domain,count in quotas.items():groups['TimeMMD']+=builder.series_rows(domain,source[domain],count)
    groups['CAF']=builder.caf();groups['NHC']=builder.nhc();groups['AULF']=builder.aulf()
    expected={'BTC':2000,'TimeMMD':4000,'CAF':1061,'AULF':2805,'NHC':4999}
    for name,rows in groups.items():
        if len(rows)!=expected[name] or len({r['record_id'] for r in rows})!=len(rows):raise ValueError(f'{name} wrong unique count')
        for row in rows:validate_request(row)
    # Round-robin families so the first150 dispatches already include all5 groups.
    all_rows=[]
    for i in range(max(map(len,groups.values()))):
        for name in expected:
            if i<len(groups[name]):all_rows.append(groups[name][i])
    if len(all_rows)!=14865 or len({r['record_id'] for r in all_rows})!=14865:raise ValueError('global identity mismatch')
    args.output.mkdir(parents=True,exist_ok=True);outputs={}
    for name,rows in [*groups.items(),('ALL',all_rows)]:
        path=args.output/f'{name}_REQUESTS.jsonl'
        content=''.join(canonical(row)+'\n' for row in rows)
        if path.exists() and path.read_text()!=content:raise ValueError('changed existing request file')
        path.write_text(content);outputs[path.name]=dict(rows=len(rows),sha256=file_digest(path))
    join=args.output/'JOIN_MAP.json';write_json(join,builder.joins)
    builder.remember(PROMPT);builder.remember(Path(__file__));builder.remember(ROOT/'scripts/qwen_impact_protocol.py')
    manifest=dict(status='prepared_no_provider_calls',rows=len(all_rows),by_family=expected,timemmd_domain_counts=quotas,
                  prompt_file=str(PROMPT),prompt_sha256=json.loads(PROMPT.read_text())['prompt_sha256'],
                  outputs=outputs,join_map_sha256=file_digest(join),source_files=builder.sources,
                  numeric_array_members_accessed=builder.members,source_audits=builder.audit,
                  split='TRAIN only with original per-domain boundaries and full native target timestamps before boundary',
                  target_arrays_read=False,DEV_or_TEST_label_files_opened=False,training_started=False,
                  availability_limits=['BTC source publication metadata is not an authenticated revision ledger.',
                    'Time-MMD fact interval end is a source availability proxy; no preds field used.',
                    'CAF is offline conditional scenario text with logical replay calendar.',
                    'AULF day-bucket timestamps lack certified timezone/revision history; selected article prefixes are explicitly recorded.',
                    'NHC accepted sanitized text retains NUM masks; archived numerical observations are not a certified revision ledger.'])
    write_json(args.output/'REQUEST_COHORT.json',manifest)
    print(canonical({'status':manifest['status'],'rows':len(all_rows),'by_family':expected,'timemmd_domain_counts':quotas,'output':str(args.output)}),flush=True)


if __name__=='__main__':main()
