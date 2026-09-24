"""Frozen, small, all-domain DoubleCast input-context experiment preparation."""
from __future__ import annotations
import argparse
import bisect
import collections
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.forecast_prompt_search import canonical, digest, file_digest, write_json as write
from scripts.doublecast_input_context import select_cases, render_score, render_memory, assemble_context

BASE = ROOT/'artifacts/chronomem_sota/doublecast_all_domain_quick_20260917'
REPORT = ROOT/'research/2026-09-17-doublecast-all-domain-quick'
PROTOCOL = REPORT/'PROTOCOL.md'
SNAP = ROOT/'data/chronomem_sota/timemmd_raw_00281e2d86058286d5548b15a7670e8eda57ef62/time_mmd'
BTC = ROOT/'data/chronomem_sota/fntf_raw_c285bc0744b5a21a3119cfb7042f5783e4a437d0/data'
ARMS = ('original','reference_only','score','memory','score_memory')
SETTINGS = {
 'Agriculture':('M',48,12,365,'US retail broiler composite price, source native units'),
 'Climate':('W',104,52,90,'US drought measure OT (None: area without drought), source native units'),
 'Economy':('M',48,12,365,'US trade balance, source native units'),
 'Energy':('W',104,52,90,'US all-grades gasoline price in dollars per gallon'),
 'Environment':('D',168,7,30,'source CBSA daily air quality index'),
 'Health_AFR':('W',104,52,90,'weekly African influenza measure OT, source native units'),
 'Health_US':('W',104,52,90,'weekly US unweighted influenza-like illness percentage'),
 'Security':('M',48,12,365,'monthly US FEMA disaster grant amount, source native units'),
 'SocialGood':('M',48,12,365,'monthly unadjusted US unemployment rate'),
 'Traffic':('M',48,12,365,'monthly US vehicle miles travelled, source native units'),
 'BTC':('D',168,7,7,'Bitcoin daily price in USD, raw series ID price'),
}

def read(p): return json.loads(Path(p).read_text())
def sha(p): return file_digest(Path(p))
def iso(t): return t.isoformat().replace('+00:00','Z')
def date(v): return datetime.fromisoformat(v.replace('Z','+00:00')).replace(tzinfo=timezone.utc)
def end_of(t,freq):
    if freq=='M': return t.replace(year=t.year+(t.month==12),month=t.month%12+1,day=1)
    return t+timedelta(days=7 if freq=='W' else 1)
def choose_evenly(items,n):
    if len(items)<=n:return list(items)
    return [items[int(i)] for i in np.linspace(0,len(items)-1,n,dtype=int)]
def fact_allowed(text,end):
    years=[int(x) for x in re.findall(r'(?<!\d)((?:19|20)\d{2})(?!\d)',text)]
    return not years or max(years)<=date(end).year
def clean_btc_date(row):
    try: issued=date(row['publication_time'])
    except (KeyError,ValueError,TypeError):return None
    if not fact_allowed(row.get('title',''),issued.isoformat()):return None
    for y,m,d in re.findall(r'(?<!\d)((?:19|20)\d{2})[-/]?(0[1-9]|1[0-2])[-/]?([0-2]\d|3[01])',row.get('link','')):
        try: linked=datetime(int(y),int(m),int(d),tzinfo=timezone.utc)
        except ValueError:continue
        if linked.date()>issued.date():return None
    return issued,issued.replace(hour=0,minute=0,second=0,microsecond=0)+timedelta(days=1)

def rank_cases(query,cases,similarity):
    candidates=[dict(c,similarity=float(s)) for c,s in zip(cases,similarity)]
    return select_cases(query['id'],query['origin'],candidates,k=2,mode='strict')

def sources(domain):
    audit=collections.Counter(); docs=[]
    if domain=='BTC':
        paths=[BTC/'raw_time_series_data/bitcoin_daily.csv',BTC/'raw_news_data/bitcoin_news.json']
        raw=[(i,r) for i,r in enumerate(csv.DictReader(paths[0].open())) if r['ID']=='price']
        rows=[(i,{'date':r['TIME'],'OT':r['VALUE']}) for i,r in raw]
        for i,r in enumerate(read(paths[1])):
            audit['text_source_rows']+=1
            times=clean_btc_date(r)
            title=r.get('title','').strip()
            if not times:audit['time_or_year_conflict']+=1;continue
            if not re.search(r'bitcoin|\bbtc\b',title,re.I):audit['title_unrelated']+=1;continue
            if not title:audit['text_empty']+=1;continue
            issued,available=times
            docs.append(dict(source_id=f'BTC:headline:{i}',issued_at=iso(issued),available_at=iso(available),text=title,
                             source_row=i,source_file=str(paths[1]),link=r.get('link','')))
    else:
        paths=[SNAP/'numerical'/domain/f'{domain}.csv',*sorted((SNAP/'textual'/domain).glob('*.csv'))]
        rows=list(enumerate(csv.DictReader(paths[0].open())))
        for path in paths[1:]:
            for i,r in enumerate(csv.DictReader(path.open())):
                audit['text_source_rows']+=1
                body=r.get('fact','').strip()
                if body.lower() in ('','na','nan'):audit['text_empty']+=1;continue
                try:start,end=date(r['start_date']),date(r['end_date'])
                except ValueError:audit['invalid_dates']+=1;continue
                if start>end or not fact_allowed(body,r['end_date']):audit['time_or_year_conflict']+=1;continue
                docs.append(dict(source_id=f'{domain}:{path.stem}:{i}',issued_at=iso(start),available_at=iso(end),
                                 text=body,source_row=i,source_file=str(path)))
    by_date={};removed=[]
    for i,r in rows:
        when=date(r['date'])
        if when in by_date:removed.append(by_date[when][0])
        by_date[when]=(i,r)
    ordered=sorted(by_date)
    values=[]
    for t in ordered:
        try:v=float(by_date[t][1]['OT'])
        except (ValueError,TypeError):v=float('nan')
        values.append(v)
    docs.sort(key=lambda d:(d['available_at'],d['source_id']))
    unique={}
    for d in docs:
        key=' '.join(d['text'].split())
        if key not in unique:unique[key]=d
        else:audit['duplicate_body']+=1
    docs=sorted(unique.values(),key=lambda d:(d['available_at'],d['source_id']))
    audit=dict(audit,source_numeric_rows=len(rows),unique_numeric_dates=len(ordered),
               duplicate_numeric_rows_removed=removed,accepted_documents=len(docs),
               numeric_source_date_min=iso(ordered[0]),numeric_source_date_max=iso(ordered[-1]),
               source_hashes={str(p):sha(p) for p in paths})
    return ordered,np.asarray(values,np.float64),docs,audit

def prepare():
    BASE.mkdir(parents=True,exist_ok=False)
    queries=[];banks=[];targets={};bank_targets={};audits={};global_row=0
    for domain,(freq,L,season,lookback,target) in SETTINGS.items():
        dates,values,docs,audit=sources(domain);ends=[date(d['available_at']) for d in docs]
        def source_at(i):
            j=bisect.bisect_left(ends,dates[i])-1
            if j<0 or (dates[i]-ends[j]).days>lookback:return None
            return docs[j]
        def valid_input(i):
            return (np.isfinite(values[i-L:i]).all() and source_at(i) is not None and
                    all(end_of(dates[j],freq)==dates[j+1] for j in range(i-L,i+5)))
        origins=[i for i in range(L,len(dates)-5) if valid_input(i)]
        if len(origins)<20:raise ValueError(f'{domain}: too few valid input origins {len(origins)}')
        # Calendar boundaries depend only on dates and input availability, never target values.
        calendar=list(range(origins[0],len(dates)-5))
        fit_boundary=calendar[int(.70*len(calendar))]
        test_boundary=calendar[int(.85*len(calendar))]
        fit=choose_evenly([i for i in origins if i+6<=fit_boundary],64)
        dev=choose_evenly([i for i in origins if fit_boundary<=i<test_boundary],4)
        if len(dev)!=4 or len(fit)<2:raise ValueError(f'{domain}: insufficient FIT/DEV coverage')
        def record(i,role):
            x=values[i-L:i];doc=source_at(i);mean=float(np.mean(np.abs(x)))
            if not mean>0:mean=1.
            return dict(id=f'{domain}:{dates[i].date()}:{role}',domain=domain,role=role,target=target,
                        origin=iso(dates[i]),available_at=iso(end_of(dates[i+5],freq)),source_index=i,
                        x=x.tolist(),scale=mean,mase_scale=float(np.mean(np.abs(x[season:]-x[:-season]))),
                        history=[dict(time=iso(t),available_at=iso(end_of(t,freq)),value=float(v)) for t,v in zip(dates[i-L:i],x)],
                        lead_days=[(end_of(t,freq)-dates[i]).total_seconds()/86400 for t in dates[i:i+6]],
                        forecast_period_ends=[iso(end_of(t,freq)) for t in dates[i:i+6]],
                        metadata=dict(freq=freq,future_timestamp=[str(t.date()) for t in dates[i:i+6]]),
                        source=doc,text=doc['text'],source_kind='dataset_publication_proxy' if domain=='BTC' else 'dataset_interval_asof')
        for i in fit:
            r=record(i,'fit');banks.append(r);bank_targets[r['id']]=values[i:i+6].tolist()
        for i in dev:
            r=record(i,'dev');r['query_row']=global_row;r['seed']=20260917+global_row;global_row+=1
            queries.append(r);targets[r['id']]=values[i:i+6].tolist()
        audits[domain]=dict(audit,frequency=freq,history_length=L,horizon=6,seasonality=season,
                           valid_input_windows=len(origins),candidate_start=iso(dates[origins[0]]),
                           fit_boundary=iso(dates[fit_boundary]),test_boundary=iso(dates[test_boundary]),
                           candidate_fit_count=len(fit),queries=[iso(dates[i]) for i in dev])
        print(json.dumps({'domain':domain,'fit':len(fit),'dev':len(dev),'accepted_texts':len(docs)}),flush=True)
    write(BASE/'QUERIES.json',queries);write(BASE/'BANK_CANDIDATES.json',banks)
    write(BASE/'FIT_OUTCOMES.json',bank_targets)
    # Separate artifact: nothing else opens this until every prediction is frozen.
    write(BASE/'SEALED_DEV_OUTCOMES.json',targets)
    write(BASE/'SOURCE_AUDIT.json',audits)
    write(BASE/'PREPARED.json',dict(status='prepared',query_count=len(queries),bank_candidates=len(banks),
         protocol_sha256=sha(PROTOCOL),source_code_sha256=sha(Path(__file__)),
         hashes={n:sha(BASE/n) for n in ('QUERIES.json','BANK_CANDIDATES.json','FIT_OUTCOMES.json','SEALED_DEV_OUTCOMES.json','SOURCE_AUDIT.json')}))

def checked_inputs():
    plan=read(BASE/'PREPARED.json')
    if sha(PROTOCOL)!=plan['protocol_sha256']:raise ValueError('Protocol changed')
    for n in ('QUERIES.json','BANK_CANDIDATES.json'):
        if sha(BASE/n)!=plan['hashes'][n]:raise ValueError('Input identity changed')
    return read(BASE/'QUERIES.json'),read(BASE/'BANK_CANDIDATES.json')

def numeric():
    import torch
    from chronos.chronos2.model import Chronos2Model
    tick=time.monotonic();queries,_=checked_inputs();torch.set_num_threads(4)
    receipt=read(ROOT/'research/2026-09-07-sota/CHRONOS2_DOWNLOAD.json')
    model=Chronos2Model.from_pretrained(receipt['snapshot_path'],local_files_only=True,torch_dtype=torch.float32).float().cpu().eval().requires_grad_(False)
    levels=np.asarray(model.chronos_config.quantiles,np.float32);qs=[]
    with torch.inference_mode():
        for r in queries:
            x=torch.tensor([r['x']],dtype=torch.float32)
            result=model(context=x,group_ids=torch.arange(1),num_output_patches=1).quantile_preds
            qs.append(result[0,:,:6].numpy())
    array=np.asarray(qs)
    if array.shape!=(44,21,6) or not np.isfinite(array).all():raise ValueError('Bad reference forecasts')
    np.savez_compressed(BASE/'NUMERIC.npz',ids=np.array([r['id'] for r in queries]),base_q=array,levels=levels)
    write(BASE/'NUMERIC_RECEIPT.json',dict(status='completed',model=receipt,trained=False,query_targets_read=False,
         input_sha256=sha(BASE/'QUERIES.json'),output_sha256=sha(BASE/'NUMERIC.npz'),seconds=time.monotonic()-tick))

def embed_retrieve():
    import torch
    from transformers import AutoModel,AutoTokenizer
    from scripts.embed_nhc_qwen3_texts import last_valid_pool
    tick=time.monotonic();queries,banks=checked_inputs();torch.set_num_threads(4)
    model_receipt=read(ROOT/'research/2026-09-07-sota/QWEN3_EMBEDDING_DOWNLOAD.json')
    snapshot=Path(model_receipt['snapshot_path'])
    docs=sorted({r['text'] for r in queries+banks});index={s:i for i,s in enumerate(docs)}
    tokenizer=AutoTokenizer.from_pretrained(snapshot,local_files_only=True,padding_side='left')
    model=AutoModel.from_pretrained(snapshot,local_files_only=True,torch_dtype=torch.float32,attn_implementation='sdpa').eval().requires_grad_(False).cpu()
    features=[dict(tokenizer(s,truncation=False,padding=False)) for s in docs]
    lengths=[len(f['input_ids']) for f in features];order=sorted(range(len(docs)),key=lambda i:lengths[i])
    vectors=np.empty((len(docs),1024),np.float32)
    for start in range(0,len(order),8):
        at=order[start:start+8];batch=tokenizer.pad([features[i] for i in at],padding=True,return_tensors='pt')
        with torch.inference_mode():
            hidden=model(**batch,use_cache=False).last_hidden_state
            pooled=last_valid_pool(hidden,batch['attention_mask']).float()
            vec=torch.nn.functional.normalize(pooled,p=2,dim=1).cpu().numpy()
        if not np.isfinite(vec).all():raise ValueError('Invalid semantic retrieval vector')
        vectors[at]=vec
        write(BASE/'RETRIEVAL_PROGRESS.json',dict(completed=start+len(at),total=len(order),seconds=time.monotonic()-tick))
    np.savez_compressed(BASE/'RETRIEVAL_EMBEDDINGS.npz',text_sha256=np.array([hashlib.sha256(s.encode()).hexdigest() for s in docs]),embeddings=vectors)
    ranked=[];selected_ids=set()
    def norm(x):
        x=np.asarray(x,np.float64);x=x-x.mean();return x/max(float(np.linalg.norm(x)),1e-12)
    for q in queries:
        candidates=[b for b in banks if b['domain']==q['domain']]
        sim=[.5*float(norm(q['x'])@norm(b['x']))+.5*float(vectors[index[q['text']]]@vectors[index[b['text']]]) for b in candidates]
        chosen=rank_cases(q,candidates,sim)
        if len(chosen)!=2:raise ValueError('Missing two mature examples')
        selection=[dict(id=b['id'],similarity=b['similarity']) for b in chosen]
        selected_ids.update(b['id'] for b in chosen);ranked.append(dict(query_id=q['id'],cases=selection))
    selected=[b for b in banks if b['id'] in selected_ids]
    for i,b in enumerate(selected):b.update(index=i,seed=20261017+i,arm='bank',context=b['text'])
    write(BASE/'RETRIEVAL.json',ranked);write(BASE/'BANK_SELECTED.json',selected)
    save_encoder(BASE/'bank_encoder',selected)
    write(BASE/'RETRIEVAL_RECEIPT.json',dict(status='completed',candidates=len(banks),selected=len(selected),query_count=len(queries),
         query_targets_read=False,case_outcomes_read=False,model=model_receipt,truncated_tokens=0,
         selected_sha256=sha(BASE/'BANK_SELECTED.json'),retrieval_sha256=sha(BASE/'RETRIEVAL.json'),seconds=time.monotonic()-tick))

def save_encoder(directory,rows):
    directory.mkdir(parents=True,exist_ok=False)
    x=np.full((len(rows),max(len(r['x']) for r in rows)),np.nan,np.float32)
    for i,r in enumerate(rows):x[i,-len(r['x']):]=r['x']
    np.savez_compressed(directory/'DATA.npz',train_x=x)
    write(directory/'TEXTS.json',dict(train_texts=[r['context'] for r in rows]))
    write(directory/'ROWS.json',dict(train=[r['metadata'] for r in rows]))

def assemble(controls=False):
    queries,_=checked_inputs();selected=read(BASE/'BANK_SELECTED.json');bank={r['id']:r for r in selected}
    result=read(BASE/'bank_predicted/RESULT.json')
    if result['status']!='completed' or result['completed']!=len(selected):raise ValueError('Bank predictions incomplete')
    predictions={e['id']:e for e in read(BASE/'bank_predicted/INDEX.json')}
    bank_outcomes=read(BASE/'FIT_OUTCOMES.json')
    if sha(BASE/'FIT_OUTCOMES.json')!=read(BASE/'PREPARED.json')['hashes']['FIT_OUTCOMES.json']:raise ValueError('FIT outcomes changed')
    retrieval={r['query_id']:r['cases'] for r in read(BASE/'RETRIEVAL.json')}
    scores={}
    if not controls:
        score_receipt=read(BASE/'scoring/RESULT.json')
        if score_receipt['status']!='complete':raise ValueError('Scoring incomplete')
        if sha(BASE/'scoring/SCORES.json')!=score_receipt['scores_sha256']:raise ValueError('Scores changed')
        scores={r['record_id']:r for r in read(BASE/'scoring/SCORES.json')}
    with np.load(BASE/'NUMERIC.npz',allow_pickle=False) as z:
        ids=z['ids'].tolist();ref=z['base_q'][:,10]
    if ids!=[r['id'] for r in queries]:raise ValueError('Reference identity differs')
    groups=[]
    for i,q in enumerate(queries):
        offsets=[d*24 for d in q['lead_days']]
        points=([dict(offset_hours=d) for d in offsets] if controls else scores[q['id']]['forecast_impacts'])
        ref_text=render_score(offsets,ref[i],points,q['scale'],reference_only=True,reference_model_description='frozen pretrained Chronos-2 model')
        score_text=None if controls else render_score(offsets,ref[i],points,q['scale'],reference_model_description='frozen pretrained Chronos-2 model')
        cases=[]
        for chosen in retrieval[q['id']]:
            b=bank[chosen['id']];entry=predictions[b['id']]
            if b['available_at']>q['origin'] or b['origin']>=q['origin']:raise ValueError('Immature retrieved result')
            if sha(entry['path'])!=entry['sha256']:raise ValueError('Bank forecast changed')
            with np.load(entry['path'],allow_pickle=False) as z:median=z['median'].tolist()
            cases.append(dict(b,similarity=chosen['similarity'],prediction=median,outcome=bank_outcomes[b['id']]))
        memory=render_memory(cases,mode='dataset_interval_asof',entity_relation='same_series')
        memory=memory.replace('monthly period-end proxies','statistical-period-end proxies')
        memory=memory.replace('dataset interval and statistical-period-end proxies','dataset timestamp and statistical-period-end proxies')
        contexts=[q['text'],assemble_context(q['text'],ref_text),None if controls else assemble_context(q['text'],score_text),
                  assemble_context(q['text'],memory_text=memory),None if controls else assemble_context(q['text'],score_text,memory)]
        for arm,context in zip(ARMS,contexts):groups.append(dict(q,index=len(groups),arm=arm,context=context))
    if controls:
        write(BASE/'CONTROLS.json',groups);save_encoder(BASE/'controls_encoder',groups)
        write(BASE/'CONTROLS_RECEIPT.json',dict(status='completed',rows_to_encode=[r['index'] for r in groups if r['context'] is not None],
             query_targets_read=False,scoring_read=False,groups_sha256=sha(BASE/'CONTROLS.json')))
        return
    if (BASE/'CONTROLS.json').exists():
        before=read(BASE/'CONTROLS.json')
        for old,new in zip(before,groups):
            if old['context'] is not None and old!=new:raise ValueError('Independent control context changed')
    write(BASE/'GROUPS.json',groups);save_encoder(BASE/'query_encoder',groups)
    write(BASE/'ASSEMBLED.json',dict(status='completed',groups=len(groups),groups_sha256=sha(BASE/'GROUPS.json'),
         query_targets_read=False,protocol_sha256=sha(PROTOCOL)))

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('stage',choices=('prepare','numeric','retrieve','controls','assemble'))
    a=ap.parse_args();{'prepare':prepare,'numeric':numeric,'retrieve':embed_retrieve,'controls':lambda:assemble(True),'assemble':assemble}[a.stage]()
