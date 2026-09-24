"""Pinned source adapters. Target values are never deserialized here."""
from __future__ import annotations

import bisect
from collections import Counter, defaultdict
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np

from scripts.fixed_evidence_eval import dt, sha, canonical, check_separation

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT/'artifacts/chronomem_sota'
COHORT = ART/'qwen_future_impact_20260918/cohort'
CAMPAIGN = ART/'scoring_campaign_20260921/prepared_no_thinking'
AULF_RAW = ROOT/'data/chronomem_sota/fixed_evidence_aulf_test_raw_20260921'


def iso(t): return t.isoformat().replace('+00:00', 'Z')


def stamp(value):
    value = datetime.fromisoformat(value.replace('Z', '+00:00'))
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


def end_of(t, freq):
    if freq == 'M': return t.replace(year=t.year+(t.month == 12), month=t.month%12+1, day=1)
    return t+timedelta(days=7 if freq == 'W' else 1)


def evenly(items, limit):
    if len(items) <= limit: return items
    return [items[i*(len(items)-1)//(limit-1)] for i in range(limit)]


def ref(doc): return {k:doc[k] for k in ('source_id', 'issued_at', 'available_at')}


def request_source_paths(manifest):
    paths = {Path(p).name:p for p in manifest['source_files'] if Path(p).name.endswith('_REQUESTS.jsonl')}
    expected = {f+'_REQUESTS.jsonl' for f in ('BTC','AULF','TimeMMD','CAF','NHC')}
    if set(paths)!=expected:raise ValueError('expected five fixed family request streams')
    return set(paths.values())


def series_panel(rows, docs, *, family, domain, freq, context, fit_boundary,
                 test_boundary, path, target_column, tune_limit=64, test_limit=128,
                 lookback_days=365):
    """Choose windows from clocks/history only; keep raw future cells opaque."""
    dates = [dt(r[0]) for r in rows]
    if dates != sorted(set(dates)): raise ValueError('duplicate/nonordered numeric dates')
    docs = sorted(docs, key=lambda d:(dt(d['available_at']), d['source_id']))
    ends = [dt(d['available_at']) for d in docs]
    candidates = defaultdict(list)
    for i in range(context, len(rows)-5):
        origin = dates[i]
        if origin < dt(fit_boundary): continue
        times = [end_of(dates[j], freq) for j in range(i, i+6)]
        if not all(end_of(dates[j], freq) == dates[j+1] for j in range(i-context, i+5)): continue
        split = 'TUNE' if origin < dt(test_boundary) else 'FINAL_TEST_CANDIDATE'
        if split == 'TUNE' and times[-1] > dt(test_boundary): continue
        # Values from the six future rows are not parsed, filtered or summarized.
        try: values = [float(r[2]) for r in rows[i-context:i]]
        except (ValueError, TypeError): continue
        if not all(math.isfinite(v) for v in values): continue
        candidates[split].append((i, values, times))
    records, targets = [], {}
    for split in ('TUNE', 'FINAL_TEST_CANDIDATE'):
        for i, values, times in evenly(candidates[split], tune_limit if split == 'TUNE' else test_limit):
            origin = dates[i]; stop = bisect.bisect_right(ends, origin)
            selected = []; seen = set()
            for doc in reversed(docs[max(0,stop-400):stop]):
                if (origin-dt(doc['available_at'])).days > lookback_days: break
                key = ' '.join(doc['text'].split())
                if key in seen: continue
                seen.add(key); selected.append(doc)
                if len(selected) == (4 if family == 'BTC' else 1): break
            rid = f'{family}:{domain}:{origin.date()}:{split.lower()}'
            records.append(dict(record_id=rid, family=family, entity_id=domain, group_id=domain,
                task_key=domain, split=split, origin=iso(origin), target_times=list(map(iso,times)),
                target_available_at=iso(times[-1]), history=[dict(time=iso(t), available_at=iso(end_of(t,freq)), value=v)
                    for t,v in zip(dates[i-context:i],values)], text_refs=[ref(d) for d in reversed(selected)],
                source_kind='dataset_publication_proxy', exposure='previous_development' if split=='TUNE' else 'exposure_unattested',
                limitations=['publication/revision times are source proxies', 'base model pretraining overlap not certified']))
            targets[rid] = dict(path=str(path), format='csv_rows', rows=[rows[j][1] for j in range(i,i+6)],
                                column=target_column, timestamps=list(map(iso,times)), value_transform='identity',
                                validity='evaluate_finite_mask_after_freeze')
    return records, targets


def extract_label_metadata(line):
    """Extract only identity/time fields from a mixed JSONL, not numeric labels."""
    result = {}
    for key in ('storm_id', 'split', 'discussion_sha256', 'valid_time', 'issue_time', 'advisory_number'):
        pattern = r'"'+key+r'"\s*:\s*("(?:[^"\\]|\\.)*"|\d+)'
        matches = re.findall(pattern, line)
        if len(matches) != 1: raise ValueError('ambiguous/missing label metadata '+key)
        result[key] = json.loads(matches[0])
    return result


def nhc_window(current, pool):
    origin = dt(current['issue_time'])
    anchor = datetime.fromtimestamp(int(origin.timestamp())//10800*10800, timezone.utc)
    start = anchor-timedelta(hours=189)
    grid = {anchor-timedelta(hours=3*i) for i in range(64)}
    latest = {}; texts = []
    for s in sorted(pool,key=lambda s:(dt(s['issue_time']),s['advisory_number'])):
        issued, valid = dt(s['issue_time']), dt(s['observed_value_time'])
        if issued > origin or valid > issued or s['corrected']: continue
        if start <= issued <= origin:
            texts.append(dict(source_id=s['source_body_sha256'], issued_at=iso(issued), available_at=iso(issued)))
        if valid in grid:
            latest[valid] = dict(time=iso(valid), available_at=iso(issued), value=float(s['initial_intensity_kt']))
    return [latest[t] for t in sorted(latest)], texts, [iso(anchor+timedelta(hours=3*i)) for i in range(1,41)]


class Sources:
    def __init__(self):
        self.paths = set(); self.sources = {}; self.records = []; self.targets = {}; self.notes = {}

    def remember(self, p):
        p=Path(p).resolve()
        if not p.is_file(): raise FileNotFoundError(p)
        self.paths.add(p); return p

    def add_doc(self, d):
        key=d['source_id']; document={k:v for k,v in d.items() if k not in ('issued_at','available_at')}
        if key in self.sources and self.sources[key]['text'] != document['text']:
            raise ValueError('same source id different body: '+key)
        self.sources.setdefault(key,document)

    def extend(self, records, targets):
        if set(targets).intersection(self.targets): raise ValueError('duplicate target identity')
        self.records.extend(records);self.targets.update(targets)

    def training_metadata(self):
        manifest=json.loads(self.remember(CAMPAIGN/'MANIFEST.json').read_text())
        # Frozen SOURCE files, not evolving diagnostic scores or API credentials.
        path=self.remember(COHORT/'HORIZON_METADATA.jsonl')
        with path.open() as f: horizons={r['record_id']:r for r in map(json.loads,f)}
        rows=[]
        request_paths=request_source_paths(manifest)
        for filename, expected in manifest['source_files'].items():
            path=self.remember(filename)
            if sha(path)!=expected: raise ValueError('training source hash mismatch '+filename)
            if filename not in request_paths:continue
            with path.open() as stream:
                for line in stream:
                    r=json.loads(line);h=horizons[r['record_id']];family=h['family'];domain=h['domain']
                    if family=='CAF': entity=r['record_id']
                    elif family=='NHC': entity=r['record_id'].split(':')[1]
                    else: entity=domain
                    rows.append(dict(record_id=r['record_id'],family=family,entity_id=entity,group_id=entity,
                                     task_key=domain if family in ('BTC','TimeMMD','CAF') else family,
                                     split='FIT',origin=r['origin'],target_times=h['native_target_timestamps'],
                                     target_available_at=h['native_target_timestamps'][-1],
                                     text_refs=[ref(t) for t in r['texts']]))
        if len(rows)!=14865: raise ValueError('training cohort membership changed')
        self.notes['training_cohort']={'count':len(rows),'identity':'current scoring campaign input snapshot',
            'not_approval':'score semantics and eventual training delivery still pending'}
        return rows

    def series(self):
        from scripts.doublecast_all_domain_quick import SETTINGS, SNAP, BTC, clean_btc_date
        from scripts.prepare_qwen_full_scoring import EXT, excerpt
        from scripts.prepare_qwen_future_cohort import load_raw_facts, SOURCE_QUARANTINE
        audit=json.loads(self.remember(ART/'doublecast_all_domain_quick_20260917/SOURCE_AUDIT.json').read_text())
        for domain,(freq,context,_,lookback,_) in SETTINGS.items():
            family='BTC' if domain=='BTC' else 'TimeMMD';docs=[];by_time={}
            path=self.remember(BTC/'raw_time_series_data/bitcoin_daily.csv' if domain=='BTC' else SNAP/'numerical'/domain/(domain+'.csv'))
            with path.open() as stream:
                for i,r in enumerate(csv.DictReader(stream)):
                    if domain=='BTC' and r['ID']!='price': continue
                    t=iso(stamp(r['TIME'] if domain=='BTC' else r['date']))
                    by_time[t]=(t,i,r['VALUE'] if domain=='BTC' else r['OT'])
            if domain=='BTC':
                news=self.remember(BTC/'raw_news_data/bitcoin_news.json')
                for i,r in enumerate(json.loads(news.read_text())):
                    times=clean_btc_date(r);title=r.get('title','').strip()
                    if not times or not title or not re.search(r'bitcoin|\bbtc\b',title,re.I): continue
                    issued,available=times
                    docs.append(dict(source_id=f'BTC:headline:{i}',issued_at=iso(issued),available_at=iso(available),
                        text=title,source_file=str(news),source_row=i,link=r.get('link'),content_scope='title_only'))
                news=self.remember(EXT/'BTC_match_title.csv');self.remember(EXT/'PROVENANCE.json')
                with news.open() as stream:
                    for i,r in enumerate(csv.DictReader(stream)):
                        title=r.get('title','').strip()
                        if not re.search(r'bitcoin|\bbtc\b',title,re.I): continue
                        try: issued=stamp(r['date_time'])
                        except (ValueError,TypeError): continue
                        available=issued.replace(hour=0,minute=0,second=0,microsecond=0)+timedelta(days=1)
                        body=title+'\n'+r.get('article_text','').strip()
                        docs.append(dict(source_id=f'BTC:extension:{i}',issued_at=iso(issued),available_at=iso(available),
                            text=excerpt(body,8000),source_file=str(news),source_row=i,link=r.get('url'),content_scope='prefix_up_to_8000'))
            else:
                docs, files, _ = load_raw_facts(domain,'2100-01-01T00:00:00Z')
                self.paths.update(Path(p).resolve() for p in files)
                docs=[d for d in docs if d['source_id'] not in SOURCE_QUARANTINE['source_ids']]
            records,targets=series_panel([by_time[k] for k in sorted(by_time)], docs, family=family, domain=domain,
                freq=freq, context=context, fit_boundary=audit[domain]['fit_boundary'],test_boundary=audit[domain]['test_boundary'],
                path=path,target_column='VALUE' if family=='BTC' else 'OT',lookback_days=lookback,
                tune_limit=128 if family=='BTC' else 64,test_limit=256 if family=='BTC' else 128)
            used={t['source_id'] for r in records for t in r['text_refs']}
            for d in docs:
                if d['source_id'] in used:self.add_doc(d)
            self.extend(records,targets)
        self.notes['series']={'horizon':6,'sampling':'deterministic calendar-spread caps before outcomes',
            'tune_cap_per_domain':64,'test_cap_per_domain':128,'btc_caps':[128,256],
            'BTC_numeric_duplicate_dates':'last raw row wins, same as inherited source adapter',
            'TimeMMD':'interval proxies; quarantine of three known bad source IDs inherited'}

    def aulf(self):
        from scripts.prepare_qwen_full_scoring import select_aulf_articles, aulf_request, excerpt, ELECTRIC, WEATHER, STATE_NAMES
        from scripts.filter_aulf_train_news import objects
        numeric=self.remember(AULF_RAW/'weather_load_2019-2022.csv')
        data=defaultdict(dict)
        with numeric.open() as stream:
            for i,r in enumerate(csv.DictReader(stream)):
                t=stamp(r['SETTLEMENTDATE'])
                # Retain strings, not parsed future labels; input history later uses float.
                if datetime(2020,8,1,tzinfo=timezone.utc)<=t<datetime(2022,1,1,tzinfo=timezone.utc):
                    key=(r['State'],t)
                    if t in data[r['State']]:raise ValueError('duplicate AULF half-hour')
                    data[r['State']][t]=(i,r['TOTALDEMAND'])
        news_paths=[self.remember(ROOT/'data/chronomem_sota/aulf_daybucket_train_20260908/clean_news_2019_2020.jsonl'),
                    self.remember(AULF_RAW/'news_processed_data_2021.json')]
        for part in ('aa','ab','ac'):self.remember(AULF_RAW/('news_processed_data_2021_part_'+part))
        news=defaultdict(list);seen=set();counts=Counter()
        for path in news_paths:
            def entries():
                if path.suffix=='.json': yield from objects(path)
                else:
                    with path.open() as stream: yield from map(json.loads,stream)
            for i,r in enumerate(entries()):
                try: day=stamp(r['publication_time']).date().isoformat()
                except (ValueError,TypeError):counts['invalid_day']+=1;continue
                if not '2020-08-06'<=day<'2022-01-01':continue
                original='\n'.join(r.get(k,'') for k in ('title','summary','full_article'))
                if not ELECTRIC.search(original) and not WEATHER.search(original):continue
                body_hash=hashlib.sha256(original.encode()).hexdigest()
                if body_hash in seen:continue
                seen.add(body_hash)
                article=dict(source_id='AULF:eval:'+body_hash,day=day,text=excerpt(original,12000),
                    source_file=str(path),source_row=i,link=r.get('link'),original_text_sha256=body_hash)
                news[day].append(article);self.add_doc(article)
        prepared=ART/'aulf_text_screen_20260908/prepared'
        origins=list(np.load(self.remember(prepared/'NSW.npz'),allow_pickle=False)['dev_origin'].astype(str))
        origins += [(datetime(2021,1,1)+timedelta(days=i)).date().isoformat() for i in range(365)]
        for state in STATE_NAMES:
            for day in origins:
                origin=stamp(day);split='TUNE' if day<'2021-01-01' else 'FINAL_TEST_CANDIDATE'
                past=[origin-timedelta(minutes=30*(336-j)) for j in range(336)]
                future=[origin+timedelta(minutes=30*j) for j in range(48)]
                if not all(t in data[state] for t in past+future):raise ValueError('AULF missing native slots '+state+day)
                articles=[a for lag in range(1,8) for a in news[(origin-timedelta(days=lag)).date().isoformat()]]
                selected=select_aulf_articles(articles,day,state)
                r=aulf_request(state,day,[float(data[state][t][1]) for t in past],selected)
                rid=r['record_id']+':'+split.lower()
                record=dict(record_id=rid,family='AULF',entity_id=state,group_id=state,task_key='AULF',split=split,
                    origin=r['origin'],target_times=list(map(iso,future)),target_available_at=iso(origin+timedelta(days=1)),
                    history=r['history'],text_refs=[ref(t) for t in r['texts']],source_kind=r['source_kind'],
                    exposure='previous_development' if split=='TUNE' else 'new_local_2021_candidate',
                    limitations=['source calendar clock serialized with Z; no timezone/revision certification','2021 base pretraining overlap unverified'])
                self.extend([record],{rid:dict(path=str(numeric),format='csv_rows',rows=[data[state][t][0] for t in future],
                    column='TOTALDEMAND',timestamps=list(map(iso,future)),value_transform='identity',state=state)})
        self.notes['AULF']={'TUNE':'existing 141 days per state; already exposed',
            'test_candidate':'2021-01-01 through 2021-12-31; all five states, 48 native half-hours',
            'article_policy':'same fixed lexical ranking, at most 8 sources / 48000 characters; D-7 to D-1',
            'source_commit':'c285bc0744b5a21a3119cfb7042f5783e4a437d0','news_filter_counts':dict(counts)}

    def nhc(self):
        from timeline_v2.chronomem_nhc.parsing import parse_discussion, sanitize_rationale, extract_product_text, NoNumericForecastError
        base=ROOT/'data/chronomem_nhc/model_inputs_20260907'
        ip=self.remember(base/'validation_inputs.npz');tp=self.remember(base/'validation_text.jsonl');lp=self.remember(base/'validation_labels.npz')
        with np.load(ip,allow_pickle=False) as z:
            ids=z['sample_id'].astype(str);x=z['x_initial_intensity_kt'];mask=z['x_observed_mask']
        with tp.open() as stream:texts=list(map(json.loads,stream))
        for i,r in enumerate(texts):
            if ids[i]!=f"{r['storm_id']}:{r['advisory_number']}":raise ValueError('NHC identity mismatch')
            origin=dt(r['origin_issue_time']);anchor=datetime.fromtimestamp(int(origin.timestamp())//10800*10800,timezone.utc)
            history=[dict(time=iso(anchor-timedelta(hours=3*(63-j))),available_at=iso(origin),value=float(x[i,j])) for j in range(64) if mask[i,j]]
            docs=[dict(source_id=s['source_body_sha256'],issued_at=s['issue_time'],available_at=s['issue_time'],text=s['sanitized_rationale_full']) for s in r['texts']]
            for d in docs:self.add_doc(d)
            times=[iso(anchor+timedelta(hours=3*j)) for j in range(1,41)];rid='NHC:'+ids[i]+':tune'
            self.extend([dict(record_id=rid,family='NHC',entity_id=r['storm_id'],group_id=r['storm_id'],task_key='NHC',
                split='TUNE',origin=iso(origin),target_times=times,target_available_at=times[-1],history=history,
                text_refs=[ref(d) for d in docs],source_kind='dataset_publication_proxy',exposure='previous_development',
                limitations=['official future forecasts excluded; sanitized narrative retains NUM placeholders'])],
                {rid:dict(path=str(lp),format='npz_row',row=i,id_member='sample_id',expected_id=ids[i],
                    member='y_target_intensity_kt',mask_member='evaluation_mask',value_transform='identity')})
        manifest=self.remember(ROOT/'data/chronomem_nhc/NHC_ARCHIVE_TEST_MANIFEST.json')
        raw_root=ROOT/'data/chronomem_nhc/raw/objects';pools=defaultdict(list);counts=Counter()
        for storm in json.loads(manifest.read_text())['storms']:
            sid=storm['storm_id']
            if not 2022<=int(sid[-4:])<=2025:raise ValueError('unexpected NHC heldout season')
            for entry in storm.get('discussions',[]):
                if entry['parse_status']!='parsed':continue
                digest=entry['body_sha256'];p=self.remember(raw_root/digest[:2]/digest);body=p.read_bytes()
                if hashlib.sha256(body).hexdigest()!=digest:raise ValueError('NHC raw hash mismatch')
                try:r=parse_discussion(body,expected_storm_id=sid,expected_advisory_number=entry['advisory_number'])
                except NoNumericForecastError:counts['no_numeric']+=1;continue
                init=next((x for x in r.forecast_points if x.horizon_hours==0),None)
                if init is None:continue
                corrected=bool(re.search(r'(?im)(?:^\s*[^\n]*Discussion[^\n]*Number[^\n]*Corrected|^TTAA[^\n]*CC[A-Z])',extract_product_text(body)))
                doc=dict(storm_id=sid,advisory_number=entry['advisory_number'],issue_time=iso(r.issue_time),
                    observed_value_time=iso(init.valid_time),initial_intensity_kt=init.max_wind_kt,
                    source_body_sha256=digest,sanitized_rationale_full=sanitize_rationale(r.narrative,view='full'),corrected=corrected)
                pools[sid].append(doc)
                self.add_doc(dict(source_id=digest,text=doc['sanitized_rationale_full'],source_file=str(p)))
        labels=self.remember(ROOT/'data/chronomem_nhc/processed/examples.jsonl');index=defaultdict(list)
        with labels.open() as stream:
            for i,line in enumerate(stream):
                # No json.loads(line): the file contains forbidden target values.
                if not re.search(r'"split"\s*:\s*"test"',line):continue
                m=extract_label_metadata(line);index[(m['storm_id'],m['advisory_number'])].append((i,m))
        for sid,pool in sorted(pools.items()):
            for current in sorted(pool,key=lambda d:(dt(d['issue_time']),d['advisory_number'])):
                if current['corrected'] or dt(current['observed_value_time'])>dt(current['issue_time']):counts['current_clock_or_correction']+=1;continue
                history,refs,times=nhc_window(current,pool)
                matched=[]
                for i,m in index[(sid,current['advisory_number'])]:
                    if m['discussion_sha256']!=current['source_body_sha256'] or dt(m['issue_time'])!=dt(current['issue_time']):
                        raise ValueError('NHC label source identity mismatch')
                    t=iso(stamp(m['valid_time']))
                    if t in times:matched.append(dict(source_row=i,target_index=times.index(t)))
                if not history or not matched:counts['no_history_or_target_metadata']+=1;continue
                if len({m['target_index'] for m in matched})!=len(matched):raise ValueError('duplicate NHC label grid slot')
                rid=f"NHC:{sid}:{current['advisory_number']}:final_test_candidate"
                self.extend([dict(record_id=rid,family='NHC',entity_id=sid,group_id=sid,task_key='NHC',split='FINAL_TEST_CANDIDATE',
                    origin=current['issue_time'],target_times=times,target_available_at=times[-1],history=history,text_refs=refs,
                    source_kind='dataset_publication_proxy',exposure='original_2022_2025_test_unattested',
                    limitations=['official future forecast excluded','test target parity not audited yet','NUM placeholders remain unknown'])],
                    {rid:dict(path=str(labels),format='jsonl_sparse_grid',grid_length=40,matches=matched,
                        column='target_intensity_kt',value_transform='identity',unmatched='masked_not_zero',
                        target_quality='unaudited_no_official_parity_claim')})
        self.notes['NHC']={'TUNE':'807 existing validation windows from 2019-2021',
            'test_candidate':'original 2022-2025 seasons; source-only history rebuilt; labels accessed as metadata only',
            'filters':dict(counts),'no_public_forecast_input':True}

    def caf(self):
        from scripts.prepare_qwen_full_scoring import caf_request
        base=ART/'conditional_forecast_20260916/data_caf_adapted_text_aligned'
        source=self.remember(ART/'feedback_fixed_text_panel_20260914/m4_monthly/train.npz')
        with np.load(source,allow_pickle=False) as z:
            monthly={str(r):x for r,x in zip(z['entity_ids'],z['x'])}
        for domain in ('m4_monthly','m4_weekly','mexico_city_bikes'):
            p=self.remember(base/domain/'search.npz');t=self.remember(base/domain/'search_texts.json')
            docs={r['entity_id']:r for r in json.loads(t.read_text())}
            with np.load(p,allow_pickle=False) as z:
                ids=z['ids'].astype(str);horizon=z['lead_days'].shape[1]
                xs=[monthly[r] for r in ids] if domain=='m4_monthly' else z['x']
            for i,rid in enumerate(ids):
                raw=caf_request(docs[rid],xs[i],horizon)
                times=[iso(dt(raw['origin'])+timedelta(hours=float(h))) for h in raw['forecast_offsets_hours']]
                for d in raw['texts']:self.add_doc(d)
                eid=rid;rid=rid+':tune'
                self.extend([dict(record_id=rid,family='CAF',entity_id=eid,group_id=eid,task_key=domain,split='TUNE',
                    origin=raw['origin'],target_times=times,target_available_at=times[-1],history=raw['history'],
                    text_refs=[ref(d) for d in raw['texts']],source_kind='synthetic_scenario',exposure='previous_development',
                    limitations=['author TRAIN-derived scenario; not official TEST or real-news evidence'])],
                    {rid:dict(path=str(p),format='npz_row',row=i,member='y',mask_member='target_mask',
                        id_member='ids',expected_id=eid,value_transform='identity')})
        self.notes['CAF']={'TUNE':267,'final_test_status':'no_independent_official_test_in_prepared_local_panels',
            'reason':'prior confirmation48/fresh12 have revealed results; never relabel them as new test'}

    def finish(self, train):
        check_separation(train,self.records)
        check_separation([r for r in self.records if r['split']=='TUNE'],
                         [r for r in self.records if r['split']=='FINAL_TEST_CANDIDATE'])
        used={t['source_id'] for r in self.records for t in r['text_refs']}
        self.sources={k:v for k,v in self.sources.items() if k in used}
        self.records.sort(key=lambda r:(r['family'],r['split'],r['entity_id'],r['origin']))
        return self.records,self.sources,self.targets,self.paths,train,self.notes
