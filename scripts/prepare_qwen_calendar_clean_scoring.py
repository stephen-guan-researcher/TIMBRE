"""Conservative literal-calendar guard for retrospective Time-MMD fact text.

This creates a new request revision. It never modifies original datasets and
does not certify historical publication dates from generated fact summaries.
"""
from __future__ import annotations

import bisect
import calendar
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from scripts.prepare_qwen_full_scoring import Builder,OUT,SETTINGS,ART,PROMPT,iso,balanced_counts,native_train_eligible,end_of
from scripts.forecast_prompt_search import canonical,digest,file_digest,stamp,write_json
from scripts.qwen_impact_protocol import validate_request

MONTHS='January February March April May June July August September October November December'.split()
MONTH_RE='(?:'+'|'.join(MONTHS)+')'


def fact_calendar_floor(text,available_at):
    """Earliest conservative calendar floor, not an authenticated publication.

    Fact fields are retrospective: full-month/year descriptions may only be
    consumed after the described calendar period. Day precision is retained
    when supplied; unqualified years deliberately wait until year-end. This
    sacrifices some usable mentions rather than exposing a future fact.
    """
    original=stamp(available_at);floor=original;covered=[];terms=[]
    def add(match,year,month,day,kind):
        nonlocal floor
        date=datetime(int(year),int(month),int(day),tzinfo=timezone.utc)
        covered.append(match.span());terms.append(dict(text=match.group(),kind=kind,last_calendar_day=iso(date)))
        floor=max(floor,date)
    def overlaps(match):return any(match.start()<b and a<match.end() for a,b in covered)
    def month_number(name):return [x.lower() for x in MONTHS].index(name.lower())+1
    for m in re.finditer(r'\b((?:19|20)\d{2})-(\d{2})-(\d{2})\b',text):add(m,*m.groups(),'explicit_day')
    for m in re.finditer(r'\b('+MONTH_RE+r')\s+(\d{1,2})(?:st|nd|rd|th)?[,]?\s+((?:19|20)\d{2})\b',text,re.I):
        name,day,year=m.groups();add(m,year,month_number(name),day,'explicit_day')
    for m in re.finditer(r'\b(\d{1,2})(?:st|nd|rd|th)?\s+('+MONTH_RE+r')\s+((?:19|20)\d{2})\b',text,re.I):
        day,name,year=m.groups();add(m,year,month_number(name),day,'explicit_day')
    for m in re.finditer(r'\b('+MONTH_RE+r')\s+((?:19|20)\d{2})\b',text,re.I):
        if overlaps(m):continue
        name,year=m.groups();month=month_number(name);add(m,year,month,calendar.monthrange(int(year),month)[1],'whole_month')
    for m in re.finditer(r'\b(?:19|20)\d{2}\b',text):
        if not overlaps(m):add(m,m.group(),12,31,'unqualified_year_upper_bound')
    # A named day without a year is conservatively anchored to the declared
    # report year. No look-ahead label or realized target is used to date it.
    for m in re.finditer(r'\b('+MONTH_RE+r')\s+(\d{1,2})(?:st|nd|rd|th)?\b',text,re.I):
        if not overlaps(m):
            name,day=m.groups();add(m,original.year,month_number(name),day,'day_in_declared_year')
    relative=re.search(r'\b(?:towards? the end of the month|by the end of the month|throughout the month|entire month|whole month)\b',text,re.I)
    if relative and not any(t['kind']=='whole_month' for t in terms):
        add(relative,original.year,original.month,calendar.monthrange(original.year,original.month)[1],'whole_report_month')
    return floor,terms


def guarded_series(builder,domain,boundary):
    dates,values,docs,_=builder.load_series(domain,boundary);kept=[];delayed=[];invalid=[]
    for doc in docs:
        try:floor,terms=fact_calendar_floor(doc['text'],doc['available_at'])
        except ValueError:
            invalid.append(doc['source_id']);continue
        if floor>stamp(doc['available_at']):
            delayed.append(dict(source_id=doc['source_id'],previous_available_at=doc['available_at'],effective_available_at=iso(floor),terms=terms))
            doc=dict(doc,available_at=iso(floor),calendar_guard=delayed[-1])
        if floor<boundary:kept.append(doc)
    kept.sort(key=lambda d:(d['available_at'],d['issued_at'],d['source_id']))
    ends=[stamp(d['available_at']) for d in kept];freq,L,_,lookback,_=SETTINGS[domain];eligible=[]
    for i in range(L,len(dates)-5):
        origin=dates[i]
        if not native_train_eligible(origin,freq,6,boundary) or not np.isfinite(values[i-L:i]).all():continue
        if not all(end_of(dates[j],freq)==dates[j+1] for j in range(i-L,i+5)):continue
        j=bisect.bisect_left(ends,origin)-1
        if j<0 or (origin-ends[j]).total_seconds()>lookback*86400:continue
        eligible.append((i,j))
    builder.audit[domain].update(eligible_train=len(eligible),accepted_documents=len(kept),calendar_delayed_documents=len(delayed),invalid_calendar_documents=invalid)
    return (dates,values,kept,eligible),delayed


def main():
    dest=OUT/'calendar_clean_v4'
    if (dest/'REQUEST_COHORT.json').exists():raise ValueError('clean cohort already frozen')
    original=json.loads((OUT/'REQUEST_COHORT.json').read_text());builder=Builder()
    boundaries=builder.json(ART/'doublecast_all_domain_quick_20260917/SOURCE_AUDIT.json');source={};delays={}
    for domain in SETTINGS:
        if domain=='BTC':continue
        source[domain],delays[domain]=guarded_series(builder,domain,stamp(boundaries[domain]['fit_boundary']))
    quotas=balanced_counts({name:len(data[3]) for name,data in source.items()},4000)
    rows=[]
    for domain,count in quotas.items():rows+=builder.series_rows(domain,source[domain],count)
    for row in rows:
        for doc in row['texts']:
            floor,_=fact_calendar_floor(doc['text'],doc['available_at'])
            # Relative references were anchored to the original report clock,
            # already preserved by the guard metadata; absolute mentions must
            # independently fit the current query clock as well.
            if floor>=stamp(row['origin']):raise ValueError('calendar fact not complete before query origin')
        validate_request(row)
    groups={'TimeMMD':rows}
    for family in original['by_family']:
        if family!='TimeMMD':
            with (OUT/(family+'_REQUESTS.jsonl')).open() as f:groups[family]=[json.loads(line) for line in f]
    joins=[r for r in json.loads((OUT/'JOIN_MAP.json').read_text()) if r['family']!='TimeMMD']+builder.joins
    all_rows=[]
    for i in range(max(map(len,groups.values()))):
        for family in original['by_family']:
            if i<len(groups[family]):all_rows.append(groups[family][i])
    assert len(all_rows)==len({r['record_id'] for r in all_rows})==14865
    dest.mkdir(exist_ok=True);outputs={}
    for family,records in [*groups.items(),('ALL',all_rows)]:
        path=dest/(family+'_REQUESTS.jsonl')
        with path.open('w') as f:
            for row in records:f.write(canonical(row)+'\n')
        outputs[path.name]=dict(rows=len(records),sha256=file_digest(path))
    write_json(dest/'JOIN_MAP.json',joins)
    sources=dict(original['source_files']);sources.update(builder.sources)
    for code in [ROOT/'scripts/qwen_impact_protocol.py',Path(__file__)]:sources[str(code)]=file_digest(code)
    manifest=dict(original,status='prepared_calendar_clean_revision',outputs=outputs,join_map_sha256=file_digest(dest/'JOIN_MAP.json'),
                  source_files=sources,timemmd_domain_counts=quotas,source_audits={**original['source_audits'],**builder.audit},
                  supersedes=str(OUT/'REQUEST_COHORT.json'),calendar_policy='Time-MMD fact mentions must finish before origin: explicit day, full month, unqualified year upper bound; original train boundary unchanged. Conservative availability proxy, not certified publication.',
                  availability_limits=[*original['availability_limits'],'Time-MMD calendar guard delays full-month and unqualified-year fact summaries; it may discard useful early information and does not certify all semantic temporal claims.'])
    write_json(dest/'REQUEST_COHORT.json',manifest)
    write_json(dest/'CALENDAR_GUARD_AUDIT.json',dict(delayed_source_documents=delays,counts={k:len(v) for k,v in delays.items()},by_domain=builder.audit))
    for name in ['COMPILER_REGRESSION.json','UNIT_TESTS.log']:shutil.copy2(OUT/name,dest/name)
    oldmap={r['record_id']:r['input_sha256'] for r in json.loads((OUT/'JOIN_MAP.json').read_text()) if r['family']=='TimeMMD'}
    unchanged=sum(oldmap.get(r['record_id'])==r['input_sha256'] for r in builder.joins)
    write_json(dest/'REVISION.json',dict(reason='Confirmed retrospective month-end fact before its calendar completion in original Time-MMD metadata.',
          evidence_record_ids=['Climate:2004-07-06:fit','Climate:2004-01-06:fit'],unchanged_other_family_windows=10865,
          unchanged_timemmd_windows=unchanged,changed_or_new_timemmd_windows=4000-unchanged,original_source_datasets_modified=False,
          invalidation='Old Time-MMD receipts are reusable only when exact cleaned input hashes match; all other old receipts are excluded from final scores.'))
    print(canonical(dict(rows=len(all_rows),quotas=quotas,unchanged_timemmd=unchanged,eligible={k:len(v[3]) for k,v in source.items()},output=str(dest))))


if __name__=='__main__':main()
