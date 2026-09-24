"""Independent-context Qwen impact calls with resumable, audited receipts.

Only explicit input JSONL is read. Credentials remain in process memory and are
sent exclusively to the configured official DashScope HTTPS endpoint.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import re
import socket
import ssl
import sys
import threading
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.forecast_prompt_search import canonical,digest,file_digest,write_json
from scripts.qwen_impact_protocol import SCHEMA,build_messages,features,parse_response,validate_request


def settings(concurrency=150,model='qwen3.8-flash',max_tokens=4096,timeout=120,retries=3):
    if not 1<=concurrency<=150 or max_tokens<128 or timeout<=0 or not 0<=retries<=6:
        raise ValueError('invalid concurrency/generation/retry limit')
    return dict(model=model,base_url='https://dashscope.aliyuncs.com/compatible-mode/v1',
                temperature=0.0,enable_thinking=False,max_tokens=max_tokens,
                response_format={'type':'json_object'},concurrency=concurrency,
                timeout_seconds=timeout,retries=retries,repair_attempts=0,thinking_budget=None,revision_label='2026-09-17-module-experiment')


def candidate_settings(candidate,concurrency=150):
    cfg=settings(concurrency=concurrency,max_tokens=candidate.get('max_tokens',4096))
    for name in ['repair_attempts','enable_thinking','thinking_budget']:
        if name in candidate:cfg[name]=candidate[name]
    return cfg


def credential(path=None):
    for name in ['QWEN_API_KEY','DASHSCOPE_API_KEY']:
        if os.environ.get(name):return os.environ[name]
    if path is not None:
        values=set(re.findall(r'\bsk-[A-Za-z0-9_-]{16,}',Path(path).read_text()))
        if len(values)==1:return next(iter(values))
        raise ValueError('explicit credential file must contain one distinct DashScope key')
    raise ValueError('QWEN_API_KEY or DASHSCOPE_API_KEY is required; no provider fallback')


class ProviderFailure(Exception):
    def __init__(self,status,code='provider_error',retry_after=0):
        self.status=status;self.code=code;self.retry_after=retry_after
        super().__init__(f'provider_http_{status}')


def transport_for(cfg,key):
    url=cfg['base_url'].rstrip('/')+'/chat/completions'
    parsed=urlsplit(url)
    if parsed.scheme!='https' or parsed.hostname not in {'dashscope.aliyuncs.com','dashscope-intl.aliyuncs.com'} or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError('only an official plain DashScope HTTPS endpoint is permitted')
    # The framework Python on this Mac lacks a linked system CA bundle.
    # Use the installed certifi roots; certificate verification stays enabled.
    try:
        import certifi
        context=ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        context=ssl.create_default_context()
    def send(payload):
        request=urllib.request.Request(url,method='POST',data=canonical(payload).encode(),
                        headers={'Content-Type':'application/json','Authorization':'Bearer '+key})
        try:
            with urllib.request.urlopen(request,timeout=cfg['timeout_seconds'],context=context) as response:
                return json.load(response)
        except urllib.error.HTTPError as err:
            try:
                body=json.loads(err.read());code=body.get('error',{}).get('code','provider_error')
                code=code if isinstance(code,str) and re.fullmatch(r'[A-Za-z0-9_.-]{1,80}',code) else 'provider_error'
            except Exception:code='provider_error'
            try:delay=min(60,max(0,float(err.headers.get('Retry-After',0))))
            except (TypeError,ValueError):delay=0
            raise ProviderFailure(err.code,code,delay) from None
    return send


def _safe_error(err):
    if isinstance(err,ProviderFailure):return dict(type='ProviderFailure',http_status=err.status,code=err.code)
    if isinstance(err,ValueError):return dict(type=type(err).__name__,message=str(err)[:220])
    # Never serialize headers, request reprs, URLs or arbitrary exception bodies.
    return dict(type=type(err).__name__)


def run_requests(rows,bundle,candidate,output,cfg,*,transport=None,key=None):
    rows=[validate_request(r) for r in rows]
    if not rows or len({r['record_id'] for r in rows})!=len(rows):
        raise ValueError('nonempty unique request IDs required')
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    for name in ['cache','failures','attempts']: (output/name).mkdir(exist_ok=True)
    if not 0<=cfg.get('repair_attempts',0)<=2 or not 1<=cfg['concurrency']<=150:
        raise ValueError('invalid repair or concurrency limits')
    generation={k:cfg[k] for k in ['model','base_url','temperature','enable_thinking','max_tokens','response_format','revision_label','repair_attempts','thinking_budget']}
    generation['protocol_source_sha256']=file_digest(ROOT/'scripts/qwen_impact_protocol.py')
    generation['dispatcher_source_sha256']=file_digest(Path(__file__))
    prompt_sha=digest({'common_system':bundle['common_system'],'candidate':candidate})
    jobs=[];cached=[]
    for row in rows:
        messages=build_messages(row,candidate,bundle)
        identity=dict(schema=SCHEMA,input_sha256=digest(row),messages_sha256=digest(messages),
                      prompt_sha256=prompt_sha,generation=generation)
        cache_key=digest(identity);path=output/'cache'/f'{cache_key}.json'
        if path.exists():
            receipt=json.loads(path.read_text())
            if receipt.get('identity')!=identity:
                raise ValueError('cache identity differs')
            score=parse_response(receipt['raw_response'],row)
            if receipt.get('score')!=score or receipt.get('features')!=features(score):
                raise ValueError('cache content integrity differs')
            actual=receipt.get('request_messages')
            if not isinstance(actual,list) or actual[:2]!=messages or digest(actual)!=receipt.get('request_messages_sha256'):
                raise ValueError('cache request transcript integrity differs')
            cached.append(dict(record_id=row['record_id'],cache_key=cache_key,status='scored',cached=True))
        else:jobs.append((row,messages,identity,cache_key))
    if transport is None and jobs:
        transport=transport_for(cfg,key if key is not None else credential())
    lock=threading.Lock();stop=threading.Event()
    state=dict(active=0,peak_in_flight=0,requests=0,retries=0,repairs=0,rate_limits=0,cooldown_until=0.0,
               prompt_tokens=0,completion_tokens=0,usage_missing_responses=0)
    run_id=digest(dict(inputs=[digest(r) for r in rows],prompt=prompt_sha,settings=cfg))
    run_manifest=dict(status='running',rows=len(rows),settings=cfg,
            prompt_sha256=prompt_sha,input_sha256=digest(rows),single_context_per_record=True,
            created_at=datetime.now(timezone.utc).isoformat(),dataset_builder_called=False)
    write_json(output/f'RUN_{run_id}.json',run_manifest)
    started=time.monotonic()
    def worker(job):
        row,messages,identity,cache_key=job
        payload={k:cfg[k] for k in ['model','temperature','max_tokens','response_format','enable_thinking']}
        if cfg.get('thinking_budget') is not None:payload['thinking_budget']=cfg['thinking_budget']
        payload.update(messages=messages,stream=False)
        attempt_dir=output/'attempts'/cache_key;attempt_dir.mkdir(exist_ok=True)
        # New attempt ordinals on resume preserve all old failed transport receipts.
        prior=len(list(attempt_dir.glob('*.json')))
        repair_count=0;transport_retries=0
        for index in range(cfg['retries']+cfg.get('repair_attempts',0)+1):
            if stop.is_set():
                return dict(record_id=row['record_id'],cache_key=cache_key,status='not_dispatched_after_provider_failure',cached=False)
            with lock:delay=max(0,state['cooldown_until']-time.monotonic())
            if delay:time.sleep(delay)
            tick=time.monotonic();provider=None;raw=None;can_repair=False
            try:
                with lock:
                    state['active']+=1;state['requests']+=1
                    state['peak_in_flight']=max(state['peak_in_flight'],state['active'])
                try:provider=transport(payload)
                finally:
                    with lock:state['active']-=1
                usage=provider.get('usage') or {}
                with lock:
                    if not usage:state['usage_missing_responses']+=1
                    for src,dst in [('prompt_tokens','prompt_tokens'),('completion_tokens','completion_tokens')]:
                        value=usage.get(src,0)
                        if isinstance(value,int) and value>=0:state[dst]+=value
                model=provider.get('model','')
                if model!=cfg['model'] and not model.startswith(cfg['model']+'-'):
                    raise ValueError('provider returned a different model; no implicit substitution')
                choices=provider.get('choices',[])
                if len(choices)!=1 or choices[0].get('finish_reason')!='stop':
                    raise ValueError('provider response missing or truncated')
                message=choices[0]['message']
                if message.get('tool_calls') or message.get('function_call'):
                    raise ValueError('tool use is forbidden in scoring')
                raw=message.get('content')
                if not isinstance(raw,str):raise ValueError('text JSON response required')
                meta={k:provider.get(k) for k in ['id','model','created','system_fingerprint','usage']}
                can_repair=True
                score=parse_response(raw,row)
                receipt=dict(identity=identity,record_id=row['record_id'],prompt_id=candidate['id'],
                             raw_response=raw,score=score,features=features(score),provider_response=meta,
                             attempt=prior+index+1,seconds=time.monotonic()-tick,repair_count=repair_count,
                             request_messages=payload['messages'],request_messages_sha256=digest(payload['messages']))
                write_json(output/'cache'/f'{cache_key}.json',receipt)
                write_json(attempt_dir/f'{prior+index+1:03d}.json',dict(status='scored',provider_response=meta,seconds=receipt['seconds']))
                return dict(record_id=row['record_id'],cache_key=cache_key,status='scored',cached=False)
            except Exception as err:
                error=_safe_error(err)
                attempt=dict(status='failed',record_id=row['record_id'],identity=identity,
                             error=error,attempt=prior+index+1,seconds=time.monotonic()-tick,
                             raw_response=raw,provider_response=({k:provider.get(k) for k in ['id','model','usage']} if isinstance(provider,dict) else None))
                write_json(attempt_dir/f'{prior+index+1:03d}.json',attempt)
                if can_repair and isinstance(err,ValueError) and repair_count<cfg.get('repair_attempts',0):
                    repair_count+=1
                    with lock:state['repairs']+=1
                    payload['messages']=[*payload['messages'],{'role':'assistant','content':raw},
                        {'role':'user','content':'The strict source-only validator rejected this response: '+str(err)[:500]+'. Correct the complete JSON using ONLY the original same-record sources. Check every evidence interval, exact contiguous quote and all native/calendar points. Do not add fields, new evidence or future facts. This is a format/consistency correction, not feedback on a future outcome.'}]
                    continue
                recoverable=(isinstance(err,ProviderFailure) and err.status in {408,429,500,502,503,504}) or isinstance(err,(urllib.error.URLError,TimeoutError,socket.timeout))
                if isinstance(err,ProviderFailure) and err.status in {401,403,404}:
                    stop.set()
                if recoverable and transport_retries<cfg['retries']:
                    delay=min(30,2**transport_retries+random.random());transport_retries+=1
                    with lock:
                        state['retries']+=1
                        if isinstance(err,ProviderFailure) and err.status==429:
                            state['rate_limits']+=1
                            state['cooldown_until']=max(state['cooldown_until'],time.monotonic()+max(delay,err.retry_after))
                    time.sleep(delay)
                    continue
                write_json(output/'failures'/f'{cache_key}.json',attempt)
                return dict(record_id=row['record_id'],cache_key=cache_key,status='failed',error=error,cached=False)
    records=list(cached)
    with ThreadPoolExecutor(max_workers=cfg['concurrency'],thread_name_prefix='qwen-impact') as executor:
        futures=[executor.submit(worker,job) for job in jobs]
        for future in as_completed(futures):
            records.append(future.result())
            if len(records)%10==0 or len(records)==len(rows):
                progress=dict(completed=len(records),total=len(rows),scored=sum(r['status']=='scored' for r in records),
                              failed=sum(r['status']=='failed' for r in records),seconds=round(time.monotonic()-started,2))
                write_json(output/'PROGRESS.json',progress)
                print(canonical(progress),flush=True)
    order={r['record_id']:i for i,r in enumerate(rows)}
    records.sort(key=lambda r:order[r['record_id']])
    write_json(output/'SCORES.json',records)
    stats={k:v for k,v in state.items() if k not in {'active','cooldown_until'}}
    scored=sum(r['status']=='scored' for r in records)
    result=dict(status='complete' if scored==len(rows) else 'partial_failure',rows=len(rows),scored=scored,
                failed=sum(r['status']=='failed' for r in records),not_dispatched=sum(r['status'].startswith('not_dispatched') for r in records),
                cache_hits=len(cached),new_requests=state['requests'],seconds=time.monotonic()-started,
                prompt_id=candidate['id'],prompt_sha256=prompt_sha,run_id=run_id,settings=cfg,**{k:v for k,v in stats.items() if k!='requests'})
    result['estimated_uncached_beijing_yuan']=(state['prompt_tokens']*.8+state['completion_tokens']*2.7)/1e6 if cfg['model']=='qwen3.8-flash' else None
    result['cost_basis']='List prices; excludes discounts. HTTP errors without usage may have unobserved billing.'
    write_json(output/'RESULT.json',result)
    write_json(output/f'RUN_{run_id}.json',dict(run_manifest,status=result['status'],
               completed_at=datetime.now(timezone.utc).isoformat(),result_sha256=digest(result)))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--prompts',type=Path,required=True)
    parser.add_argument('--candidate',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--credential-file',type=Path)
    parser.add_argument('--concurrency',type=int,default=150)
    parser.add_argument('--max-tokens',type=int)
    parser.add_argument('--model',default='qwen3.8-flash')
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args()
    bundle=json.loads(args.prompts.read_text());candidates={c['id']:c for c in bundle['candidates']}
    if args.candidate not in candidates:raise ValueError('unknown prompt candidate')
    # JSONL boundaries are physical newlines, not Unicode separators embedded
    # in quoted source text (str.splitlines also splits U+0085/U+2028/U+2029).
    with args.input.open(encoding='utf-8') as source:
        rows=[validate_request(json.loads(line)) for line in source if line.strip()]
    cfg=candidate_settings(candidates[args.candidate],args.concurrency)
    cfg['model']=args.model
    if args.max_tokens is not None:cfg['max_tokens']=args.max_tokens
    if args.dry_run:
        args.output.mkdir(parents=True,exist_ok=True)
        result=dict(status='dry_run_no_api',rows=len(rows),settings=cfg,
                    prompt_sha256=digest({'common_system':bundle['common_system'],'candidate':candidates[args.candidate]}),
                    prompt_bundle_sha256=file_digest(args.prompts),input_sha256=file_digest(args.input))
        write_json(args.output/'DRY_RUN.json',result)
    else:result=run_requests(rows,bundle,candidates[args.candidate],args.output,cfg,key=credential(args.credential_file))
    print(canonical(result),flush=True)
    if result.get('status')=='partial_failure':return 1
    return 0


if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception as error:
        print(canonical({'status':'error','error':_safe_error(error)}),file=sys.stderr)
        raise SystemExit(1) from None
