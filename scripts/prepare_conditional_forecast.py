"""Prepare reusable CAF development views for the fixed conditional architecture.

Independent CAF support cases are explicitly offline, not publication-certified
online memory. Internal fitting/search are deterministic entity-level splits.
Previously seen diagnostic inputs remain separate and have no labels here.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
ART=ROOT/'artifacts/chronomem_sota'
PANEL=ART/'feedback_fixed_text_panel_20260914'
CACHE=ART/'text_feedback_v1_20260914/cache/text'
OUT=ART/'conditional_forecast_20260916/data'
FAMILIES=('m4_monthly','m4_weekly','mexico_city_bikes')


def read_npz(path):
    with np.load(path,allow_pickle=False) as z: return {k:z[k].copy() for k in z.files}


def unit(x):
    x=np.asarray(x,np.float32)
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-6)


def ordered_quantiles(q):
    """Repair crossings without changing the native median point forecast."""
    q=np.array(q,copy=True);m=q.shape[1]//2;median=q[:,m:m+1]
    q[:,:m]=np.minimum(np.sort(q[:,:m],axis=1),median)
    q[:,m+1:]=np.maximum(np.sort(q[:,m+1:],axis=1),median)
    return q


def text_key(data):
    safe=np.where(data['text_mask'][...,None],data['text_features'],0.)
    return unit(safe.sum(1)/np.maximum(data['text_mask'].sum(1,keepdims=True),1))


def load_pair(family,split):
    data=read_npz(PANEL/family/f'{split}.npz');cache=read_npz(CACHE/family/f'{split}.npz')
    if not np.array_equal(data['entity_ids'],cache['entity_ids']): raise ValueError('Cache identity mismatch')
    if split=='dev_inputs' and 'y' in data: raise ValueError('Diagnostic target leakage')
    return data,cache


def pack(data,cache,bank,bc,family,top_k=16):
    ids=data['entity_ids'].astype(str);bank_ids=bank['entity_ids'].astype(str)
    if set(ids)&set(bank_ids): raise ValueError('Support/query entity overlap')
    textsim=text_key(data)@text_key(bank).T
    numsim=unit(cache['hidden'].mean(1))@unit(bc['hidden'].mean(1)).T
    sim=.5*(textsim+numsim)
    k=min(top_k,len(bank_ids));neighbors=np.argsort(-sim,axis=1,kind='stable')[:,:k]
    rows=np.arange(len(ids))[:,None]
    bscale=bc['scale'].reshape(-1).clip(1e-5)
    bres=np.clip((bank['y']-bc['base_q'][:,10,:])/bscale[:,None],-10,10)
    match=np.stack((textsim[rows,neighbors],numsim[rows,neighbors],
                     np.zeros_like(neighbors,dtype=np.float32),np.zeros_like(neighbors,dtype=np.float32)),axis=-1)
    records=json.loads((PANEL/family/'metadata.json').read_text())
    # Physical elapsed days, never replace days with numerical steps.
    record_by_id={r['entity_id']:r for split in records['splits'].values() for r in split['records']}
    horizon=cache['base_q'].shape[-1];lead=[]
    for eid in ids:
        meta=record_by_id[eid]['source_metadata']
        ft=np.array(meta['future_timestamp'][:horizon],dtype='datetime64[s]')
        # Source metadata may have complete context timestamps; last context is origin.
        ht=meta.get('past_timestamp',meta.get('history_timestamp',meta.get('context_timestamp',[])))
        if ht: origin=np.datetime64(ht[-1],'s')
        else:raise ValueError('Source history timestamps required for physical impact horizons')
        lead.append((ft-origin).astype('timedelta64[s]').astype(np.float32)/86400.)
    out=dict(ids=ids,hidden=cache['hidden'].astype(np.float32),base_q=ordered_quantiles(cache['base_q']).astype(np.float32),
        scale=cache['scale'].reshape(-1).astype(np.float32).clip(1e-5),
        text=data['text_features'].astype(np.float32),text_mask=data['text_mask'].astype(bool),
        scores=np.zeros((len(ids),7),np.float32),score_mask=np.zeros((len(ids),7),bool),
        lead_days=np.asarray(lead,np.float32),case_residuals=bres[neighbors].astype(np.float32),
        case_match=match.astype(np.float32),case_mask=np.ones(neighbors.shape,bool),
        neighbor_ids=bank_ids[neighbors],levels=cache['quantile_levels'].astype(np.float32),
        mase_scale=data['mase_scale'].astype(np.float32).clip(1e-5))
    if 'y' in data:
        out['y']=data['y'].astype(np.float32);out['target_mask']=np.isfinite(out['y'])
    return out


def subset(data,ids):
    n=len(data['ids'])
    return {k:(v[ids] if k!='levels' and v.ndim and len(v)==n else v) for k,v in data.items()}


def prepare(output=OUT):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    report={}
    for family in FAMILIES:
        dest=output/family
        if (dest/'MANIFEST.json').exists():
            report[family]=json.loads((dest/'MANIFEST.json').read_text());continue
        dest.mkdir(exist_ok=True)
        bank,bc=load_pair(family,'calibration');data,cache=load_pair(family,'train')
        train=pack(data,cache,bank,bc,family)
        order=np.array(sorted(range(len(train['ids'])),key=lambda i:hashlib.sha256(
            f'20260916:{family}:{train["ids"][i]}'.encode()).digest()))
        split=max(1,int(len(order)*.8));fit,search=order[:split],order[split:]
        if set(train['ids'][fit])&set(train['ids'][search]):raise ValueError('fit/search overlap')
        for name,ids in [('fit',fit),('search',search)]: np.savez_compressed(dest/f'{name}.npz',**subset(train,ids))
        dev,dc=load_pair(family,'dev_inputs');diagnostic=pack(dev,dc,bank,bc,family)
        np.savez_compressed(dest/'diagnostic_inputs.npz',**diagnostic)
        manifest=dict(family=family,fit=len(fit),search=len(search),diagnostic=len(dev['x']),
            bank=len(bank['x']),horizon=train['base_q'].shape[-1],text_dim=train['text'].shape[-1],
            memory_semantics='independent_offline_support_no_publication_time_claim',
            score_status='missing_explicit_mask_pending_fresh_LLM_calls',
            search_status='TRAIN_internal_entity_hash_split',diagnostic_status='previously_seen_development',
            source=str(PANEL/family),numeric_source=str(CACHE/family),
            baseline='frozen Chronos-2 native cache; no original weights changed',
            base_quantile_crossing_fraction=float(np.mean(np.diff(train['base_q'],axis=1)<0)),
            lead_days_status='exact source future_timestamp minus last past_timestamp; no inferred origin')
        (dest/'MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n');report[family]=manifest
        print(json.dumps(manifest),flush=True)
    (output/'MANIFEST.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,default=OUT)
    prepare(ap.parse_args().output)
