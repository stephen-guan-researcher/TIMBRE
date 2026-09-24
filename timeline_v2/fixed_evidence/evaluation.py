"""Independent NumPy metrics from saved predictions, never a training loss.

The caller must authenticate the development protocol against its frozen bundle.
File/row binding here is necessary, not semantic certification of that bundle.
FINAL_TEST is deliberately unavailable until the separate all-arms freeze gate.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from numbers import Real
from pathlib import Path
import re

import numpy as np


METRICS=('mae','rmse','pinball','wis','mase','scaled_mae','scaled_pinball',
         'coverage_80','width_80','coverage_90','width_90')


def _require(condition,message):
    if not condition:raise ValueError(message)


def _keys(value,expected,label):
    _require(isinstance(value,dict) and set(value)==set(expected.split()),label+' fields differ')


def _numbers(value,label):
    array=np.asarray(value,dtype=object)
    _require(all(x is None or (isinstance(x,Real) and not isinstance(x,(bool,np.bool_)))
                 for x in array.flat),label+' must contain numeric values or masked nulls')
    return np.asarray(value,dtype=np.float64)


def _levels(value):
    levels=_numbers(value,'quantile levels')
    _require(levels.ndim==1 and len(levels)>0 and np.isfinite(levels).all()
        and (levels>0).all() and (levels<1).all() and (np.diff(levels)>0).all()
        and np.count_nonzero(levels==.5)==1,'unique ordered quantiles including median required')
    return levels


def group_metrics(quantiles,values,mask,*,levels,history_scale,mase_scale):
    """One complete [V,Q,T] group, in the explicitly declared target unit.

    Zero MASE denominators are reported separately, never replaced by epsilon.
    WIS uses all central quantile pairs; an asymmetric grid has no WIS here.
    Coverage is reported only when the two exact endpoint quantiles exist.
    """
    tau=_levels(levels);q=_numbers(quantiles,'quantiles');y=_numbers(values,'targets')
    valid=np.asarray(mask)
    _require(q.ndim==3 and min(q.shape)>0 and q.shape[1]==len(tau),'quantile shape must be [V,Q,T]')
    shape=(q.shape[0],q.shape[2])
    _require(y.shape==shape and valid.shape==shape and valid.dtype==np.bool_,'target shape or boolean mask differs')
    scale=_numbers(history_scale,'history scales');mase=_numbers(mase_scale,'MASE scales')
    _require(scale.shape==(shape[0],) and np.isfinite(scale).all() and (scale>0).all(),'positive finite history scales required')
    _require(mase.shape==(shape[0],) and np.isfinite(mase).all() and (mase>=0).all(),'nonnegative finite MASE scales required')
    clean_q=np.where(valid[:,None,:],q,0.);clean_y=np.where(valid,y,0.)
    _require(np.isfinite(clean_q).all() and np.isfinite(clean_y).all(),'visible predictions/targets must be finite')
    _require((np.diff(clean_q,axis=1)>=0).all(),'quantile crossing in saved predictions')
    count=int(valid.sum());mase_valid=valid&(mase[:,None]>0)
    result=dict(valid_points=count,mase_valid_points=int(mase_valid.sum()),
        mase_undefined_points=int((valid&~mase_valid).sum()),
        mase_undefined_variables=int(((mase==0)&valid.any(axis=1)).sum()),
        **{name:None for name in METRICS})
    if not count:return result
    median=clean_q[:,int(np.flatnonzero(tau==.5)[0]),:]
    absolute=np.abs(clean_y-median)
    errors=clean_y[:,None,:]-clean_q
    pinball=np.maximum(tau[None,:,None]*errors,(tau[None,:,None]-1.)*errors)
    qm=np.broadcast_to(valid[:,None,:],q.shape)
    result.update(mae=float(absolute[valid].mean()),rmse=float(np.sqrt(np.square(absolute[valid]).mean())),
        pinball=float(pinball[qm].mean()),scaled_mae=float((absolute/scale[:,None])[valid].mean()),
        scaled_pinball=float((pinball/scale[:,None,None])[qm].mean()))
    if mase_valid.any():
        scaled=np.zeros_like(absolute)
        np.divide(absolute,mase[:,None],out=scaled,where=mase_valid)
        result['mase']=float(scaled[mase_valid].mean())
    pairs=[]
    for lower in np.flatnonzero(tau<.5):
        upper=np.flatnonzero(np.isclose(tau,1.-tau[lower],rtol=0.,atol=1e-12))
        if len(upper)==1:pairs.append((lower,int(upper[0])))
    if len(pairs)*2+1==len(tau):
        numerator=.5*absolute
        for lower,upper in pairs:
            lo,hi=clean_q[:,lower,:],clean_q[:,upper,:]
            numerator+=tau[lower]*(hi-lo)+np.maximum(lo-clean_y,0.)+np.maximum(clean_y-hi,0.)
        result['wis']=float((numerator/(len(pairs)+.5))[valid].mean())
    for nominal in (80,90):
        tail=(1.-nominal/100.)/2.
        lower=np.flatnonzero(np.isclose(tau,tail,rtol=0.,atol=1e-12))
        upper=np.flatnonzero(np.isclose(tau,1.-tail,rtol=0.,atol=1e-12))
        if len(lower)==len(upper)==1:
            lo,hi=clean_q[:,lower[0],:],clean_q[:,upper[0],:]
            result[f'coverage_{nominal}']=float(((clean_y>=lo)&(clean_y<=hi))[valid].mean())
            result[f'width_{nominal}']=float((hi-lo)[valid].mean())
    _require(all(value is None or math.isfinite(value) for value in result.values()),'metric overflow')
    return result


def _unique(pairs):
    result={}
    for key,value in pairs:
        _require(key not in result,'duplicate JSON key: '+key);result[key]=value
    return result


def _nonfinite(value):
    raise ValueError('nonstandard nonfinite JSON token: '+value)


def _sha(value):
    _require(isinstance(value,str) and re.fullmatch('[0-9a-f]{64}',value) is not None,'invalid SHA256')
    return value


def _digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),
        ensure_ascii=False,allow_nan=False).encode()).hexdigest()


def _read_rows(path,expected_sha):
    raw=Path(path).read_bytes()
    _require(hashlib.sha256(raw).hexdigest()==_sha(expected_sha),'artifact hash drift')
    rows={}
    for line in raw.decode('utf-8').splitlines():
        if not line.strip():continue
        row=json.loads(line,object_pairs_hook=_unique,parse_constant=_nonfinite)
        _require(isinstance(row,dict),'JSONL row must be an object')
        rid=row.get('record_id')
        _require(isinstance(rid,str) and rid and rid not in rows,'missing/duplicate record_id')
        rows[rid]=row
    return rows


def _time(value):
    _require(isinstance(value,str),'timestamp must be an ISO string')
    dt=datetime.fromisoformat(value.replace('Z','+00:00'))
    _require(dt.tzinfo is not None,'timestamp timezone required')
    return dt.astimezone(timezone.utc)


def _mean(rows):
    return {name:(float(np.mean([row[name] for row in rows if row[name] is not None]))
                  if any(row[name] is not None for row in rows) else None) for name in METRICS}


def evaluate_predictions(predictions:Path,targets:Path,protocol:dict)->dict:
    # Check before opening either file; no flag lets a dev caller unseal TEST.
    if protocol.get('split') not in {'FIT','TUNE'}:
        raise PermissionError('development evaluator refuses sealed FINAL_TEST targets')
    _keys(protocol,'schema split levels records predictions_sha256 targets_sha256 checkpoint_sha256','evaluation protocol')
    _require(protocol['schema']=='fixed-evidence-evaluation-v1','evaluation protocol schema differs')
    levels=_levels(protocol['levels']);records=protocol['records']
    _require(isinstance(records,dict) and records,'nonempty expected record panel required')
    checkpoint=_sha(protocol['checkpoint_sha256']);units={};owners={}
    for rid,meta in records.items():
        _require(isinstance(rid,str) and rid,'record ID required')
        _keys(meta,'task unit entity_id group_id origin target_times variable_ids input_sha256 history_scale mase_scale','record metadata')
        for key in ('task','unit','entity_id','group_id'):
            _require(isinstance(meta[key],str) and bool(meta[key].strip()),key+' required')
        _sha(meta['input_sha256'])
        variables=meta['variable_ids'];times=meta['target_times']
        _require(isinstance(variables,list) and variables and all(isinstance(v,str) and v for v in variables)
            and len(set(variables))==len(variables),'unique variable IDs required')
        _require(isinstance(times,list) and times,'target times required')
        stamps=[_time(t) for t in times];origin=_time(meta['origin'])
        _require(stamps[0]>=origin and all(a<b for a,b in zip(stamps,stamps[1:])),
                 'target timestamps must increase and not precede origin')
        task=meta['task'];owner=(task,meta['group_id'])
        _require(task not in units or units[task]==meta['unit'],'cannot pool different target units in one task')
        _require(owner not in owners or owners[owner]==meta['entity_id'],'aggregation group mixes entities')
        units[task]=meta['unit'];owners[owner]=meta['entity_id']
    saved=_read_rows(predictions,protocol['predictions_sha256'])
    labels=_read_rows(targets,protocol['targets_sha256'])
    _require(set(saved)==set(labels)==set(records),'prediction/target panel is incomplete or contains extra records')
    per_record={};groups=defaultdict(list);task_rows=defaultdict(list);skipped=[]
    for rid in sorted(records):
        meta=records[rid];prediction=saved[rid];target=labels[rid]
        _keys(prediction,'record_id input_sha256 checkpoint_sha256 target_times variable_ids quantiles','prediction')
        _keys(target,'record_id target_times values mask','target')
        _require(prediction['input_sha256']==meta['input_sha256'],'prediction input hash differs')
        _require(prediction['checkpoint_sha256']==checkpoint,'prediction checkpoint differs')
        _require(prediction['target_times']==target['target_times']==meta['target_times'],'prediction/target time axis differs')
        _require(prediction['variable_ids']==meta['variable_ids'],'prediction variable order differs')
        stats=group_metrics(prediction['quantiles'],target['values'],target['mask'],levels=levels,
            history_scale=meta['history_scale'],mase_scale=meta['mase_scale'])
        _require(np.shape(target['values'])==(len(meta['variable_ids']),len(meta['target_times'])),
                 'target tensor shape differs from declared axes')
        per_record[rid]=dict(task=meta['task'],group_id=meta['group_id'],**stats)
        if not stats['valid_points']:skipped.append(rid);continue
        groups[meta['task'],meta['group_id']].append(stats);task_rows[meta['task']].append(stats)
    by_task={}
    for task,unit in units.items():
        group_means=[_mean(rows) for (task_id,_),rows in groups.items() if task_id==task]
        by_task[task]=dict(unit=unit,records=len(task_rows[task]),groups=len(group_means),
            record_macro=_mean(task_rows[task]),group_macro=_mean(group_means),
            mase_undefined_variables=sum(row['mase_undefined_variables'] for row in task_rows[task]),
            mase_undefined_points=sum(row['mase_undefined_points'] for row in task_rows[task]))
    panel=dict(split=protocol['split'],levels=protocol['levels'],records=records,targets_sha256=protocol['targets_sha256'])
    return dict(schema='fixed-evidence-metrics-v1',split=protocol['split'],record_count=len(records),
        skipped_record_ids=skipped,per_record=per_record,by_task=by_task,
        panel_sha256=_digest(panel),protocol_sha256=_digest(protocol),
        predictions_sha256=protocol['predictions_sha256'],targets_sha256=protocol['targets_sha256'],
        checkpoint_sha256=checkpoint,evaluator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scope='independent development metrics; bundle semantic acceptance and run authentication are separate')


def make_bootstrap_plan(records,*,kind,repetitions=10000,seed=20260921,
                        block_hours=None,step_hours=None,period_hours=None):
    """Freeze dependent-sample indices for ONE task/unit, without reading labels.

    Event draws contain complete events, including unequal numbers of windows.
    Moving-block draws are stratified by entity, require regular origins, and
    truncate only the last drawn block to the original number of windows.
    Irregular/gappy series need an explicit future protocol, not an iid fallback.
    This plan fixes indices only: it neither computes CIs nor authenticates G5.
    """
    _require(kind in {'event','moving_block'},'unknown bootstrap kind')
    _require(type(repetitions) is int and repetitions>0,'positive bootstrap repetitions required')
    _require(type(seed) is int and seed>=0,'nonnegative integer bootstrap seed required')
    _require(isinstance(records,dict) and records,'nonempty bootstrap panel required')
    ids=sorted(records);owners={};units=set();series=defaultdict(list);events=defaultdict(list)
    max_horizon=0.
    for index,rid in enumerate(ids):
        _require(isinstance(rid,str) and rid,'record ID required')
        meta=records[rid]
        for field in ('task','unit','entity_id','group_id'):
            _require(isinstance(meta.get(field),str) and bool(meta[field].strip()),field+' required')
        units.add((meta['task'],meta['unit']))
        group=meta['group_id'];entity=meta['entity_id']
        _require(group not in owners or owners[group]==entity,'event group mixes entities')
        owners[group]=entity;events[group].append(index)
        origin=_time(meta['origin']);times=[_time(t) for t in meta['target_times']]
        _require(times and times[0]>=origin and all(a<b for a,b in zip(times,times[1:])),
                 'invalid bootstrap target clock')
        max_horizon=max(max_horizon,(times[-1]-origin).total_seconds()/3600.)
        series[entity].append((origin,index))
    _require(len(units)==1,'bootstrap must not pool tasks or target units')
    strata=[]
    if kind=='event':
        _require(block_hours is None and step_hours is None and period_hours is None,
                 'event bootstrap does not accept time-block parameters')
        _require(len(events)>=2,'at least two events required for bootstrap')
        strata.append(dict(id='events',sample_size=len(events),blocks=[events[k] for k in sorted(events)]))
    else:
        for name,value in [('block',block_hours),('step',step_hours),('period',period_hours)]:
            _require(isinstance(value,Real) and not isinstance(value,bool) and math.isfinite(value) and value>0,
                     'positive finite '+name+' hours required')
        length=block_hours/step_hours;cycles=block_hours/period_hours
        _require(math.isclose(length,round(length),rel_tol=0,abs_tol=1e-9) and round(length)>=2,
                 'block must contain at least two whole origin steps, not iid windows')
        _require(math.isclose(cycles,round(cycles),rel_tol=0,abs_tol=1e-9) and round(cycles)>=1,
                 'block must span whole predeclared periods')
        _require(block_hours+1e-9>=max_horizon,'block is shorter than maximum forecast horizon')
        length=round(length)
        for entity,points in sorted(series.items()):
            points.sort();ordered=[index for _,index in points]
            _require(len(points)>length,'insufficient origins for nondegenerate moving blocks')
            _require(all(math.isclose((b[0]-a[0]).total_seconds()/3600.,step_hours,rel_tol=0,abs_tol=1e-9)
                         for a,b in zip(points,points[1:])),
                     'series has duplicate, irregular or gappy forecast origins')
            strata.append(dict(id=entity,sample_size=len(points),
                blocks=[ordered[start:start+length] for start in range(len(points)-length+1)]))
    plan=dict(schema='fixed-evidence-bootstrap-v1',kind=kind,record_ids=ids,
        records_sha256=_digest(records),repetitions=repetitions,seed=seed,rng='PCG64',
        block_hours=block_hours,step_hours=step_hours,period_hours=period_hours,strata=strata)
    return dict(plan,plan_sha256=_digest(plan))


def bootstrap_samples(plan):
    """Stream fixed cluster draws; never allocate R x N expanded window indices.

    Returned indices address plan['record_ids']. For events, average windows
    WITHIN each returned cluster before averaging the sampled event means. Do
    not flatten unequal events. For time series, preserve the declared temporal
    aggregation and entity weights; all arms/seeds must reuse these same draws.
    A plan hash detects drift, not authorship; the runner binds it before fitting.
    """
    snapshot=json.loads(json.dumps(plan,allow_nan=False))
    claimed=snapshot.pop('plan_sha256')
    _require(_digest(snapshot)==_sha(claimed),'bootstrap plan hash drift')
    _require(snapshot['schema']=='fixed-evidence-bootstrap-v1' and snapshot['rng']=='PCG64',
             'bootstrap schema or RNG differs')
    rng=np.random.Generator(np.random.PCG64(snapshot['seed']))
    for _ in range(snapshot['repetitions']):
        sample={}
        for stratum in snapshot['strata']:
            blocks=stratum['blocks'];n=stratum['sample_size'];clusters=[]
            if snapshot['kind']=='event':
                clusters=[list(blocks[int(i)]) for i in rng.integers(len(blocks),size=n)]
            else:
                remaining=n
                for index in rng.integers(len(blocks),size=math.ceil(n/len(blocks[0]))):
                    cluster=list(blocks[int(index)][:remaining]);clusters.append(cluster)
                    remaining-=len(cluster)
            sample[stratum['id']]=clusters
        yield sample


def decide_strength(metrics:dict,protocol:dict)->dict:
    """G3 arithmetic/diagnostic candidate, NOT permission to launch experiments.

    Recompute group and temporal means from independent per-record receipts.
    The later experiment runner must authenticate the actual prediction files,
    accepted bundles, training/checkpoint logs and precommitted protocol. Caller
    supplied hashes/diagnostic flags alone cannot perform that authentication.
    """
    from scripts.fixed_evidence_strength_gate import assess_strength

    _keys(protocol,'schema split records levels targets_sha256 panel_sha256 evaluator_sha256 '
                   'early_record_ids late_record_ids','strength protocol')
    _require(protocol['schema']=='fixed-evidence-strength-v1' and protocol['split']=='TUNE',
             'strength decision requires development TUNE protocol')
    records=protocol['records'];_require(isinstance(records,dict) and records,'expected panel required')
    panel=dict(split='TUNE',levels=protocol['levels'],records=records,targets_sha256=protocol['targets_sha256'])
    _require(_digest(panel)==_sha(protocol['panel_sha256']),'strength protocol panel hash differs')
    _sha(protocol['evaluator_sha256']);_sha(protocol['targets_sha256'])
    _levels(protocol['levels'])
    early=protocol['early_record_ids'];late=protocol['late_record_ids']
    _require(isinstance(early,list) and isinstance(late,list)
        and len(early)==len(set(early)) and len(late)==len(set(late))
        and not set(early)&set(late) and set(early)|set(late)==set(records),
        'early/late partition must be disjoint, complete and fixed')
    _require({m['task'] for m in records.values()}=={'BTC','AULF'},'both primary families required')
    for family in ('BTC','AULF'):
        e=[_time(records[r]['origin']) for r in early if records[r]['task']==family]
        l=[_time(records[r]['origin']) for r in late if records[r]['task']==family]
        _require(e and l and max(e)<min(l),'early/late origin blocks must be chronological in each family')
    _keys(metrics,'runs','strength metrics');runs=metrics['runs']
    _require(isinstance(runs,list),'run receipts required')
    expected={(seed,arm) for seed in (17,29,43) for arm in ('FULL','ORDINARY_ESM','NUMERIC_STRONG')}
    identities=set();rows=[];failures=[];target_counts=None
    for run in runs:
        _keys(run,'seed arm receipt diagnostics','strength run')
        _require(type(run['seed']) is int,'integer training seed required')
        key=(run['seed'],run['arm'])
        _require(key in expected and key not in identities,'unexpected/duplicate run identity')
        identities.add(key);receipt=run['receipt']
        _require(receipt['schema']=='fixed-evidence-metrics-v1' and receipt['split']=='TUNE',
                 'independent development receipt required')
        for field in ('panel_sha256','evaluator_sha256','targets_sha256'):
            _require(receipt[field]==protocol[field],field+' differs across matched runs')
        for field in ('predictions_sha256','checkpoint_sha256','protocol_sha256'):_sha(receipt[field])
        ep=dict(schema='fixed-evidence-evaluation-v1',split='TUNE',records=records,levels=protocol['levels'],
            **{field:receipt[field] for field in ('targets_sha256','predictions_sha256','checkpoint_sha256')})
        _require(receipt['protocol_sha256']==_digest(ep),'evaluation protocol differs')
        per_record=receipt['per_record']
        _require(set(per_record)==set(records) and receipt['record_count']==len(records),
                 'strength record panel differs')
        counts={};skipped=[]
        for rid,row in per_record.items():
            meta=records[rid]
            _require(row['task']==meta['task'] and row['group_id']==meta['group_id'],
                     'per-record task or aggregation group differs')
            count=row['valid_points']
            _require(type(count) is int and count>=0,'invalid valid-point count')
            counts[rid]=count
            if not count:skipped.append(rid)
            for metric in ('mae','pinball'):
                value=row[metric]
                _require((not count and value is None) or (count and isinstance(value,Real)
                    and not isinstance(value,bool) and math.isfinite(value) and value>=0),
                    'invalid per-record '+metric)
        _require(sorted(skipped)==sorted(receipt['skipped_record_ids']),'skipped records differ')
        _require(target_counts is None or counts==target_counts,'target coverage differs between runs')
        target_counts=counts
        diagnostics=run['diagnostics']
        _keys(diagnostics,'nonfinite_count persistent_saturation fabricated_missingness','run diagnostics')
        _require(type(diagnostics['nonfinite_count']) is int and diagnostics['nonfinite_count']>=0,
                 'invalid nonfinite count')
        for flag in ('persistent_saturation','fabricated_missingness'):
            _require(type(diagnostics[flag]) is bool,'diagnostic flags must be boolean')
        if any(diagnostics.values()):failures.append(f'diagnostics:{run["seed"]}:{run["arm"]}')

        def aggregate(family,selected,metric):
            grouped=defaultdict(list)
            for rid in selected:
                row=per_record[rid]
                if row['task']==family and row['valid_points']:grouped[row['group_id']].append(row[metric])
            _require(bool(grouped),'no labelled groups in required family/time block')
            return float(np.mean([np.mean(values) for values in grouped.values()]))

        for family in ('BTC','AULF'):
            rows.append(dict(family=family,seed=run['seed'],arm=run['arm'],
                mae=aggregate(family,records,'mae'),pinball=aggregate(family,records,'pinball'),
                early_mae=aggregate(family,early,'mae'),late_mae=aggregate(family,late,'mae')))
    _require(identities==expected,'complete three-seed three-arm matched matrix required')
    decision=assess_strength(dict(split='TUNE',rows=rows))
    decision['failures']+=failures;decision['passed']=not decision['failures']
    decision.update(formal_experiments_allowed=False,protocol_sha256=_digest(protocol),
        action='eligible_for_receipt_authentication' if decision['passed'] else 'stop_formal_experiments',
        limitation='Arithmetic and supplied diagnostics only; authenticate accepted data, saved predictions, '
                   'checkpoints and training logs before G3/G4 permission. This is not a significance test.')
    return decision
