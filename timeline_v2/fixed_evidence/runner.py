"""Offline bundle-to-run orchestration for bounded learning diagnostics.

This runner implements smoke/fit segments, not G1/G2 acceptance, development
search or formal experiments. A completed segment is not a passed research
gate. Numeric adapters/postprocessing other than the explicitly supported
native/identity snapshot fail closed, rather than silently changing the arm.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import resource
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

from .cache import get_numeric_cache,load_cache
from .data import (TargetStore,build_evidence,load_bundle,_canonical,_digest,
                   _json,_plain,_read,_strings)
from .evaluation import evaluate_predictions
from .experiment import TrainingSession,_implementation_hash,_integer,_require
from .model import FixedEvidenceForecaster,ModelConfig,decode_native_quantiles
from .readout import ordered_quantiles
from .types import Bundle
from .native_time import native_target_positions, select_native_points


def _file_sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def _artifact(path):
    return dict(path=str(Path(path).resolve()),sha256=_file_sha(path))


def _checked(descriptor):
    _require(isinstance(descriptor,dict) and set(descriptor)=={'path','sha256'},'artifact descriptor differs')
    path=Path(descriptor['path'])
    _require(_file_sha(path)==descriptor['sha256'],'artifact file hash differs: '+str(path))
    return path


def _write_json(path,value):
    with Path(path).open('xb') as stream:stream.write(_canonical(value)+b'\n')
    return _artifact(path)


def _write_rows(path,rows):
    with Path(path).open('xb') as stream:
        for row in rows:stream.write(_canonical(row)+b'\n')
    return _artifact(path)


def _check_config(config):
    if config.get('evaluation_split','TUNE')!='TUNE' or config.get('train_split','FIT')!='FIT':
        raise PermissionError('training uses FIT and selection uses TUNE; FINAL_TEST remains sealed')
    required={'schema','phase','seed','device','max_updates','effective_batch_size','lr','weight_decay',
              'train_ids','tune_ids','context_buckets','numeric_snapshot','metrics'}
    _require(required<=set(config)<=required|{'evaluation_split','train_split'},'exact run configuration required')
    _require(config['schema']=='fixed-evidence-run-v1','run schema differs')
    _require(config['phase'] in {'smoke','fit'},'develop/formal needs authenticated G1/G2 and campaign budget; not enabled')
    cap=128 if config['phase']=='smoke' else 500
    _require(_integer(config['max_updates'],1) and config['max_updates']<=cap,'diagnostic update budget exceeded')
    _require(_integer(config['seed']) and _integer(config['effective_batch_size'],1),'invalid seed or effective batch size')
    for key,positive in [('lr',True),('weight_decay',False)]:
        value=config[key]
        _require(type(value) in (int,float) and np.isfinite(value) and (value>0 if positive else value>=0),'invalid '+key)
    _require(config['device'] in {'cpu','mps','cuda','cuda:0'},'explicit supported backend required')
    for key in ('train_ids','tune_ids'):_strings(config[key],key,nonempty=True)
    buckets=config['context_buckets']
    _require(isinstance(buckets,list) and buckets and all(_integer(b,1) for b in buckets)
        and buckets==sorted(set(buckets)),'fixed increasing context buckets required')


def _snapshot(bundle,config):
    numeric=bundle.manifest['numeric'];snapshot=config['numeric_snapshot']
    _require(numeric['adapter_revision']=='native' and numeric['postprocess_revision']=='identity',
             'only native/identity numeric snapshots are implemented; adapted branches must not fall back to native')
    _require(isinstance(snapshot,dict) and set(snapshot)=={'path','revision','files'},'numeric snapshot schema differs')
    _require(snapshot['revision']==numeric['model_revision'],'numeric snapshot revision differs from bundle')
    _require(set(snapshot['files'])=={'config.json','model.safetensors'},'explicit unsharded safetensors snapshot required')
    root=Path(snapshot['path'])
    for name,expected in snapshot['files'].items():
        _require(_file_sha(root/name)==expected,'numeric snapshot hash mismatch: '+name)
    return root


def _mase(record,reference,lag):
    _require(reference['split']=='FIT','MASE reference must be FIT input history')
    _require(record['family']==reference['family'] and record['entity_id']==reference['entity_id']
        and record['variable_ids']==reference['variable_ids'],'MASE reference series/variables differ')
    _require(_integer(lag,1) and lag<len(reference['history_times']),'MASE FIT lag outside history')
    result=[]
    for values,mask in zip(reference['context'],reference['context_mask']):
        differences=[abs(values[i]-values[i-lag]) for i in range(lag,len(values)) if mask[i] and mask[i-lag]]
        _require(bool(differences),'MASE reference has no valid FIT naive differences')
        result.append(sum(differences)/len(differences))
    return result


def _panel(bundle,config):
    for key,split in [('train_ids','FIT'),('tune_ids','TUNE')]:
        for rid in config[key]:
            _require(rid in bundle.records,'unknown panel record: '+rid)
            if bundle.records[rid]['split']!=split:
                raise PermissionError('panel split access denied; FINAL_TEST remains sealed')
    _require(set(config['metrics'])==set(config['tune_ids']),'metric metadata must match complete TUNE panel')
    result={}
    for rid in config['tune_ids']:
        record=bundle.records[rid];meta=config['metrics'][rid]
        _require(set(meta)=={'unit','mase_fit_record_id','mase_lag'} and isinstance(meta['unit'],str)
            and bool(meta['unit'].strip()),'explicit unit and FIT MASE metadata required')
        _require(meta['mase_fit_record_id'] in bundle.records,'unknown MASE FIT reference')
        result[rid]=dict(task=record['family'],unit=meta['unit'],entity_id=record['entity_id'],
            group_id=record['group_id'],origin=record['request']['origin'],
            target_times=list(record['target_times']),variable_ids=list(record['variable_ids']),
            input_sha256=record['input_sha256'],
            mase_scale=_mase(record,bundle.records[meta['mase_fit_record_id']],meta['mase_lag']))
    return result


class _Batches:
    def __init__(self,bundle,base,labels,root,buckets):
        self.bundle=bundle;self.base=base;self.labels=labels;self.root=root;self.buckets=buckets;self.identities={}

    def evidence_cache(self,rid):
        evidence=build_evidence(self.bundle,[rid])
        if rid not in self.identities:
            length=evidence.context.shape[-1]
            choices=[b for b in self.buckets if b>=length]
            _require(bool(choices),'context exceeds declared padding buckets; truncation refused')
            cache=get_numeric_cache(self.root,self.base,evidence,padding_length=choices[0])
            self.identities[rid]=cache.identity
        else:
            identity=self.identities[rid]
            cache=load_cache(self.root/(identity['key']+'.pt'),expected_identity=identity,
                device=next(self.base.backbone.parameters()).device)
        return evidence,cache

    def __call__(self,ids):
        # One complete group, never one variable. This keeps cache keys stable
        # across epochs and permits heterogeneous group sizes in accumulation.
        for rid in ids:
            evidence,cache=self.evidence_cache(rid)
            yield SimpleNamespace(evidence=evidence,cache=cache,targets=self.labels.get([rid]))


def _counts(evidence,targets,cache):
    return dict(numeric_observations=int(evidence.context_mask.sum()),text_tokens=int(evidence.text_mask.sum()),
        score_points=int((evidence.score_status>0).sum()),memory_points=int(evidence.memory_mask.sum()),
        future_patch_tokens=int(np.prod(cache.hidden.shape[:3])),label_points=int(targets.mask.sum()))


def train_run(bundle,model_config,run_config,output,*,resume=None,stop_after=None):
    start=time.perf_counter()
    config=deepcopy(run_config);_check_config(config)
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('run directory must be new: '+str(output))
    # Reopen even an existing Bundle object: a stale in-memory receipt cannot
    # authenticate changed files at the beginning of a new/resumed segment.
    old=bundle if isinstance(bundle,Bundle) else None
    bundle=load_bundle(old.root if old is not None else bundle)
    if old is not None:_require(bundle.manifest_sha256==old.manifest_sha256,'bundle manifest drift')
    metadata=_panel(bundle,config);snapshot=_snapshot(bundle,config)
    if not isinstance(model_config,ModelConfig):
        model_config=ModelConfig(**{'width':64,**model_config})
    _require(model_config.text_dim==bundle.manifest['text']['dimension'],'text dimension differs from accepted bundle')
    _require(type(model_config.score_dim) is int and model_config.score_dim==len(bundle.manifest['score']['fields']),
             'score dimension differs from accepted bundle fields')
    labels=TargetStore(bundle)
    for rid in config['train_ids']+config['tune_ids']:labels.get([rid])
    _require(any(labels.get([rid]).mask.any() for rid in config['train_ids']),'FIT panel has no valid labels')
    if stop_after is not None:_require(_integer(stop_after,1) and stop_after<=config['max_updates'],'invalid absolute stop update')
    parent=None
    if resume is not None:
        parent=_json(_checked(resume).read_bytes())
        _require(parent['schema']=='fixed-evidence-run-result-v1' and parent['status']=='interrupted',
                 'resume requires an authenticated interrupted run')
        _require(parent['configuration']==config and parent['model_config']==asdict(model_config),'resume configuration drift')
        _require(stop_after is None or stop_after>parent['progress']['updates'],'resume stop must advance')
        for role in parent['roles'].values():
            for key in ('adapter','checkpoint','protocol','predictions','evaluation'):
                if key in role:_checked(role[key])
        _checked(parent['targets']);_checked(parent['trace'])
    from chronos.chronos2.model import Chronos2Model
    from timeline_v2.chronos2_patch_text_fusion import Chronos2PatchTextFusion
    base=Chronos2PatchTextFusion(Chronos2Model.from_pretrained(snapshot,local_files_only=True,
        use_safetensors=True).float().eval(),text_dim=model_config.text_dim,width=model_config.width,heads=model_config.heads)
    base.to(config['device']);base.fixed_evidence_identity=dict(bundle.manifest['numeric'])
    torch.manual_seed(config['seed'])
    model=FixedEvidenceForecaster(base,model_config).to(config['device'])
    levels=list(model.readout.levels)
    identity=dict(code_sha256=_implementation_hash(),data_sha256=bundle.manifest_sha256,
                  protocol_sha256=_digest(dict(run=config,model=asdict(model_config))))
    session=TrainingSession(model,record_ids=config['train_ids'],identity=identity,levels=levels,
        **{k:config[k] for k in ('phase','seed','max_updates','effective_batch_size','lr','weight_decay')})
    if parent is not None:
        checkpoint=parent['roles']['last']['checkpoint']
        session.load_checkpoint(_checked(checkpoint),expected_sha256=checkpoint['sha256'])
    output.mkdir(parents=True,exist_ok=False)
    provider=_Batches(bundle,base,labels,output/'numeric-cache',config['context_buckets'])
    tokens={'train':{},'evaluation':{}}
    roles={} if parent is None else deepcopy(parent['roles'])
    resources=dict(wall_seconds=0.,training_seconds=0.,evaluation_seconds=0.,mps_sampled_driver_bytes=0)
    if config['device'].startswith('cuda'):torch.cuda.reset_peak_memory_stats(torch.device(config['device']))

    def revalidate():
        current=load_bundle(bundle.root)
        _require(current.manifest_sha256==bundle.manifest_sha256,'bundle manifest drift')
        labels.verify();_snapshot(bundle,config)
        for rid in config['train_ids']+config['tune_ids']:
            for source in bundle.records[rid]['request']['texts']:
                encoding=bundle.sources[source['source_id']]['encoding']
                _read(bundle.root,encoding['path'],encoding['sha256'])

    def count(bucket,batch):
        for key,value in _counts(batch.evidence,batch.targets,batch.cache).items():
            tokens[bucket][key]=tokens[bucket].get(key,0)+value
        if config['device']=='mps':
            resources['mps_sampled_driver_bytes']=max(resources['mps_sampled_driver_bytes'],torch.mps.driver_allocated_memory())

    def predictions(path,checkpoint_sha,*,native=False):
        rows=[];training=model.training;model.eval()
        try:
            with torch.no_grad():
                for batch in provider(config['tune_ids']):
                    rid=batch.evidence.record_ids[0];count('evaluation',batch)
                    metadata[rid]['history_scale']=batch.cache.scale[0,:,0].cpu().tolist()
                    if native:
                        q=select_native_points(decode_native_quantiles(model.backbone,batch.cache.hidden,batch.cache),
                                               native_target_positions(batch.evidence))
                        q=ordered_quantiles(q,levels)
                    else:q=model(batch.evidence,batch.cache).quantiles
                    rows.append(dict(record_id=rid,input_sha256=metadata[rid]['input_sha256'],
                        checkpoint_sha256=checkpoint_sha,target_times=metadata[rid]['target_times'],
                        variable_ids=metadata[rid]['variable_ids'],quantiles=q[0].cpu().tolist()))
        finally:model.train(training)
        return _write_rows(path,rows)

    def evaluate(folder,adapter,*,native=False):
        pred=predictions(folder/'PREDICTIONS.jsonl',adapter['sha256'],native=native)
        protocol=dict(schema='fixed-evidence-evaluation-v1',split='TUNE',levels=levels,records=metadata,
                      predictions_sha256=pred['sha256'],targets_sha256=target_artifact['sha256'],checkpoint_sha256=adapter['sha256'])
        p=_write_json(folder/'PROTOCOL.json',protocol)
        metrics=evaluate_predictions(Path(pred['path']),Path(target_artifact['path']),protocol)
        return metrics,dict(predictions=pred,protocol=p,evaluation=_write_json(folder/'METRICS.json',metrics))

    def checkpoint(*,evaluate_now):
        revalidate();step=session.progress['updates'];folder=output/f'step-{step:06d}';folder.mkdir()
        model.save_adapter(folder/'adapter.pt');adapter=_artifact(folder/'adapter.pt')
        role=dict(updates=step,adapter=adapter)
        improved=False
        if evaluate_now:
            eval_start=time.perf_counter();metrics,artifacts=evaluate(folder,adapter)
            role.update(artifacts);improved=session.observe(metrics,reference)
            resources['evaluation_seconds']+=time.perf_counter()-eval_start
        saved=session.save_checkpoint(folder/'training.pt')
        role['checkpoint']={k:saved[k] for k in ('path','sha256')}
        if step==0:roles['step0']=deepcopy(role)
        if improved:roles['best']=deepcopy(role)
        roles['last']=role

    try:
        _write_json(output/'RUN.json',dict(configuration=config,model_config=asdict(model_config),identity=identity,resume=resume))
        # Keep original float64/JSON label precision for independent metrics.
        target_artifact=_write_rows(output/'TUNE_TARGETS.jsonl',
            (row for rid in config['tune_ids'] for row in labels.rows([rid])))
        native_folder=output/'native';native_folder.mkdir()
        native_binding=_write_json(native_folder/'NUMERIC.json',dict(numeric=_plain(bundle.manifest['numeric']),snapshot=config['numeric_snapshot']))
        eval_start=time.perf_counter();native_metrics,native_artifacts=evaluate(native_folder,native_binding,native=True)
        resources['evaluation_seconds']+=time.perf_counter()-eval_start
        reference={family:dict(unit=row['unit'],mae=row['group_macro']['mae']) for family,row in native_metrics['by_task'].items()}
        if parent is None:checkpoint(evaluate_now=True)
        else:
            _require(_digest(reference)==session.progress['reference_sha256'],'native reference drift on resume')
            _require(native_metrics['panel_sha256']==session.progress['evaluation_identity']['panel_sha256'],'evaluation panel drift on resume')
        last_saved=session.progress['updates'];limit=config['max_updates'] if stop_after is None else stop_after
        no_update_batches=0
        with (output/'UPDATES.jsonl').open('xb') as trace:
            while session.progress['updates']<limit and not session.progress['stopped']:
                def batches(ids):
                    for batch in provider(ids):count('train',batch);yield batch
                step_start=time.perf_counter();report=session.step(batches)
                resources['training_seconds']+=time.perf_counter()-step_start
                trace.write(_canonical(report)+b'\n');trace.flush()
                no_update_batches=0 if report['updated'] else no_update_batches+1
                _require(no_update_batches<=len(config['train_ids']),'no successful update in a full FIT epoch')
                step=session.progress['updates']
                if report['updated'] and (step%128==0 or step==config['max_updates']):
                    checkpoint(evaluate_now=True);last_saved=step
            if session.progress['updates']!=last_saved:checkpoint(evaluate_now=False)
        revalidate()
        resources.update(wall_seconds=time.perf_counter()-start,
            process_lifetime_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024),
            cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(torch.device(config['device'])) if config['device'].startswith('cuda') else None,
            scope='segment wall time includes preflight; training/evaluation seconds include batch preparation; process-lifetime RSS; MPS sampled driver memory is not a true peak')
        result=dict(schema='fixed-evidence-run-result-v1',status='completed' if session.progress['updates']==config['max_updates'] or session.progress['stopped'] else 'interrupted',
            configuration=config,model_config=asdict(model_config),identity=identity,parent=resume,progress=deepcopy(session.progress),roles=roles,
            targets=target_artifact,trace=_artifact(output/'UPDATES.jsonl'),native=dict(binding=native_binding,**native_artifacts),
            parameters=model.parameter_report(),resources=resources,tokens=tokens,
            formal_experiments_allowed=False,scope='bounded diagnostic segment; not a G1/G2 gate or real-data semantic certification')
        _write_json(output/'RESULT.json',result)
        return result
    except Exception as error:
        _write_json(output/'FAILED.json',dict(error_type=type(error).__name__,message=str(error),
            progress=session.progress,formal_experiments_allowed=False))
        raise
