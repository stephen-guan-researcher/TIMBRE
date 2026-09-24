"""Explicitly uncertified, one-epoch development run over frozen components.

This is NOT the accepted-bundle interface and never grants a research gate.
It keeps recorded proxy-clock limitations, missing evidence, separate targets,
and original upstream artifacts. The model and loss are the existing ORDINARY_ESM path.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import replace
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch

from timeline_v2.fixed_evidence.data import (_canonical, _digest, _freeze, _plain, _record, _source, _memory, _seconds,
                   _target_tensors, build_evidence)
from timeline_v2.fixed_evidence.cache import (encode_numeric, _weights_hash, _tensor_hash, cache_key,
                    CACHE_SCHEMA, TENSOR_LAYOUT, native_cache)
from timeline_v2.fixed_evidence.types import NumericCache
from timeline_v2.fixed_evidence.experiment import TrainingSession, _implementation_hash as _core_implementation_hash
from timeline_v2.fixed_evidence.model import FixedEvidenceForecaster, ModelConfig, decode_native_quantiles
from timeline_v2.fixed_evidence.native_time import native_target_positions, select_native_points, position_rows
from timeline_v2.fixed_evidence.readout import ordered_quantiles
from timeline_v2.fixed_evidence.evaluation import evaluate_predictions
from timeline_v2.fixed_evidence.runner import _file_sha, _write_json, _write_rows


def token_indices(documents, budget):
    """Round-robin source quotas; evenly spaced original tokens per source."""
    documents = [list(d) for d in documents if d]
    if type(budget) is not int or budget < max(1, len(documents)):
        raise ValueError('token budget must retain every available source')
    quota = [0]*len(documents)
    for _ in range(min(budget, sum(map(len, documents)))):
        eligible = [i for i,d in enumerate(documents) if quota[i] < len(d)]
        i = min(eligible, key=lambda i: (quota[i], i))
        quota[i] += 1
    selected = []
    for indices,n in zip(documents, quota):
        positions = np.linspace(0, len(indices)-1, n).round().astype(int)
        selected.extend(indices[i] for i in positions)
    return sorted(selected)


def temporal_training_panel(records):
    """Purge only FIT windows touching/crossing the first TUNE origin per series."""
    cutoffs={}
    for r in records:
        if r['split']=='TUNE':
            key=(r['family'],r['entity_id']);stamp=_seconds(r['request']['origin'])
            cutoffs[key]=min(cutoffs.get(key,stamp),stamp)
    selected=[];excluded={}
    for r in records:
        if r['split']!='FIT':continue
        cutoff=cutoffs.get((r['family'],r['entity_id']))
        if cutoff is not None and _seconds(r['target_times'][-1])>=cutoff:
            excluded[r['record_id']]=dict(reason='target_grid_end_not_strictly_before_tune_origin',
                target_end=r['target_times'][-1],tune_origin_epoch_seconds=cutoff)
        else:selected.append(r['record_id'])
    return sorted(selected),excluded


def score_view(record, attempts, legacy, *, reference_sha256, reference):
    """Same-reference vote mean, else exact legacy native score; never percent.

    Channel two is supported-vote fraction, NOT model confidence/probability.
    Disagreement cancellation is inferred zero, not an explicit neutral vote.
    """
    rid = record['record_id']; hours = record['request']['forecast_offsets_hours']
    models = set(); current = []
    for a in attempts:
        if a['record_id'] != rid or a['input_sha256'] != record['input_sha256']:
            continue
        if a['family'] != record['family'] or a['split'] != record['split']:
            raise ValueError('current score family/split differs')
        if a['status'] != 'completed':
            continue
        if a['reference_sha256'] != reference_sha256 or a['model_id'] in models:
            raise ValueError('current score reference or duplicate model differs')
        points = a['receipt']['opinion']['points']
        if [p['hour'] for p in points] != hours:
            raise ValueError('current score native geometry differs')
        models.add(a['model_id']); current.append(points)
    old = []
    for row in legacy:
        if (row['record_id'] == rid and row['input_sha256'] == record['input_sha256']
                and row['status'] == 'scored'):
            split = {'train_fit':'FIT', 'train_tune':'TUNE'}.get(row['split'],row['split'])
            if row['family'] != record['family'] or split != record['split']:
                raise ValueError('legacy score family/split differs')
            points = row['score']['forecast_impacts']
            if [p['offset_hours'] for p in points] != hours:
                raise ValueError('legacy score native geometry differs')
            old.append(points)
    if len(old) > 1:
        raise ValueError('multiple legacy versions cannot be independent votes')
    values=[]; status=[]; references=[]; refmask=[]; modes=[]
    for j in range(len(hours)):
        votes=[]; directions=[]
        for points in current:
            p=points[j]
            if p['status'] != 'valid':
                continue
            if p['direction'] not in ('up','down','neutral'):
                raise ValueError('invalid vote direction')
            x=p['strength']
            if isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x) or not 0<=x<=1:
                raise ValueError('invalid vote strength')
            if (p['direction']=='neutral') != (x==0):
                raise ValueError('neutral vote strength differs')
            votes.append(-x if p['direction']=='down' else x); directions.append(p['direction'])
        if votes:
            values.append([sum(votes)/len(votes),len(votes)/len(current)])
            status.append('neutral' if all(d=='neutral' for d in directions) else 'inferred')
            references.append(reference[j]); refmask.append(True); modes.append('current_same_reference')
        elif old and old[0][j]['status'] in ('supported','neutral'):
            p=old[0][j]; x=p['score']
            if isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x) or not -1<=x<=1:
                raise ValueError('invalid legacy native score')
            if (p['status']=='neutral') != (x==0):
                raise ValueError('legacy neutral differs')
            values.append([x,1.]); status.append('neutral' if p['status']=='neutral' else 'inferred')
            references.append(None); refmask.append(False); modes.append('legacy_native_unknown_reference')
        else:
            known=bool(current or old)
            values.append([None,0.] if known else [None,None]); status.append('unknown' if known else 'missing')
            references.append(None); refmask.append(False); modes.append('unsupported')
    return dict(record_id=rid,input_sha256=record['input_sha256'],
        source_set=sorted(s['source_id'] for s in record['request']['texts']),hours=hours,
        values=values,status=status,reference=references,reference_mask=refmask,
        modes=modes,models=sorted(models),fields=['signed_strength','supported_vote_fraction'])


class FrozenNumericReuse:
    """Reuse independently audited CPU hidden states, not fabricated encodings.

    Full frozen weights are hashed at construction and run boundaries; normal
    tensor version counters guard each use. Every restored head output must
    match the frozen per-record quantiles before the cache reaches the model.
    """
    def __init__(self, base):
        self.base=base
        self.versions=tuple(p._version for p in base.backbone.parameters())
        self.model_identity=dict(**base.fixed_evidence_identity,
            weights_sha256=_weights_hash(base.backbone),config_sha256=_digest(base.backbone.config.to_dict()),
            backend='cpu',torch_version=str(torch.__version__),tensor_layout=TENSOR_LAYOUT)

    def __call__(self, e, feature):
        base=self.base; backbone=base.backbone
        if (next(backbone.parameters()).device.type!='cpu' or backbone.training
                or any(p.requires_grad for p in backbone.parameters())
                or self.versions!=tuple(p._version for p in backbone.parameters())):
            raise ValueError('frozen CPU backbone changed')
        if e.context.shape[:2]!=(1,1):raise ValueError('memory features represent one complete univariate group')
        positions=native_target_positions(e)
        if not np.array_equal(positions[0].numpy(),feature['native_positions']):
            raise ValueError('frozen numeric target geometry differs')
        hidden=torch.from_numpy(np.array(feature['hidden'],dtype=np.float32,copy=True))[None,None].contiguous()
        b,v,length=e.context.shape;p=hidden.shape[2];size=backbone.chronos_config.output_patch_size
        if int(positions.max())>=p*size:raise ValueError('frozen numeric patch budget insufficient')
        clean=torch.where(e.context_mask,e.context,0.)
        with torch.no_grad():
            _,(loc,scale)=backbone.instance_norm(clean.masked_fill(~e.context_mask,float('nan')).flatten(0,1))
        if not np.allclose(scale.numpy().reshape(-1),np.asarray(feature['scale']).reshape(-1),rtol=8e-6,atol=1e-5):
            raise ValueError('frozen numeric history scale differs')
        parts=dict(evidence_identity=dict(snapshot=_plain(e.identity),context_sha256=_tensor_hash(clean),
            mask_sha256=_tensor_hash(e.context_mask),history_sha256=_tensor_hash(e.history_times),
            history_mask_sha256=_tensor_hash(e.history_mask),target_times_sha256=_tensor_hash(e.target_times),
            target_mask_sha256=_tensor_hash(e.target_mask)),model_identity=self.model_identity,
            group_identity=dict(record_ids=list(e.record_ids),variable_ids=[list(x) for x in e.variable_ids],
                group_ids=e.group_ids.tolist(),native_target_positions=position_rows(positions,e.target_mask),
                shape=[b,v,length],padding_length=length,patches=p,patch_size=size),dtype='torch.float32')
        cache=NumericCache(hidden,loc.reshape(b,v,1).detach().contiguous(),scale.reshape(b,v,1).detach().contiguous(),
            torch.zeros(b,v,p,size),_freeze(dict(schema=CACHE_SCHEMA,key=cache_key(**parts),key_parts=parts)))
        native_cache(cache)
        with torch.no_grad():
            q=ordered_quantiles(select_native_points(decode_native_quantiles(backbone,hidden,cache),positions),
                                backbone.chronos_config.quantiles)[0,0].numpy()
        if not np.allclose(q,feature['base_q'],rtol=8e-6,atol=1e-4):
            raise ValueError('restored frozen native quantiles differ')
        return cache


def verify_memory_component(root):
    root=Path(root);manifest=json.loads((root/'MEMORY_MANIFEST.json').read_text())
    audit=json.loads((root/'AUDIT.json').read_text())
    if (audit.get('status')!='MEMORY_COMPONENT_AUDITED_FOR_DEVELOPMENT_UNDER_PROXY_CLOCKS'
            or audit.get('manifest_sha256')!=_file_sha(root/'MEMORY_MANIFEST.json')
            or audit.get('final_test_read') is not False):
        raise ValueError('memory independent audit does not bind current component')
    pins={str(root/name):sha for name,sha in manifest['files'].items()}
    pins.update(manifest['export_code_pins'])
    pins.update({str(root/name):_file_sha(root/name) for name in ('AUDIT.json','MEMORY_MANIFEST.json')})
    for path,sha in pins.items():
        if _file_sha(path)!=sha:raise ValueError('memory component hash mismatch: '+path)
    return manifest,pins


def load_development(basic_root, memory_root, archive_root):
    """Read only the previously audited packages; no scoring or new retrieval."""
    from timeline_v2.fixed_evidence.basic_dataset import BasicForecastDataset
    from scripts.collect_reference_archive import verify as verify_archive
    basic_root=Path(basic_root).resolve();memory_root=Path(memory_root).resolve();archive_root=Path(archive_root).resolve()
    manifest,pins=verify_memory_component(memory_root)
    input_receipt=json.loads((memory_root/'INPUTS.json').read_text())
    pins.update(input_receipt['source_pins']);pins.update(input_receipt['code_pins'])
    fm=json.loads((memory_root/'FEATURES.json').read_text())
    pins.update(fm['embedding_pins'])
    runtime=json.loads((memory_root/'RUNTIME.json').read_text());pins.update(runtime['file_pins'])
    for path,h in pins.items():
        if _file_sha(path)!=h:raise ValueError('audited source/code changed: '+path)
    archive=verify_archive(archive_root)
    pins.update({str(archive_root/n):h for n,h in archive['files'].items()})
    pins[str(archive_root/'MANIFEST.json')]=_file_sha(archive_root/'MANIFEST.json')
    basic=json.loads((basic_root/'BASIC_MANIFEST.json').read_text())
    pins[str(basic_root/'BASIC_MANIFEST.json')]=_file_sha(basic_root/'BASIC_MANIFEST.json')
    pins.update({str(basic_root/n):h for n,h in basic['files'].items()})
    records=[];targets={};missing=set();sources=None
    for split in ('FIT','TUNE'):
        ds=BasicForecastDataset(basic_root,split=split,mode='numeric')
        if sources is None:sources=ds.sources
        for row in ds.rows:
            r=row['record']
            if r['family']=='CAF':continue
            if r['family'] not in ('BTC','AULF','TimeMMD','NHC'):raise ValueError('unplanned family')
            records.append(r);targets[r['record_id']]=row['target'];missing.update(row['missing_source_ids'])
        print(json.dumps(dict(stage='load',split=split,records=len(records))),flush=True)
    def rows(path):
        with Path(path).open() as stream:
            return [json.loads(line) for line in stream if line.strip()]
    memories={r['record_id']:r for r in rows(memory_root/'MEMORY.jsonl')}
    refs_path=next(Path(p) for p in input_receipt['source_pins'] if Path(p).name=='REFERENCES.jsonl')
    refs={r['record_id']:r for r in rows(refs_path)}
    current=defaultdict(list);old=defaultdict(list)
    for r in rows(archive_root/'sources/current_reference_attempts.jsonl'):current[r['record_id']].append(r)
    for r in rows(archive_root/'sources/btc_windows_qwen38flash.jsonl'):old[r['record_id']].append(r)
    scores={r['record_id']:score_view(r,current[r['record_id']],old[r['record_id']],
        reference_sha256=refs[r['record_id']]['reference_sha256'],reference=refs[r['record_id']]['median']) for r in records}
    identity=dict(basic_manifest_sha256=pins[str(basic_root/'BASIC_MANIFEST.json')],
        memory_manifest_sha256=pins[str(memory_root/'MEMORY_MANIFEST.json')],
        memory_audit_sha256=pins[str(memory_root/'AUDIT.json')],
        reference_archive_sha256=pins[str(archive_root/'MANIFEST.json')],
        limitations=['proxy_clocks_not_publication_certified','scores_auxiliary_not_ground_truth',
            'legacy_articles_and_daily_percentages_archived_not_native_tensors','no_final_test'])
    numeric=dict(model_revision=fm['model_identity']['revision'],adapter_revision='native',postprocess_revision='identity')
    data=DevelopmentData(records=records,sources=sources,targets=targets,memories=memories,scores=scores,
        text_config=basic['text'],text_root=basic['text_cache_root'],memory_config=manifest['memory'],
        numeric=numeric,identity=identity,missing_sources=missing,token_budget=256)
    data.pins=pins
    reuse={}
    def feature_loader(base,e):
        rid=e.record_ids[0];entry=fm['features'][rid];path=(memory_root/entry['path']).resolve()
        if not path.is_relative_to(memory_root):raise ValueError('feature path escapes memory root')
        receipt_path=path.with_suffix('.json');receipt=json.loads(receipt_path.read_text())
        if receipt!={'binding':entry['binding'],'sha256':entry['sha256']} or _file_sha(path)!=entry['sha256']:
            raise ValueError('audited feature receipt/hash differs: '+rid)
        data.pins[str(path)]=entry['sha256'];data.pins[str(receipt_path)]=_file_sha(receipt_path)
        with np.load(path,allow_pickle=False) as f:feature={k:f[k].copy() for k in f.files}
        if not reuse:reuse['reader']=FrozenNumericReuse(base)
        return reuse['reader'](e,feature)
    data.feature_loader=feature_loader
    return data


class DevelopmentData:
    """No accepted/semantic-certified flag and no FINAL_TEST accessor."""
    def __init__(self, *, records, sources, targets, memories, scores, text_config,
                 text_root, memory_config, numeric, identity, missing_sources, token_budget):
        self.records={r['record_id']:deepcopy(r) for r in records}
        if len(self.records)!=len(records) or not records:
            raise ValueError('nonempty unique development record population required')
        if any(r['split'] not in ('FIT','TUNE') for r in records):
            raise PermissionError('FIT/TUNE only; FINAL_TEST remains sealed')
        self.targets=deepcopy(targets); self.memories=deepcopy(memories); self.scores=deepcopy(scores)
        if not set(self.records)==set(targets)==set(memories)==set(scores):
            raise ValueError('component membership differs')
        self.numeric=deepcopy(numeric); self.token_budget=token_budget
        self.sources=deepcopy(sources); self.pins={}; self.feature_loader=None
        needed={s['source_id'] for r in records for s in r['request']['texts']}
        self.sources={sid:self.sources[sid] for sid in needed}
        for sid,s in self.sources.items():
            _source(s,{'text':text_config})
            if sid in missing_sources:s['token_mask']=[False]*len(s['token_mask'])
        for r in records:
            rid=r['record_id'];_record(r)
            _memory(self.memories[rid],r,{'memory':memory_config})
            _target_tensors([r],self.targets,[rid])
            for s in r['request']['texts']:
                actual=self.sources[s['source_id']]
                if any(actual[k]!=s[k] for k in ('text','issued_at','available_at')):
                    raise ValueError('original source binding differs')
        self.train_ids,self.excluded_fit=temporal_training_panel(records)
        self.identity=deepcopy(identity)
        self.data_sha256=_digest(dict(identity=identity,record_ids=sorted(self.records),excluded_fit=self.excluded_fit,token_budget=token_budget,
            score_fields=['signed_strength','supported_vote_fraction'],scope='development_only_proxy_clocks'))
        self.view=SimpleNamespace(root=Path(text_root),manifest_sha256=self.data_sha256,
            manifest=dict(text=deepcopy(text_config),numeric=self.numeric,
                          score=dict(fields=['signed_strength','supported_vote_fraction'])),
            records=_freeze(self.records),sources=_freeze(self.sources),scores=_freeze(self.scores),
            memories=_freeze(self.memories),allowed_splits=('FIT','TUNE'))

    def ids(self, split):
        if split not in ('FIT','TUNE'):raise PermissionError('FIT/TUNE only; FINAL_TEST remains sealed')
        if split=='FIT':return list(self.train_ids)
        return sorted(rid for rid,r in self.records.items() if r['split']==split)

    def evidence(self, rid):
        e=build_evidence(self.view,[rid]); docs=defaultdict(list)
        for i,doc in enumerate(e.document_ids[0]):
            if doc is not None and bool(e.text_mask[0,i]):docs[doc].append(i)
        selected=token_indices(list(docs.values()),self.token_budget)
        if not selected:
            return replace(e,text=e.text[:,:1]*0,text_mask=e.text_mask[:,:1]&False,
                available_at=e.available_at[:,:1],document_ids=((None,),),source_sets=((None,),))
        index=torch.tensor(selected,dtype=torch.long)
        return replace(e,text=e.text[:,index],text_mask=e.text_mask[:,index],available_at=e.available_at[:,index],
            document_ids=(tuple(e.document_ids[0][i] for i in selected),),
            source_sets=(tuple(e.source_sets[0][i] for i in selected),))

    def target(self, rid):
        return _target_tensors([self.records[rid]],self.targets,[rid])

    def verify(self):
        for path,h in self.pins.items():
            if _file_sha(path)!=h:raise ValueError('frozen input changed: '+str(path))


def _metadata(data, rid, cache):
    r=data.records[rid]; family=r['family']
    # Distinct TimeMMD domains never share an original-unit aggregate.
    task=family+':'+r['entity_id'] if family=='TimeMMD' else family
    unit={'BTC':'USD','AULF':'MW','NHC':'knot'}.get(family,r['request']['target'])
    candidates=[x for x in data.records.values() if x['split']=='FIT' and x['family']==family
                and x['entity_id']==r['entity_id'] and x['variable_ids']==r['variable_ids']]
    # NHC has held-out storms: no same-entity FIT MASE reference exists.
    mase=[0.]*len(r['variable_ids'])
    if candidates:
        ref=min(candidates,key=lambda x:x['request']['origin'])
        for j,(values,mask) in enumerate(zip(ref['context'],ref['context_mask'])):
            ds=[abs(values[i]-values[i-1]) for i in range(1,len(values)) if mask[i] and mask[i-1]]
            if ds:mase[j]=sum(ds)/len(ds)
    return dict(task=task,unit=unit,entity_id=r['entity_id'],group_id=r['group_id'],
        origin=r['request']['origin'],target_times=r['target_times'],variable_ids=r['variable_ids'],
        input_sha256=r['input_sha256'],history_scale=cache.scale[0,:,0].cpu().tolist(),mase_scale=mase)


def run_once(data, base, config, output):
    """One fixed epoch; TUNE evaluated only after last checkpoint is frozen."""
    output=Path(output)
    if output.exists():raise FileExistsError(output)
    required={'seed','epochs','batch_size','lr','weight_decay','width','heads','u_dim','device','token_budget'}
    if set(config)!=required or config['epochs']!=1 or config['token_budget']!=data.token_budget:
        raise ValueError('one fixed epoch and exact configuration required')
    if config['device']!='cpu':raise ValueError('this run uses the audited CPU float32 feature backend')
    fit=data.ids('FIT');tune=data.ids('TUNE')
    if not fit or not tune:raise ValueError('nonempty FIT and TUNE required')
    updates=math.ceil(len(fit)/config['batch_size'])
    data.verify();base.backbone.requires_grad_(False).eval();base.to('cpu')
    torch.manual_seed(config['seed'])
    mc=ModelConfig(arm='ORDINARY_ESM',text_dim=data.view.manifest['text']['dimension'],score_dim=2,
                   **{k:config[k] for k in ('width','heads','u_dim')})
    model=FixedEvidenceForecaster(base,mc)
    levels=list(model.readout.levels)
    identity=dict(data_sha256=data.data_sha256,code_sha256=_implementation_hash(),protocol_sha256=_digest(config))
    session=TrainingSession(model,record_ids=fit,identity=identity,max_updates=updates,phase='develop',
        seed=config['seed'],effective_batch_size=config['batch_size'],lr=config['lr'],
        weight_decay=config['weight_decay'],levels=levels)
    frozen_before=_weights_hash(model.backbone)
    trainable_before={n:p.detach().clone() for n,p in model.named_parameters() if p.requires_grad}
    output.mkdir(parents=True,exist_ok=False);started=time.monotonic()
    _write_json(output/'RUN.json',dict(config=config,model_config=mc.__dict__,identity=identity,
        train_ids=fit,tune_ids=tune,semantic_accuracy_certified=False,publication_time_certified=False,
        final_test_read=False,checkpoint_selection='last_only_no_tune_selection',
        pins=data.pins,components=data.identity))
    _write_json(output/'PURGED_FIT.json',data.excluded_fit)
    numeric={}
    def pair(rid):
        e=data.evidence(rid)
        if rid not in numeric:
            numeric[rid]=data.feature_loader(base,e) if data.feature_loader else encode_numeric(base,e)
        return e,numeric[rid]
    try:
        # One representative of each family; no fitting or configuration choice.
        initial=[]
        for family in sorted({data.records[r]['family'] for r in fit}):
            rid=next(r for r in fit if data.records[r]['family']==family);e,c=pair(rid)
            with torch.no_grad():
                predicted=model(e,c).quantiles
                native=ordered_quantiles(select_native_points(decode_native_quantiles(model.backbone,c.hidden,c),native_target_positions(e)),levels)
            if not torch.equal(predicted,native):raise ValueError('initial ORDINARY_ESM/native parity failed: '+rid)
            initial.append(dict(record_id=rid,max_abs=float((predicted-native).abs().max())))
        _write_json(output/'INITIAL_PARITY.json',initial)
        model.save_adapter(output/'INITIAL_ADAPTER.pt')
        seen=set()
        with (output/'UPDATES.jsonl').open('xb') as trace:
            for _ in range(updates):
                def provider(ids):
                    for rid in ids:
                        e,c=pair(rid);yield SimpleNamespace(evidence=e,cache=c,targets=data.target(rid))
                start=time.monotonic();report=session.step(provider)
                if not report['updated']:raise ValueError('one-shot update has no valid labels')
                if seen.intersection(report['record_ids']):raise ValueError('one epoch repeats training records')
                seen.update(report['record_ids']);report.update(seconds=time.monotonic()-start,elapsed_seconds=time.monotonic()-started)
                trace.write(_canonical(report)+b'\n');trace.flush()
                print(json.dumps(dict(stage='train',update=report['update'],updates=updates,loss=report['loss'],
                    seconds=report['seconds'],seen=len(seen),records=len(fit)),allow_nan=False),flush=True)
                if report['update']%64==0:
                    session.save_checkpoint(output/f'checkpoint-{report["update"]:06d}.pt')
        if seen!=set(fit):raise ValueError('one-shot training did not consume the complete FIT panel')
        model.save_adapter(output/'LAST_ADAPTER.pt');adapter_sha=_file_sha(output/'LAST_ADAPTER.pt')
        session.save_checkpoint(output/'LAST_TRAINING.pt')
        changed=any(not torch.equal(trainable_before[n],p.detach()) for n,p in model.named_parameters() if p.requires_grad)
        if not changed:raise ValueError('training did not change trainable weights')
        if _weights_hash(model.backbone)!=frozen_before:raise ValueError('frozen backbone changed')
        target_artifact=_write_rows(output/'TUNE_TARGETS.jsonl',(data.targets[rid] for rid in tune))
        metadata={};predictions={'native':[],'ordinary':[]};model.eval()
        with torch.no_grad():
            for i,rid in enumerate(tune):
                e,c=pair(rid);metadata[rid]=_metadata(data,rid,c)
                qs=dict(ordinary=model(e,c).quantiles,native=ordered_quantiles(select_native_points(
                    decode_native_quantiles(model.backbone,c.hidden,c),native_target_positions(e)),levels))
                for arm,q in qs.items():
                    predictions[arm].append(dict(record_id=rid,input_sha256=data.records[rid]['input_sha256'],
                        checkpoint_sha256=adapter_sha if arm=='ordinary' else frozen_before,
                        target_times=data.records[rid]['target_times'],variable_ids=data.records[rid]['variable_ids'],
                        quantiles=q[0].cpu().tolist()))
                if (i+1)%50==0:print(json.dumps(dict(stage='evaluation',records=i+1,total=len(tune))),flush=True)
        results={}
        for arm in ('native','ordinary'):
            folder=output/arm;folder.mkdir();pred=_write_rows(folder/'PREDICTIONS.jsonl',predictions[arm])
            protocol=dict(schema='fixed-evidence-evaluation-v1',split='TUNE',levels=levels,records=metadata,
                predictions_sha256=pred['sha256'],targets_sha256=target_artifact['sha256'],
                checkpoint_sha256=adapter_sha if arm=='ordinary' else frozen_before)
            _write_json(folder/'PROTOCOL.json',protocol)
            result=evaluate_predictions(folder/'PREDICTIONS.jsonl',output/'TUNE_TARGETS.jsonl',protocol)
            _write_json(folder/'METRICS.json',result);results[arm]=result
        data.verify()
        if _implementation_hash()!=identity['code_sha256']:raise ValueError('training code changed during run')
        summary=dict(schema='fixed-evidence-one-shot-v1',status='completed',updates=updates,
            train_records_seen=len(seen),tune_records=len(tune),trainable_weights_changed=changed,
            excluded_fit_records=len(data.excluded_fit),
            frozen_weights_unchanged=True,final_test_read=False,semantic_accuracy_certified=False,
            publication_time_certified=False,checkpoint_selection='last_only_no_tune_selection',
            checkpoint_sha256=adapter_sha,wall_seconds=time.monotonic()-started,
            parameters=model.parameter_report(),comparison={})
        for task,ordinary in results['ordinary']['by_task'].items():
            native=results['native']['by_task'][task]
            base_mae=native['group_macro']['mae'];full_mae=ordinary['group_macro']['mae']
            summary['comparison'][task]=dict(unit=ordinary['unit'],records=ordinary['records'],groups=ordinary['groups'],
                native=native['group_macro'],ordinary=ordinary['group_macro'],mae_gain=1-full_mae/base_mae if base_mae>0 else None)
        _write_json(output/'RESULT.json',summary)
        return summary
    except Exception as error:
        _write_json(output/'FAILED.json',dict(error_type=type(error).__name__,message=str(error),
            updates=session.progress['updates'],final_test_read=False))
        raise


def _implementation_hash():
    """Bind both the unchanged core and this isolated control implementation."""
    return _digest(dict(core=_core_implementation_hash(), ordinary_control=_file_sha(__file__)))
