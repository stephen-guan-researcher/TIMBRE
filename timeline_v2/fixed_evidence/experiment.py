"""Shared training mechanics; real-run orchestration remains separately gated."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import io
import math
import os
from pathlib import Path
import random
import re
import sys
import tempfile

import numpy as np
import torch

from .cache import _tensor_hash
from .data import _canonical,_digest
from .losses import NoValidTargetsError,loss_components


def accumulated_update(model,optimizer,microbatches,loss_config):
    """One exact group-macro update, including an undersized last microbatch.

    Each microbatch has evidence, cache and separate targets attributes. Point
    and pinball average over labelled groups; auxiliary advice averages only
    over groups with advice support. Their denominators can differ, so naively
    scaling the entire microbatch loss by its labelled-group fraction is wrong.

    Accumulate two unnormalized gradient sums, then normalize each by its own
    actual count. This uses two backwards when advice is present, but frees
    each microbatch graph before the next forward. No second stochastic forward
    or whole-effective-batch graph is needed. Clip once, then update once.
    """
    parameters=[p for p in model.parameters() if p.requires_grad]
    optimized=[p for group in optimizer.param_groups for p in group['params']]
    if (not parameters or len(optimized)!=len(parameters)
            or {id(p) for p in optimized}!={id(p) for p in parameters}):
        raise ValueError('optimizer must contain exactly the trainable parameters, no frozen or duplicate members')
    if any(p.grad is not None for p in model.parameters() if not p.requires_grad):
        raise ValueError('frozen model parameter already has a gradient')
    optimizer.zero_grad(set_to_none=True)
    main_sums=[None]*len(parameters);advice_sums=[None]*len(parameters)
    valid_count=advice_count=skipped=0;seen=set();micro_count=0
    totals=dict(median=0.,pinball=0.,advice=0.)

    def add(bucket,gradients,weight):
        for i,gradient in enumerate(gradients):
            if gradient is None:continue
            contribution=gradient.detach()*weight
            bucket[i]=contribution if bucket[i] is None else bucket[i]+contribution

    for batch in microbatches:
        ids=batch.targets.record_ids
        if len(ids)!=len(set(ids)) or seen.intersection(ids):
            raise ValueError('duplicate complete groups in one optimizer update')
        seen.update(ids);micro_count+=1
        out=model(batch.evidence,batch.cache)
        try:terms=loss_components(out,batch.targets,batch.cache.scale,loss_config)
        except NoValidTargetsError as exc:
            skipped+=exc.skipped_groups;continue
        n=terms['valid_groups'];na=terms['advice_groups']
        main=torch.autograd.grad(terms['median']+terms['pinball'],parameters,
                                 retain_graph=na>0,allow_unused=True)
        add(main_sums,main,n)
        if na:
            auxiliary=torch.autograd.grad(terms['advice'],parameters,allow_unused=True)
            add(advice_sums,auxiliary,na)
        valid_count+=n;advice_count+=na;skipped+=terms['skipped_groups']
        for key in ('median','pinball'):totals[key]+=float(terms[key].detach())*n
        totals['advice']+=float(terms['advice'].detach())*na
    if not micro_count:raise ValueError('optimizer update requires at least one complete-group microbatch')
    report=dict(valid_groups=valid_count,advice_groups=advice_count,skipped_groups=skipped,
                microbatches=micro_count,updated=False,loss=None,grad_norm=None)
    if not valid_count:return report
    for parameter,main,advice in zip(parameters,main_sums,advice_sums):
        gradient=None if main is None else main/valid_count
        if advice is not None:
            auxiliary=.1*advice/advice_count
            gradient=auxiliary if gradient is None else gradient+auxiliary
        parameter.grad=gradient
    norm=torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
    optimizer.step()
    mean=dict(median=totals['median']/valid_count,pinball=totals['pinball']/valid_count,
              advice=totals['advice']/advice_count if advice_count else 0.)
    report.update(updated=True,grad_norm=float(norm),**mean,
                  loss=mean['median']+mean['pinball']+.1*mean['advice'])
    return report


def _require(condition,message):
    if not condition:raise ValueError(message)


def train_run(bundle,model_config,run_config,output,*,resume=None,stop_after=None):
    """Run an immutable, content-bound development segment; never unlock TEST."""
    from .runner import train_run as run
    return run(bundle,model_config,run_config,output,resume=resume,stop_after=stop_after)


def _integer(value,minimum=0):
    return type(value) is int and value>=minimum


def _finite_number(value,minimum=0.):
    return type(value) in (int,float) and math.isfinite(value) and value>=minimum


class GroupSampler:
    """Seeded without-replacement epochs, retaining the incomplete final batch."""
    def __init__(self,record_ids,*,seed,batch_size):
        _require(isinstance(record_ids,(list,tuple)) and record_ids
            and all(isinstance(r,str) and r for r in record_ids)
            and len(set(record_ids))==len(record_ids),'unique nonempty record IDs required')
        _require(_integer(seed) and _integer(batch_size,1),'integer seed and positive group batch size required')
        self.record_ids=sorted(record_ids);self.seed=seed;self.batch_size=batch_size
        self.rng=np.random.Generator(np.random.PCG64(seed))
        self.order=self.rng.permutation(len(self.record_ids)).tolist();self.cursor=0;self.epoch=0

    def next_batch(self):
        if self.cursor==len(self.order):
            self.epoch+=1;self.cursor=0;self.order=self.rng.permutation(len(self.order)).tolist()
        end=min(self.cursor+self.batch_size,len(self.order))
        result=tuple(self.record_ids[i] for i in self.order[self.cursor:end]);self.cursor=end
        return result

    def state_dict(self):
        return deepcopy(dict(record_ids=self.record_ids,seed=self.seed,batch_size=self.batch_size,
            order=self.order,cursor=self.cursor,epoch=self.epoch,rng=self.rng.bit_generator.state))

    def load_state_dict(self,state):
        expected=set(self.state_dict())
        _require(isinstance(state,dict) and set(state)==expected,'sampler state fields differ')
        for field in ('record_ids','seed','batch_size'):
            _require(state[field]==getattr(self,field),'sampler population/configuration differs')
        order=state['order'];n=len(self.record_ids)
        _require(isinstance(order,list) and all(_integer(i) for i in order)
            and sorted(order)==list(range(n)),'sampler order is not the complete permutation')
        _require(_integer(state['cursor']) and state['cursor']<=n and _integer(state['epoch']),
                 'invalid sampler cursor/epoch')
        rng=np.random.Generator(np.random.PCG64())
        rng.bit_generator.state=deepcopy(state['rng'])
        self.order=list(order);self.cursor=state['cursor'];self.epoch=state['epoch'];self.rng=rng


class WarmupCosine:
    """Five-percent warmup, then cosine; completed-update count is checkpointed."""
    def __init__(self,optimizer,max_updates):
        _require(_integer(max_updates,1),'positive scheduler horizon required')
        self.optimizer=optimizer;self.max_updates=max_updates
        self.warmup_updates=max(1,math.ceil(.05*max_updates))
        self.base_lrs=[float(g['lr']) for g in optimizer.param_groups]
        self.completed_updates=0;self._apply()

    def _apply(self):
        count=self.completed_updates;warm=self.warmup_updates;total=self.max_updates
        if count>=total:factor=0.
        elif count<warm:factor=(count+1)/warm
        else:factor=.5*(1.+math.cos(math.pi*(count-warm)/(total-warm)))
        for group,base in zip(self.optimizer.param_groups,self.base_lrs):group['lr']=base*factor

    def step(self):
        _require(self.completed_updates<self.max_updates,'scheduler update budget exhausted')
        self.completed_updates+=1;self._apply()

    def state_dict(self):
        return dict(max_updates=self.max_updates,warmup_updates=self.warmup_updates,
                    base_lrs=list(self.base_lrs),completed_updates=self.completed_updates)

    def load_state_dict(self,state):
        _require(isinstance(state,dict) and set(state)==set(self.state_dict()),'scheduler state fields differ')
        for field in ('max_updates','warmup_updates','base_lrs'):
            _require(state[field]==getattr(self,field),'scheduler horizon/base learning rate differs')
        _require(_integer(state['completed_updates']) and state['completed_updates']<=self.max_updates,
                 'invalid completed scheduler updates')
        self.completed_updates=state['completed_updates'];self._apply()


def _model_contract(model):
    parameters=dict(model.named_parameters())
    return dict(type=type(model).__module__+'.'+type(model).__qualname__,structure=repr(model),
        numeric_identity=deepcopy(getattr(model,'fixed_evidence_identity',None)),
        parameters={name:dict(shape=list(p.shape),dtype=str(p.dtype),device=str(p.device),trainable=p.requires_grad)
                    for name,p in parameters.items()},
        frozen_sha256={name:_tensor_hash(p) for name,p in parameters.items() if not p.requires_grad},
        buffers_sha256={name:_tensor_hash(b) for name,b in model.named_buffers()})


def _implementation_hash():
    root=Path(__file__).resolve().parent
    files=list(root.glob('*.py'))+[root.parent/'chronos2_patch_text_fusion.py']
    return _digest({str(p.relative_to(root.parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})


def _rng_state(device):
    algorithm,keys,position,has_gauss,cached=np.random.get_state()
    result=dict(python=random.getstate(),numpy=dict(algorithm=algorithm,keys=keys.tolist(),
        position=position,has_gauss=has_gauss,cached=cached),torch_cpu=torch.get_rng_state(),
        backend=device.type,accelerator=None)
    if device.type=='cuda':result['accelerator']=torch.cuda.get_rng_state(device)
    elif device.type=='mps':result['accelerator']=torch.mps.get_rng_state()
    return result


def _validated_rng(state,device):
    _require(isinstance(state,dict) and set(state)=={'python','numpy','torch_cpu','backend','accelerator'}
             and state['backend']==device.type,'RNG state/backend differs')
    random.Random().setstate(state['python'])
    n=state['numpy'];np_state=(n['algorithm'],np.asarray(n['keys'],dtype=np.uint32),
                              n['position'],n['has_gauss'],n['cached'])
    np.random.RandomState().set_state(np_state)
    torch.Generator().set_state(state['torch_cpu'])
    if device.type!='cpu':
        current=torch.cuda.get_rng_state(device) if device.type=='cuda' else torch.mps.get_rng_state()
        saved=state['accelerator']
        _require(torch.is_tensor(saved) and saved.dtype==current.dtype and saved.shape==current.shape,
                 'accelerator RNG state differs')
    else:_require(state['accelerator'] is None,'unexpected accelerator RNG')
    return np_state


def _restore_rng(state,device):
    np_state=_validated_rng(state,device)
    random.setstate(state['python']);np.random.set_state(np_state);torch.set_rng_state(state['torch_cpu'])
    if device.type=='cuda':torch.cuda.set_rng_state(state['accelerator'],device)
    elif device.type=='mps':torch.mps.set_rng_state(state['accelerator'])


def _save_exclusive(path,payload):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():raise FileExistsError(path)
    temporary=None
    try:
        descriptor,name=tempfile.mkstemp(prefix='.'+path.name+'.',suffix='.partial',dir=path.parent)
        temporary=Path(name)
        with os.fdopen(descriptor,'wb') as stream:
            torch.save(payload,stream);stream.flush();os.fsync(stream.fileno())
        # Publish a complete inode without replacing an existing checkpoint.
        os.link(temporary,path)
    finally:
        if temporary is not None:temporary.unlink(missing_ok=True)
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TrainingSession:
    """Bounded development state machine, used by the forthcoming bundle runner.

    This does not certify dataset semantics or authorize formal experiments.
    Checkpoints contain trainable parameters only, with actual fixed tensors,
    runtime, code, population, configuration and caller's run identity bound.
    """
    def __init__(self,model,*,record_ids,identity,max_updates,phase,seed,effective_batch_size=32,
                 lr=1e-4,weight_decay=.01,levels):
        from .readout import validate_levels
        caps={'smoke':128,'fit':500,'develop':2048,'extended':4096}
        _require(phase in caps and _integer(max_updates,1) and max_updates<=caps[phase],
                 'unsupported development phase or update budget exceeds phase cap')
        _require(_finite_number(lr) and lr>0 and _finite_number(weight_decay),'invalid optimizer hyperparameters')
        _require(isinstance(identity,dict) and set(identity)=={'code_sha256','data_sha256','protocol_sha256'}
            and all(isinstance(v,str) and re.fullmatch('[0-9a-f]{64}',v) for v in identity.values()),
            'explicit code/data/protocol SHA256 run identity required')
        self.model=model;self.identity=deepcopy(identity)
        self.config=dict(max_updates=max_updates,phase=phase,seed=seed,effective_batch_size=effective_batch_size,
                         lr=lr,weight_decay=weight_decay,levels=list(validate_levels(levels)))
        self.sampler=GroupSampler(record_ids,seed=seed,batch_size=effective_batch_size)
        self.named_trainable={name:p for name,p in model.named_parameters() if p.requires_grad}
        _require(bool(self.named_trainable),'no trainable parameters; deterministic reference needs no training session')
        devices={p.device for p in self.named_trainable.values()}
        _require(len(devices)==1 and next(iter(devices)).type in {'cpu','cuda','mps'},'one supported training device required')
        self.device=next(iter(devices))
        self.optimizer=torch.optim.AdamW(list(self.named_trainable.values()),lr=lr,weight_decay=weight_decay)
        self.scheduler=WarmupCosine(self.optimizer,max_updates)
        self.progress=dict(updates=0,batches=0,valid_groups=0,skipped_groups=0,advice_groups=0,
            best_score=None,best_step=None,last_evaluation_step=None,bad_evaluations=0,
            reference_sha256=None,evaluation_identity=None,stopped=False,sampling_trace_sha256='0'*64)
        self._contract=_model_contract(model);self._code_hash=_implementation_hash();self._failed=False
        self._runtime=dict(python=sys.version,torch=str(torch.__version__),numpy=np.__version__,
            threads=torch.get_num_threads(),deterministic=torch.are_deterministic_algorithms_enabled(),
            backend=str(self.device))
        random.seed(seed);np.random.seed(seed%(2**32));torch.manual_seed(seed)
        if self.device.type=='mps':torch.mps.manual_seed(seed)
        self.model.train()

    def step(self,batch_provider):
        _require(not self._failed,'session failed; restore the last authenticated checkpoint before continuing')
        _require(self.progress['updates']<self.config['max_updates'],'optimizer update budget exhausted')
        _require(not self.progress['stopped'],'early-stopping gate is closed')
        ids=self.sampler.next_batch();lr=self.optimizer.param_groups[0]['lr']
        try:
            batches=list(batch_provider(ids))
            supplied=[rid for batch in batches for rid in batch.targets.record_ids]
            _require(len(supplied)==len(ids) and set(supplied)==set(ids),'batch provider changed the sampled complete-group panel')
            report=accumulated_update(self.model,self.optimizer,batches,{'levels':self.config['levels']})
        except Exception:
            self._failed=True;raise
        self.progress['batches']+=1
        for key in ('valid_groups','skipped_groups','advice_groups'):self.progress[key]+=report[key]
        if report['updated']:
            self.progress['updates']+=1;self.scheduler.step()
        self.progress['sampling_trace_sha256']=_digest([self.progress['sampling_trace_sha256'],list(ids)])
        return dict(report,record_ids=list(ids),update=self.progress['updates'],learning_rate=lr,
                    sampling_trace_sha256=self.progress['sampling_trace_sha256'])

    def observe(self,metrics,reference):
        _require(metrics.get('split')=='TUNE','checkpoint selection accepts TUNE only, never FINAL_TEST')
        binding={key:metrics.get(key) for key in ('panel_sha256','evaluator_sha256','targets_sha256')}
        _require(all(isinstance(v,str) and re.fullmatch('[0-9a-f]{64}',v) for v in binding.values()),
                 'complete evaluation identity required')
        _require(self.progress['evaluation_identity'] in (None,binding),'evaluation identity changed during selection')
        if self.progress['evaluation_identity'] is None:
            _require(self.progress['updates']==0,'freeze evaluation identity and native reference at step zero')
        tasks=metrics.get('by_task',{})
        _require(isinstance(reference,dict) and reference and set(tasks)==set(reference),
                 'checkpoint selection requires the complete fixed family panel')
        ratios=[]
        for family,row in tasks.items():
            ref=reference[family];mae=row['group_macro']['mae'];base=ref['mae']
            _require(row['unit']==ref['unit'],'checkpoint selection unit differs')
            _require(_integer(row['groups'],1) and _finite_number(mae) and _finite_number(base) and base>0,
                     'finite nonempty original-unit metrics and positive native references required')
            ratios.append(mae/base)
        reference_hash=_digest(reference)
        _require(self.progress['reference_sha256'] in (None,reference_hash),'native reference changed during selection')
        step=self.progress['updates'];last=self.progress['last_evaluation_step']
        _require((step==0 or step%128==0 or step==self.config['max_updates'])
            and (last is None or step>last),'evaluation must follow the fixed update cadence without duplicates')
        score=sum(ratios)/len(ratios);_require(math.isfinite(score),'selection score overflow')
        best=self.progress['best_score'];improved=best is None or score<best
        self.progress.update(last_evaluation_step=step,reference_sha256=reference_hash,evaluation_identity=binding)
        if improved:self.progress.update(best_score=score,best_step=step,bad_evaluations=0)
        else:self.progress['bad_evaluations']+=1
        if step>=256 and self.progress['bad_evaluations']>=4:self.progress['stopped']=True
        return improved

    def _binding(self):
        return dict(identity=self.identity,configuration=self.config,runtime=self._runtime,
                    implementation_sha256=self._code_hash,model=self._contract,
                    trainable_order=list(self.named_trainable))

    def save_checkpoint(self,path):
        _require(not self._failed,'cannot checkpoint a failed partial update')
        _require(_implementation_hash()==self._code_hash,'training implementation drift')
        _require(_model_contract(self.model)==self._contract,'frozen model or parameter contract drift')
        payload=dict(schema='fixed-evidence-training-checkpoint-v1',binding=deepcopy(self._binding()),
            parameters={name:p.detach().cpu().clone() for name,p in self.named_trainable.items()},
            optimizer=self.optimizer.state_dict(),scheduler=self.scheduler.state_dict(),
            sampler=self.sampler.state_dict(),progress=deepcopy(self.progress),rng=_rng_state(self.device),
            training=self.model.training)
        digest=_save_exclusive(path,payload)
        return dict(path=str(Path(path)),sha256=digest,updates=self.progress['updates'],
                    sampling_trace_sha256=self.progress['sampling_trace_sha256'])

    def load_checkpoint(self,path,*,expected_sha256):
        raw=Path(path).read_bytes()
        _require(isinstance(expected_sha256,str) and hashlib.sha256(raw).hexdigest()==expected_sha256,
                 'checkpoint artifact hash differs')
        payload=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
        _require(isinstance(payload,dict) and set(payload)=={'schema','binding','parameters','optimizer',
            'scheduler','sampler','progress','rng','training'}
            and payload['schema']=='fixed-evidence-training-checkpoint-v1','checkpoint schema differs')
        _require(_implementation_hash()==self._code_hash,'training implementation drift')
        _require(_model_contract(self.model)==self._contract,'frozen model or parameter contract drift')
        _require(_canonical(payload['binding'])==_canonical(self._binding()),'checkpoint code/data/protocol/model/runtime identity differs')
        saved=payload['parameters']
        _require(set(saved)==set(self.named_trainable),'checkpoint trainable parameter membership differs')
        for name,parameter in self.named_trainable.items():
            value=saved[name]
            _require(torch.is_tensor(value) and value.shape==parameter.shape and value.dtype==parameter.dtype
                and torch.isfinite(value).all(),'checkpoint parameter shape/dtype/finite check failed: '+name)
        # Validate restorable state on isolated objects before touching the live model.
        sampler=GroupSampler(self.sampler.record_ids,seed=self.config['seed'],batch_size=self.config['effective_batch_size'])
        sampler.load_state_dict(payload['sampler'])
        optimizer=deepcopy(self.optimizer);optimizer.load_state_dict(payload['optimizer'])
        for state in optimizer.state.values():
            _require(all(not torch.is_tensor(v) or torch.isfinite(v).all() for v in state.values()),
                     'checkpoint optimizer contains nonfinite state')
        scheduler=deepcopy(self.scheduler);scheduler.optimizer=optimizer;scheduler.load_state_dict(payload['scheduler'])
        progress=payload['progress']
        _require(isinstance(progress,dict) and set(progress)==set(self.progress),'checkpoint progress fields differ')
        for key in ('updates','batches','valid_groups','skipped_groups','advice_groups','bad_evaluations'):
            _require(_integer(progress[key]),'invalid checkpoint progress '+key)
        _require(progress['updates']==scheduler.completed_updates and progress['updates']<=progress['batches'],
                 'checkpoint update counters differ')
        _require(type(progress['stopped']) is bool and type(payload['training']) is bool,'invalid checkpoint boolean flags')
        for key in ('best_step','last_evaluation_step'):
            _require(progress[key] is None or (_integer(progress[key]) and progress[key]<=progress['updates']),
                     'invalid checkpoint evaluation step')
        _require((progress['best_score'] is None)==(progress['best_step'] is None)
            and (progress['best_score'] is None or _finite_number(progress['best_score'])),
            'invalid checkpoint best score')
        _validated_rng(payload['rng'],self.device)
        with torch.no_grad():
            for name,parameter in self.named_trainable.items():parameter.copy_(saved[name].to(self.device))
        self.optimizer.load_state_dict(payload['optimizer']);self.scheduler.load_state_dict(payload['scheduler'])
        self.sampler=sampler;self.progress=deepcopy(progress);self._failed=False
        self.model.train(payload['training']);self.optimizer.zero_grad(set_to_none=True)
        # Restore last: loading/validation must not perturb the saved random stream.
        _restore_rng(payload['rng'],self.device)
