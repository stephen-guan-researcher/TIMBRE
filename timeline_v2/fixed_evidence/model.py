"""Fixed upstream A/B/C/F/U forecaster at the final future-patch interface.

This registry is the current core implementation, not the superseded expanded
experiment matrix. Baseline arms keep all E/S/M metadata and share the native
head, fixed postprocessing, quantile ordering and output budget.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, replace
import math
import inspect
from pathlib import Path
from types import MappingProxyType

import torch
from torch import nn
import torch.nn.functional as F

from .cache import _tensor_hash, _weights_hash, native_cache
from .data import _canonical, _digest, _plain
from .readout import SharedReadout,identity_postprocess
from .relations import SourceRelations
from .reliability import EvidenceReliability,view_read
from .response import ResponseTransfer
from .types import ForecastOutput,ReliabilityOutput
from .native_time import native_target_positions, position_rows, select_native_points


ARMS=MappingProxyType({
    'SHARED_BASE':dict(A=False,B=False,C=False,F=False,U=False,time=False),
    'ORDINARY_ESM':dict(A=False,B=False,C=False,F=True,U=False,time=False),
    'TIME_ESM':dict(A=False,B=False,C=False,F=True,U=False,time=True),
    'FULL':dict(A=True,B=True,C=True,F=True,U=True,time=True),
    'NO_A':dict(A=False,B=True,C=True,F=True,U=True,time=True),
    'NO_B':dict(A=True,B=False,C=True,F=True,U=True,time=True),
    'NO_C':dict(A=True,B=True,C=False,F=True,U=False,time=True),
})


def _postprocess_identity(operator):
    """Bind implementation and fixed state; separate declared config from logs."""
    if isinstance(operator,nn.Module):
        implementation=type(operator)
        state=dict(tensors=_weights_hash(operator),structure=repr(operator))
    elif inspect.isfunction(operator):
        implementation=operator
        closure=inspect.getclosurevars(operator)
        # Modules/functions are dependencies, bound by the implementation/code
        # snapshot. Captured data/config must be serializable, not opaque state.
        captured={k:v for k,v in {**closure.globals,**closure.nonlocals}.items()
                  if not inspect.ismodule(v) and not callable(v)}
        state=dict(defaults=operator.__defaults__,keyword_defaults=operator.__kwdefaults__,captured=captured)
    else:
        implementation=type(operator)
        if not hasattr(operator,'identity'):
            raise ValueError('fixed postprocess callable objects require an explicit immutable identity')
        state=dict(configuration=operator.identity)
    try:source=inspect.getsource(implementation)
    except (TypeError,OSError) as exc:raise ValueError('fixed postprocess implementation source is unavailable') from exc
    return _digest(dict(module=implementation.__module__,name=implementation.__qualname__,source=source,state=state))


@dataclass(frozen=True)
class ModelConfig:
    arm: str='FULL'
    text_dim: int=5120
    width: int=128
    heads: int=4
    u_dim: int=16
    score_dim: int=4


def points_to_patches(points,mask,*,patch_size,num_patches,point_indices=None):
    if points.ndim!=4 or mask.shape!=points.shape[:3] or mask.dtype!=torch.bool:
        raise ValueError('point updates [B,V,T,D] and boolean point mask required')
    if type(patch_size) is not int or type(num_patches) is not int or min(patch_size,num_patches)<1:
        raise ValueError('positive native patch geometry required')
    b,v,t,d=points.shape;total=patch_size*num_patches
    if point_indices is not None:
        if (point_indices.shape!=(b,t) or point_indices.dtype!=torch.long
                or (point_indices<0).any() or (point_indices>=total).any()):
            raise ValueError('point updates exceed cached native patch geometry')
        clean=torch.where(mask[...,None],points,0.)
        if not torch.isfinite(clean).all():raise ValueError('nonfinite supported point update')
        # Fixed selectors avoid a repeated-index scatter reduction on MPS.
        selector=F.one_hot(point_indices.to(points.device)//patch_size,num_classes=num_patches).to(points.dtype)
        sums=(clean.transpose(-1,-2)@selector[:,None]).transpose(-1,-2)
        counts=mask.to(points.dtype)@selector
        return sums/counts[...,None].clamp_min(1)
    if t>total:raise ValueError('point updates exceed cached patch budget')
    clean=torch.where(mask[...,None],points,0.)
    if not torch.isfinite(clean).all():raise ValueError('nonfinite supported point update')
    clean=F.pad(clean,(0,0,0,total-t)).reshape(b,v,num_patches,patch_size,d)
    valid=F.pad(mask,(0,total-t)).reshape(b,v,num_patches,patch_size)
    return clean.sum(-2)/valid.sum(-1,keepdim=True).clamp_min(1)


def decode_native_quantiles(backbone,hidden,cache):
    """Keep native head and inverse scaling autograd; no future targets here."""
    b,v,p,d=hidden.shape;q=backbone.num_quantiles;size=backbone.chronos_config.output_patch_size
    raw=backbone.output_patch_embedding(hidden.reshape(b*v,p,d))
    normalized=raw.reshape(b*v,p,q,size).permute(0,2,1,3).reshape(b*v,q,p*size)
    decoded=backbone.instance_norm.inverse(normalized.reshape(b*v,-1),
                                         (cache.loc.flatten(0,1),cache.scale.flatten(0,1)))
    return decoded.reshape(b,v,q,p*size)


class FutureEvidenceFusion(nn.Module):
    def __init__(self,hidden_dim,width,heads):
        super().__init__();self.width=width;self.heads=heads
        self.norm=nn.LayerNorm(hidden_dim,elementwise_affine=False)
        self.evidence_norm=nn.LayerNorm(width,elementwise_affine=False)
        self.query=nn.Linear(hidden_dim,width,bias=False)
        self.time_query=nn.Linear(2,width,bias=False)
        self.key=nn.Linear(width,width,bias=False);self.value=nn.Linear(width,width,bias=False)
        self.memory_projection=nn.Linear(6,width)
        self.output=nn.Linear(width,hidden_dim,bias=False)
        nn.init.zeros_(self.output.weight)

    def _read(self,query,values,mask):
        b,v,t,w=query.shape;n=values.shape[1];size=w//self.heads
        q=query.reshape(b,v,t,self.heads,size).permute(0,1,3,2,4)
        values=self.evidence_norm(torch.where(mask[...,None],values,0.))
        k=self.key(values).reshape(b,n,self.heads,size).permute(0,2,1,3)[:,None]
        z=self.value(values).reshape(b,n,self.heads,size).permute(0,2,1,3)[:,None]
        logits=q@k.transpose(-1,-2)/math.sqrt(size);valid=mask[:,None,None,None,:]
        weights=logits.masked_fill(~valid,torch.finfo(logits.dtype).min).softmax(-1)*valid
        weights=weights/weights.sum(-1,keepdim=True).clamp_min(torch.finfo(logits.dtype).eps)
        return (weights@z).permute(0,1,3,2,4).reshape(b,v,t,w)

    def forward(self,hidden,canonical,response,leads,reliability,*,time_queries=True):
        query=self.query(self.norm(hidden))
        if time_queries:
            time=torch.stack((leads.sign()*torch.log1p(leads.abs()),leads/leads.abs().amax(-1,keepdim=True).clamp_min(1)),dim=-1)
            query=query+self.time_query(time)[:,None]
        reads=[]
        for view in (0,1):
            reads.append(self._read(query,canonical.values,canonical.mask & (canonical.view_ids==view)))
        m,_=view_read(canonical,leads,2)
        memory=torch.stack((response.curve,response.dispersion,response.effective_count,
                            response.warp.sign()*torch.log1p(response.warp.abs()),
                            response.reference,response.reference_mask.to(hidden.dtype)),dim=-1)
        memory=m+self.memory_projection(torch.where(response.mask[...,None],memory,0.))
        reads.append(self._read(query,memory,response.mask))
        combined=(torch.stack(reads,dim=-2)*reliability.r[...,None]).sum(-2)
        return self.output(combined)


class FixedEvidenceForecaster(nn.Module):
    def __init__(self,base,model_config,fixed_postprocess=identity_postprocess):
        super().__init__()
        self.config=model_config if isinstance(model_config,ModelConfig) else ModelConfig(**model_config)
        if self.config.arm not in ARMS:raise ValueError('unknown current arm')
        if min(self.config.width,self.config.heads,self.config.u_dim,self.config.text_dim)<1 or self.config.width%self.config.heads:
            raise ValueError('positive dimensions and compatible attention heads required')
        self.arm=dict(ARMS[self.config.arm])
        self.backbone=base.backbone.requires_grad_(False).eval()
        identity=getattr(base,'fixed_evidence_identity',None)
        if identity is None:raise ValueError('authenticated numeric identity required')
        self.fixed_evidence_identity=dict(identity)
        self._base_hash=_weights_hash(self.backbone)
        self._base_config_hash=_digest(self.backbone.config.to_dict())
        self._base_versions=self._versions()
        d=self.backbone.model_dim;w=self.config.width
        self.relations=SourceRelations(text_dim=self.config.text_dim,width=w,heads=self.config.heads,
                                       score_dim=self.config.score_dim)
        self.response=ResponseTransfer(hidden_dim=d,evidence_dim=w,width=w)
        self.reliability=EvidenceReliability(hidden_dim=d,evidence_dim=w,width=w,u_dim=self.config.u_dim)
        self.fusion=FutureEvidenceFusion(d,w,self.config.heads)
        self.readout=SharedReadout(self.backbone.chronos_config.quantiles,u_dim=self.config.u_dim,fixed_postprocess=fixed_postprocess)
        self._postprocess_hash=_postprocess_identity(fixed_postprocess)
        if not self.arm['A']:
            for layer in (self.relations.norm,self.relations.qkv,self.relations.output):layer.requires_grad_(False)
            self.relations.relation_bias.requires_grad_(False)
        for name,module in (('B',self.response),('C',self.reliability),('F',self.fusion),('U',self.readout.interval)):
            if not self.arm[name]:module.requires_grad_(False)
        if not self.arm['time']:self.fusion.time_query.requires_grad_(False)
        if not self.arm['F']:self.relations.requires_grad_(False)

    def _versions(self):
        return tuple((name,p._version,p.requires_grad) for name,p in self.backbone.named_parameters())

    def train(self,mode=True):
        super().train(mode);self.backbone.eval();return self

    def _check_cache(self,evidence,cache):
        if evidence.score_values.shape!=(*evidence.target_mask.shape,self.config.score_dim):
            raise ValueError('score shape differs from configured native score dimension')
        native_cache(cache)  # Structural/finite/frozen feature validation.
        if self._versions()!=self._base_versions:raise ValueError('frozen backbone changed after binding')
        if _postprocess_identity(self.readout.fixed_postprocess)!=self._postprocess_hash:
            raise ValueError('fixed postprocess changed after binding')
        parts=cache.identity['key_parts'];identity=parts['model_identity']
        if any(identity.get(k)!=v for k,v in self.fixed_evidence_identity.items()) or identity['weights_sha256']!=self._base_hash or identity['config_sha256']!=self._base_config_hash:
            raise ValueError('numeric cache model identity mismatch')
        clean=torch.where(evidence.context_mask,evidence.context,0.)
        current=dict(snapshot=_plain(evidence.identity),context_sha256=_tensor_hash(clean),
            mask_sha256=_tensor_hash(evidence.context_mask),history_sha256=_tensor_hash(evidence.history_times),
            history_mask_sha256=_tensor_hash(evidence.history_mask),
            target_times_sha256=_tensor_hash(evidence.target_times),target_mask_sha256=_tensor_hash(evidence.target_mask))
        if _canonical(current)!=_canonical(parts['evidence_identity']):raise ValueError('numeric cache input identity mismatch')
        group=parts['group_identity']
        if tuple(group['record_ids'])!=evidence.record_ids or _plain(group['variable_ids'])!=[list(x) for x in evidence.variable_ids] or _plain(group['group_ids'])!=evidence.group_ids.cpu().tolist():
            raise ValueError('numeric cache complete group identity mismatch')
        positions=native_target_positions(evidence)
        if _plain(group['native_target_positions'])!=position_rows(positions,evidence.target_mask):
            raise ValueError('numeric cache native target positions mismatch')
        if cache.hidden.device!=next(self.backbone.parameters()).device:raise ValueError('move cache to the model device explicitly')
        return positions

    def forward(self,evidence,cache,*,drop_views=(),disable_interval=False):
        positions=self._check_cache(evidence,cache)
        if not set(drop_views)<=set('ESM'):raise ValueError('unknown dropped evidence view')
        # These inference probes change only the new input path, never the
        # original evidence passed to an existing fixed calibration function.
        changes={}
        if 'E' in drop_views:changes['text_mask']=torch.zeros_like(evidence.text_mask)
        if 'S' in drop_views:changes['score_status']=torch.zeros_like(evidence.score_status)
        if 'M' in drop_views:changes['memory_mask']=torch.zeros_like(evidence.memory_mask)
        working=replace(evidence,**changes) if changes else evidence
        b,v,p,d=cache.hidden.shape;t=evidence.target_times.shape[-1];size=self.backbone.chronos_config.output_patch_size
        if int(positions.max())>=p*size:raise ValueError('cached patch count does not cover requested native targets')
        device,dtype=cache.hidden.device,cache.hidden.dtype
        leads=evidence.lead_hours.to(device=device,dtype=dtype)
        target_mask=evidence.target_mask.to(device)[:,None].expand(b,v,t)
        source_mask=torch.zeros(b,v,t,3,dtype=torch.bool,device=device)
        advice=cache.hidden.new_zeros(b,v,t,2);advice_mask=torch.zeros_like(advice,dtype=torch.bool)
        u=cache.hidden.new_zeros(b,v,t,self.config.u_dim);delta=torch.zeros_like(cache.hidden)
        if self.arm['F']:
            canonical=self.relations(working,canonicalize=self.arm['A'],learned=self.arm['A'])
            response=self.response(cache.hidden,canonical,working,leads,identity=not self.arm['B'])
            # Padded query times often contain zero, which is a valid memory
            # lead. They must not become additional keys for real predictions.
            response=replace(response,mask=response.mask & evidence.target_mask.to(device),
                             reference_mask=response.reference_mask & evidence.target_mask.to(device))
            points=select_native_points(cache.hidden.transpose(-1,-2),positions//size).transpose(-1,-2)
            if self.arm['C']:
                baseline=select_native_points(decode_native_quantiles(self.backbone,cache.hidden,cache),positions)[...,self.readout.levels.index(.5),:].detach()
                ref=torch.stack((working.score_reference.to(device=device,dtype=dtype),response.reference),dim=-1)
                refmask=torch.stack((working.reference_mask.to(device),response.reference_mask),dim=-1)
                reliability=self.reliability(points,canonical,response,leads,ref[:,None].expand(b,v,t,2),
                    refmask[:,None].expand(b,v,t,2),baseline=baseline,scale=cache.scale,target_mask=target_mask)
            else:
                # Equal available-view weights, no advice supervision and no U.
                masks=[view_read(canonical,leads,view)[1] for view in (0,1)]+[response.mask]
                source_mask=torch.stack(masks,dim=-1)[:,None].expand(b,v,t,3)&target_mask[...,None]
                r=source_mask.to(dtype);r=r/r.sum(-1,keepdim=True).clamp_min(1)
                reliability=ReliabilityOutput(advice,advice_mask,r,u,source_mask,
                    cache.hidden.new_zeros(b,v,t),torch.zeros(b,v,t,dtype=torch.bool,device=device))
            source_mask=reliability.source_mask;advice=reliability.advice;advice_mask=reliability.advice_mask;u=reliability.u
            point_update=self.fusion(points,canonical,response,leads,reliability,time_queries=self.arm['time'])
            delta=points_to_patches(point_update,target_mask,patch_size=size,num_patches=p,point_indices=positions)
        quantiles=select_native_points(decode_native_quantiles(self.backbone,cache.hidden+delta,cache),positions)
        read=self.readout(quantiles,u,use_interval=self.arm['U'] and not disable_interval,
            mask=target_mask,support=source_mask.any(-1),context=evidence)
        diagnostics=dict(arm=self.config.arm,source_mask=source_mask.detach(),
            active_new_sources=int(source_mask.sum()),delta_hidden_max=float(delta.detach().abs().max()),
            ordering_correction_count=read.correction_count,ordering_correction_max=read.correction_max,
            advice_loss_enabled=self.arm['C'],fixed_postprocess_revision=self.fixed_evidence_identity['postprocess_revision'])
        return ForecastOutput(read.quantiles,read.median,advice,advice_mask,diagnostics,evidence.record_ids)

    def parameter_report(self):
        buckets={key:[] for key in ('base','inputs','A','B','C','F','U')}
        for name,p in self.named_parameters():
            if name.startswith('backbone.'):key='base'
            elif name.startswith('relations.'):
                key='A' if name.split('.')[1] in ('norm','qkv','output','relation_bias') else 'inputs'
            elif name.startswith('response.'):key='B'
            elif name.startswith('reliability.'):key='C'
            elif name.startswith('fusion.'):key='F'
            elif name.startswith('readout.interval.'):key='U'
            else:key='base'  # Fixed branch-specific postprocessor, if parameterized.
            buckets[key].append(p)
        result={key:dict(total=sum(p.numel() for p in ps),trainable=sum(p.numel() for p in ps if p.requires_grad)) for key,ps in buckets.items()}
        result['baseline_trainable']=sum(v['trainable'] for v in result.values()) if self.config.arm in ('ORDINARY_ESM','TIME_ESM') else 0
        return result

    def save_adapter(self,path):
        if self._versions()!=self._base_versions:raise ValueError('frozen backbone changed')
        if _postprocess_identity(self.readout.fixed_postprocess)!=self._postprocess_hash:raise ValueError('fixed postprocess changed')
        state={k:v.detach().cpu() for k,v in self.state_dict().items() if not k.startswith(('backbone.','readout.fixed_postprocess.'))}
        payload=dict(schema='fixed-evidence-adapter-v1',config=asdict(self.config),numeric_identity=self.fixed_evidence_identity,
                     weights_sha256=self._base_hash,config_sha256=self._base_config_hash,
                     postprocess_sha256=self._postprocess_hash,state=state)
        with Path(path).open('xb') as stream:torch.save(payload,stream)

    @classmethod
    def load_adapter(cls,base,path,*,fixed_postprocess=identity_postprocess):
        payload=torch.load(Path(path),map_location='cpu',weights_only=True)
        if payload['schema']!='fixed-evidence-adapter-v1':raise ValueError('adapter schema mismatch')
        model=cls(base,payload['config'],fixed_postprocess=fixed_postprocess)
        if payload.get('postprocess_sha256')!=model._postprocess_hash:raise ValueError('adapter fixed postprocess mismatch')
        if payload['numeric_identity']!=model.fixed_evidence_identity or payload['weights_sha256']!=model._base_hash or payload['config_sha256']!=model._base_config_hash:
            raise ValueError('adapter upstream identity mismatch')
        expected={k for k in model.state_dict() if not k.startswith(('backbone.','readout.fixed_postprocess.'))}
        if set(payload['state'])!=expected:raise ValueError('adapter state membership mismatch')
        model.load_state_dict(payload['state'],strict=False)
        return model
