"""C: separately supervised target-space advice, then E/S/M reliability.

Raw score and historical response values are never subtracted. Only advice
expressed in the same current target units is used to compute disagreement.
"""
from __future__ import annotations

import torch
from torch import nn

from .types import ReliabilityOutput


def view_read(canonical,leads,view,*,match_time=False):
    mask=canonical.mask & (canonical.view_ids==view)
    selection=mask[:,None,:].expand(-1,leads.shape[1],-1)
    if match_time:selection=selection & (canonical.times[:,None,:]==leads[:,:,None])
    weights=selection.to(canonical.values.dtype)
    weights=weights/weights.sum(-1,keepdim=True).clamp_min(1)
    return weights@torch.where(canonical.mask[...,None],canonical.values,0.),selection.any(-1)


def _mlp(inputs,width,outputs):
    return nn.Sequential(nn.Linear(inputs,width),nn.GELU(),nn.Linear(width,outputs))


class EvidenceReliability(nn.Module):
    def __init__(self,*,hidden_dim,evidence_dim,width=128,u_dim=16):
        super().__init__()
        self.score_advice=_mlp(hidden_dim+evidence_dim+3,width,1)
        self.memory_advice=_mlp(hidden_dim+evidence_dim+6,width,1)
        # H, E context, two same-space residuals, their difference and support,
        # E/S/M masks, original reference masks, dispersion and effective count.
        inputs=hidden_dim+evidence_dim+11
        self.reliability=_mlp(inputs,width,3)
        self.uncertainty=_mlp(inputs,width,u_dim)

    def forward(self,hidden,evidence,response,leads,reference,reference_mask,*,baseline,scale,target_mask=None):
        if hidden.ndim!=4:raise ValueError('per-target hidden [B,V,T,D] required')
        b,v,t,_=hidden.shape;device,dtype=hidden.device,hidden.dtype
        leads=leads.to(device=device,dtype=dtype)
        if leads.shape!=(b,t) or baseline.shape!=(b,v,t) or reference.shape!=(b,v,t,2) or reference_mask.shape!=reference.shape or reference_mask.dtype!=torch.bool:
            raise ValueError('reliability lead/baseline/reference shapes mismatch')
        target_mask=torch.ones((b,v,t),dtype=torch.bool,device=device) if target_mask is None else target_mask
        if target_mask.shape!=(b,v,t) or target_mask.dtype!=torch.bool:raise ValueError('target mask mismatch')
        hidden=torch.where(target_mask[...,None],hidden,0.)
        baseline=torch.where(target_mask,baseline.detach(),0.)
        scale=scale.detach().to(device=device,dtype=dtype).expand(b,v,t)
        refmask=reference_mask.to(device)&target_mask[...,None]
        reference=torch.where(refmask,reference.detach().to(device=device,dtype=dtype),0.)
        if any(not torch.isfinite(x).all() for x in (hidden,baseline,scale,reference,leads)) or not (scale>0).all():
            raise ValueError('nonfinite visible reliability input or nonpositive numeric scale')
        if response.curve.shape!=(b,t) or response.mask.shape!=(b,t):raise ValueError('response time shape mismatch')
        def expand(x):return x[:,None].expand(-1,v,*x.shape[1:])
        e,emask=view_read(evidence,leads,0)
        s,smask=view_read(evidence,leads,1,match_time=True)
        m,_=view_read(evidence,leads,2)
        emask=expand(emask)&target_mask;smask=expand(smask)&target_mask
        mmask=expand(response.mask)&target_mask
        sources=torch.stack((emask,smask,mmask),dim=-1)
        time=expand(leads.sign()*torch.log1p(leads.abs()))[...,None]
        ref_delta=torch.where(refmask,(reference-baseline[...,None])/scale[...,None],0.)
        sf=torch.cat((hidden,expand(s),time,ref_delta[...,:1],refmask[...,:1].to(dtype)),dim=-1)
        curve=torch.where(mmask,expand(response.curve),0.)/scale
        dispersion=torch.where(mmask,expand(response.dispersion),0.)/scale
        count=torch.where(mmask,expand(response.effective_count),0.)
        if any(not torch.isfinite(x).all() for x in (sf,curve,dispersion,count)):
            raise ValueError('nonfinite visible source evidence')
        mf=torch.cat((hidden,expand(m),time,ref_delta[...,1:],refmask[...,1:].to(dtype),
                      torch.stack((curve,dispersion,count),dim=-1)),dim=-1)
        ds=self.score_advice(sf).squeeze(-1);dm=self.memory_advice(mf).squeeze(-1)
        advice_mask=torch.stack((smask,mmask),dim=-1)
        residual=torch.where(advice_mask,torch.stack((ds,dm),dim=-1),0.)
        advice=torch.where(advice_mask,baseline[...,None]+scale[...,None]*residual,0.)
        both=smask&mmask
        disagreement=torch.where(both,(advice[...,0]-advice[...,1]).abs(),0.)
        features=torch.cat((hidden,expand(e),residual,(disagreement/scale)[...,None],both[...,None].to(dtype),
                            sources.to(dtype),refmask.to(dtype),dispersion[...,None],count[...,None]),dim=-1)
        logits=self.reliability(features)
        weights=logits.masked_fill(~sources,torch.finfo(dtype).min).softmax(-1)*sources
        weights=weights/weights.sum(-1,keepdim=True).clamp_min(torch.finfo(dtype).eps)
        u=torch.where(sources.any(-1)[...,None],self.uncertainty(features),0.)
        if any(not torch.isfinite(x).all() for x in (advice,weights,u)):
            raise ValueError('nonfinite reliability output')
        return ReliabilityOutput(advice,advice_mask,weights,u,sources,disagreement,both)
