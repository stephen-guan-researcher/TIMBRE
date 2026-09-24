"""Shared fixed postprocessing, median-anchored ordering and bounded U tails."""
from __future__ import annotations

import math

import torch
from torch import nn

from .types import ReadoutOutput


def validate_levels(levels):
    levels=tuple(float(x) for x in levels)
    if not levels or any(not math.isfinite(x) or not 0<x<1 for x in levels) or tuple(sorted(set(levels)))!=levels or .5 not in levels:
        raise ValueError('unique increasing quantile levels including 0.5 required')
    return levels


def _clean(q,levels,mask):
    if q.ndim!=4 or q.shape[-2]!=len(levels) or not q.is_floating_point():
        raise ValueError('quantiles [B,V,Q,T] with matching levels required')
    if mask is None:mask=torch.ones(q.shape[:2]+q.shape[-1:],device=q.device,dtype=torch.bool)
    if mask.dtype!=torch.bool or mask.shape!=q.shape[:2]+q.shape[-1:]:
        raise ValueError('quantile mask shape/dtype mismatch')
    clean=torch.where(mask.unsqueeze(-2),q,0.)
    if not torch.isfinite(clean).all():raise ValueError('nonfinite visible quantiles')
    return clean,mask


def ordered_quantiles(q,levels,*,mask=None):
    levels=validate_levels(levels);q,mask=_clean(q,levels,mask);index=levels.index(.5)
    median=q[...,index:index+1,:]
    lower=torch.minimum(q[...,:index,:],median).sort(dim=-2).values
    upper=torch.maximum(q[...,index+1:,:],median).sort(dim=-2).values
    return torch.cat((lower,median,upper),dim=-2)


class IntervalReadout(nn.Module):
    def __init__(self,levels,*,u_dim):
        super().__init__();self.levels=validate_levels(levels)
        self.projection=nn.Linear(u_dim,2)
        nn.init.zeros_(self.projection.weight);nn.init.zeros_(self.projection.bias)

    def scales(self,u):
        return torch.exp(math.log(2.)*torch.tanh(self.projection(u)))

    def forward(self,q,u,*,mask=None,support=None):
        q,mask=_clean(q,self.levels,mask)
        if u.shape[:-1]!=mask.shape or u.shape[-1]!=self.projection.in_features:
            raise ValueError('interval condition must have shape [B,V,T,U]')
        support=mask if support is None else support
        if support.shape!=mask.shape or support.dtype!=torch.bool:
            raise ValueError('interval support mask mismatch')
        clean=torch.where((mask&support)[...,None],u,0.)
        if not torch.isfinite(clean).all():raise ValueError('nonfinite visible interval condition')
        if (q.diff(dim=-2)<0).any():raise ValueError('interval readout requires ordered quantiles')
        scales=self.scales(clean)
        scales=torch.where((mask&support)[...,None],scales,1.)
        index=self.levels.index(.5);median=q[...,index:index+1,:]
        lower=scales[...,0].unsqueeze(-2);upper=scales[...,1].unsqueeze(-2)
        levels=q.new_tensor(self.levels).view(1,1,-1,1)
        scale=torch.where(levels<.5,lower,torch.where(levels>.5,upper,1.))
        # Algebraically m + scale*(q-m), but exact identity at scale==1.
        out=q+(scale-1.)*(q-median)
        if not torch.isfinite(out).all():raise ValueError('nonfinite interval output')
        return out


def identity_postprocess(q,*,context=None):
    return q


class SharedReadout(nn.Module):
    def __init__(self,levels,*,u_dim,fixed_postprocess=identity_postprocess):
        super().__init__();self.levels=validate_levels(levels)
        self.fixed_postprocess=fixed_postprocess
        if isinstance(fixed_postprocess,nn.Module):fixed_postprocess.requires_grad_(False).eval()
        self.interval=IntervalReadout(self.levels,u_dim=u_dim)

    def train(self,mode=True):
        super().train(mode)
        if isinstance(self.fixed_postprocess,nn.Module):self.fixed_postprocess.eval()
        return self

    def forward(self,q,u=None,*,use_interval=True,mask=None,support=None,context=None):
        clean,mask=_clean(q,self.levels,mask)
        fixed=self.fixed_postprocess(clean,context=context)
        fixed,_=_clean(fixed,self.levels,mask)
        ordered=ordered_quantiles(fixed,self.levels,mask=mask)
        correction=(ordered-fixed).abs()
        result=self.interval(ordered,u,mask=mask,support=support) if use_interval else ordered
        return ReadoutOutput(result,result[...,self.levels.index(.5),:],
            int((correction>0).sum()),float(correction.detach().max()) if correction.numel() else 0.)
