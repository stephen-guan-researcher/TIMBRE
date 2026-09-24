"""B: bounded amplitude and monotone, support-preserving time adaptation."""
from __future__ import annotations

import math

import torch
from torch import nn

from .types import ResponseView


def _curve(times, values, mask, dispersion, count):
    """Validate/canonicalize duplicate physical times without bridging gaps."""
    if times.ndim!=1 or values.shape!=times.shape or mask.shape!=times.shape or dispersion.shape!=times.shape or count.shape!=times.shape:
        raise ValueError('memory curve shape mismatch')
    if mask.dtype!=torch.bool or not torch.isfinite(times).all() or (times.diff()<0).any():
        raise ValueError('memory times must be finite and sorted, mask boolean')
    fields=torch.stack((values,dispersion,count),dim=-1)
    fields=torch.where(mask[:,None],fields,0.)
    if not torch.isfinite(fields).all():raise ValueError('nonfinite supported memory')
    keep=[]
    for i in range(len(times)):
        if keep and times[i]==times[keep[-1]]:
            j=keep[-1]
            if mask[i]!=mask[j] or not torch.equal(fields[i],fields[j]):
                raise ValueError('duplicate memory times disagree on value/statistics/support')
        else:keep.append(i)
    return times[keep],fields[keep],mask[keep]


def _interpolate(times, fields, mask, query):
    if not len(times):
        return fields.new_zeros(query.shape[0],3),torch.zeros_like(query,dtype=torch.bool)
    right=torch.searchsorted(times.contiguous(),query.contiguous())
    at=right.clamp(max=len(times)-1)
    exact=(right<len(times)) & (times[at]==query)
    left=(right-1).clamp(min=0,max=len(times)-1)
    in_range=(query>=times[0]) & (query<=times[-1])
    valid=in_range & torch.where(exact,mask[at],mask[left]&mask[at])
    distance=times[at]-times[left]
    # A single or exact point is supported even adjacent to a missing point.
    mix=(query-times[left])/distance.clamp_min(1e-6)
    interpolated=(1-mix[:,None])*fields[left]+mix[:,None]*fields[at]
    result=torch.where(exact[:,None],fields[at],interpolated)
    return torch.where(valid[:,None],result,0.),valid


class ResponseTransfer(nn.Module):
    def __init__(self, *, hidden_dim, evidence_dim, width=64):
        super().__init__()
        condition=hidden_dim+evidence_dim
        self.clock=nn.Linear(condition,2)
        self.amplitude_head=nn.Sequential(nn.Linear(condition+1,width),nn.GELU(),nn.Linear(width,1))
        nn.init.zeros_(self.clock.weight);nn.init.zeros_(self.clock.bias)
        nn.init.zeros_(self.amplitude_head[-1].weight);nn.init.zeros_(self.amplitude_head[-1].bias)

    def forward(self, hidden, canonical, memory, leads, *, identity=False):
        if hidden.ndim!=4 or hidden.shape[0]!=leads.shape[0] or leads.ndim!=2:
            raise ValueError('hidden [B,V,P,D] and leads [B,T] required')
        device,dtype=hidden.device,hidden.dtype
        leads=leads.to(device=device,dtype=dtype)
        if not torch.isfinite(hidden).all() or not torch.isfinite(leads).all():
            raise ValueError('nonfinite conditioning or physical leads')
        clean=torch.where(canonical.mask[...,None],canonical.values,0.)
        pooled=clean.sum(1)/canonical.mask.sum(1,keepdim=True).clamp_min(1)
        condition=torch.cat((hidden.mean((1,2)),pooled),dim=-1)
        z=self.clock(condition)
        alpha=torch.exp(math.log(2.)*torch.tanh(z[:,0]))
        curves=[];maxima=[];references=[]
        for b in range(hidden.shape[0]):
            n=len(memory.memory_receipts[b]['hours'])
            row=_curve(memory.memory_times[b,:n].to(device=device,dtype=dtype),
                memory.memory[b,:n].detach().to(device=device,dtype=dtype),memory.memory_mask[b,:n].to(device),
                memory.dispersion[b,:n].detach().to(device=device,dtype=dtype),
                memory.effective_count[b,:n].detach().to(device=device,dtype=dtype))
            curves.append(row)
            reference=memory.memory_reference[b,:n].detach().to(device=device,dtype=dtype)
            references.append(_curve(memory.memory_times[b,:n].to(device=device,dtype=dtype),reference,
                memory.memory_reference_mask[b,:n].to(device),torch.zeros_like(reference),torch.zeros_like(reference)))
            maxima.append(torch.where(row[2],row[0],0.).max() if n else leads.new_zeros(()))
        max_lead=torch.stack(maxima)
        beta=.25*max_lead*torch.tanh(z[:,1])
        warp=alpha[:,None]*leads+beta[:,None]
        time=(leads/(max_lead[:,None].clamp_min(1.)))[...,None]
        amp=2*torch.sigmoid(self.amplitude_head(torch.cat((condition[:,None,:].expand(-1,leads.shape[1],-1),time),dim=-1)).squeeze(-1))
        if identity:
            alpha=torch.ones_like(alpha);beta=torch.zeros_like(beta);warp=leads;amp=torch.ones_like(amp)
        values=[];masks=[];ref_values=[];ref_masks=[]
        for b,(times,fields,mask) in enumerate(curves):
            value,valid=_interpolate(times,fields,mask,warp[b]);values.append(value);masks.append(valid)
            rt,rv,rm=references[b]
            ref,ref_mask=_interpolate(rt,rv,rm,warp[b]);ref_values.append(ref[:,0]);ref_masks.append(ref_mask)
        fields=torch.stack(values);valid=torch.stack(masks)
        curve=torch.where(valid,amp*fields[...,0],0.)
        if not torch.isfinite(curve).all():raise ValueError('nonfinite adapted response')
        return ResponseView(curve,valid,fields[...,1],fields[...,2],warp,amp,alpha,beta,
                            torch.stack(ref_values),torch.stack(ref_masks))
