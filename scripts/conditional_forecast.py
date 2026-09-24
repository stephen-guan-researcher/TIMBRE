"""Fixed numerical/text/impact/case architecture with gated quantile correction.

This module performs no I/O and never loads targets. The numerical backbone and
Qwen feature caches are supplied by the caller. All quantiles share a positive
spread multiplier, preserving their input order and the exact initial forecast.
"""
from __future__ import annotations

import math
import torch
from torch import nn

from scripts.forecast_case_memory import ForecastCaseMemory


def quantile_js(base, adapted, levels, scale, bins=33):
    """JS between smoothed quantile-mixture bin masses, NOT quantile softmax.

    Quantile atoms have Voronoi probability weights on [0,1]. Logistic kernels
    smooth the empirical distribution. A common, detached base-defined support
    includes both unbounded tail bins. This is an explicitly approximate loss.
    """
    if base.shape != adapted.shape or base.ndim != 3:
        raise ValueError('Expected equal [batch, quantile, horizon] arrays')
    levels = torch.as_tensor(levels, device=base.device, dtype=base.dtype)
    if levels.numel() != base.shape[1] or not bool(torch.all(levels[1:] > levels[:-1])):
        raise ValueError('Quantile levels must be strictly increasing')
    mid=(levels[1:]+levels[:-1])*.5
    edges=torch.cat((levels.new_zeros(1),mid,levels.new_ones(1)))
    weights=edges[1:]-edges[:-1]
    sigma=scale.reshape(-1,1,1).clamp_min(1e-5)
    # Normalize first to keep stable kernels even for disparate physical units.
    center=base[:,base.shape[1]//2,:].detach()
    a=(base-center[:,None,:])/sigma
    b=(adapted-center[:,None,:])/sigma
    radius=(a.detach().abs().amax(dim=1)+2.).clamp_min(4.)
    grid=torch.linspace(-1.,1.,bins,device=base.device,dtype=base.dtype)
    support=radius[...,None]*grid
    def mass(x):
        delta=support[:,None,:,:]-x[:,:,:,None]
        cdf=(torch.sigmoid(delta/.15)*weights[None,:,None,None]).sum(dim=1)
        cdf=torch.cat((torch.zeros_like(cdf[...,:1]),cdf,torch.ones_like(cdf[...,:1])),dim=-1)
        p=(cdf[...,1:]-cdf[...,:-1]).clamp_min(1e-8)
        return p/p.sum(dim=-1,keepdim=True)
    p,q=mass(a),mass(b)
    m=.5*(p+q)
    return (.5*(p*(p.log()-m.log())+q*(q.log()-m.log())).sum(dim=-1)).mean().clamp_min(0.)


class ConditionalForecast(nn.Module):
    def __init__(self, hidden_dim=768, text_dim=5120, width=64, dropout=0., use_known_query=False):
        super().__init__()
        self.width=width
        self.numeric=nn.Sequential(nn.LayerNorm(hidden_dim),nn.Linear(hidden_dim,width))
        self.lead=nn.Sequential(nn.Linear(6,width),nn.GELU(),nn.Linear(width,width))
        self.text_key=nn.Linear(text_dim,width,bias=False)
        self.text_value=nn.Linear(text_dim,width,bias=False)
        self.score_projection=nn.Sequential(nn.Linear(14,width),nn.GELU())
        self.memory=ForecastCaseMemory(query_dim=width,match_dim=4,hidden_dim=max(16,width//2))
        self.fusion=nn.Sequential(nn.Linear(width*3+3,width),nn.GELU(),nn.Dropout(dropout))
        self.correction=nn.Sequential(nn.Linear(width,width),nn.GELU(),nn.Linear(width,3))
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)
        self.score_curve_projection=nn.Sequential(nn.Linear(3,width),nn.GELU())
        self.use_known_query=use_known_query
        self.known_projection=nn.Sequential(nn.Linear(3,width),nn.GELU()) if use_known_query else None

    def _lead_query(self, base_q, hidden, lead_days, scale, known=None, known_mask=None):
        """Align each lead to its Chronos-2 output patch of sixteen steps.

        The six lead features and all learned parameters are unchanged. If a
        caller supplies fewer patch states, later leads reuse the last state.
        """
        b,nq,h=base_q.shape
        if hidden.ndim!=3 or hidden.shape[0]!=b or hidden.shape[1]<1:
            raise ValueError('Expected hidden states [batch, nonempty patches, width]')
        s=scale.reshape(b,1).clamp_min(1e-5)
        median=base_q[:,nq//2]
        position=torch.linspace(0.,1.,h,device=base_q.device)[None,:].expand(b,h)
        numeric_features=torch.stack(((median-median[:,:1])/s,
            (base_q[:,-1]-base_q[:,0])/s,torch.log1p(lead_days.clamp_min(0.))/8.,
            position,torch.sin(position*math.pi),torch.cos(position*math.pi)),dim=-1)
        patch_index=(torch.arange(h,device=hidden.device)//16).clamp_max(hidden.shape[1]-1)
        numeric_state=self.numeric(hidden).index_select(1,patch_index)
        query=numeric_state+self.lead(numeric_features)
        if self.use_known_query and known is not None:
            if known.shape != (b,h) or known_mask is None or known_mask.shape != (b,h):
                raise ValueError('Known numerical covariate and mask must match forecast horizon')
            value=torch.where(known_mask,known,median)
            features=torch.stack((((value-median)/s).clamp(-10.,10.),
                ((value-median[:,:1])/s).clamp(-10.,10.),known_mask.to(base_q.dtype)),dim=-1)
            query=query+self.known_projection(features)*known_mask[...,None]
        return query

    def forward(self, base_q, hidden, text, text_mask, scores, score_mask,
                lead_days, scale, case_residuals, case_match, case_mask,
                mode='full', memory_mode='learned', score_curve=None, case_groups=None,
                known=None, known_mask=None):
        modes={'full','numeric','text','text_scores','text_memory'}
        if mode not in modes: raise ValueError(f'Invalid model mode {mode}')
        b,nq,h=base_q.shape
        s=scale.reshape(b,1).clamp_min(1e-5)
        median=base_q[:,nq//2]
        query=self._lead_query(base_q,hidden,lead_days,scale,known,known_mask)
        tm=text_mask if mode!='numeric' else torch.zeros_like(text_mask)
        safe_text=torch.where(tm[:,:,None],text,torch.zeros_like(text))
        safe_text=safe_text/(safe_text.square().mean(-1,keepdim=True)+1e-6).sqrt()
        if text.shape[1]:
            key,val=self.text_key(safe_text),self.text_value(safe_text)
            logits=torch.einsum('bhd,btd->bht',query,key)/math.sqrt(self.width)
            logits=logits.masked_fill(~tm[:,None,:],-1e4)
            attention=torch.softmax(logits,dim=-1)*tm[:,None,:]
            attention=attention/attention.sum(-1,keepdim=True).clamp_min(1e-8)
            tc=torch.einsum('bht,btd->bhd',attention,val)
        else: tc=torch.zeros_like(query)
        sm=score_mask if mode in {'full','text_scores'} else torch.zeros_like(score_mask)
        safe_scores=torch.where(sm,scores,torch.zeros_like(scores))
        sc=self.score_projection(torch.cat((safe_scores,sm.float()),dim=-1))
        sc=sc*sm.any(-1,keepdim=True)
        sc=sc[:,None,:].expand(b,h,-1)
        if score_curve is not None and mode in {'full','text_scores'}:
            if score_curve.shape != (b,h,3):
                raise ValueError('Expected score/confidence/support for each forecast lead')
            supported=score_curve[...,2]>0
            safe_curve=torch.where(supported[...,None],score_curve,torch.zeros_like(score_curve))
            sc=sc+self.score_curve_projection(safe_curve)*supported[...,None]
        cm=case_mask if mode in {'full','text_memory'} else torch.zeros_like(case_mask)
        mem=self.memory(query,case_residuals,case_match,cm,mode=memory_mode,case_groups=case_groups)
        mf=torch.stack((mem['memory'],mem['dispersion'],torch.log1p(mem['effective_count'])),dim=-1)
        fused=self.fusion(torch.cat((query,tc,sc,mf),dim=-1))
        raw=self.correction(fused)
        gate=torch.sigmoid(raw[...,2])
        shift=gate*3.*torch.tanh(raw[...,0])
        spread=torch.exp(gate*.7*torch.tanh(raw[...,1]))
        q=median[:,None,:]+(base_q-median[:,None,:])*spread[:,None,:]+s[:,None,:]*shift[:,None,:]
        return dict(quantiles=q,gate=gate,shift=shift,spread=spread,**mem)


def forecast_loss(out, target, mask, scale, levels, base_q, js_weight=.01):
    """Masked scaled MAE + pinball and the explicit approximate JS penalty."""
    q=out['quantiles'];mask=mask.bool()
    target=torch.where(mask,target,torch.zeros_like(target))
    s=scale[:,None].clamp_min(1e-5)
    error=(target-q[:,q.shape[1]//2])/s
    point=(error.abs()*mask).sum()/mask.sum().clamp_min(1)
    e=(target[:,None,:]-q)/s[:,None,:]
    tau=torch.as_tensor(levels,device=q.device,dtype=q.dtype)[None,:,None]
    pin=(torch.maximum(tau*e,(tau-1)*e)*mask[:,None,:]).sum()/(mask.sum().clamp_min(1)*q.shape[1])
    stability=quantile_js(base_q,q,levels,scale) if js_weight else q.new_zeros(())
    total=point+.1*pin+js_weight*stability+1e-4*out['shift'].abs().mean()
    return total,dict(point=point.detach(),pinball=pin.detach(),js=stability.detach())
