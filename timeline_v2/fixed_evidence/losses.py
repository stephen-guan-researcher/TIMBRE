"""The fixed training objective. Future outcomes enter only at this boundary."""
from __future__ import annotations

import torch

from .readout import validate_levels


class NoValidTargetsError(ValueError):
    """The trainer must record and skip this minibatch, not optimize a fake zero."""
    def __init__(self, skipped_groups):
        self.skipped_groups=skipped_groups
        super().__init__(f'no valid targets; skip and record {skipped_groups} groups')


def _group_mean(values,mask):
    axes=tuple(range(1,values.ndim))
    counts=mask.sum(axes);valid=counts>0
    if not valid.any():
        return values.sum()*0.,0
    per_group=torch.where(mask,values,0.).sum(axes)/counts.clamp_min(1)
    return per_group[valid].mean(),int(valid.sum())


def loss_components(out,targets,scales,config):
    """Return differentiable terms plus group counts for the training receipt.

    Advice averages over groups with both targets and supported advice. A group
    with no advice is absent from that auxiliary mean, not an artificial zero.
    Completely unlabelled groups are absent from every objective term.
    `scales` must be the fixed history-derived [B,V,1] scale, never target-derived.
    """
    if set(config)!={'levels'}:
        raise ValueError('loss config requires only levels; weights are fixed at 1, 1, 0.1')
    levels=validate_levels(config['levels']);q=out.quantiles
    if q.ndim!=4 or not q.is_floating_point() or not all(q.shape):
        raise ValueError('quantiles require nonempty floating [B,V,Q,T]')
    b,v,nq,t=q.shape
    if nq!=len(levels):raise ValueError('quantile level count mismatch')
    shape=(b,v,t)
    if (targets.values.shape!=shape or targets.mask.shape!=shape or targets.mask.dtype!=torch.bool
            or out.median.shape!=shape):
        raise ValueError('target/median shapes or mask dtype differ')
    if (out.record_ids!=targets.record_ids or len(out.record_ids)!=b
            or len(set(out.record_ids))!=b):
        raise ValueError('prediction and target record identities differ')
    if (scales.shape!=(b,v,1) or not scales.is_floating_point() or scales.requires_grad
            or not torch.isfinite(scales).all() or not (scales>0).all()):
        raise ValueError('fixed positive finite history scale [B,V,1] required')
    if (out.source_advice.shape!=(*shape,2) or out.advice_mask.shape!=(*shape,2)
            or out.advice_mask.dtype!=torch.bool):
        raise ValueError('S/M advice and masks require [B,V,T,2]')
    enabled=out.diagnostics.get('advice_loss_enabled')
    if type(enabled) is not bool:raise ValueError('explicit advice_loss_enabled flag required')
    mask=targets.mask.to(q.device)
    valid_groups=mask.flatten(1).any(1)
    if not valid_groups.any():raise NoValidTargetsError(b)
    scale=scales.detach().to(device=q.device,dtype=q.dtype)
    if not torch.isfinite(scale).all() or not (scale>0).all():
        raise ValueError('scale is not finite/positive in prediction dtype')
    y=torch.where(mask,targets.values.detach().to(device=q.device,dtype=q.dtype),0.)
    clean_q=torch.where(mask.unsqueeze(-2),q,0.)
    median=torch.where(mask,out.median.to(q.device),0.)
    if not torch.isfinite(y).all() or not torch.isfinite(clean_q).all() or not torch.isfinite(median).all():
        raise ValueError('visible targets and predictions must be finite')
    if not torch.equal(median,clean_q[:,:,levels.index(.5)]):
        raise ValueError('median must match the 0.5 quantile')
    error=(y.unsqueeze(-2)-clean_q)/scale.unsqueeze(-2)
    tau=q.new_tensor(levels).reshape(1,1,nq,1)
    pinball,count=_group_mean(torch.maximum(tau*error,(tau-1.)*error),
                             mask.unsqueeze(-2).expand_as(q))
    point,_=_group_mean(((y-median)/scale).abs(),mask)
    advice=point*0.;advice_groups=0
    if enabled:
        advice_mask=out.advice_mask.to(q.device)&mask.unsqueeze(-1)
        prediction=torch.where(advice_mask,out.source_advice.to(q.device),0.)
        if not torch.isfinite(prediction).all():raise ValueError('visible advice must be finite')
        error=torch.where(advice_mask,(prediction-y.unsqueeze(-1))/scale.unsqueeze(-1),0.)
        advice,advice_groups=_group_mean(error.abs(),advice_mask)
    loss=point+pinball+.1*advice
    if not torch.isfinite(loss):raise ValueError('nonfinite loss after history normalization')
    return dict(loss=loss,median=point,pinball=pinball,advice=advice,valid_groups=count,
                skipped_groups=b-count,advice_groups=advice_groups)


def forecast_loss(out,targets,scales,config):
    return loss_components(out,targets,scales,config)['loss']
