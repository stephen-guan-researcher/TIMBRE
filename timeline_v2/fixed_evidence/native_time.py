"""Map requested physical times onto the frozen model's dense native horizon.

The complete history grid, including missing observations, determines cadence.
Only a uniquely identified fixed interval or calendar-month grid is accepted;
ambiguous short histories fail closed rather than guessing a sampling rule.
No target values, text, scores or memory enter this mapping.
"""
from __future__ import annotations

import calendar
from datetime import datetime, timezone
import math

import torch


def _cadence(history):
    if len(history)<2 or any(not math.isfinite(x) for x in history):
        raise ValueError('at least two finite native history grid times required')
    delta=[b-a for a,b in zip(history,history[1:])]
    if min(delta)<=0: raise ValueError('history grid must be strictly increasing')
    candidates=[]
    if all(math.isclose(x,delta[0],rel_tol=0,abs_tol=1e-5) for x in delta):
        candidates.append(('fixed',delta[0],None))
    dates=[datetime.fromtimestamp(x,timezone.utc) for x in history]
    months=[d.year*12+d.month for d in dates]
    steps=[b-a for a,b in zip(months,months[1:])]
    clocks={(d.hour,d.minute,d.second,d.microsecond) for d in dates}
    if min(steps)>0 and len(set(steps))==1 and len(clocks)==1:
        for anchor in ('month_start','month_end'):
            if all(d.day==(1 if anchor=='month_start' else calendar.monthrange(d.year,d.month)[1]) for d in dates):
                candidates.append(('calendar',steps[0],anchor))
    if len(candidates)!=1: raise ValueError('unsupported or ambiguous native history cadence')
    return candidates[0]


def native_target_positions(evidence):
    """Zero-based native output positions [B,T]; padded queries carry inert zero."""
    ht,hm=evidence.history_times.detach().cpu(),evidence.history_mask.detach().cpu()
    tt,tm=evidence.target_times.detach().cpu(),evidence.target_mask.detach().cpu()
    if (ht.ndim!=2 or hm.shape!=ht.shape or hm.dtype!=torch.bool or tt.ndim!=2
            or tt.shape[0]!=ht.shape[0] or tm.shape!=tt.shape or tm.dtype!=torch.bool):
        raise ValueError('native history/target grid shapes and boolean masks required')
    if not torch.equal(hm,torch.arange(ht.shape[1])[None,:]>=ht.shape[1]-hm.sum(1)[:,None]):
        raise ValueError('history grid mask must retain every slot in a left-padded suffix')
    if not torch.equal(tm,torch.arange(tt.shape[1])[None,:]<tm.sum(1)[:,None]) or not tm.any(1).all():
        raise ValueError('target grid must have a nonempty right-padded prefix')
    positions=torch.zeros_like(tt,dtype=torch.long)
    for b in range(ht.shape[0]):
        history=ht[b,hm[b]].tolist();targets=tt[b,tm[b]].tolist()
        kind,step,anchor=_cadence(history);last=history[-1]
        if any(not math.isfinite(x) for x in targets) or targets!=sorted(set(targets)):
            raise ValueError('target times must be finite, unique and increasing')
        last_date=datetime.fromtimestamp(last,timezone.utc);indices=[]
        for target in targets:
            if target<=last: raise ValueError('target is not after native history end')
            if kind=='fixed':
                distance=target-last;steps=round(distance/step)
                if not math.isclose(steps*step,distance,rel_tol=0,abs_tol=1e-5):
                    raise ValueError('target is off native fixed grid')
            else:
                date=datetime.fromtimestamp(target,timezone.utc)
                months=(date.year-last_date.year)*12+date.month-last_date.month
                if (months%step or date.day!=(1 if anchor=='month_start' else calendar.monthrange(date.year,date.month)[1])
                        or date.time()!=last_date.time()):
                    raise ValueError('target is off native calendar grid')
                steps=months//step
            if not 1<=steps<=2**63-1: raise ValueError('native step outside valid range')
            indices.append(steps-1)
        positions[b,:len(indices)]=torch.tensor(indices,dtype=torch.long)
    return positions


def position_rows(positions, mask):
    return [row[valid].tolist() for row,valid in zip(positions.cpu(),mask.cpu())]


def select_native_points(values, positions):
    """Select [B,...,T] from [B,...,native steps], preserving autograd."""
    if (values.ndim<2 or positions.ndim!=2 or positions.shape[0]!=values.shape[0]
            or positions.dtype!=torch.long or (positions<0).any() or (positions>=values.shape[-1]).any()):
        raise ValueError('native positions exceed output geometry')
    shape=[len(positions)]+[1]*(values.ndim-2)+[positions.shape[1]]
    index=positions.to(values.device).reshape(shape).expand(*values.shape[:-1],positions.shape[1])
    return torch.gather(values,-1,index)
