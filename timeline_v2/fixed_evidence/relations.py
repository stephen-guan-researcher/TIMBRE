"""A: canonical document views and learned same/disjoint/unknown relations."""
from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F

from .cache import _tensor_hash
from .types import CanonicalEvidence


def source_relation_codes(source_sets):
    """0 shared known origin, 1 known-disjoint, 2 unknown (including self)."""
    n = len(source_sets)
    result = torch.full((n,n), 2, dtype=torch.long)
    for i, a in enumerate(source_sets):
        for j, b in enumerate(source_sets):
            if a is not None and b is not None:
                result[i,j] = 0 if set(a) & set(b) else 1
    return result


def _clean(values, mask, label):
    result = torch.where(mask, values, 0.)
    if not torch.isfinite(result).all():
        raise ValueError(f'nonfinite visible {label}')
    return result


def _time_feature(hours):
    return hours.sign() * torch.log1p(hours.abs())


class SourceRelations(nn.Module):
    """Canonicalize confirmed whole-document copies, never repeated tokens.

    Learned relation attention acts only on downstream representations. Raw
    score confidence, memory curves/weights and document tensors are unmodified.
    canonicalize=False and learned=False provide explicit simple controls.
    """
    def __init__(self, *, text_dim, width=128, heads=4, score_dim=4):
        super().__init__()
        if min(text_dim,width,heads)<1 or width % heads:
            raise ValueError('positive dimensions and width divisible by heads required')
        if type(score_dim) is not int or score_dim not in (2,4):
            raise ValueError('score dimension must describe native point or interval fields')
        self.score_dim=score_dim
        self.text_dim,self.width,self.heads = text_dim,width,heads
        self.text_projection=nn.Linear(text_dim,width)
        self.score_projection=nn.Linear(score_dim+7,width)
        self.memory_projection=nn.Linear(6,width)
        self.time_projection=nn.Linear(1,width,bias=False)
        self.view_embedding=nn.Embedding(3,width)
        self.norm=nn.LayerNorm(width)
        self.qkv=nn.Linear(width,width*3,bias=False)
        self.output=nn.Linear(width,width,bias=False)
        self.relation_bias=nn.Parameter(torch.zeros(3,heads))

    def forward(self, evidence, *, canonicalize=True, learned=True):
        device,dtype = self.text_projection.weight.device,self.text_projection.weight.dtype
        text=evidence.text.detach().to(device=device,dtype=dtype)
        text_mask=evidence.text_mask.to(device)
        if text.ndim!=3 or text.shape[-1]!=self.text_dim or text_mask.shape!=text.shape[:2] or text_mask.dtype!=torch.bool:
            raise ValueError('text shape/mask mismatch')
        text=_clean(text,text_mask[...,None],'text')
        score=evidence.score_values.detach().to(device=device,dtype=dtype)
        status=evidence.score_status.to(device)
        if score.shape!=(*status.shape,self.score_dim):
            raise ValueError('score shape differs from configured native score dimension')
        smask=((status==2)|(status==3)) & evidence.target_mask.to(device)
        score=_clean(score,smask[...,None],'score')
        srefmask=evidence.reference_mask.to(device)
        sref=_clean(evidence.score_reference.detach().to(device=device,dtype=dtype),srefmask,'reference')
        leads=evidence.lead_hours.to(device=device,dtype=dtype)
        memory_mask=evidence.memory_mask.to(device)
        mem=_clean(evidence.memory.detach().to(device=device,dtype=dtype),memory_mask,'memory')
        disp=_clean(evidence.dispersion.detach().to(device=device,dtype=dtype),memory_mask,'dispersion')
        count=_clean(evidence.effective_count.detach().to(device=device,dtype=dtype),memory_mask,'effective count')
        mtimes=evidence.memory_times.to(device=device,dtype=dtype)
        mrefmask=evidence.memory_reference_mask.to(device)
        mref=_clean(evidence.memory_reference.detach().to(device=device,dtype=dtype),mrefmask,'memory reference')
        projected_text=self.text_projection(text)
        projected_score=self.score_projection(torch.cat((score,F.one_hot(status,num_classes=4).to(dtype),
            sref[...,None],srefmask[...,None].to(dtype),_time_feature(leads)[...,None]),dim=-1))
        projected_memory=self.memory_projection(torch.stack((mem,disp,count,_time_feature(mtimes),mref,mrefmask.to(dtype)),dim=-1))
        rows=[]
        for b in range(text.shape[0]):
            values=[];masks=[];views=[];times=[];refs=[];ref_masks=[];sources=[]
            def append(value, mask, view, time, source, reference=None, ref_mask=False):
                values.append(value);masks.append(bool(mask));views.append(view);times.append(time)
                sources.append(source);refs.append(0. if reference is None else reference);ref_masks.append(bool(ref_mask))
            documents={}
            for index,doc in enumerate(evidence.document_ids[b]):
                if doc is not None:documents.setdefault(doc,[]).append(index)
            seen=set()
            for indices in documents.values():
                sets=[evidence.source_sets[b][j] for j in indices]
                clocks=evidence.available_at[b,indices]
                # Compare complete ordered representations and masks, not token
                # equality. A repeated word in one document is still two tokens.
                known=bool(sets) and all(s is not None and s==sets[0] for s in sets)
                key=(tuple(sorted(sets[0])),_tensor_hash(text[b,indices]),
                     _tensor_hash(text_mask[b,indices]),_tensor_hash(clocks)) if known else None
                if canonicalize and key is not None and key in seen:continue
                if key is not None:seen.add(key)
                for j in indices:
                    hour=((evidence.available_at[b,j]-evidence.origins[b])/3600).to(device=device,dtype=dtype)
                    append(projected_text[b,j],text_mask[b,j],0,hour,evidence.source_sets[b][j])
            for j in range(int(evidence.target_mask[b].sum())):
                append(projected_score[b,j],smask[b,j],1,leads[b,j],evidence.score_receipts[b]['source_set'],sref[b,j],srefmask[b,j])
            for j in range(len(evidence.memory_receipts[b]['hours'])):
                append(projected_memory[b,j],memory_mask[b,j],2,mtimes[b,j],evidence.memory_receipts[b]['source_set'],mref[b,j],mrefmask[b,j])
            rows.append((values,masks,views,times,refs,ref_masks,sources))
        n=max(1,max(len(row[0]) for row in rows));batch=len(rows)
        values=text.new_zeros(batch,n,self.width);mask=torch.zeros(batch,n,dtype=torch.bool,device=device)
        views=torch.full((batch,n),-1,dtype=torch.long,device=device);times=text.new_zeros(batch,n)
        refs=text.new_zeros(batch,n);ref_mask=mask.clone();source_sets=[]
        for b,(vs,ms,vi,ts,rs,rm,ss) in enumerate(rows):
            size=len(vs)
            if size:
                values[b,:size]=torch.stack(vs);mask[b,:size]=torch.tensor(ms,device=device)
                views[b,:size]=torch.tensor(vi,device=device)
                times[b,:size]=torch.stack([torch.as_tensor(t,device=device,dtype=dtype) for t in ts])
                refs[b,:size]=torch.stack([torch.as_tensor(r,device=device,dtype=dtype) for r in rs])
                ref_mask[b,:size]=torch.tensor(rm,device=device)
            source_sets.append(tuple(ss+[None]*(n-size)))
        codes=torch.stack([source_relation_codes(s) for s in source_sets]).to(device)
        values=values+self.view_embedding(views.clamp_min(0))+self.time_projection(_time_feature(times)[...,None])
        values=torch.where(mask[...,None],values,0.)
        if learned:
            size=self.width//self.heads
            q,k,v=self.qkv(self.norm(values)).reshape(batch,n,3,self.heads,size).permute(2,0,3,1,4).unbind(0)
            # Repeated indexed gathers accumulate bias gradients with unordered
            # atomics on MPS, even with deterministic_algorithms=True. The three
            # relation classes have an equivalent fixed dense selector whose
            # matrix reduction is reproducible on the verified CPU/MPS paths.
            relation_bias=F.one_hot(codes,num_classes=3).to(dtype)@self.relation_bias
            logits=q@k.transpose(-1,-2)/math.sqrt(size)+relation_bias.permute(0,3,1,2)
            valid=mask[:,None,None,:]
            weights=logits.masked_fill(~valid,torch.finfo(dtype).min).softmax(dim=-1)*valid
            weights=weights/weights.sum(dim=-1,keepdim=True).clamp_min(torch.finfo(dtype).eps)
            read=(weights@v).transpose(1,2).reshape(batch,n,self.width)
            values=values+self.output(read)
        values=torch.where(mask[...,None],values,0.)
        if not torch.isfinite(values).all():raise ValueError('nonfinite canonical evidence')
        return CanonicalEvidence(values,mask,tuple(source_sets),views,times,refs,ref_mask,codes)
