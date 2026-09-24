"""Small runtime boundaries for the fixed reading diagnostic."""
import numpy as np
import torch


def active_normalized(hidden,mask):
    if hidden.ndim!=3 or mask.shape!=hidden.shape[:2] or mask.dtype!=torch.bool or not mask.any(1).all():
        raise ValueError('Invalid token extraction layout')
    result=[]
    for row,valid in zip(hidden,mask):
        values=row[valid].float()
        norm=torch.linalg.vector_norm(values,dim=-1,keepdim=True)
        if not torch.isfinite(values).all() or not (norm>0).all():raise ValueError('Invalid active vector')
        result.append((values/norm).cpu().numpy())
    return result


def pack(hidden,offsets,indices,arm):
    offsets=np.asarray(offsets);indices=np.asarray(indices)
    if (hidden.ndim!=2 or offsets.ndim!=1 or len(offsets)<2 or offsets[0]!=0 or offsets[-1]!=len(hidden)
        or not np.issubdtype(offsets.dtype,np.integer) or not (np.diff(offsets)>0).all()
        or indices.ndim!=1 or not len(indices) or not np.issubdtype(indices.dtype,np.integer)
        or indices.min()<0 or indices.max()>=len(offsets)-1):raise ValueError('Invalid ragged cache layout')
    if arm=='pool':
        return np.asarray(hidden[offsets[indices+1]-1],np.float32)[:,None],np.ones((len(indices),1),bool)
    if arm!='tokens':raise ValueError('Unknown representation arm')
    lengths=offsets[indices+1]-offsets[indices]
    text=np.zeros((len(indices),int(lengths.max()),hidden.shape[1]),np.float32)
    mask=np.zeros(text.shape[:2],bool)
    for row,(index,n) in enumerate(zip(indices,lengths)):
        text[row,:n]=hidden[offsets[index]:offsets[index+1]];mask[row,:n]=True
    return text,mask


def selected_index(accuracy):
    values=np.asarray(accuracy,dtype=np.float64)
    if values.ndim!=1 or not len(values) or not np.isfinite(values).all():raise ValueError('Invalid selection metric')
    return int(values.argmax())


def bootstrap(tokens,pool,draws=10000,seed=20260918):
    tokens,pool=np.asarray(tokens),np.asarray(pool)
    if (tokens.shape!=pool.shape or tokens.ndim!=2 or not tokens.size or
        not np.isfinite(tokens).all() or not np.isfinite(pool).all()):raise ValueError('Unmatched seed and storm panel')
    delta=(tokens-pool).mean(0)
    take=np.random.default_rng(seed).integers(len(delta),size=(draws,len(delta)))
    interval=np.quantile(delta[take].mean(1),[.025,.975]).tolist()
    return dict(difference=float(delta.mean()),interval=interval,draws=draws,seed=seed)
