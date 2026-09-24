"""Atomic frozen Chronos caches, keyed by actual tensors and complete groups.

Only the numeric encoder path from Chronos2PatchTextFusion is used; its old
text fusion layer is not part of this architecture or this cache. No labels
are accepted, read or embedded. Raw text features remain separately hashed
by the data loader; the same immutable upstream snapshot serves all arms.
"""
from __future__ import annotations

import hashlib
import io
import math
import os
from pathlib import Path
import tempfile

import torch
import torch.nn.functional as F

from .data import _canonical, _digest, _freeze, _plain
from .types import EvidenceBatch, NumericCache
from .native_time import native_target_positions, position_rows


TENSOR_FIELDS = ('hidden', 'loc', 'scale', 'future_covariates_mask')
CACHE_SCHEMA = 'fixed-evidence-numeric-cache-v3'
TENSOR_LAYOUT = 'contiguous-future-patches-v1'


def cache_key(evidence_identity, model_identity, group_identity, dtype) -> str:
    return _digest(dict(evidence_identity=evidence_identity, model_identity=model_identity,
                        group_identity=group_identity, dtype=dtype))


def _tensor_hash(tensor):
    value = tensor.detach().cpu().contiguous()
    h = hashlib.sha256(_canonical(dict(shape=list(value.shape), dtype=str(value.dtype))))
    h.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _weights_hash(backbone):
    # Hash actual frozen weights, not just a user-supplied revision label. No
    # memoization by object ID: an in-place weight change invalidates caches.
    return _digest({name: _tensor_hash(value) for name, value in backbone.state_dict().items()})


def _prepare(model, evidence: EvidenceBatch, *, padding_length=None,
             num_output_patches=None):
    backbone = model.backbone
    if backbone.training:
        raise ValueError('numeric encoder must be in eval mode')
    if any(p.requires_grad for p in backbone.parameters()):
        raise ValueError('numeric encoder and native head must be frozen')
    registered = getattr(model, 'fixed_evidence_identity', None)
    expected = evidence.identity['numeric']
    if registered is None or dict(registered) != dict(expected):
        raise ValueError('numeric model revision/adapter/postprocess differs from bundle')
    x, mask, groups = evidence.context, evidence.context_mask, evidence.group_ids
    if x.ndim != 3 or mask.shape != x.shape or mask.dtype != torch.bool:
        raise ValueError('numeric context/mask shape or dtype mismatch')
    b, v, length = x.shape
    if (b != len(evidence.record_ids) or b != len(evidence.variable_ids)
            or any(len(ids) != v for ids in evidence.variable_ids)):
        raise ValueError('complete variable groups required')
    if (groups.shape != (b,v) or groups.dtype != torch.long
            or not torch.equal(groups, groups[:,:1].expand(b,v))
            or groups[:,0].unique().numel() != b):
        raise ValueError('each complete prediction group needs one distinct group ID')
    if not min(b,v,length) or not x.is_floating_point():
        raise ValueError('nonempty floating numeric input required')
    clean = torch.where(mask, x, 0.)
    if not torch.isfinite(clean).all():
        raise ValueError('nonfinite visible numeric input')
    if evidence.target_mask.dtype != torch.bool or evidence.target_times.shape != evidence.target_mask.shape or evidence.target_times.shape[0] != b:
        raise ValueError('target time/mask shape mismatch')
    counts = evidence.target_mask.sum(dim=1)
    if (counts <= 0).any() or not torch.equal(evidence.target_mask,
            torch.arange(evidence.target_mask.shape[1], device=counts.device)[None,:] < counts[:,None]):
        raise ValueError('native target points must be a nonempty prefix')
    patch_size = backbone.chronos_config.output_patch_size
    positions = native_target_positions(evidence)
    required = math.ceil((int(positions[evidence.target_mask.cpu()].max())+1) / patch_size)
    patches = required if num_output_patches is None else num_output_patches
    if type(patches) is not int or patches < required or patches > backbone.chronos_config.max_output_patches:
        raise ValueError('future patch count outside native supported range')
    padding = length if padding_length is None else padding_length
    if type(padding) is not int or padding < length:
        raise ValueError('padding cannot truncate the supplied input')
    if padding > backbone.chronos_config.context_length:
        raise ValueError('context exceeds native limit; declare upstream history selection explicitly')
    parameter = next(backbone.parameters())
    dtype, device = parameter.dtype, parameter.device
    key_parts = dict(
        evidence_identity=dict(snapshot=_plain(evidence.identity),
            context_sha256=_tensor_hash(clean), mask_sha256=_tensor_hash(mask),
            history_sha256=_tensor_hash(evidence.history_times),
            history_mask_sha256=_tensor_hash(evidence.history_mask),
            target_times_sha256=_tensor_hash(evidence.target_times),
            target_mask_sha256=_tensor_hash(evidence.target_mask)),
        model_identity=dict(**registered, weights_sha256=_weights_hash(backbone),
            config_sha256=_digest(backbone.config.to_dict()), backend=str(device),
            torch_version=str(torch.__version__), tensor_layout=TENSOR_LAYOUT),
        group_identity=dict(record_ids=list(evidence.record_ids),
            variable_ids=[list(ids) for ids in evidence.variable_ids], group_ids=groups.cpu().tolist(),
            native_target_positions=position_rows(positions,evidence.target_mask),
            shape=[b,v,length], padding_length=padding, patches=patches, patch_size=patch_size),
        dtype=str(dtype))
    # Chronos instance_norm consumes NaNs, not context_mask. Preserve missing
    # slots as NaN before normalization; zero placeholders would bias loc/scale.
    numeric = clean.masked_fill(~mask, float('nan')).flatten(0,1).to(device=device, dtype=torch.float32)
    visible = mask.flatten(0,1).to(device=device)
    if padding > length:
        numeric = F.pad(numeric, (padding-length,0), value=float('nan'))
        visible = F.pad(visible, (padding-length,0), value=False)
    return (numeric, visible, groups.flatten().to(device), key_parts)


def _encode(model, prepared):
    numeric, visible, groups, key_parts = prepared
    group = key_parts['group_identity']
    b,v,_ = group['shape']; patches = group['patches']; patch_size = group['patch_size']
    with torch.no_grad():
        raw = model.encode_numeric(numeric, context_mask=visible,
            group_ids=groups, num_output_patches=patches)
    # Encoder slices retain gaps between groups. Disk serialization and H+delta
    # compact those gaps, selecting a different CPU GEMM path despite identical
    # values. Canonicalize at this shared boundary for every arm and cache mode;
    # neither weights nor feature values change. Bind the layout in the key.
    cache = NumericCache(raw['hidden'].reshape(b,v,patches,-1).detach().contiguous(),
        raw['loc'].reshape(b,v,-1).detach().contiguous(), raw['scale'].reshape(b,v,-1).detach().contiguous(),
        raw['future_covariates_mask'].reshape(b,v,patches,patch_size).detach().contiguous(),
        _freeze(dict(schema=CACHE_SCHEMA, key=cache_key(**key_parts), key_parts=key_parts)))
    _validate(cache)
    return cache


def encode_numeric(model, evidence: EvidenceBatch, *, padding_length=None,
                   num_output_patches=None) -> NumericCache:
    return _encode(model, _prepare(model, evidence, padding_length=padding_length,
                                   num_output_patches=num_output_patches))


def get_numeric_cache(root: Path, model, evidence: EvidenceBatch, *, padding_length=None,
                      num_output_patches=None) -> NumericCache:
    """Validate the current input/model identity before choosing an existing file."""
    prepared = _prepare(model, evidence, padding_length=padding_length, num_output_patches=num_output_patches)
    key_parts = prepared[-1]
    identity = dict(schema=CACHE_SCHEMA, key=cache_key(**key_parts), key_parts=key_parts)
    path = Path(root) / (identity['key']+'.pt')
    if path.exists():
        return load_cache(path, expected_identity=identity, device=next(model.backbone.parameters()).device)
    result = _encode(model, prepared)
    save_cache(path, result)
    return result


def _validate(cache):
    if set(cache.identity) != {'schema', 'key', 'key_parts'} or cache.identity['schema'] != CACHE_SCHEMA:
        raise ValueError('unsupported cache identity schema')
    if cache.identity['key_parts']['model_identity'].get('tensor_layout') != TENSOR_LAYOUT:
        raise ValueError('cache tensor layout identity mismatch')
    if cache.identity['key'] != cache_key(**dict(cache.identity['key_parts'])):
        raise ValueError('cache identity key mismatch')
    group = cache.identity['key_parts']['group_identity']
    b,v,_ = group['shape']; p = group['patches']
    positions=group.get('native_target_positions')
    if (not isinstance(positions,(list,tuple)) or len(positions)!=b
            or any(not row or any(type(i) is not int or not 0<=i<p*group['patch_size'] for i in row)
                   or list(row)!=sorted(set(row)) for row in positions)):
        raise ValueError('cache native target positions invalid')
    if (cache.hidden.ndim != 4 or tuple(cache.hidden.shape[:3]) != (b,v,p)
            or tuple(cache.loc.shape) != (b,v,1) or cache.scale.shape != cache.loc.shape
            or tuple(cache.future_covariates_mask.shape) != (b,v,p,group['patch_size'])):
        raise ValueError('cache tensor shape differs from group identity')
    for name in TENSOR_FIELDS:
        value = getattr(cache, name)
        if not value.is_floating_point() or not torch.isfinite(value).all():
            raise ValueError(f'nonfinite or nonfloating cache {name}')
        if value.requires_grad:
            raise ValueError('cached numeric features must be detached')
        if not value.is_contiguous():
            raise ValueError('cache tensors must use the bound contiguous layout')
    if not (cache.scale > 0).all():
        raise ValueError('native scale must be positive')


def native_cache(cache: NumericCache) -> dict:
    """Restore the unmodified native head interface from logical group axes."""
    _validate(cache)
    return {**{name: getattr(cache, name).flatten(0,1) for name in TENSOR_FIELDS},
            'num_output_patches': cache.hidden.shape[2]}


def save_cache(path: Path, cache: NumericCache) -> None:
    """Exclusive writer; atomic no-overwrite publication of one complete file."""
    _validate(cache)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_name(path.name+'.lock')
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(fd)
    temporary = None
    try:
        if path.exists():
            raise FileExistsError(path)
        tensors = {name: getattr(cache, name).detach().cpu().clone() for name in TENSOR_FIELDS}
        payload = dict(identity=_plain(cache.identity), tensors=tensors,
                       tensor_sha256={name: _tensor_hash(value) for name, value in tensors.items()})
        fd, name = tempfile.mkstemp(prefix='.'+path.name+'.', suffix='.partial', dir=path.parent)
        temporary = Path(name)
        with os.fdopen(fd, 'wb') as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        # A hard link publishes the completed inode atomically and fails if a
        # different process already created the destination (no replacement).
        os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        lock.unlink(missing_ok=True)


def load_cache(path: Path, *, expected_identity, device='cpu') -> NumericCache:
    raw = Path(path).read_bytes()
    payload = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)
    if not isinstance(payload, dict) or set(payload) != {'identity', 'tensors', 'tensor_sha256'}:
        raise ValueError('cache file schema mismatch')
    if _canonical(payload['identity']) != _canonical(expected_identity):
        raise ValueError('cache identity mismatch')
    tensors = payload['tensors']
    if set(tensors) != set(TENSOR_FIELDS) or set(payload['tensor_sha256']) != set(TENSOR_FIELDS):
        raise ValueError('cache tensor membership mismatch')
    for name in TENSOR_FIELDS:
        if not torch.is_tensor(tensors[name]) or _tensor_hash(tensors[name]) != payload['tensor_sha256'][name]:
            raise ValueError(f'cache {name} hash mismatch')
    result = NumericCache(**{name: tensors[name].to(device) for name in TENSOR_FIELDS},
                          identity=_freeze(payload['identity']))
    _validate(result)
    return result
