"""Bind as-of inputs to an unadapted native numerical forecast, without labels."""
from __future__ import annotations

import copy
from datetime import datetime, timezone
import math
from types import SimpleNamespace

import torch

from scripts.forecast_prompt_search import digest
from timeline_v2.fixed_evidence.data import _record, _seconds, _stamp, _hash, _keys, _masked
from timeline_v2.fixed_evidence.native_time import native_target_positions
from timeline_v2.fixed_evidence.cache import _weights_hash


class FrozenStateChangedError(ValueError):
    """A reference session changed and none of its unaudited outputs may publish."""


class FrozenReferenceState:
    """Hash an owned frozen model once; guard versions and fully audit at finish.

    This is deliberately not a global object-ID cache. A final full audit is
    mandatory because writes through .data/external storage bypass versions.
    """
    def __init__(self, model):
        self.model = model
        self.signature = self._signature(model)
        self.state_sha256 = _weights_hash(model.backbone)

    @staticmethod
    def _signature(model):
        if model.training or any(p.requires_grad for p in model.parameters()):
            raise FrozenStateChangedError('reference session is not frozen')
        config = model.backbone.chronos_config
        config_identity = (config.output_patch_size, config.max_output_patches,
                           config.context_length, tuple(config.quantiles))
        tensors = tuple((name, id(value), value.data_ptr(), value._version,
                         tuple(value.shape), tuple(value.stride()), value.dtype, value.device)
                        for name, value in model.backbone.state_dict(keep_vars=True).items())
        return config_identity, tensors

    def verify(self, model, *, full=False):
        if model is not self.model or self._signature(model) != self.signature:
            raise FrozenStateChangedError('frozen reference state/config changed')
        if full and _weights_hash(model.backbone) != self.state_sha256:
            raise FrozenStateChangedError('frozen reference full audit failed')
        return self.state_sha256


def validate_source(record: dict, *, split: str) -> dict:
    if split not in ('FIT', 'TUNE') or record.get('split') != split:
        raise ValueError('only matching FIT/TUNE sources are permitted')
    _record(record)
    if record['request']['split'] != {'FIT': 'train_fit', 'TUNE': 'development'}[split]:
        raise ValueError('request/outer split mismatch')
    if len(record['variable_ids']) != 1:
        raise ValueError('this reference protocol requires a single target variable')
    return copy.deepcopy(record)


def reference_identity(reference: dict) -> dict:
    return {key: copy.deepcopy(reference[key]) for key in (
        'record_id', 'input_sha256', 'geometry_sha256', 'hours', 'target_times',
        'median', 'mask', 'model_identity', 'information_cutoff')}


def build_reference(record: dict, model, *, model_identity: dict, state_guard=None) -> dict:
    record = validate_source(record, split=record['split'])
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError('reference model must be frozen and in evaluation mode')
    if any(p.device.type != 'cpu' or p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError('reference requires CPU float32 weights')
    config = model.backbone.chronos_config
    history = torch.tensor([[_seconds(t) for t in record['history_times']]], dtype=torch.float64)
    target = torch.tensor([[_seconds(t) for t in record['target_times']]], dtype=torch.float64)
    clocks = SimpleNamespace(history_times=history, history_mask=torch.ones_like(history, dtype=torch.bool),
                             target_times=target, target_mask=torch.ones_like(target, dtype=torch.bool))
    positions = native_target_positions(clocks)[0]
    patches = math.ceil((int(positions.max()) + 1) / config.output_patch_size)
    if len(record['history_times']) > config.context_length or patches > config.max_output_patches:
        raise ValueError('reference exceeds native model geometry; truncation forbidden')
    context = torch.tensor([[math.nan if v is None else v for v in record['context'][0]]], dtype=torch.float32)
    mask = torch.tensor(record['context_mask'], dtype=torch.bool)
    identity = copy.deepcopy(model_identity)
    state_hash = (_weights_hash(model.backbone) if state_guard is None
                  else state_guard.verify(model))
    if 'state_sha256' in identity and identity['state_sha256'] != state_hash:
        raise ValueError('model state_sha256 mismatch')
    identity['state_sha256'] = state_hash
    identity['native_config'] = dict(output_patch_size=config.output_patch_size,
        max_output_patches=config.max_output_patches, context_length=config.context_length,
        quantiles=list(config.quantiles))
    if list(config.quantiles).count(0.5) != 1:
        raise ValueError('one native median quantile required')
    torch.set_num_threads(4)
    with torch.inference_mode():
        encoded = model.encode_numeric(context, context_mask=mask, group_ids=torch.tensor([0]),
                                       num_output_patches=patches)
        predictions = model.predict_from_cache(encoded).quantile_preds
        median = predictions[0, list(config.quantiles).index(0.5), positions].tolist()
    if state_guard is not None:
        state_guard.verify(model)
    if any(not math.isfinite(x) for x in median):
        raise ValueError('reference contains nonfinite predictions')
    result = dict(record_id=record['record_id'], input_sha256=record['input_sha256'],
        geometry_sha256=digest(record), hours=record['request']['forecast_offsets_hours'][:],
        target_times=record['target_times'][:], median=median, mask=[True] * len(median),
        model_identity=identity, information_cutoff=record['request']['origin'],
        generated_at=datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z'))
    result['reference_sha256'] = digest(reference_identity(result))
    return result


def make_case(record: dict, reference: dict) -> dict:
    record = validate_source(record, split=record['split'])
    _keys(reference, 'record_id input_sha256 geometry_sha256 hours target_times median mask '
          'model_identity information_cutoff generated_at reference_sha256', 'reference')
    expected = dict(record_id=record['record_id'], input_sha256=record['input_sha256'],
        geometry_sha256=digest(record), hours=record['request']['forecast_offsets_hours'],
        target_times=record['target_times'], information_cutoff=record['request']['origin'])
    for key, value in expected.items():
        if reference[key] != value:
            raise ValueError(f'reference {key} mismatch')
    _masked(reference['median'], reference['mask'], 'reference')
    if len(reference['median']) != len(record['target_times']) or not all(reference['mask']):
        raise ValueError('complete aligned numerical reference required')
    if not isinstance(reference['model_identity'], dict):
        raise ValueError('model identity object required')
    _stamp(reference['generated_at'])
    _hash(reference['reference_sha256'], 'reference_sha256')
    if digest(reference_identity(reference)) != reference['reference_sha256']:
        raise ValueError('reference_sha256 mismatch')
    return dict(record_id=record['record_id'], input_sha256=record['input_sha256'],
        request=copy.deepcopy(record['request']), target_times=record['target_times'][:],
        reference=copy.deepcopy(reference))
