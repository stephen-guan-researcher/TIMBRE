"""Local frozen feature extraction with content-addressed resume receipts."""
from __future__ import annotations

import json
import math
from pathlib import Path
import time
from types import SimpleNamespace
import numpy as np
import torch

from scripts.forecast_prompt_search import digest
from scripts.prepare_conditional_forecast import ordered_quantiles
from timeline_v2.expert_reference.inputs import FrozenReferenceState
from timeline_v2.fixed_evidence.data import _seconds
from timeline_v2.fixed_evidence.native_time import native_target_positions
from .source import sha, verify_pins, write_json, feature_protocol


def unit(x):
    x = np.asarray(x, np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-6)


def pool_text_keys(keys, dimension):
    return unit(np.mean(keys, axis=0)) if keys else np.zeros(dimension, np.float32)


def feature_path(root, record_id):
    key = digest(record_id)
    return Path(root)/'features'/key[:2]/(key+'.npz')


def save_feature(path, binding, arrays):
    path = Path(path)
    if path.exists() or path.with_suffix('.json').exists():
        raise FileExistsError('feature already exists')
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.partial')
    with temp.open('wb') as stream:
        np.savez(stream, **arrays)
    temp.rename(path)
    write_json(path.with_suffix('.json'), dict(binding=binding, sha256=sha(path)))


def read_feature(path, binding=None):
    path = Path(path)
    receipt = json.loads(path.with_suffix('.json').read_text())
    if binding is not None and receipt['binding'] != binding:
        raise ValueError('feature binding mismatch')
    if sha(path) != receipt['sha256']:
        raise ValueError('feature hash mismatch')
    with np.load(path, allow_pickle=False) as f:
        return {key: f[key].copy() for key in f.files}


def binding(source, record, protocol_hash):
    return digest(dict(protocol=protocol_hash, record=digest(record),
        reference=source.references[record['record_id']]['reference_sha256'],
        sources={s['source_id']: source.sources[s['source_id']]['encoding']['sha256']
                 for s in record['request']['texts']}))


def load_feature(root, record_id):
    return read_feature(feature_path(root, record_id))


def numeric_feature(record, model, guard, reference):
    guard.verify(model)
    ht = torch.tensor([[_seconds(t) for t in record['history_times']]], dtype=torch.float64)
    tt = torch.tensor([[_seconds(t) for t in record['target_times']]], dtype=torch.float64)
    positions = native_target_positions(SimpleNamespace(history_times=ht, target_times=tt,
        history_mask=torch.ones_like(ht, dtype=torch.bool), target_mask=torch.ones_like(tt, dtype=torch.bool)))[0]
    patch = model.backbone.chronos_config.output_patch_size
    if not torch.equal(positions//patch, torch.arange(len(positions))//patch):
        raise ValueError('original lead query cannot represent this target patch geometry')
    patches = math.ceil((int(positions.max())+1)/patch)
    context = torch.tensor([[math.nan if v is None else v for v in record['context'][0]]], dtype=torch.float32)
    mask = torch.tensor(record['context_mask'], dtype=torch.bool)
    with torch.inference_mode():
        encoded = model.encode_numeric(context, context_mask=mask, group_ids=torch.tensor([0]),
                                       num_output_patches=patches)
        q = model.predict_from_cache(encoded).quantile_preds[0, :, positions].numpy().copy()
    median_index = list(model.backbone.chronos_config.quantiles).index(.5)
    if not np.array_equal(q[median_index], np.asarray(reference['median'], np.float32)):
        raise ValueError('native reference median differs: '+record['record_id'])
    hidden = encoded['hidden'][0].numpy().copy()
    scale = np.float32(max(float(encoded['scale'].reshape(-1)[0]), 1e-5))
    arrays = dict(hidden=hidden, base_q=ordered_quantiles(q[None])[0], scale=np.asarray(scale),
                  num_key=unit(hidden.mean(0)), hours=np.asarray(record['request']['forecast_offsets_hours'], np.float32),
                  native_positions=positions.numpy())
    if any(not np.isfinite(v).all() for v in arrays.values()):
        raise ValueError('nonfinite numerical feature')
    return arrays


def prepare_features(source, output, *, limit=None):
    from scripts.score_expert_references import load_reference_model
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    protocol = feature_protocol(source)
    write_json(output/'INPUTS.json', protocol)
    protocol_hash = digest(protocol)
    selected = source.records if limit is None else source.records[:limit]
    model, identity = load_reference_model()
    guard = FrozenReferenceState(model)
    for ref in source.references.values():
        if any(ref['model_identity'][k] != v for k, v in identity.items()):
            raise ValueError('reference model identity differs')
        if ref['model_identity']['state_sha256'] != guard.state_sha256:
            raise ValueError('reference frozen weights differ')
    text_means, encodings = {}, {}
    inventory = {}
    started = time.monotonic()
    for i, record in enumerate(selected):
        rid = record['record_id']; path = feature_path(output, rid)
        expected = binding(source, record, protocol_hash)
        if path.exists():
            arrays = read_feature(path, expected)
        else:
            keys = []
            for s in record['request']['texts']:
                sid = s['source_id']
                if sid in source.missing:
                    continue
                view = source.sources[sid]; enc = view['encoding']
                ep = (source.text_root/enc['path']).resolve()
                if not ep.is_relative_to(source.text_root.resolve()):
                    raise ValueError('embedding path escapes cache')
                key = enc['sha256']
                if key not in text_means:
                    if sha(ep) != key:
                        raise ValueError('embedding hash mismatch')
                    a = np.load(ep, allow_pickle=False)
                    tm = np.asarray(view['token_mask'], bool)
                    if (list(a.shape) != enc['shape'] or str(a.dtype) != enc['dtype']
                            or tm.shape != (len(a),) or not tm.any() or not np.isfinite(a[tm]).all()):
                        raise ValueError('embedding geometry mismatch')
                    text_means[key] = a[tm].astype(np.float32).mean(0)
                encodings[str(ep)] = key
                keys.append(text_means[key])
            arrays = numeric_feature(record, model, guard, source.references[rid])
            arrays.update(text_key=pool_text_keys(keys, source.text_config['dimension']),
                          text_present=np.asarray(bool(keys)))
            save_feature(path, expected, arrays)
        inventory[rid] = dict(path=str(path.relative_to(output)), **json.loads(path.with_suffix('.json').read_text()))
        if (i+1) % 200 == 0 or i+1 == len(selected):
            print(json.dumps(dict(stage='features', completed=i+1, total=len(selected),
                elapsed_seconds=round(time.monotonic()-started, 1))), flush=True)
    guard.verify(model, full=True)
    verify_pins(source.pins); verify_pins(protocol['code_pins'])
    if limit is None:
        # Complete source descriptors bind all encoding paths, including cache hits.
        encodings = {str((source.text_root/s['encoding']['path']).resolve()): s['encoding']['sha256']
                     for sid, s in source.sources.items() if sid not in source.missing}
        verify_pins(encodings)
        manifest = dict(schema='fixed-memory-feature-cache-v1', protocol_sha256=protocol_hash,
            record_count=len(inventory), features=inventory, embedding_pins=encodings,
            native_median_exact_matches=len(inventory), model_identity=identity,
            frozen_state_sha256=guard.state_sha256, tune_targets_read=False)
        write_json(output/'FEATURES.json', manifest)
        return manifest
    return dict(probe_records=len(inventory), native_median_exact_matches=len(inventory))


def load_features(source, output):
    output = Path(output)
    protocol = feature_protocol(source)
    if json.loads((output/'INPUTS.json').read_text()) != protocol:
        raise ValueError('feature protocol drift')
    manifest = json.loads((output/'FEATURES.json').read_text())
    if manifest['protocol_sha256'] != digest(protocol):
        raise ValueError('feature manifest protocol mismatch')
    if set(manifest['features']) != {r['record_id'] for r in source.records}:
        raise ValueError('feature manifest membership mismatch')
    out = {}
    for r in source.records:
        rid = r['record_id']; receipt = manifest['features'][rid]
        path = feature_path(output, rid)
        if receipt != dict(path=str(path.relative_to(output)), **json.loads(path.with_suffix('.json').read_text())):
            raise ValueError('feature inventory differs')
        out[rid] = read_feature(path, binding(source, r, digest(protocol)))
    return out
