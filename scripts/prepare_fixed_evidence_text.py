#!/usr/bin/env python3
"""Offline full-token E component. This never accepts a training bundle or scores text."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import gc
import hashlib
import inspect
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from timeline_v2.fixed_evidence.data import _canonical, _source
from timeline_v2.text_time_binding_runtime import active_normalized

REVISION = '97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3'
DRIVER_LIMIT = 8 * 1024**3
BUCKETS = (128, 256, 512, 768, 1024, 1536, 2048, 3072, 4096, 5120)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(_canonical(value)).hexdigest()


def rows(path):
    with Path(path).open() as f:
        for line in f: yield json.loads(line)


def dump_new(path, value):
    with Path(path).open('xb') as f: f.write(_canonical(value) + b'\n')


def tokenize_sources(sources, tokenizer, max_tokens):
    features = {}; ids = set()
    for s in sources:
        if s['source_id'] in ids: raise ValueError('duplicate source identity')
        ids.add(s['source_id'])
        if hashlib.sha256(s['text'].encode()).hexdigest() != s['text_sha256']:
            raise ValueError('source text hash mismatch')
        if s.get('encoding_status') != 'pending_fixed_encoder_binding':
            raise ValueError('unexpected source encoding status')
        if s['text_sha256'] in features: continue
        feature = dict(tokenizer(s['text'], truncation=False, padding=False))
        n = len(feature['input_ids'])
        if not 0 < n <= max_tokens: raise ValueError('full token length outside model capacity')
        if feature['attention_mask'] != [1]*n: raise ValueError('unexpected input token mask')
        features[s['text_sha256']] = feature
    if not features: raise ValueError('no source text')
    return features


def encode_batch(model, tokenizer, features, device, *, pad_to):
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError('encoder must be frozen and eval')
    if pad_to < max(len(f['input_ids']) for f in features): raise ValueError('padding would truncate')
    batch = tokenizer.pad(features, padding='max_length', max_length=pad_to, return_tensors='pt')
    batch = {k: v.to(device) for k, v in batch.items()}
    with torch.inference_mode():
        hidden = model(**batch, use_cache=False).last_hidden_state
        values = active_normalized(hidden.cpu(), batch['attention_mask'].cpu().bool())
    if device == 'mps':
        torch.mps.synchronize()
        if torch.mps.driver_allocated_memory() > DRIVER_LIMIT:
            raise RuntimeError('encoder sampled driver memory exceeds 8 GiB guard')
    del hidden, batch
    return values


def feature_paths(root, h):
    if len(h) != 64 or any(c not in '0123456789abcdef' for c in h): raise ValueError('invalid text hash')
    return root/'embeddings'/h[:2]/(h+'.npy'), root/'entries'/(h+'.json')


def store_feature(root, h, feature, values, protocol_hash):
    values = np.asarray(values)
    if (values.ndim != 2 or values.shape[0] != len(feature['input_ids']) or not values.shape[1]
            or not np.isfinite(values).all()
            or not np.allclose(np.linalg.norm(values.astype(np.float32), axis=1), 1., atol=.001)):
        raise ValueError('invalid all-token normalized feature array')
    path, receipt = feature_paths(Path(root), h)
    if path.exists() or receipt.exists(): raise FileExistsError('immutable feature already exists')
    path.parent.mkdir(parents=True, exist_ok=True); receipt.parent.mkdir(parents=True, exist_ok=True)
    packed = values.astype(np.float16)
    with path.open('xb') as f: np.save(f, packed, allow_pickle=False)
    entry = dict(text_sha256=h, tokenization_sha256=digest(feature), protocol_sha256=protocol_hash,
                 path=str(path.relative_to(root)), sha256=sha(path), shape=list(packed.shape), dtype='float16')
    dump_new(receipt, entry)
    return entry


def read_feature(root, h, feature, protocol_hash):
    path, receipt = feature_paths(Path(root), h)
    if not path.exists() and not receipt.exists(): return None
    if not path.is_file() or not receipt.is_file(): raise ValueError('incomplete feature; no silent overwrite')
    entry = json.loads(receipt.read_text())
    if (entry['text_sha256'] != h or entry['protocol_sha256'] != protocol_hash
            or entry['tokenization_sha256'] != digest(feature)
            or entry['path'] != str(path.relative_to(root))):
        raise ValueError('feature protocol/token identity mismatch')
    if sha(path) != entry['sha256']: raise ValueError('feature file hash mismatch')
    array = np.load(path, allow_pickle=False, mmap_mode='r')
    if (list(array.shape) != entry['shape'] or array.dtype != np.float16 or entry['dtype'] != 'float16'
            or array.ndim != 2 or array.shape[0] != len(feature['input_ids'])
            or not np.isfinite(array).all()
            or not np.allclose(np.linalg.norm(array.astype(np.float32), axis=1), 1., atol=.001)):
        raise ValueError('invalid cached all-token array')
    return entry


def bind_sources(sources, entries, config):
    if set(entries) != {s['text_sha256'] for s in sources}: raise ValueError('incomplete source encodings')
    result = []
    for s in sources:
        e = entries[s['text_sha256']]
        view = {k:v for k,v in s.items() if k != 'encoding_status'}
        view['encoding'] = {k:e[k] for k in ('path', 'sha256', 'shape', 'dtype')}
        view['encoding'].update({k:config[k] for k in ('encoder_revision', 'tokenizer_revision', 'representation')})
        view['token_mask'] = [True]*e['shape'][0]
        _source(view, {'text':config})
        result.append(view)
    return result


def verify(pins):
    for path, expected in pins.items():
        if sha(path) != expected: raise ValueError('pinned file changed: '+path)


def staged_sources():
    base = ROOT/'artifacts/chronomem_sota'
    packs = [('FIT', base/'fixed_evidence_training_staging_20260922/v2', 'STAGING_MANIFEST.json', 14865),
             ('TUNE', base/'fixed_evidence_tune_staging_20260922/v1', 'TUNE_STAGING_MANIFEST.json', 2506)]
    sources = []; pins = {}; split_sources = {}
    for split, path, name, count in packs:
        manifest_path = path/name; manifest = json.loads(manifest_path.read_text())
        if manifest['records'] != count or manifest['training_allowed'] is not False:
            raise ValueError('incorrect input staging contract')
        pins[str(manifest_path)] = sha(manifest_path)
        pins.update(manifest['source_hashes'])
        for name, h in manifest['outputs'].items(): pins[str(path/name)] = h
        verify(pins)
        pack_sources = list(rows(path/'SOURCE_VIEWS_PENDING.jsonl'))
        indexed = {s['source_id']:s for s in pack_sources}
        if len(indexed) != len(pack_sources) or len(indexed) != manifest['source_views']:
            raise ValueError('source membership mismatch')
        seen = set(); used = set()
        for r in rows(path/'RECORDS.jsonl'):
            if r['split'] != split or r['record_id'] in seen: raise ValueError('split or member conflict')
            seen.add(r['record_id'])
            for ref in r['request']['texts']:
                src = indexed[ref['source_id']]; used.add(ref['source_id'])
                if any(src[k] != ref[k] for k in ('source_id', 'text', 'issued_at', 'available_at')):
                    raise ValueError('record/source mismatch')
        if len(seen) != count or used != set(indexed): raise ValueError('unreferenced or missing source')
        sources.extend(pack_sources); split_sources[split] = list(indexed)
    return sources, pins, split_sources


@contextmanager
def run_lock(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root/'RUN.lock').open('a') as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def runtime_probe(model, tokenizer, features, snapshot, output, protocol_hash):
    from transformers import AutoModel
    order = sorted(features, key=lambda h:(len(features[h]['input_ids']), h))
    short, long = order[0], order[-1]
    samples = []; forwards = 0; driver = []
    def enc(keys, pad_to, backend=model, device='mps'):
        nonlocal forwards
        result = encode_batch(backend, tokenizer, [features[h] for h in keys], device, pad_to=pad_to)
        forwards += 1
        if device == 'mps':
            driver.append(torch.mps.driver_allocated_memory()); torch.mps.empty_cache()
        return result
    # Longest source first, before committing a full cache.
    nlong = len(features[long]['input_ids'])
    # Exercise the exact longest bucket used during full encoding, not only its unpadded shape.
    gpu_long = enc([long], next(n for n in BUCKETS if n >= nlong))[0]
    gpu_short = enc([short], len(features[short]['input_ids']))[0]
    # Test left padding at the short-input bucket actually used by the full run.
    bucket = next(n for n in BUCKETS if n >= len(features[short]['input_ids']))
    peers = [h for h in order if len(features[h]['input_ids']) <= bucket][:4]
    padded = enc(peers, bucket)
    for h, value in zip(peers, padded):
        alone = gpu_short if h == short else enc([h], len(features[h]['input_ids']))[0]
        delta = float(np.max(np.abs(value-alone)))
        samples.append(dict(kind='padded_vs_single', text_sha256=h, max_abs=delta))
        print(json.dumps(samples[-1]), flush=True)
        if delta > .01: raise RuntimeError('full-token padding parity exceeds .01')
    cpu = AutoModel.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False,
                                   dtype=torch.float32, attn_implementation='eager').eval().requires_grad_(False)
    for h, gpu in [(short, gpu_short), (long, gpu_long)]:
        values = enc([h], len(features[h]['input_ids']), cpu, 'cpu')[0]
        delta = float(np.max(np.abs(values-gpu)))
        samples.append(dict(kind='cpu_fp32_vs_mps_fp32', text_sha256=h, tokens=len(values), max_abs=delta))
        print(json.dumps(samples[-1]), flush=True)
        if delta > .01: raise RuntimeError('full-token CPU/MPS parity exceeds .01')
    del cpu; gc.collect(); torch.mps.empty_cache()
    result = dict(status='passed', protocol_sha256=protocol_hash, checks=samples,
                  max_sampled_driver_bytes=max(driver), sampled_not_peak_memory=True,
                  encoder_forwards=forwards, paid_api_calls=0, labels_read=False)
    dump_new(output/'RUNTIME_PROBE.json', result)
    return result


def run(output, *, probe_only=False):
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTORCH_ENABLE_MPS_FALLBACK='0')
    from transformers import AutoModel, AutoTokenizer
    import transformers
    if not torch.backends.mps.is_available(): raise RuntimeError('fixed local MPS backend unavailable')
    torch.set_num_threads(4); torch.manual_seed(17)
    with run_lock(output):
        started = time.monotonic()
        if (output/'MANIFEST.json').exists(): raise FileExistsError('completed E component is immutable')
        sources, pins, split_sources = staged_sources()
        receipt_path = ROOT/'research/2026-09-07-sota/QWEN3_EMBEDDING_DOWNLOAD.json'
        receipt = json.loads(receipt_path.read_text()); snapshot = Path(receipt['snapshot_path'])
        if receipt['model'] != 'Qwen/Qwen3-Embedding-0.6B' or receipt['revision'] != REVISION:
            raise ValueError('wrong fixed encoder snapshot')
        pins[str(receipt_path)] = sha(receipt_path)
        pins.update({str(snapshot/k):v['sha256'] for k,v in receipt['files'].items()})
        for p in [Path(__file__), ROOT/'timeline_v2/text_time_binding_runtime.py', ROOT/'timeline_v2/fixed_evidence/data.py']:
            pins[str(p)] = sha(p)
        verify(pins)
        config = json.loads((snapshot/'config.json').read_text())
        tok = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False, padding_side='left')
        features = tokenize_sources(sources, tok, config['max_position_embeddings'])
        tokens = sum(len(f['input_ids']) for f in features.values())
        if len(sources) != 18355 or len(features) != 18165: raise ValueError('full FIT/TUNE source cohort differs')
        if max(len(f['input_ids']) for f in features.values()) > BUCKETS[-1]: raise ValueError('no complete runtime bucket')
        model = AutoModel.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False,
                                         dtype=torch.float32, attn_implementation='eager').eval().requires_grad_(False).to('mps')
        for obj in (type(model), type(tok)):
            p = Path(inspect.getfile(obj)); pins[str(p)] = sha(p)
        text_config = dict(encoder_revision=REVISION, tokenizer_revision=REVISION,
                           dimension=config['hidden_size'], representation='tokens')
        protocol = dict(schema='fixed-full-token-e-v1', input_hashes=pins, text=text_config,
            model=receipt['model'], snapshot=str(snapshot), source_count=len(sources), unique_texts=len(features),
            tokens=tokens, tokenizations_sha256=digest(features), torch=torch.__version__,
            transformers=transformers.__version__, device='mps', dtype='float32', attention='eager',
            buckets=list(BUCKETS), batch_size='4 for <=1024 tokens; 1 otherwise', padding='left',
            truncation=False, prompt=None, normalization='CPU float32 L2 per active token; cache float16',
            tolerance_max_abs=.01, driver_limit_bytes=DRIVER_LIMIT, source_identity_merging=False,
            labels_read=False, paid_api_calls=0, training_allowed=False)
        protocol_path = output/'PROTOCOL.json'
        if protocol_path.exists():
            if json.loads(protocol_path.read_text()) != protocol: raise ValueError('resume protocol drift')
        else: dump_new(protocol_path, protocol)
        ph = sha(protocol_path)
        probe_path = output/'RUNTIME_PROBE.json'
        if probe_path.exists():
            probe = json.loads(probe_path.read_text())
            if probe['protocol_sha256'] != ph or probe['status'] != 'passed': raise ValueError('invalid runtime probe')
        else: probe = runtime_probe(model, tok, features, snapshot, output, ph)
        print(json.dumps(dict(stage='probe_passed', unique_texts=len(features), tokens=tokens, checks=probe['checks'])), flush=True)
        if probe_only: return
        entries = {}
        for h, feature in features.items():
            entry = read_feature(output, h, feature, ph)
            if entry is not None: entries[h] = entry
        needed = sum(len(features[h]['input_ids'])*config['hidden_size']*2 for h in features if h not in entries)
        if shutil.disk_usage(output).free < needed + 10*1024**3: raise RuntimeError('insufficient storage reserve')
        order = sorted((h for h in features if h not in entries), key=lambda h:(-len(features[h]['input_ids']), h))
        resumed = len(entries); forwards = 0; driver_max = 0; done_tokens = 0
        cursor = 0; last_report = 0.
        while cursor < len(order):
            h = order[cursor]; length = len(features[h]['input_ids']); bucket = next(n for n in BUCKETS if n >= length)
            batch_size = 4 if length <= 1024 else 1
            selected = order[cursor:cursor+batch_size]
            values = encode_batch(model, tok, [features[h] for h in selected], 'mps', pad_to=bucket)
            forwards += 1
            driver_max = max(driver_max, torch.mps.driver_allocated_memory())
            for h, value in zip(selected, values):
                entries[h] = store_feature(output, h, features[h], value, ph)
                done_tokens += len(value)
            cursor += len(selected)
            torch.mps.empty_cache()
            now = time.monotonic()
            if now-last_report >= 30 or cursor == len(order):
                progress = dict(stage='encoding', cached_texts=len(entries), total_texts=len(features),
                    resumed_texts=resumed, new_tokens=done_tokens, encoder_forwards_this_process=forwards,
                    elapsed_seconds=now-started, sampled_driver_bytes=driver_max, paid_api_calls=0)
                # Mutable progress is never an acceptance receipt.
                temp = output/'PROGRESS.tmp'
                temp.write_bytes(_canonical(progress)+b'\n'); temp.replace(output/'PROGRESS.json')
                print(json.dumps(progress), flush=True); last_report = now
        verify(pins)
        # Reopen every committed file and its token/protocol identity before publishing.
        entries = {h:read_feature(output, h, f, ph) for h,f in features.items()}
        views = bind_sources(sources, entries, text_config)
        stream_path = output/'SOURCE_VIEWS.jsonl'
        with stream_path.open('xb') as f:
            for view in views: f.write(_canonical(view)+b'\n')
        dump_new(output/'SPLIT_SOURCES.json', split_sources)
        manifest = dict(schema='fixed-evidence-text-component-v1', status='TEXT_COMPONENT_COMPLETE_NOT_TRAINING_READY',
            protocol_sha256=ph, runtime_probe_sha256=sha(probe_path), text=text_config,
            sources=len(views), unique_texts=len(entries), tokens=tokens,
            outputs={p.name:sha(p) for p in (stream_path, output/'SPLIT_SOURCES.json')},
            encoding_receipts_sha256=digest(entries), resumed_texts=resumed,
            encoder_forwards_this_process=forwards, probe_forwards=probe['encoder_forwards'],
            sampled_driver_bytes=driver_max, elapsed_seconds=time.monotonic()-started,
            paid_api_calls=0, labels_read=False, semantic_acceptance=False, training_allowed=False,
            pending=['accepted score bindings', 'fixed memory bindings', 'G0 bundle acceptance'])
        dump_new(output/'MANIFEST.json', manifest)
        print(json.dumps(dict(stage='complete', sources=len(views), unique_texts=len(entries), tokens=tokens)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--probe-only', action='store_true')
    args = parser.parse_args()
    run(args.output.resolve(), probe_only=args.probe_only)
