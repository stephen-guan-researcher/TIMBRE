"""FIT-prefix establishment of the existing query and historical-case reranker."""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

from scripts.conditional_forecast import ConditionalForecast
from scripts.forecast_prompt_search import digest
from timeline_v2.fixed_evidence.data import _seconds
from .geometry import DonorIndex, align_curve, outcome_available_at, pool_key, prefix_split, source_available_at
from .source import sha, write_json, code_pins, verify_pins
from .recovery import quarantine_uncommitted
from .runtime import guard_runtime

DEFAULT_CONFIG = dict(prefix_fraction=.2, steps=256, batch_size=32, learning_rate=.001,
                      weight_decay=0., seed=20260924, top_k=16, width=64)
INPUT_KEYS = {'base_q', 'hidden', 'lead_days', 'scale', 'case_residuals',
              'case_match', 'case_support', 'case_groups'}


def new_model(*, hidden_dim=768, width=64, seed=20260924):
    torch.manual_seed(seed)
    model = ConditionalForecast(hidden_dim=hidden_dim, text_dim=1024, width=width)
    model.requires_grad_(False)
    for name in ('numeric', 'lead', 'memory'):
        getattr(model, name).requires_grad_(True)
    return model


def memory_forward(model, inputs):
    """The unchanged memory forward, batched as one query per physical lead.

    FIT query outcomes are deliberately absent from this function's contract.
    """
    if set(inputs) != INPUT_KEYS:
        raise ValueError('memory input fields differ; query outcomes are forbidden')
    query = model._lead_query(inputs['base_q'], inputs['hidden'], inputs['lead_days'], inputs['scale'])
    b, h, d = query.shape
    residual, support = inputs['case_residuals'], inputs['case_support']
    k = residual.shape[1]
    if support.shape != (b, k, h) or support.dtype != torch.bool:
        raise ValueError('lead-specific donor support required')
    matches = inputs['case_match'][:, None].expand(-1, h, -1, -1).reshape(b*h, k, 4)
    groups = inputs['case_groups'][:, None].expand(-1, h, -1).reshape(b*h, k)
    result = model.memory(query.reshape(b*h, 1, d),
        residual.permute(0, 2, 1).reshape(b*h, k, 1), matches,
        support.permute(0, 2, 1).reshape(b*h, k), case_groups=groups)
    out = {key: value.reshape(b, h, k) if key == 'weights' else value.reshape(b, h)
           for key, value in result.items()}
    out['mask'] = support.any(1)
    return out


def snapshot_available(snapshot, origin):
    return snapshot['status'] == 'trained' and _seconds(origin) > _seconds(snapshot['available_at'])


def grouped_records(source):
    groups = defaultdict(list)
    for r in source.records:
        groups[pool_key(r)].append(r)
    return dict(sorted(groups.items()))


def prepare_group(records, features, targets, top_k=16):
    """Causal retrieval and FIT donor responses; targets stay outside inputs."""
    index = DonorIndex(records)
    fs = [features[r['record_id']] for r in records]
    n, h = len(records), len(fs[0]['hours'])
    if any(len(f['hours']) != h for f in fs):
        raise ValueError('inconsistent horizons within series')
    nk = np.stack([f['num_key'] for f in fs]); tk = np.stack([f['text_key'] for f in fs])
    text_present = np.asarray([bool(f['text_present']) for f in fs])
    # Fixed matrix products make candidate ties independent of batching/selection.
    numsim, textsim = nk @ nk.T, tk @ tk.T
    residuals, masks = {}, {}
    for i, (r, f) in enumerate(zip(records, fs)):
        if r['split'] == 'FIT':
            t = targets[r['record_id']]
            masks[i] = np.asarray(t['mask'][0], bool)
            y = np.asarray([0. if v is None else v for v in t['values'][0]], np.float32)
            residuals[i] = np.where(masks[i], (y-f['base_q'][len(f['base_q'])//2])/f['scale'], 0.)
    neighbors = np.full((n, top_k), -1, np.int64)
    values, matches = np.zeros((n, top_k, h), np.float32), np.zeros((n, top_k, 4), np.float32)
    support, groups = np.zeros((n, top_k, h), bool), np.zeros((n, top_k), np.int64)
    storm_groups = {g: i for i, g in enumerate(sorted(set(index.entities)))}
    for q, (r, f) in enumerate(zip(records, fs)):
        if not text_present[q]:
            continue
        similarity = np.where(text_present, .5*(numsim[q]+textsim[q]), -np.inf)
        chosen = index.select(q, similarity, top_k)
        neighbors[q] = chosen
        for k, c in enumerate(chosen):
            if c < 0:
                continue
            values[q, k], support[q, k] = align_curve(fs[c]['hours'], residuals[c], masks[c], f['hours'])
            age = (index.origins[q]-index.origins[c])/86400.
            matches[q, k] = [textsim[q, c], numsim[q, c], 0., -np.log1p(age)/10.]
            groups[q, k] = storm_groups[records[c]['entity_id']] if r['family'] == 'NHC' else c
    packed = dict(base_q=np.stack([f['base_q'] for f in fs]), hidden=np.stack([f['hidden'] for f in fs]),
        scale=np.stack([f['scale'] for f in fs]), lead_days=np.stack([f['hours']/24. for f in fs]),
        case_residuals=values, case_support=support, case_match=matches, case_groups=groups)
    return packed, neighbors, residuals, masks


def tensor_batch(packed, indices):
    return {key: torch.from_numpy(np.ascontiguousarray(value[indices])) for key, value in packed.items()}


def training_protocol(source, output, config):
    return dict(schema='fixed-memory-prefix-training-v1', config=config,
        inputs_sha256=sha(Path(output)/'INPUTS.json'), features_sha256=sha(Path(output)/'FEATURES.json'),
        runtime_sha256=sha(Path(output)/'RUNTIME.json'),
        code_pins=code_pins(source.root, ['timeline_v2/fixed_memory/learn.py',
            'timeline_v2/fixed_memory/recovery.py', 'timeline_v2/fixed_memory/runtime.py',
            'scripts/conditional_forecast.py', 'scripts/forecast_case_memory.py', 'scripts/grouped_case_support.py']),
        objective='masked_smooth_l1_normalized_residual_mean_per_window',
        checkpoint_rule='final_fixed_step_no_tune_selection', tune_targets_read=False,
        source_clock='dataset_publication_proxy', outcome_clock='complete_target_grid_plus_one_native_interval_proxy')


def load_model(output, snapshot):
    if snapshot['status'] != 'trained':
        return None
    path = Path(output)/snapshot['checkpoint']
    if sha(path) != snapshot['checkpoint_sha256']:
        raise ValueError('checkpoint hash mismatch')
    model = new_model(hidden_dim=snapshot['hidden_dim'], width=snapshot['width'], seed=snapshot['seed'])
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    model.requires_grad_(False).eval()
    return model


def fit_memory(source, features, output, config=None):
    config = dict(DEFAULT_CONFIG if config is None else config)
    if set(config) != set(DEFAULT_CONFIG) or config['steps'] < 1 or config['batch_size'] < 1:
        raise ValueError('invalid fixed learning protocol')
    output = Path(output); (output/'snapshots').mkdir(exist_ok=True)
    guard_runtime(source.root, output)
    protocol = training_protocol(source, output, config)
    write_json(output/'TRAINING_PROTOCOL.json', protocol)
    protocol_hash = digest(protocol)
    torch.set_num_threads(4)
    snapshots = {}
    for group, records in grouped_records(source).items():
        receipt_path = output/'snapshots'/(digest(group)+'.json')
        if receipt_path.exists():
            snapshot = json.loads(receipt_path.read_text())
            if snapshot['protocol_sha256'] != protocol_hash or snapshot['group'] != group:
                raise ValueError('snapshot binding differs')
            load_model(output, snapshot)
            snapshots[group] = snapshot
            continue
        if any((output/name).exists() for name in ('SNAPSHOTS.json', 'MEMORY_MANIFEST.json', 'AUDIT.json')):
            raise ValueError('completed checkpoint receipt is missing; recovery refused')
        quarantine_uncommitted(receipt_path.with_suffix('.pt'), receipt_path, output)
        packed, neighbors, residuals, masks = prepare_group(records, features, source.targets, config['top_k'])
        prefix = prefix_split(records, config['prefix_fraction'])
        eligible = [i for i in prefix if (masks[i] & packed['case_support'][i].any(0)).any()]
        cutoff = max([outcome_available_at(records[i]) for i in prefix]
                     + [source_available_at(records[i]) for i in prefix], key=_seconds)
        snapshot = dict(group=group, protocol_sha256=protocol_hash, seed=config['seed'], width=config['width'],
            hidden_dim=packed['hidden'].shape[-1], available_at=cutoff,
            prefix_record_ids=[records[i]['record_id'] for i in prefix],
            train_record_ids=[records[i]['record_id'] for i in eligible],
            train_donor_ids=sorted({records[j]['record_id'] for i in eligible for j in neighbors[i] if j >= 0}),
            total_fit=sum(r['split'] == 'FIT' for r in records), train_windows=len(eligible), updates=0)
        if len(eligible) < 2:
            snapshot['status'] = 'insufficient_training_support'
            write_json(receipt_path, snapshot); snapshots[group] = snapshot
            print(json.dumps(dict(stage='fit', group=group, status=snapshot['status'])), flush=True)
            continue
        model = new_model(hidden_dim=snapshot['hidden_dim'], width=config['width'], seed=config['seed'])
        before = {k: p.detach().clone() for k, p in model.named_parameters() if p.requires_grad}
        parameters = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(parameters, lr=config['learning_rate'], weight_decay=config['weight_decay'])
        rng = np.random.default_rng(config['seed']); losses, gradients = [], []
        y = np.stack([residuals[i] for i in eligible]); ym = np.stack([masks[i] for i in eligible])
        all_inputs = tensor_batch(packed, eligible)
        y, ym = torch.from_numpy(y), torch.from_numpy(ym)
        for step in range(config['steps']):
            selected = rng.integers(len(eligible), size=config['batch_size'])
            b = {key: value[selected] for key, value in all_inputs.items()}
            out = memory_forward(model, b)
            mask = ym[selected] & out['mask']
            element = F.smooth_l1_loss(out['memory'], y[selected], reduction='none')
            loss = ((element*mask).sum(-1)/mask.sum(-1).clamp_min(1)).mean()
            if not torch.isfinite(loss):
                raise ValueError('nonfinite training loss')
            optimizer.zero_grad(set_to_none=True); loss.backward()
            gradient = torch.sqrt(sum(p.grad.square().sum() for p in parameters if p.grad is not None))
            if not torch.isfinite(gradient):
                raise ValueError('nonfinite memory gradient')
            optimizer.step()
            losses.append(float(loss.detach())); gradients.append(float(gradient))
        changes = {prefix: float(torch.sqrt(sum((p.detach()-before[k]).square().sum()
            for k, p in model.named_parameters() if k.startswith(prefix) and k in before)))
            for prefix in ('numeric.', 'lead.', 'memory.')}
        if not all(np.isfinite(v) and v > 0 for v in changes.values()):
            raise ValueError('memory parameters did not learn: '+str(changes))
        checkpoint = output/'snapshots'/(digest(group)+'.pt')
        if checkpoint.exists():
            raise FileExistsError('unreceipted checkpoint already exists')
        temp = checkpoint.with_suffix('.partial')
        torch.save(model.state_dict(), temp); temp.rename(checkpoint)
        snapshot.update(status='trained', checkpoint=str(checkpoint.relative_to(output)),
            checkpoint_sha256=sha(checkpoint), updates=config['steps'],
            losses=losses, gradient_norms=gradients, parameter_l2_changes=changes)
        write_json(receipt_path, snapshot); snapshots[group] = snapshot
        print(json.dumps(dict(stage='fit', group=group, train_windows=len(eligible), updates=config['steps'],
            loss_first=losses[0], loss_last=losses[-1], available_at=cutoff)), flush=True)
    verify_pins(protocol['code_pins']); verify_pins(source.pins)
    write_json(output/'SNAPSHOTS.json', dict(protocol_sha256=protocol_hash, snapshots=snapshots))
    return snapshots
