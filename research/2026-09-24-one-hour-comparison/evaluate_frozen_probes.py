#!/usr/bin/env python3
"""Frozen FULL checkpoint interventions, explicitly not retrained ablations."""
import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
ARMS_TO_REPORT = ('FULL', 'NO_A', 'NO_B', 'NO_C')


def probe_forward(model, evidence, cache, arm):
    import torch
    from timeline_v2.fixed_evidence.model import ARMS
    if arm not in ARMS_TO_REPORT:
        raise ValueError('unregistered frozen probe')
    previous_arm, previous_config = model.arm, model.config
    try:
        model.arm = dict(ARMS[arm])
        model.config = replace(previous_config, arm=arm)
        with torch.no_grad():
            return model(evidence, cache)
    finally:
        model.arm, model.config = previous_arm, previous_config


def evaluate(full, output, deadline):
    if output.exists():
        raise FileExistsError(output)
    remaining = (datetime.fromisoformat(deadline) - datetime.now(timezone.utc)).total_seconds()
    if remaining <= 0:
        raise TimeoutError('deadline passed; no probe started')
    def cutoff(_signum, _frame):
        raise TimeoutError('one-hour deadline: frozen probe interrupted')
    signal.signal(signal.SIGALRM, cutoff)
    signal.setitimer(signal.ITIMER_REAL, remaining)
    output.mkdir(parents=True)
    started = time.monotonic()
    try:
        import torch
        from chronos.chronos2.model import Chronos2Model
        from timeline_v2.chronos2_patch_text_fusion import Chronos2PatchTextFusion
        from timeline_v2.fixed_evidence.one_shot import load_development
        from timeline_v2.fixed_evidence.model import FixedEvidenceForecaster, ARMS
        from timeline_v2.fixed_evidence.cache import _weights_hash
        from timeline_v2.fixed_evidence.experiment import _implementation_hash
        from timeline_v2.fixed_evidence.evaluation import evaluate_predictions
        from timeline_v2.fixed_evidence.runner import _file_sha, _write_rows, _write_json
        from scripts.score_expert_references import CHECKPOINT, MODEL_HASHES
        torch.set_num_threads(4)
        run = json.loads((full / 'RUN.json').read_text())
        original = json.loads((full / 'full/PROTOCOL.json').read_text())
        if original['split'] != 'TUNE' or run['model_config']['arm'] != 'FULL':
            raise ValueError('only the completed FULL TUNE run is permitted')
        for name, h in MODEL_HASHES.items():
            if _file_sha(CHECKPOINT / name) != h:
                raise ValueError('frozen numeric checkpoint differs')
        art = ROOT / 'artifacts/chronomem_sota'
        data = load_development(art / 'basic_forecast_data_20260922/v1',
                                art / 'fixed_memory_20260924/v2',
                                art / 'combined_reference_archive_20260924/v1')
        if data.data_sha256 != run['identity']['data_sha256']:
            raise ValueError('data differs from trained FULL')
        data.pins[str(Path(__file__).resolve())] = _file_sha(__file__)
        data.pins[str((full / 'LAST_ADAPTER.pt').resolve())] = _file_sha(full / 'LAST_ADAPTER.pt')
        base = Chronos2PatchTextFusion(Chronos2Model.from_pretrained(
            CHECKPOINT, local_files_only=True, use_safetensors=True).float().eval(),
            text_dim=1024, width=64, heads=4)
        base.fixed_evidence_identity = dict(data.numeric)
        model = FixedEvidenceForecaster.load_adapter(base, full / 'LAST_ADAPTER.pt').eval()
        weights_before = _weights_hash(model)
        code_before = _implementation_hash()
        ids = [rid for rid in run['tune_ids'] if data.records[rid]['family'] in ('BTC', 'AULF')]
        if len(ids) != 833:
            raise ValueError('fixed primary-family panel changed')
        expected = {}
        with (full / 'full/PREDICTIONS.jsonl').open() as stream:
            for line in stream:
                r = json.loads(line)
                if r['record_id'] in ids:
                    expected[r['record_id']] = r['quantiles']
        if set(expected) != set(ids):
            raise ValueError('saved FULL prediction coverage differs')
        metadata = {rid: original['records'][rid] for rid in ids}
        targets = _write_rows(output / 'TUNE_TARGETS.jsonl', (data.targets[rid] for rid in ids))
        recipes, recipe_hashes, predictions = {}, {}, {arm: [] for arm in ARMS_TO_REPORT}
        for arm in ARMS_TO_REPORT:
            folder = output / arm
            folder.mkdir()
            recipe = dict(schema='frozen-checkpoint-intervention-v1', source_arm='FULL',
                          intervention=arm, forward_flags=dict(ARMS[arm]), source_checkpoint_sha256=
                          _file_sha(full / 'LAST_ADAPTER.pt'), retrained=False, optimizer_updates=0,
                          split='TUNE', families=['BTC', 'AULF'], full_replay_required=True,
                          code_sha256=_file_sha(__file__), core_sha256=code_before,
                          cannot_replace_retrained_ablation=True, final_test_read=False)
            _write_json(folder / 'PROBE_RECIPE.json', recipe)
            recipes[arm] = recipe
            recipe_hashes[arm] = _file_sha(folder / 'PROBE_RECIPE.json')
        _write_json(output / 'RUN.json', dict(scope='frozen_checkpoint_diagnostic_not_retraining',
                    arms=list(ARMS_TO_REPORT), ids=ids, deadline_utc=deadline, training_updates=0,
                    checkpoint_sha256=_file_sha(full / 'LAST_ADAPTER.pt'), source_full=str(full.resolve()),
                    final_test_read=False, rules_fixed_before_probe_results=True))
        for i, rid in enumerate(ids):
            e = data.evidence(rid)
            cache = data.feature_loader(base, e)
            for arm in ARMS_TO_REPORT:
                q = probe_forward(model, e, cache, arm).quantiles[0].cpu().tolist()
                if arm == 'FULL' and q != expected[rid]:
                    raise ValueError('frozen FULL replay differs from saved prediction: ' + rid)
                r = data.records[rid]
                predictions[arm].append(dict(record_id=rid, input_sha256=r['input_sha256'],
                    checkpoint_sha256=recipe_hashes[arm], target_times=r['target_times'],
                    variable_ids=r['variable_ids'], quantiles=q))
            if (i+1) % 25 == 0:
                print(json.dumps(dict(stage='frozen_probe', records=i+1, total=len(ids),
                                      elapsed_seconds=time.monotonic()-started)), flush=True)
        if _weights_hash(model) != weights_before or _implementation_hash() != code_before:
            raise ValueError('frozen model weights or implementation changed')
        data.verify()
        results = {}
        for arm in ARMS_TO_REPORT:
            folder = output / arm
            pred = _write_rows(folder / 'PREDICTIONS.jsonl', predictions[arm])
            protocol = dict(schema='fixed-evidence-evaluation-v1', split='TUNE', levels=original['levels'],
                            records=metadata, predictions_sha256=pred['sha256'],
                            targets_sha256=targets['sha256'], checkpoint_sha256=recipe_hashes[arm])
            _write_json(folder / 'PROTOCOL.json', protocol)
            metrics = evaluate_predictions(folder / 'PREDICTIONS.jsonl', output / 'TUNE_TARGETS.jsonl', protocol)
            _write_json(folder / 'METRICS.json', metrics)
            results[arm] = metrics
        original_metrics = json.loads((full / 'full/METRICS.json').read_text())
        for family in ('BTC', 'AULF'):
            if results['FULL']['by_task'][family] != original_metrics['by_task'][family]:
                raise ValueError('FULL primary metrics do not reproduce original run')
        result = dict(status='completed_frozen_diagnostic', retrained=False, training_updates=0,
                      records=len(ids), full_replay_exact=True, weights_unchanged=True,
                      final_test_read=False, wall_seconds=time.monotonic()-started,
                      cannot_replace_retrained_ablation=True,
                      metrics={arm:{task:v['group_macro'] for task,v in m['by_task'].items()}
                               for arm,m in results.items()})
        _write_json(output / 'INPUT_PINS.json', data.pins)
        _write_json(output / 'RESULT.json', result)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)
    except Exception as error:
        (output / 'FAILED.json').write_text(json.dumps(dict(error_type=type(error).__name__,
            error=str(error), final_test_read=False, training_updates=0), ensure_ascii=False, indent=2)+'\n')
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--full', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--deadline-utc', required=True)
    a = p.parse_args()
    evaluate(a.full, a.output, a.deadline_utc)
