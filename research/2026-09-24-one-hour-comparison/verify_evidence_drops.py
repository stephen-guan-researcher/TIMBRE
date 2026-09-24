#!/usr/bin/env python3
"""Verify saved frozen interventions and report them separately from retraining."""
import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main(output):
    from scripts.verify_fixed_evidence_once import read, sha, require
    from timeline_v2.fixed_evidence.evaluation import evaluate_predictions
    from timeline_v2.fixed_evidence.model import ARMS
    run, result = read(output / 'RUN.json'), read(output / 'RESULT.json')
    require(result['status'] == 'completed_frozen_diagnostic', 'probe incomplete')
    require(result['retrained'] is False and result['training_updates'] == 0, 'scope changed to training')
    require(result['cannot_replace_retrained_ablation'] is True, 'interpretation boundary missing')
    require(result['full_replay_exact'] is True and result['weights_unchanged'] is True, 'runtime checks failed')
    full = Path(run['source_full'])
    source_run = read(full / 'RUN.json')
    source_protocol = read(full / 'full/PROTOCOL.json')
    ids = [rid for rid in source_run['tune_ids']
           if source_protocol['records'][rid]['task'] in ('BTC', 'AULF')]
    require(run['ids'] == ids and len(ids) == 833, 'primary panel changed')
    for path, h in read(output / 'INPUT_PINS.json').items():
        require(sha(path) == h, 'source changed: ' + path)
    source_targets = {}
    with (full / 'TUNE_TARGETS.jsonl').open() as stream:
        for line in stream:
            row = json.loads(line)
            source_targets[row['record_id']] = row
    with (output / 'TUNE_TARGETS.jsonl').open() as stream:
        target_rows = [json.loads(line) for line in stream]
    require(target_rows == [source_targets[rid] for rid in ids], 'probe targets differ from existing TUNE targets')
    original_predictions = {}
    with (full / 'full/PREDICTIONS.jsonl').open() as stream:
        for line in stream:
            row = json.loads(line)
            original_predictions[row['record_id']] = row
    with (output / 'FULL/PREDICTIONS.jsonl').open() as stream:
        replay = [json.loads(line) for line in stream]
    require([r['record_id'] for r in replay] == ids, 'FULL replay coverage differs')
    for r in replay:
        expected = original_predictions[r['record_id']]
        for field in ('input_sha256', 'target_times', 'variable_ids', 'quantiles'):
            require(r[field] == expected[field], 'FULL replay differs: ' + r['record_id'])
    metrics = {}
    for arm in ('FULL', 'DROP_E', 'DROP_S', 'DROP_M'):
        folder = output / arm
        recipe, protocol = read(folder / 'PROBE_RECIPE.json'), read(folder / 'PROTOCOL.json')
        require(recipe['source_checkpoint_sha256'] == sha(full / 'LAST_ADAPTER.pt'), 'checkpoint differs')
        require(recipe['intervention'] == arm and recipe['forward_flags'] == dict(ARMS['FULL']) and recipe['drop_views'] == ([] if arm == 'FULL' else [arm[-1]]), 'forward switches differ')
        require(recipe['retrained'] is False and recipe['optimizer_updates'] == 0, 'probe trained unexpectedly')
        require(protocol['checkpoint_sha256'] == sha(folder / 'PROBE_RECIPE.json'), 'recipe binding differs')
        require(protocol['records'] == {rid:source_protocol['records'][rid] for rid in ids}, 'metadata changed')
        m = evaluate_predictions(folder / 'PREDICTIONS.jsonl', output / 'TUNE_TARGETS.jsonl', protocol)
        require(m == read(folder / 'METRICS.json'), 'saved probe metrics differ')
        require({task:v['group_macro'] for task,v in m['by_task'].items()} == result['metrics'][arm],
                'result summary differs')
        metrics[arm] = m
    require(len({m['panel_sha256'] for m in metrics.values()}) == 1, 'probes use different panels')
    rows = []
    for arm in ('FULL', 'DROP_E', 'DROP_S', 'DROP_M'):
        row = dict(mode=arm + '_FROZEN', retrained=False, optimizer_updates=0)
        for task in ('BTC', 'AULF'):
            value = metrics[arm]['by_task'][task]['group_macro']['mae']
            reference = metrics['FULL']['by_task'][task]['group_macro']['mae']
            row[task + '_mae'] = value
            row[task + '_mae_change_vs_full_percent'] = 100 * (value / reference - 1)
        rows.append(row)
    with (output / 'DIAGNOSTIC_RESULTS.csv').open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = ['# 固定权重的输入内容遮蔽诊断', '',
             '本表复用已经训练的 FULL 权重，训练更新为零，只在既定 BTC/AULF 的 833 条 TUNE 记录上比较。FULL 预测与原保存结果逐条完全相同。', '',
             '这不是从共同初始化重新训练的消融，也不是多种子结果。E/S/M 遮蔽使用既有 drop_views 开关，只遮蔽内容与相应支持路径，保留原参考可用性元数据；不能撤销 FULL 训练时使用这些输入的历史影响，也不等同于完全移除上游模块。', '',
             '| 推理模式 | BTC MAE | 相对 FULL 变化 | AULF MAE | 相对 FULL 变化 |',
             '|---|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['mode']} | {r['BTC_mae']:.6g} | {r['BTC_mae_change_vs_full_percent']:+.2f}% | {r['AULF_mae']:.6g} | {r['AULF_mae_change_vs_full_percent']:+.2f}% |")
    lines += ['', '变化百分比为正表示关闭后 MAE 上升，为负表示关闭后 MAE 下降。它反映已训练模型对当前前向机制的敏感性，不能证明该模块在重新训练比较中必然有增益。']
    (output / 'DIAGNOSTIC_REPORT.md').write_text('\n'.join(lines) + '\n')
    receipt = dict(status='independently_verified_frozen_content_diagnostics', records=len(ids),
                   retrained=False, final_test_read=False, full_replay_exact=True,
                   result_sha256=sha(output / 'RESULT.json'), verifier_sha256=sha(__file__), rows=rows)
    (output / 'VERIFICATION.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    print(json.dumps(receipt, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    main(args.output)
