#!/usr/bin/env python3
"""Independently verify the two saved runs and write the matched pilot table."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))


def compare(full_path, ordinary_path, output, persistence_path=None, simple_baselines_path=None):
    import torch
    from scripts.verify_fixed_evidence_once import verify as verify_full, read, sha, require
    from verify_ordinary import verify as verify_ordinary
    full_path, ordinary_path, output = map(Path, (full_path, ordinary_path, output))
    if output.exists():
        raise FileExistsError(output)
    full = verify_full(full_path)
    ordinary = verify_ordinary(ordinary_path)
    a, b = read(full_path / 'RUN.json'), read(ordinary_path / 'RUN.json')
    require(a['model_config']['arm'] == 'FULL', 'reference is not FULL')
    for key in ('config', 'train_ids', 'tune_ids', 'components'):
        require(a[key] == b[key], 'unmatched comparison field: ' + key)
    require(a['identity']['data_sha256'] == b['identity']['data_sha256'], 'different data identity')
    shared_pins = a['pins'].keys() & b['pins'].keys()
    require(all(a['pins'][p] == b['pins'][p] for p in shared_pins), 'shared source identities differ')
    require(sha(full_path / 'TUNE_TARGETS.jsonl') == sha(ordinary_path / 'TUNE_TARGETS.jsonl'),
            'TUNE target files differ')
    require(sha(full_path / 'native/PREDICTIONS.jsonl') == sha(ordinary_path / 'native/PREDICTIONS.jsonl'),
            'native predictions differ')
    def records(path):
        return [json.loads(x)['record_ids'] for x in (path / 'UPDATES.jsonl').read_text().splitlines()]
    require(records(full_path) == records(ordinary_path), 'training order differs')
    initial_a = torch.load(full_path / 'INITIAL_ADAPTER.pt', map_location='cpu', weights_only=True)
    initial_b = torch.load(ordinary_path / 'INITIAL_ADAPTER.pt', map_location='cpu', weights_only=True)
    require(set(initial_a['state']) == set(initial_b['state']), 'initial parameter names differ')
    require(all(torch.equal(initial_a['state'][k], initial_b['state'][k]) for k in initial_a['state']),
            'initial parameter values differ')
    require(set(full['comparison']) == set(ordinary['comparison']), 'task membership differs')
    persistence = None
    simple = {}
    if persistence_path is not None:
        from timeline_v2.fixed_evidence.evaluation import evaluate_predictions
        persistence_path = Path(persistence_path)
        protocol = read(persistence_path / 'PROTOCOL.json')
        persistence = evaluate_predictions(persistence_path / 'PREDICTIONS.jsonl',
                                           full_path / 'TUNE_TARGETS.jsonl', protocol)
        require(persistence == read(persistence_path / 'METRICS.json'), 'persistence metrics differ')
        require(persistence['panel_sha256'] == read(full_path / 'full/METRICS.json')['panel_sha256'],
                'persistence evaluation panel differs')
    if simple_baselines_path is not None:
        from timeline_v2.fixed_evidence.evaluation import evaluate_predictions
        simple_baselines_path = Path(simple_baselines_path)
        for name in ('history_mean', 'seasonal_naive'):
            folder = simple_baselines_path / name
            metrics = evaluate_predictions(folder / 'PREDICTIONS.jsonl', full_path / 'TUNE_TARGETS.jsonl',
                                           read(folder / 'PROTOCOL.json'))
            require(metrics == read(folder / 'METRICS.json'), name + ' metrics differ')
            require(metrics['panel_sha256'] == read(full_path / 'full/METRICS.json')['panel_sha256'],
                    name + ' evaluation panel differs')
            simple[name] = metrics
    rows = []
    for task, f in full['comparison'].items():
        o = ordinary['comparison'][task]
        for key in ('unit', 'records', 'groups', 'native'):
            require(f[key] == o[key], 'task geometry/native reference differs: ' + task)
        row = dict(task=task, unit=f['unit'], records=f['records'], groups=f['groups'])
        if persistence is not None:
            row['persistence_mae'] = persistence['by_task'][task]['group_macro']['mae']
        for name, metrics in simple.items():
            row[name + '_mae'] = metrics['by_task'][task]['group_macro']['mae']
        for arm, metrics in (('native', f['native']), ('ordinary', o['ordinary']), ('full', f['full'])):
            for metric in ('mae', 'pinball', 'wis'):
                row[arm + '_' + metric] = metrics[metric]
        row['full_gain_vs_native_percent'] = 100 * (1 - row['full_mae'] / row['native_mae']) if row['native_mae'] else None
        row['full_gain_vs_ordinary_percent'] = 100 * (1 - row['full_mae'] / row['ordinary_mae']) if row['ordinary_mae'] else None
        rows.append(row)
    primary = [r for r in rows if r['task'] in ('BTC', 'AULF')]
    require(len(primary) == 2, 'primary family coverage differs')
    means = {field: sum(r[field] for r in primary) / len(primary)
             for field in ('full_gain_vs_native_percent', 'full_gain_vs_ordinary_percent')}
    result = dict(schema='one-hour-matched-development-comparison-v1', status='verified',
                  created_at_utc=datetime.now(timezone.utc).isoformat(), seed=17, epochs=1,
                  split='TUNE', final_test_read=False, semantic_accuracy_certified=False,
                  publication_time_certified=False, research_strength_gate_passed=False,
                  selection='last_only_no_tune_selection', api_calls=0,
                  full_run=str(full_path.resolve()), ordinary_run=str(ordinary_path.resolve()),
                  persistence_run=str(persistence_path.resolve()) if persistence_path else None,
                  simple_baselines_run=str(simple_baselines_path.resolve()) if simple_baselines_path else None,
                  additional_simple_baselines_added_after_full_results_seen=bool(simple),
                  shared_source_pins=len(shared_pins), identical_initial_parameters=True,
                  identical_training_order=True, identical_native_predictions=True,
                  primary_equal_family_mean=means, rows=rows,
                  full_verification=full, ordinary_verification=ordinary,
                  verifier_sha256=sha(__file__), limitations=[
                      'One seed and one epoch; no convergence or multi-seed claim.',
                      'Development TUNE only; independent FINAL_TEST remains sealed.',
                      'Proxy source clocks and auxiliary scores are not semantically certified.',
                      'NO_A, NO_B, NO_C ablations were not trained under this time budget.'])
    output.mkdir(parents=True)
    (output / 'COMPARISON.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    with (output / 'COMPARISON.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = ['# 一小时内的单种子初步对比', '',
             '两组均使用 seed 17、1 epoch、13,793 条 FIT 和 2,239 条 TUNE。只在训练结束后验证，不用 TUNE 选 checkpoint。', '',
             '已复核相同数据、训练顺序、初始参数、原生预测和保存结果的独立重算。正的提升百分比表示 MAE 降低。', '',
             '| 任务 | 单位 | 历史均值 MAE | 持久性 MAE | 季节性 MAE | 原生 MAE | 普通融合 MAE | 完整模型 MAE |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        p = f"{r['persistence_mae']:.6g}" if 'persistence_mae' in r else '未评估'
        h = f"{r['history_mean_mae']:.6g}" if 'history_mean_mae' in r else '未评估'
        s = f"{r['seasonal_naive_mae']:.6g}" if 'seasonal_naive_mae' in r else '未评估'
        lines.append(f"| {r['task']} | {r['unit']} | {h} | {p} | {s} | {r['native_mae']:.6g} | {r['ordinary_mae']:.6g} | {r['full_mae']:.6g} |")
    lines += ['', f"BTC/AULF 等权平均：完整模型相对普通融合的 MAE 改善 {means['full_gain_vs_ordinary_percent']:+.2f}%。",
              '', '本轮只提供开发集初步结果。三项消融、多种子、独立测试均未完成；不据此声称已收敛、统计显著或已通过正式实验门槛。',
              '历史均值和季节性朴素是在看到完整模型结果后新增的探索性参照；规则固定后保留全部结果。季节性朴素对 NHC 及没有匹配历史相位的目标回退到持久性，逐样本记录在 SUPPORT.jsonl。简单基线仅比较点预测，不声称其退化区间是校准后的概率预测。',
              '原始资料的可用时间采用已记录的代理时钟，评分只是辅助证据，尚未取得语义有效性认证。', '',
              f'完整模型目录：{full_path.resolve()}', f'普通融合目录：{ordinary_path.resolve()}']
    (output / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps(dict(status=result['status'], rows=len(rows), primary_equal_family_mean=means,
                          output=str(output.resolve())), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full', type=Path, required=True)
    parser.add_argument('--ordinary', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--persistence', type=Path)
    parser.add_argument('--simple-baselines', type=Path)
    args = parser.parse_args()
    compare(args.full, args.ordinary, args.output, args.persistence, args.simple_baselines)
