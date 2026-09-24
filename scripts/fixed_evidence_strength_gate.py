#!/usr/bin/env python3
"""Evaluate the precommitted G3 development gate; no model jobs or test labels."""
import argparse
import json
import math
from pathlib import Path


def assess_strength(payload):
    if payload.get('split')!='TUNE':raise ValueError('G3 accepts TUNE only, never FINAL_TEST')
    expected={(f,s,a) for f in ('BTC','AULF') for s in (17,29,43)
              for a in ('FULL','ORDINARY_ESM','NUMERIC_STRONG')}
    rows={}
    for r in payload['rows']:
        key=(r['family'],r['seed'],r['arm'])
        if key in rows:raise ValueError('duplicate metric identity')
        for m in ('mae','pinball','early_mae','late_mae'):
            if not isinstance(r[m],(int,float)) or not math.isfinite(r[m]) or r[m]<0:
                raise ValueError('invalid metric '+m)
            if r['arm']!='FULL' and r[m]<=0:raise ValueError('reference metric must be positive')
        rows[key]=r
    if set(rows)!=expected:raise ValueError('complete matched two-family three-seed matrix required')
    def gains(reference,metric='mae',family=None,seed=None):
        return [1-rows[f,s,'FULL'][metric]/rows[f,s,reference][metric]
                for f in ('BTC','AULF') for s in (17,29,43)
                if (family is None or f==family) and (seed is None or s==seed)]
    def mean(values):return sum(values)/len(values)
    ordinary=mean(gains('ORDINARY_ESM'));numeric=mean(gains('NUMERIC_STRONG'))
    seed_wins=sum(mean(gains('ORDINARY_ESM',seed=s))>0 for s in (17,29,43))
    family_min=min(mean(gains(ref,family=f)) for ref in ('ORDINARY_ESM','NUMERIC_STRONG') for f in ('BTC','AULF'))
    # Protocol item 6 pools both primary families and all three seeds per block.
    # Overall per-family regressions remain independently checked above.
    block_min=min(mean(gains(ref,m)) for ref in ('ORDINARY_ESM','NUMERIC_STRONG') for m in ('early_mae','late_mae'))
    pinball=mean(gains('ORDINARY_ESM','pinball'))
    criteria={'gain_below_two_percent':ordinary+1e-12>=.02,'no_gain_vs_numeric_strong':numeric>0,
              'fewer_than_two_seed_wins':seed_wins>=2,'family_regression':family_min+1e-12>=-.02,
              'time_block_regression':block_min+1e-12>=-.02,'pinball_regression':pinball+1e-12>=-.02}
    failures=[name for name,passed in criteria.items() if not passed]
    return dict(gate='G3',passed=not failures,failures=failures,gain_vs_ordinary=ordinary,
                gain_vs_numeric_strong=numeric,seeds_beating_ordinary=seed_wins,
                worst_family_gain=family_min,worst_time_block_gain=block_min,pinball_gain=pinball,
                action='eligible_for_receipt_authentication' if not failures else 'stop_formal_experiments',
                limitation='Arithmetic gate only; runner must authenticate data, checkpoints and metric receipts.')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--metrics',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    if args.output.exists():raise FileExistsError('refusing overwrite')
    result=assess_strength(json.loads(args.metrics.read_text()))
    args.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
    raise SystemExit(0 if result['passed'] else 2)


if __name__=='__main__':main()
