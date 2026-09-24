#!/usr/bin/env python3
"""Independent saved-run verification; does not call a model or train step."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def read(path):
    def unique(pairs):
        result={}
        for k,v in pairs:
            if k in result:raise ValueError('duplicate JSON field')
            result[k]=v
        return result
    value=json.loads(Path(path).read_text(),object_pairs_hook=unique)
    json.dumps(value,allow_nan=False)
    return value


def require(condition,message):
    if not condition:raise ValueError(message)


def verify(output):
    import torch
    from timeline_v2.fixed_evidence.evaluation import evaluate_predictions
    output=Path(output).resolve();run=read(output/'RUN.json');result=read(output/'RESULT.json')
    require(run['model_config']['arm']=='ORDINARY_ESM','wrong control arm')
    require(result['status']=='completed' and run['config']['epochs']==1,'run is not one completed epoch')
    config_raw=json.dumps(run['config'],sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
    require(hashlib.sha256(config_raw).hexdigest()==run['identity']['protocol_sha256'],
            'hyperparameter protocol identity differs')
    for receipt in (run,result):
        require(receipt['final_test_read'] is False and receipt['semantic_accuracy_certified'] is False,
                'development scope changed')
        require(receipt['checkpoint_selection']=='last_only_no_tune_selection','checkpoint selection changed')
    for path,h in run['pins'].items():
        if 'FINAL_TEST' in Path(path).name:raise PermissionError('sealed targets are outside verification')
        require(sha(path)==h,'source hash mismatch: '+path)
    fit=run['train_ids'];tune=run['tune_ids']
    require(len(fit)==len(set(fit)) and len(tune)==len(set(tune)) and not set(fit)&set(tune),'split membership differs')
    with (output/'UPDATES.jsonl').open() as stream:
        trace=[json.loads(line) for line in stream if line.strip()]
    expected=math.ceil(len(fit)/run['config']['batch_size'])
    require(len(trace)==expected==result['updates'],'update budget/count incomplete')
    seen=[];previous='0'*64
    for i,row in enumerate(trace,1):
        require(row['update']==i and row['updated'] is True,'non-contiguous successful updates')
        ids=row['record_ids'];seen.extend(ids)
        require(row['valid_groups']==len(ids),'labelled group count differs')
        require(math.isfinite(row['loss']) and math.isfinite(row['grad_norm']),'nonfinite training diagnostics')
        raw=json.dumps([previous,ids],sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
        previous=hashlib.sha256(raw).hexdigest()
        require(previous==row['sampling_trace_sha256'],'sampling trace chain differs')
    require(Counter(seen)==Counter(fit),'FIT population was repeated/omitted')
    require(result['train_records_seen']==len(fit) and result['tune_records']==len(tune),'reported population differs')
    first=torch.load(output/'INITIAL_ADAPTER.pt',map_location='cpu',weights_only=True)
    last=torch.load(output/'LAST_ADAPTER.pt',map_location='cpu',weights_only=True)
    checkpoint=torch.load(output/'LAST_TRAINING.pt',map_location='cpu',weights_only=True)
    require(sha(output/'LAST_ADAPTER.pt')==result['checkpoint_sha256'],'checkpoint hash differs')
    for key in ('schema','config','numeric_identity','weights_sha256','config_sha256','postprocess_sha256'):
        require(first[key]==last[key],'adapter fixed identity differs: '+key)
    require(last['config']==run['model_config'],'model configuration differs')
    require(checkpoint['binding']['identity']==run['identity'],'training checkpoint identity differs')
    require(checkpoint['progress']['updates']==expected and checkpoint['progress']['valid_groups']==len(fit),
            'training checkpoint counts differ')
    require(checkpoint['progress']['sampling_trace_sha256']==previous,'checkpoint sampling chain differs')
    require(set(first['state'])==set(last['state']),'adapter parameter membership differs')
    changed=0;modules=Counter()
    for name,value in last['state'].items():
        require(torch.isfinite(value).all().item(),'nonfinite adapter parameter')
        if not torch.equal(value,first['state'][name]):changed+=1;modules[name.split('.')[0]]+=1
    require(changed>0 and result['trainable_weights_changed'] is True,'no real weight update')
    for name,value in checkpoint['parameters'].items():
        require(name in last['state'] and torch.equal(value,last['state'][name]),'adapter/checkpoint weights differ')
    scores={}
    for arm in ('native','ordinary'):
        folder=output/arm;protocol=read(folder/'PROTOCOL.json')
        require(protocol['split']=='TUNE' and set(protocol['records'])==set(tune),'TUNE panel differs')
        required_sha=sha(output/'LAST_ADAPTER.pt') if arm=='ordinary' else last['weights_sha256']
        require(protocol['checkpoint_sha256']==required_sha,'prediction checkpoint binding differs')
        metrics=evaluate_predictions(folder/'PREDICTIONS.jsonl',output/'TUNE_TARGETS.jsonl',protocol)
        require(metrics==read(folder/'METRICS.json'),'saved metrics fail independent recomputation')
        scores[arm]=metrics
    require(scores['native']['panel_sha256']==scores['ordinary']['panel_sha256'],'arms use different panels/units')
    comparison={}
    for task,ordinary in scores['ordinary']['by_task'].items():
        native=scores['native']['by_task'][task];base_mae=native['group_macro']['mae']
        comparison[task]=dict(unit=ordinary['unit'],records=ordinary['records'],groups=ordinary['groups'],
            native=native['group_macro'],ordinary=ordinary['group_macro'],
            mae_gain=1-ordinary['group_macro']['mae']/base_mae if base_mae>0 else None)
    require(comparison==result['comparison'],'summary table differs from predictions')
    return dict(status='verified_development_run',fit_records=len(fit),tune_records=len(tune),updates=expected,
        changed_parameter_tensors=changed,changed_by_module=dict(modules),final_test_read=False,
        result_sha256=sha(output/'RESULT.json'),run_sha256=sha(output/'RUN.json'),
        verifier_sha256=sha(__file__),comparison=comparison)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--write',action='store_true');args=parser.parse_args();result=verify(args.output)
    if args.write:
        with (args.output/'VERIFICATION.json').open('x') as stream:
            json.dump(result,stream,ensure_ascii=False,indent=2,allow_nan=False);stream.write('\n')
        with (args.output/'MAIN_RESULTS.csv').open('x',newline='') as stream:
            fields=['task','unit','records','groups','native_mae','ordinary_mae','mae_gain_percent',
                    'native_pinball','ordinary_pinball','native_wis','ordinary_wis']
            writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
            for task,r in result['comparison'].items():
                writer.writerow(dict(task=task,**{k:r[k] for k in ('unit','records','groups')},
                    mae_gain_percent=None if r['mae_gain'] is None else 100*r['mae_gain'],
                    **{arm+'_'+metric:r[arm][metric] for arm in ('native','ordinary') for metric in ('mae','pinball','wis')}))
    print(json.dumps(result,ensure_ascii=False,allow_nan=False))


if __name__=='__main__':main()
