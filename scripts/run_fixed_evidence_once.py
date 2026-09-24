#!/usr/bin/env python3
"""One fixed development epoch; no network and no FINAL_TEST entry point."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    import torch
    from chronos.chronos2.model import Chronos2Model
    from timeline_v2.chronos2_patch_text_fusion import Chronos2PatchTextFusion
    from timeline_v2.fixed_evidence.one_shot import load_development,run_once
    from timeline_v2.fixed_evidence.runner import _file_sha
    from scripts.score_expert_references import CHECKPOINT,MODEL_HASHES
    torch.set_num_threads(4)
    for name,h in MODEL_HASHES.items():
        if _file_sha(CHECKPOINT/name)!=h:raise ValueError('numeric checkpoint changed')
    art=ROOT/'artifacts/chronomem_sota'
    data=load_development(art/'basic_forecast_data_20260922/v1',art/'fixed_memory_20260924/v2',
                          art/'combined_reference_archive_20260924/v1')
    data.pins.update({str(CHECKPOINT/name):h for name,h in MODEL_HASHES.items()})
    data.pins[str(Path(__file__).resolve())]=_file_sha(__file__)
    base=Chronos2PatchTextFusion(Chronos2Model.from_pretrained(CHECKPOINT,local_files_only=True,
        use_safetensors=True).float().eval(),text_dim=1024,width=64,heads=4)
    base.fixed_evidence_identity=dict(data.numeric)
    config=dict(seed=17,epochs=1,batch_size=32,lr=1e-4,weight_decay=.01,width=64,heads=4,u_dim=16,
                device='cpu',token_budget=256)
    result=run_once(data,base,config,args.output)
    print(json.dumps(result,ensure_ascii=False,allow_nan=False),flush=True)

if __name__=='__main__':main()
