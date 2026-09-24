#!/usr/bin/env python3
"""Fixed-evidence entry point. Unsupported research gates remain closed."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['validate','cache','smoke','develop','strength','freeze','train-matrix','probe','evaluate','export'])
    parser.add_argument('--bundle',type=Path)
    parser.add_argument('--config',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--resume-sha256')
    parser.add_argument('--stop-after',type=int)
    args=parser.parse_args(argv)
    try:
        from timeline_v2.fixed_evidence.data import load_bundle,validate_bundle,_json
        from timeline_v2.fixed_evidence.experiment import train_run
        if args.command=='validate':
            if args.bundle is None:raise ValueError('--bundle required')
            result=validate_bundle(load_bundle(args.bundle))
        else:
            if args.config is None:raise ValueError('--config required')
            request=_json(args.config.read_bytes())
            config=request.get('run_config',{})
            if config.get('evaluation_split','TUNE')!='TUNE' or config.get('train_split','FIT')!='FIT':
                raise PermissionError('development command refuses FINAL_TEST')
            if args.command!='smoke':raise ValueError(args.command+' is not enabled before its authenticated research gate')
            if args.bundle is None or args.output is None:raise ValueError('--bundle and --output required')
            if config.get('phase') not in {'smoke','fit'}:raise ValueError('smoke entry accepts bounded smoke/fit phases only')
            if bool(args.resume)!=bool(args.resume_sha256):raise ValueError('resume path and hash are both required')
            resume=dict(path=str(args.resume),sha256=args.resume_sha256) if args.resume else None
            result=train_run(args.bundle,request['model_config'],config,args.output,resume=resume,stop_after=args.stop_after)
        print(json.dumps(result,ensure_ascii=False,allow_nan=False))
    except (ValueError,PermissionError,FileNotFoundError,FileExistsError,KeyError) as error:
        parser.error(str(error))


if __name__=='__main__':main()
