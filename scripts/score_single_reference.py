"""User-approved single Qwen3.7 continuation of the existing reference campaign."""
from pathlib import Path
import argparse
import sys

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from timeline_v2 import single_reference as single
from scripts.forecast_prompt_search import canonical


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('command',choices=('prepare','pilot','full','status','export'))
    parser.add_argument('--campaign',type=Path,required=True)
    parser.add_argument('--approval',type=Path)
    parser.add_argument('--workers',type=int,default=150)
    parser.add_argument('--allow-network',action='store_true')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.command=='prepare':
        if args.approval is None: parser.error('--approval required')
        result=single.prepare(args.campaign,args.approval)
    elif args.command=='status': result=single.status(args.campaign)
    elif args.command=='export':
        if args.output is None: parser.error('--output required')
        result=single.export(args.campaign,args.output)
        count=sum(1 for _ in single.load_export(args.output))
        if count!=result['record_count']: raise ValueError('full export load did not match')
        result['verified_loaded_records']=count
    else: result=single.run(args.campaign,phase=args.command,workers=args.workers,allow_network=args.allow_network)
    print(canonical(result),flush=True)


if __name__=='__main__': main()
