import argparse
import json
from pathlib import Path

def main():
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=['prepare','reference','run','collect'])
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2])
    p.add_argument('--model',default='cat_canonical')
    p.add_argument('--profile',choices=['smoke','quick','full'],default='smoke')
    p.add_argument('--output',type=Path,default=Path('runs/run'))
    p.add_argument('--runs',nargs='*',type=Path)
    p.add_argument('--official-dir',type=Path)
    p.add_argument('--holdout',action='store_true')
    p.add_argument('--issue',default=None)
    args=p.parse_args()
    if args.command=='prepare':
        from .data import prepare
        prepare(args.root,args.official_dir)
    elif args.command=='reference':
        from .data import load
        from .validation import reference_audit
        print(reference_audit(args.root,load(args.root)['canonical']).to_string(index=False))
    elif args.command=='run':
        from .experiments import run_experiment,config_for,archive_run
        c=config_for(args.model,args.profile)
        if args.issue:c['forecast_issue']=args.issue
        run=run_experiment(args.root,args.output,c,include_holdout=args.holdout)
        print(archive_run(run))
    elif args.command=='collect':
        from .collect import collect
        collect(args.root,args.runs,args.output)

if __name__=='__main__':main()
