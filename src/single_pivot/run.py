"""Rerun the original single-pivot diagnostic on frozen training maps."""
import argparse,json
from experiment import CONFIG,MAPS
from counterfactual import run_counterfactual
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4);a=p.parse_args()
 spec=CONFIG['splits']['training']
 missing=[i for i in range(spec['start_layout'],spec['start_layout']+spec['layouts']) if not (MAPS/('layout_%05d'%i)/'map.png').exists()]
 if missing:raise SystemExit('Install frozen input assets before the single-pivot protocol.')
 print(json.dumps(run_counterfactual(a.workers),indent=2))
