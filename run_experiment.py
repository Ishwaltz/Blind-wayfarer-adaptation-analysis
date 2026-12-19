"""Replay saved pilot policies, or explicitly rerun the complete original pilot."""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'src/pilot'))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True);mode.add_argument('--quick',action='store_true');mode.add_argument('--full',action='store_true')
    parser.add_argument('--workers',type=int,default=4);args=parser.parse_args()
    from upstream import ensure_upstream
    ensure_upstream()
    from engine import layouts,run_episode,Constant,RESULTS,atomic_json
    from run_pilot import load_policy
    if args.full:
        subprocess.run([sys.executable,str(ROOT/'src/single_pivot/run.py'),'--workers',str(args.workers)],check=True)
        subprocess.run([sys.executable,str(ROOT/'src/pilot/run_pilot.py'),'--run-name','reruns/pilot','--workers',str(args.workers)],check=True)
        return
    for source in (ROOT/'data/pilot_demo').iterdir():
        if source.is_dir():shutil.copytree(source,RESULTS/'environments'/source.name,dirs_exist_ok=True)
    frozen=json.loads((ROOT/'results/reference/pilot/frozen_selection.json').read_text())
    descriptions=[dict(name='fixed30',kind='fixed')]+[r['candidate'] for r in frozen['candidates']]
    examples=[s for s in layouts('validation') if s['index']==0]
    records=[];start=time.perf_counter()
    for description in descriptions:
        name=description['name']
        saved=json.loads((ROOT/'results/reference/pilot/episodes'/(name+'.json')).read_text())
        expected={(r['layout_id'],r['trial']):r for r in saved}
        for spec in examples:
            policy=Constant(30) if description['kind']=='fixed' else load_policy(str(ROOT/description['file']))
            result=run_episode(spec,0,policy);reference=expected[(spec['layout_id'],0)]
            for field in ['success','destination_success','termination','control_cycles','raw_path_px','final_x','final_y']:
                assert result[field]==reference[field],(name,spec['layout_id'],field,result[field],reference[field])
            records.append(dict(controller=name,**result))
        print(f'{name}: {len(examples)} exact saved replays',flush=True)
    atomic_json(ROOT/'results/reruns/quick/verification.json',dict(exact_saved_replays=len(records),records=records,elapsed_seconds=time.perf_counter()-start))
    print('Pilot replay checks passed. No policy fitting was performed.')

if __name__=='__main__':main()
