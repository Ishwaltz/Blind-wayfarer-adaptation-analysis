"""Recompute the pilot's paired full-journey validation comparisons."""
import json
from pathlib import Path
from run_pilot import interval_summary
ROOT=Path(__file__).resolve().parents[2];REF=ROOT/'results/reference/pilot';OUT=ROOT/'results/reproduced'
base=json.loads((REF/'episodes/fixed30.json').read_text());lookup={(r['layout_id'],r['trial']):r for r in base}
results={};checks=[]
for desc in json.loads((REF/'frozen_selection.json').read_text())['candidates']:
 name=desc['candidate']['name'];rows=json.loads((REF/'episodes'/(name+'.json')).read_text());s,_=interval_summary(rows,lookup)
 results[name]=s;checks.append(dict(item=name,matched=s['policy_success']==640 and s['cycle_change_95_interval'][0]<0<s['cycle_change_95_interval'][1]))
checks.append(dict(item='Pilot mean cycle changes',matched=sorted(round(s['mean_cycle_change'],1) for s in results.values())==[-2.6,9.0,11.8]))
(OUT/'pilot_comparisons.json').write_text(json.dumps(results,indent=2));(OUT/'pilot_verification.json').write_text(json.dumps(checks,indent=2));assert all(c['matched'] for c in checks),checks
print('Pilot escape counts, cycle changes and uncertainty statements matched.')
