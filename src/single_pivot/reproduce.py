"""Refit the original small tree from saved branch outcomes; no simulator runs."""
import json
from pathlib import Path
import numpy as np
from counterfactual import analyze

ROOT=Path(__file__).resolve().parents[2]
source=ROOT/'results/reference/single_pivot'
events=[json.loads(line) for line in (source/'events.jsonl').read_text().splitlines() if line]
branches={r['event_id']:r for r in (json.loads(line) for line in (source/'branches.jsonl').read_text().splitlines() if line)}
actual=analyze(events,branches);expected=json.loads((source/'summary.json').read_text())
checks={}
for key in ['events','training_events','held_out_layout_events','meaningful_safe_non30_oracle_fraction','oracle_mean_cycle_change',
            'oracle_layout_clustered_95_interval','simple_tree_new_failures','simple_tree_mean_cycle_change','simple_tree_layout_clustered_95_interval']:
    checks[key]=bool(np.allclose(actual[key],expected[key],rtol=0,atol=1e-9))
output=ROOT/'results/reproduced';output.mkdir(parents=True,exist_ok=True)
(output/'single_pivot.json').write_text(json.dumps(actual,indent=2))
(output/'single_pivot_verification.json').write_text(json.dumps(checks,indent=2))
assert all(checks.values()),checks
print('Single-pivot statistics matched, including 387/2000 hindsight benefits and the feedback tree’s +11.6 cycles.')
