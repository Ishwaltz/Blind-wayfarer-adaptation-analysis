"""Reconstructed analyses for Tables 4–6 and Figure 1, using saved evidence only."""
import csv
import json
import os
from collections import defaultdict
from pathlib import Path
import numpy as np
os.environ.setdefault('MPLBACKEND','Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

ROOT=Path(__file__).resolve().parent;REF=ROOT/'results/reference';OUT=ROOT/'results/reproduced'

def rows(path):
    with path.open(newline='') as stream:return list(csv.DictReader(stream))

def csv_write(path,data):
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)

def main():
    OUT.mkdir(parents=True,exist_ok=True);checks=[]
    baseline={int(r['seed']):r for r in rows(REF/'fixed_30.csv')};rule={int(r['seed']):r for r in rows(REF/'repeated_10.csv')}
    decisions=defaultdict(list)
    for r in rows(REF/'repeated_10_decisions.csv'):decisions[int(r['seed'])].append(r)
    for rs in decisions.values():rs.sort(key=lambda r:int(r['decision']))
    paired=[]
    for seed,b in sorted(baseline.items()):
        r=rule[seed]
        if b['completed']=='True' and r['completed']=='True':
            small=[d for d in decisions[seed] if int(d['selected_angle'])==10]
            paired.append(dict(seed=seed,layout=int(b['source_layout']),delta=float(r['path_length_m'])-float(b['path_length_m']),
                first_retry_cycles=int(small[0]['forward_cycles']) if small else None))
    table=[]
    for label,low,high in [('0–3',0,3),('4–7',4,7),('8–11',8,11),('All with a retry',0,11)]:
        group=[p for p in paired if p['first_retry_cycles'] is not None and low<=p['first_retry_cycles']<=high]
        values=np.array([p['delta'] for p in group])
        table.append(dict(cycles_before_first_retry=label,journeys=len(group),shorter=int((values<0).sum()),
            same=int((values==0).sum()),longer=int((values>0).sum()),mean_path_change_m=float(values.mean())))
    csv_write(OUT/'table_4.csv',table)
    expected=[(106,28,0,78,4.79),(372,144,2,226,1.03),(416,152,2,262,1.90),(894,324,4,566,1.88)]
    for row,exp in zip(table,expected):
        values=(row['journeys'],row['shorter'],row['same'],row['longer'],round(row['mean_path_change_m'],2))
        checks.append(dict(item='Table 4: '+row['cycles_before_first_retry'],matched=values==exp,computed=values,report=exp))
    groups=defaultdict(list)
    for p in paired:groups[p['layout']].append(p['delta'])
    two=[v for v in groups.values() if len(v)==2]
    mixed=sum(min(v)<0<max(v) for v in two)
    same_cue=[]
    for p in paired:
        seed=p['seed'];ds=decisions[seed]
        if len(ds)>1 and ds[1]['blocked_side']=='left' and int(ds[1]['forward_cycles'])==9 and baseline[seed]['termination']==rule[seed]['termination']=='destination_line':
            same_cue.append(dict(p,first_left=ds[0]['blocked_side']=='left'))
    same_first=[p for p in same_cue if p['first_left']]
    extras=dict(paired_escapes=len(paired),without_retry=sum(p['first_retry_cycles'] is None for p in paired),layouts_with_two_pairs=len(two),mixed_direction_layouts=mixed,
        shared_cue_trials=len(same_cue),shared_cue_layouts=len({p['layout'] for p in same_cue}),
        shared_cue_shorter=sum(p['delta']<0 for p in same_cue),shared_cue_longer=sum(p['delta']>0 for p in same_cue),
        first_also_left=len(same_first),first_also_left_shorter=sum(p['delta']<0 for p in same_first),first_also_left_longer=sum(p['delta']>0 for p in same_first))
    (OUT/'retry_cues.json').write_text(json.dumps(extras,indent=2))
    checks.append(dict(item='Tables 4–5 accompanying counts',matched=tuple(extras.values())==(997,103,498,196,60,57,23,37,20,9,11)))
    headings={int(r['seed']):float(r['heading_error_degrees']) for r in rows(REF/'second_blockage_heading.csv')}
    examples=[]
    for seed in [837,353]:
        b,r=baseline[seed],rule[seed];ds=decisions[seed]
        examples.append(dict(trial=seed,layout=int(b['source_layout']),noise_trial=int(b['source_trial']),
            retries=sum(int(d['selected_angle'])==10 for d in ds),first_side=ds[0]['blocked_side'],first_forward_cycles=int(ds[0]['forward_cycles']),
            second_side=ds[1]['blocked_side'],second_forward_cycles=int(ds[1]['forward_cycles']),heading_error_degrees=headings[seed],
            baseline_path_m=float(b['path_length_m']),repeated_path_m=float(r['path_length_m']),
            baseline_cycles=int(b['control_cycles']),repeated_cycles=int(r['control_cycles'])))
    csv_write(OUT/'table_5.csv',examples)
    checks.append(dict(item='Table 5 representative journeys',matched=[(x['retries'],x['first_forward_cycles'],x['second_forward_cycles'],round(x['heading_error_degrees'],1),round(x['baseline_path_m'],2),round(x['repeated_path_m'],2),x['baseline_cycles'],x['repeated_cycles']) for x in examples]==[(22,34,9,60.2,204.3,148.95,3120,2353),(22,63,9,61.1,79.4,119.4,1362,1933)]))
    fig,axes=plt.subplots(1,2,figsize=(8,5))
    for ax,seed in zip(axes,[837,353]):
        source=ROOT/'data/demo'/f'seed_{seed}'
        ax.imshow(plt.imread(source/'map.png'))
        for xy,radius,*_ in json.loads((source/'geometry.json').read_text())['trees']:ax.add_patch(Circle(xy,radius,color='black'))
        trace=rows(REF/f'trajectory_{seed}.csv')
        for method,color in [('Fixed 30°','#1766a1'),('Repeated 10°','#d76516')]:
            xy=np.array([[float(p['x_px']),float(p['y_px'])] for p in trace if p['method']==method])
            ax.plot(xy[:,0],xy[:,1],color=color,lw=1.1,label=method)
        ax.axhline(0,color='black',ls='--',lw=1);ax.scatter([500],[750],s=16,color='black',zorder=5)
        ax.annotate('Start',(500,750),(180,795),arrowprops={'arrowstyle':'-'},fontsize=9)
        ax.plot([40,240],[960,960],color='black');ax.text(140,940,'10 m',ha='center',fontsize=9)
        ax.set_xlim(0,1000);ax.set_ylim(1000,-25);ax.set_xticks([]);ax.set_yticks([])
        ax.set_title(f'Trial {seed}',loc='left');ax.text(980,-35,'Destination line',ha='right',fontsize=9)
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=2,frameon=False)
    fig.tight_layout(rect=(0,.07,1,1));fig.savefig(ROOT/'figures/figure_1.png',dpi=220);fig.savefig(ROOT/'figures/figure_1.pdf');plt.close(fig)
    families=['isolated_trunks','clustered_trunks','narrow_passages','concave_pockets','public_generator'];family_rows=[]
    def json_read(path):return json.loads(path.read_text())
    pilot_base=json_read(REF/'pilot/episodes/fixed30.json');pilot_rule=json_read(REF/'pilot/episodes/round1_simple_002_h1_s0.json')
    datasets=[('pilot',pilot_base,pilot_rule,'success')]
    for split in ['final','information_confirmation']:
        datasets.append((split,json_read(REF/'evolved'/split/'fixed30.json'),json_read(REF/'evolved'/split/'distilled_h1_d3_balanced.json'),'destination_success'))
    for family in families:
        row={'family':family}
        for label,base,data,criterion in datasets:
            lookup={(r['layout_id'],r['trial']):r for r in base}
            pairs=[(lookup[(r['layout_id'],r['trial'])],r) for r in data if r['family']==family]
            both=[(b,r) for b,r in pairs if b[criterion] and r[criterion]]
            row[label+'_path_change_m']=float(np.mean([(r['raw_path_px']-b['raw_path_px'])*.05 for b,r in both]))
            row[label+'_cycle_change']=float(np.mean([r['control_cycles']-b['control_cycles'] for b,r in both]))
        family_rows.append(row)
    csv_write(OUT/'table_6.csv',family_rows)
    expected6=[(.03,6.6,-.41,2.4,-.28,4.),(-1.24,-8.2,-.78,-2.3,-.97,-4.8),(1.20,33.,-1.60,-13.6,-1.55,-12.5),(.08,8.4,-.25,6.8,-.42,3.1),(-.41,8.,-2.20,-21.9,-2.13,-22.5)]
    for row,exp in zip(family_rows,expected6):
        values=tuple(round(v,2 if i%2==0 else 1) for i,v in enumerate(list(row.values())[1:]))
        checks.append(dict(item='Table 6: '+row['family'],matched=values==exp,computed=values,report=exp))
    (OUT/'verification.json').write_text(json.dumps(checks,indent=2))
    if not all(c['matched'] for c in checks):raise AssertionError('Report discrepancy; inspect results/reproduced/verification.json.')
    print('Tables 4–6 and accompanying counts matched. Figure 1 regenerated from saved cycle-by-cycle trajectories.')

if __name__=='__main__':
    main()
    import subprocess, sys
    subprocess.run([sys.executable, str(ROOT/'src/single_pivot/reproduce.py')], check=True)

    subprocess.run([sys.executable, str(ROOT/'src/pilot/reproduce.py')], check=True)
