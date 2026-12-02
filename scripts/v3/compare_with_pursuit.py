"""Paired exact McNemar comparison of confirm-panel results against the pursuit rule."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

from scipy.stats import binomtest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.v3 import overnight_intervention_dqn as exp

BASE=exp.OUT/'biplane_guidance_1p50'/'pursuit_baseline'/'confirm_rule_pursuit_0.70.json'

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('results',nargs='+',help='label=confirm.json')
    a=ap.parse_args()
    ref={r['index']:r for r in json.loads(BASE.read_text())}
    print('pursuit_rule_0.70',dict(Counter(r['ending'] for r in ref.values())))
    for spec in a.results:
        label,path=spec.split('=',1)
        rows=json.loads(Path(path).read_text())
        assert sorted(r['index'] for r in rows)==sorted(ref)
        win=sum(r['ending']=='success' and ref[r['index']]['ending']!='success' for r in rows)
        loss=sum(r['ending']!='success' and ref[r['index']]['ending']=='success' for r in rows)
        p=binomtest(win,win+loss,.5).pvalue if win+loss else 1.
        print(label,dict(Counter(r['ending'] for r in rows)),f'wins {win} losses {loss} McNemar p={p:.3g}')
