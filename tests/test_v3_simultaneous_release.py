"""Regressions for co-located ports and staggered admission in the full-route benchmark."""
import itertools
import json

import numpy as np

from scripts.v3.full_navigation_episode import episode, scene_graph
from scripts.v3.full_navigation_panel import LEGACY, MIN_START_GAP_MM, separated_row


def original_case(split, anatomy):
    return next(r for r in json.loads((LEGACY/'panel.json').read_text())[split]
                if r['task']['anatomy']==anatomy and r['starts'][0]==r['starts'][1])


def test_shared_port_is_reassigned_and_both_are_live_before_first_control():
    old=original_case('test','ica_terminus_t')
    row=separated_row(old,MIN_START_GAP_MM)
    scene,graph=scene_graph(json.dumps(row['task'],sort_keys=True))
    ports=graph.release_candidates(scene.root_station)
    feasible=[p for p in itertools.permutations(ports,2)
              if np.linalg.norm(scene.geometry[p[0]]-scene.geometry[p[1]])>=MIN_START_GAP_MM]
    costs=[sum(graph.dist[s,t] for s,t in zip(p,old['targets'])) for p in feasible]
    assert np.isclose(sum(row['length_mm']),min(costs))
    assert row['source_gap_mm']==0. and row['start_gap_mm']>=MIN_START_GAP_MM
    for team,expected in [('pair',[0.,0.]),('single0',[0.,None]),('single1',[None,0.])]:
        result,_,trace=episode(row,'weak',team,'rule',12,None,0,max_steps=1,trace=True)
        assert result['release_s']==expected
        assert trace[0,0]==0. and trace[0,1:3].tolist()==[t is not None for t in expected]
    result,_,_=episode(old,'weak','pair','rule',12,None,0,max_steps=1)
    assert result['release_s']==[0.,None]


def test_single_admissible_port_is_excluded():
    assert separated_row(original_case('train','coronary_rca'),MIN_START_GAP_MM) is None
