import json

import numpy as np
import pytest

from scripts.v3.single_encounters import choose_anchor, run, scenario, SINGLE
from scripts.v3.encounter_returns import window


def test_anchor_precedes_first_contact_and_particle_warning_is_not_contact():
    row={'length_mm':[4.,5.]}
    res=dict(safe=False,success=True,time_s=3.,wall_s=.1,particle_events=0)
    series=np.zeros((30,6));series[:,0]=4.-np.arange(30)*.01;series[:,3]=1.
    series[8:,3]=.15
    series[21,1]=.1
    states=[(i,str(i),0) for i in range(0,30,5)]
    a=choose_anchor(row,'single0',res,states,series)
    assert (a['event_step'],a['step'],a['kind'])==(21,10,'wall')
    assert a['labels']==['wall','particle_near']
    assert not window(series[:21],a,dict(success=False,lost=False))['contact']


def test_forcing_one_action_preserves_the_predecision_prefix():
    row=json.loads((SINGLE/'panels.json').read_text())['fork_current']['train'][0]
    altered=scenario(row,'single0','seeded_particle')
    assert 'challenge_particles_mm' not in row and altered['id']==row['id']
    _,states,_,_=run(altered,'single0','weak',stop=12)
    step,digest,prior_action=states[1]
    anchor=dict(index=1,step=step,digest=digest)
    _,forced,_,h=run(altered,'single0','weak',anchor=anchor,force=(prior_action+1)%12,stop=step+1)
    assert forced[1][:2]==states[1][:2] and forced[1][2]!=prior_action and h.shape[0]==4
    with pytest.raises(AssertionError):
        run(altered,'single0','weak',anchor=dict(anchor,digest='wrong'),stop=step+1)
