import numpy as np
import torch

from scripts.v3.full_navigation_episode import episode, model
from scripts.v3.long_single_navigation import SEED, random_route, rollout, weights


def test_strict_episode_ends_at_first_collision_and_cuts_td_bootstrap():
    torch.manual_seed(SEED)
    net=model('dqn',12)
    row,team,flow=random_route(0,'train')
    contacts=[]
    i=int(team[-1])
    def record_contact(env,info,geo,velocity):
        contacts.append(bool(info['wall_contact_s'][i] or info['particle_contact_s'][i]
                             or info['particle_collision_events'][i]))
    r,tr,_=episode(row,flow,team,'dqn',12,net,SEED,training=True,epsilon=.75,
                   first_contact_ends=True,on_physics=record_contact)
    assert r['ending']=='collision' and not r['success']
    assert np.flatnonzero(contacts).tolist()==[r['steps']-1]
    assert len(tr)==r['learning_decisions'] and tr[-1][-1]==0.


def test_ppo_budget_cut_is_separate_from_timeout():
    torch.manual_seed(SEED)
    r,b=rollout(('ppo',weights(model('ppo',12)),0,False,0.,1,'train'))
    assert r['steps']==1 and r['ending']=='budget_cut' and not b
