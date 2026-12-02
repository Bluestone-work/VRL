"""Warm-start five matched long DQN runs with different local flow observations."""
import argparse
from collections import deque
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from marl.v3.local_flow_observation import MODES,WIDTH
from scripts.v3 import long_single_navigation as nav
from scripts.v3.train_dqn_10000 import OUT as PREVIOUS

OUT=nav.OUT/'flow_observations'
START=10000
STOPS=(10600,11200,11800,12400)


def pad_history(h):
    return np.pad(h,((0,0),(0,WIDTH)))


def prepare():
    shared=OUT/'common_start.pt'
    if shared.exists():
        return
    src=PREVIOUS/'dqn'
    state=torch.load(src/'resume.pt',weights_only=False,map_location='cpu')
    assert state['counts'][0]==START and state['counts'][-1]
    assert state['log_bytes']==(src/'episodes.jsonl').stat().st_size
    net=nav.model('dqn',12)
    net.load_state_dict(state['net'])
    key='encoder.weight_ih_l0'
    names=list(dict(net.named_parameters()))
    param_id=state['opt']['param_groups'][0]['params'][names.index(key)]
    for group in (state['net'],state['target']):
        group[key]=torch.nn.functional.pad(group[key],(0,WIDTH))
    for name in ('exp_avg','exp_avg_sq'):
        record=state['opt']['state'][param_id]
        record[name]=torch.nn.functional.pad(record[name],(0,WIDTH))
    buffered=state['replay']
    state['replay']=deque(((pad_history(h),m,a,r,pad_history(n),nm,g)
                           for h,m,a,r,n,nm,g in buffered),maxlen=buffered.maxlen)
    assert len(buffered)==16384
    widened=nav.model('dqn',12,flow_mode='none')
    widened.load_state_dict(state['net'])
    h=torch.from_numpy(np.stack([t[0] for t in list(buffered)[::512]]))
    mask=torch.ones(len(h),12,dtype=torch.bool)
    with torch.no_grad():
        ref=net(h,mask)
        new=widened(torch.nn.functional.pad(h,(0,WIDTH)),mask)
    torch.testing.assert_close(ref,new)
    assert torch.equal(ref.argmax(1),new.argmax(1))
    nav.atomic_save(shared,state)


def train(arm,workers):
    parent=OUT/arm
    root=parent/'dqn'
    root.mkdir(parents=True,exist_ok=True)
    if not (root/'resume.pt').exists():
        shutil.copy2(PREVIOUS/'dqn'/'episodes.jsonl',root/'episodes.jsonl')
        shutil.copy2(OUT/'common_start.pt',root/'resume.new')
        (root/'resume.new').replace(root/'resume.pt')
    nav.OUT=parent
    nav.BUDGET['dqn']=STOPS[-1]
    nav.train('dqn',workers,save_at=STOPS,flow_mode=arm)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('arm',choices=('prepare',*MODES))
    ap.add_argument('--workers',type=int,default=4)
    args=ap.parse_args()
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    if args.arm=='prepare':
        prepare()
    else:
        train(args.arm,args.workers)
