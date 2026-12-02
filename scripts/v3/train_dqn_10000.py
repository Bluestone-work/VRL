"""Continue the original mixed single-cluster run without altering its previous artifacts."""
from pathlib import Path
import shutil
import sys

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.v3 import long_single_navigation as nav

BASE=nav.OUT
PLATEAU=BASE/'dqn_plateau'
OUT=BASE/'dqn_10000'
CHECKPOINTS=(2400,3600,4800,6000,7200,8400,9600,10000)


def main():
    src=PLATEAU/'dqn'
    dest=OUT/'dqn'
    dest.mkdir(parents=True,exist_ok=True)
    if not (dest/'resume.pt').exists():
        state=torch.load(src/'resume.pt',weights_only=False,map_location='cpu')
        assert state['counts'][0]==2400 and state['counts'][-1] and len(state['replay'])==16384
        assert (src/'episodes.jsonl').stat().st_size==state['log_bytes']
        initial=torch.load(src/'at_2400.pt',weights_only=True)
        assert all(torch.equal(state['net'][k],v) for k,v in initial.items())
        shutil.copy2(src/'episodes.jsonl',dest/'episodes.jsonl')
        shutil.copy2(src/'resume.pt',dest/'resume.new')
        (dest/'resume.new').replace(dest/'resume.pt')
    nav.OUT=OUT
    nav.BUDGET['dqn']=CHECKPOINTS[-1]
    torch.set_num_threads(1)
    nav.train('dqn',20,save_at=CHECKPOINTS[1:])


if __name__=='__main__':
    main()
