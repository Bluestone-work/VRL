"""Compare five-second particle encounters using validation-selected DQNs and the same baseline controllers."""
import json
import multiprocessing as mp
from pathlib import Path
import sys
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.benchmark_lysis import SettleGuard, AdaptiveSettleGuard
from scripts.v3.paired_long_baselines import ARMS, IPPOController, PacNMPC, SHORT, LONG
from scripts.v3.probe_waypoint_reward_obstacles import encounter


def run(job):
    row,method,seed,layout,epoch=job
    args=(row,method,seed,layout,LONG)
    if method=='dqn':
        return encounter(args, checkpoint=LONG/f'dqn_{seed}_r{epoch}.pt', epoch=epoch)
    def factory(ep,ctx):
        if method=='ippo':
            return IPPOController(ep,ctx,seed)
        return {'pursuit':SettleGuard,'adaptive_pursuit':AdaptiveSettleGuard,'pac_nmpc':PacNMPC}[method](ep)
    return encounter(args, controller_factory=factory)


def main():
    torch.set_num_threads(1)
    rows=json.loads((SHORT/'scenarios.json').read_text())['test']
    selected=json.loads((LONG/'selected.json').read_text())
    models=[(m,s,None) for m,s in ARMS]+[('dqn',int(s),e) for s,e in selected.items()]
    jobs=[(r,m,s,layout,e) for r in rows if r['suite']=='ordinary' for m,s,e in models for layout in ('original','near')]
    with mp.get_context('fork').Pool(8) as pool,(LONG/'probe.jsonl').open('x') as out:
        for r in pool.imap_unordered(run,jobs):
            out.write(json.dumps(r)+'\n')
            out.flush()


if __name__=='__main__':
    main()
