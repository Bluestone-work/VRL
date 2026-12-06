"""Validate the shared controller against the archived three-arm implementation and real timeout replays."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import importlib.util
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.v3 import camera_disagreement_rollout as run

rp, OUT = run.rp, run.OUT
AUDIT = OUT / 'audit'


@lru_cache(maxsize=1)
def original():
    path = AUDIT / 'original_camera_world_replay.py'
    if rp.cam.digest(path) != rp.exp.load(rp.OUT/'collection.json')['source']:
        raise ValueError('Archived controller does not match the original experiment')
    spec = importlib.util.spec_from_file_location('archived_camera_controller', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def compare(job):
    case, action = job
    index = case['index']
    row, team, flow = rp.exp.nav.random_route(index, 'train')
    def trace(policy):
        h = hashlib.sha256()
        def transform(*args):
            move = policy.transform(*args)
            run.digest_values(h, move)
            return move
        def command(now, ep, est, requests, sent, done):
            run.digest_values(h, now, sent)
        result, _, _ = rp.exp.nav.episode(row,flow,team,'rule',12,None,rp.exp.nav.SEED+index,
                                         first_contact_ends=True, image_guidance='forks',active_speed_mm_s=1.50,
                                         candidate_transform=transform,on_command=command)
        return dict(trace=h.hexdigest(),ending=result['ending'],actual_s=result['elapsed_s'],
                    time_s=result['time_s'],decisions=policy.count)
    before = trace(original().CameraController(lambda _:action))
    after = trace(rp.CameraController(lambda _:2*action, ppo_weights=run.WEIGHTS))
    if before != after:
        raise ValueError(f'Legacy arm parity failure on {index}, {action}')
    return dict(index=index, ppo_weight=run.WEIGHTS[2*action], **after)


def main():
    rp.cam.single_thread()
    rows = rp.exp.load(OUT/'route_sets.json')['train'][:8]
    with ProcessPoolExecutor(max_workers=3,initializer=rp.cam.single_thread) as pool:
        matched = list(pool.map(compare, [(r,a) for r in rows for a in range(3)]))
    terminals = []
    for file in sorted(rp.OUT.glob('replay_*.npz')):
        with np.load(file) as data:
            for j in np.where(data['duration']<.001)[0]:
                index = int(data['route'][j])
                assert data['event'][j] == rp.TERMINAL.index('timeout')
                result, replay = rp.rollout((index,'train','explore',None))
                stop = replay['event'][-1]
                assert stop == data['event'][j] and replay['duration'].min() > .001
                terminals.append(dict(index=index,before_s=float(data['duration'][j]),
                                      repaired_last_s=float(replay['duration'][-1]),
                                      repaired_min_s=float(replay['duration'].min()), ending=result['ending']))
    rp.exp.save(AUDIT/'checks.json', dict(parity=matched,timeout_replay=terminals))
    print('matches', len(matched), 'timeout repairs', terminals,flush=True)


if __name__=='__main__':
    main()
