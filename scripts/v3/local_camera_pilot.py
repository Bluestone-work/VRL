"""Train and compare map-free camera policies on the first planned waypoint leg."""
import argparse
import copy
import hashlib
import json
import multiprocessing as mp
from collections import deque
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from marl.v3.local_camera import ACTION_SETS, FEATURE_COUNT, ProjectedLumen, observation, references, rule_choice
from marl.v3.scene import BaseTask, SceneBuilder, FLOW_MODES, attach_variation
from marl.v3.vessel_graph import VesselGraph
from marl.v3.waypoint_dqn import WaypointQ, bounded, clearance_costs
from marl.v3.waypoint_ippo import WaypointActorCritic, training_batch, ppo_update
from scripts.benchmark_lysis import LysisEpisode
from scripts.v3.run_waypoint_pilot import config_from, update
from scripts.v3.compare_waypoint_rewards import line

PANEL = ROOT / 'research/NMI_V3/CENTERLINE_REWARDS12/scenarios.json'
OUT = ROOT / 'research/NMI_V3/LOCAL_CAMERA_PILOT'
DEADLINE, TOL = 8., .30
ROUNDS = 8
SEEDS = (41, 73)
LAYOUTS = ('original', 'near')


def network(method, size):
    ids = ACTION_SETS[size]
    if method == 'ppo':
        return WaypointActorCritic(ids, FEATURE_COUNT)
    return WaypointQ(centerline=True, action_ids=ids, observation_size=FEATURE_COUNT)


def endpoint_distance(env, graph, key, i=0):
    edge = int(env.edges[i])
    a, b = env.transport.ends[edge]
    _, _, _, u = env.transport.coordinates(env.positions_mm[i:i+1], env.edges[i:i+1], env.solution)
    length = env.transport.length[edge]
    return float(min(graph.dist[a, key] + u[0]*length, graph.dist[b, key] + (1-u[0])*length))


def episode(job, *, retain_cardinals=False, hide_particles=False, flow_change=None):
    row, layout, method, size, seed, weights, epsilon, training = job
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    config = config_from(row)
    scene = SceneBuilder(BaseTask(**row['task']))
    try:
        assert scene.base_task_hash == row['base_task_hash'] and config.hash(scene.base_task_hash) == row['configuration_hash']
        focal = config.release_order[0]
        station = config.release_stations[focal]
        graph = VesselGraph(scene.probe)
        plan = config.key_path_points or graph.key_path_points(config, scene.targets)
        leg = plan[focal][0]
        key = next(k for k in leg if graph.dist[station, k] > TOL)
        goal, start = scene.geometry[[key, station]]
        if layout == 'near':
            pts = scene.geometry[graph.path(station, key)]
            arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
            front = min(.55, arc[-1]*.7)
            scene.particles[0] = [np.interp(front, arc, col) for col in pts.T]
        flow, pulse = FLOW_MODES[scene.task.flow_mode]
        ep = LysisEpisode(1, scene.task.anatomy, scene.task.seed, horizon=DEADLINE, tpg=False, shield=False,
                          navigation=True, flow_inlet_mm_s=flow, dynamic_obstacle_count=scene.task.obstacles,
                          env_factory=scene.env_factory([station]))
        try:
            attach_variation(ep, scene.task.variation, pulse, 4)
            env = ep.env
            env.release(0)
            # Initialize visual tracking from the known release coordinate (available to the operator).
            ep.sensor.track = start[None].copy()
            lumen = ProjectedLumen(scene.geometry, env.transport.ends, scene.healthy_radius, start)
            initial_gap = np.linalg.norm(env.positions_mm[0]-env.positions_mm[1]) - sum(env.body_radius[:2])
            net = None
            if method != 'rule':
                net = network(method, size)
                net.load_state_dict({k: torch.as_tensor(v) for k, v in weights.items()})
                net.eval()
            counts = np.zeros(size, int)
            mask = np.ones(size, dtype=bool)
            hist = deque(maxlen=4)
            sent = [np.zeros(3)]  # command that produced each acquired frame
            normal = np.array([0., 0., 1.])
            steps, wall, contact, events = 0, 0., 0., 0
            episode_data = []
            prev_dist = np.linalg.norm(start-goal)
            seen_count = 0
            particle_decisions = 0
            success = False
            changed = False
            if flow_change is not None:
                switch_s, multiplier = flow_change
                if training or switch_s < 0 or not np.isfinite(multiplier) or multiplier <= 0:
                    raise ValueError("flow-change replay requires evaluation and a positive factor")
                prefix = hashlib.sha256()
            while True:
                if flow_change is not None and not changed and env.elapsed_s + 1.e-9 >= switch_s:
                    ep.var.flow_mean *= multiplier
                    changed = True
                est = ep.observe()
                pos = est.pos[0]
                if steps % 5 == 0:
                    stamp = round(est.frame_time_s / env.config.control_dt_s)
                    obs = observation(goal, pos, est.vel[0], sent[stamp], est.measured_axes[0],
                                      env.elapsed_s-est.frame_time_s, lumen.rays(pos), () if hide_particles else est.particles[0])
                    seen_count += int(est.measured_axes[0].all())
                    particle_decisions += int(bool(est.particles[0]))
                    hist.append(obs)
                    history = np.stack([hist[0]]*(4-len(hist)) + list(hist))
                    moves, normal = references(goal-pos, normal, size)
                    if method == 'rule':
                        action = rule_choice(obs, moves)
                    elif method == 'dqn' and training and rng.random() < epsilon:
                        action = rng.integers(size)
                    else:
                        with torch.no_grad():
                            out = net(torch.from_numpy(history[None]), torch.from_numpy(mask[None]))
                        scores = (out[0] if method == 'ppo' else out)[0]
                        if retain_cardinals:
                            if training or size != 12:
                                raise ValueError("frozen head ablation requires a 12-action checkpoint")
                            scores = scores.clone()
                            scores[[k for k, i in enumerate(ACTION_SETS[12]) if i not in ACTION_SETS[8]]] = -torch.inf
                        if method == 'ppo':
                            logits = scores
                            action = rng.choice(size, p=logits.softmax(-1).numpy()) if training else logits.argmax().item()
                        else:
                            action = scores.argmax().item()
                    ref = pos + moves[action]
                    counts[action] += 1
                    episode_data.append([history, mask, int(action), 0., 0])
                command = bounded(4.*(ref-pos) - .15*est.vel[0])
                sent.append(command)
                _, _, term, trunc, info = env.step(ep.var.actuate(command[None]))
                ep.var.observe_outcome(info)
                steps += 1
                elapsed = env.elapsed_s
                w, c = float(info['wall_contact_s'][0]), float(info['particle_contact_s'][0])
                wall += w
                contact += c
                events += int(info['particle_collision_events'][0])
                xyz = env.positions_mm[0]
                if flow_change is not None and not changed:
                    prefix.update(np.asarray([*xyz, *command], dtype='<f8').tobytes())
                dist = np.linalg.norm(xyz-goal)
                success = bool(env.active[0] and dist <= TOL and endpoint_distance(env, graph, key) <= TOL)
                lost = not env.active[0]
                # True clearances are labels used exclusively to compute the training reward.
                _, radius, radial, _ = env.transport.coordinates(env.positions_mm[:1], env.edges[:1], env.solution)
                near = clearance_costs(env, 1, radius-radial-env.body_radius[:1]).sum()
                dt = info['step_duration_s']
                reward = prev_dist-dist -.04*dt -2*(w+c) -near*dt +6*success -8*lost
                prev_dist = dist
                transition = episode_data[-1]
                transition[3] += .995**transition[4]*reward
                transition[4] += 1
                if success or lost or term or trunc or elapsed >= DEADLINE-1.e-8:
                    break
            transitions = []
            if training:
                for j, (h, m, a, r, duration) in enumerate(episode_data):
                    terminal = j == len(episode_data)-1
                    nxt = episode_data[j if terminal else j+1]
                    transitions.append((h, m, a, r, nxt[0], nxt[1], 0. if terminal else .995**duration))
            result = dict(task=row['base_task_hash'], config=row['configuration_hash'], anatomy=scene.task.anatomy,
                          n_planned=config.n, focal=focal, station=int(station), key=int(key), layout=layout,
                          key_length_mm=float(graph.dist[station,key]), initial_gap_mm=float(initial_gap),
                          success=success, safe=bool(success and wall <= 1.e-12 and contact <= 1.e-12 and not events),
                          lost=bool(lost), time_s=float(elapsed) if success else DEADLINE, wall_s=wall,
                          particle_s=contact, events=events, method=method, size=size, choices=counts.tolist(),
                          both_views=seen_count, with_particle=particle_decisions)
            if flow_change is not None:
                result.update(flow_change_s=switch_s, flow_factor=multiplier, exposed=changed,
                              prefix_hash=prefix.hexdigest(), nominal_inlet_mm_s=flow)
            if training and method == 'ppo':
                data = SimpleNamespace(transitions=transitions, owners=[0]*len(transitions), policy=net)
                return result, training_batch(data, .95)
            return result, transitions
        finally:
            ep.close()
    finally:
        scene.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    splits = {s: [r for r in rows if r['suite']=='ordinary'] for s,rows in json.loads(PANEL.read_text()).items()}
    assert not {r['base_task_hash'] for r in splits['dev']} & {r['base_task_hash'] for r in splits['test']}
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out/'protocol.json').write_text(json.dumps(dict(source=str(PANEL.relative_to(ROOT)), rounds=ROUNDS,
        action_sets=ACTION_SETS, seeds=SEEDS, layouts=LAYOUTS, deadline=DEADLINE, tolerance=TOL,
        checkpoint='fixed final round', fixed_observation_size=FEATURE_COUNT, heldout=[r['base_task_hash'] for r in splits['test']]),indent=2))
    learners = {}
    for method in ('dqn', 'ppo'):
        for size in ACTION_SETS:
            for seed in SEEDS:
                torch.manual_seed(seed)
                net = network(method,size)
                learners[method,size,seed] = (net,copy.deepcopy(net),torch.optim.Adam(net.parameters(),
                    lr=.001 if method=='dqn' else .0003),[],np.random.default_rng(seed))
    with mp.get_context('fork').Pool(args.workers) as pool, (args.out/'training.jsonl').open('x') as log:
        for epoch in range(ROUNDS):
            jobs, keys = [], []
            for key,(net,*_) in learners.items():
                method,size,seed = key
                weights = {k:v.detach().numpy() for k,v in net.state_dict().items()}
                for j,row in enumerate(splits['dev']):
                    layout = LAYOUTS[(epoch+j)%2]
                    jobs.append((row,layout,method,size,seed+100*epoch+j,weights,.60-.45*epoch/(ROUNDS-1),True))
                    keys.append(key)
            data = {k:[] for k in learners}
            for key,(res,batch) in zip(keys,pool.imap(episode,jobs)):
                line(log,dict(res,seed=key[-1],epoch=epoch+1))
                data[key].append(batch)
            for key,(net,target,opt,replay,rng) in learners.items():
                if key[0]=='ppo':
                    ppo_update(net,opt,data[key],rng,epochs=4,batch_size=64,clip=.2,entropy_weight=.01)
                else:
                    for batch in data[key]:
                        replay.extend(batch)
                    update(net,target,opt,replay,rng,100)
            print('round',epoch+1,flush=True)
        arms = []
        for (method,size,seed),(net,*_) in learners.items():
            torch.save(dict(model=net.state_dict(),size=size,method=method,seed=seed),args.out/f'{method}_{size}_{seed}.pt')
            arms.append((method,size,seed,{k:v.detach().numpy() for k,v in net.state_dict().items()}))
        arms.extend(('rule',size,0,None) for size in ACTION_SETS)
        jobs = [(r,l,m,s,seed,w,0.,False) for r in splits['test'] for l in LAYOUTS for m,s,seed,w in arms]
        with (args.out/'test.jsonl').open('x') as log:
            for job,(res,_) in zip(jobs,pool.imap(episode,jobs)):
                line(log,dict(res,seed=job[4]))
        print('test complete',flush=True)


if __name__ == '__main__':
    main()
