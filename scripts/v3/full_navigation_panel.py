"""Freeze two-target anatomy, assignment, releases and full paths before policy evaluation."""
import argparse
import csv
import hashlib
import itertools
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from marl.v3.scene import SceneBuilder, BaseTask
from marl.v3.vessel_graph import VesselGraph
from marl.v3.junction_guidance import stage_guides

LEGACY = ROOT/'research/NMI_V3/FULL_CAMERA_NAV'
OUT = Path(os.environ.get('VRL_FULL_NAV_OUT', ROOT/'research/NMI_V3/FULL_CAMERA_NAV_SYNC'))
MIN_START_GAP_MM = 10.
TRAIN_ANATOMIES = ('mca_m1_lvo','carotid_bifurcation','ica_terminus_t','renal_artery','coronary_rca','basilar_vertebral')
TEST_ANATOMIES = TRAIN_ANATOMIES[:3]+('coronary_lm_bifurcation','iliac_may_thurner','popliteal_calf_dvt')
PROFILES = {'weak':(.025,False,1.), 'strong':(.10,False,1.), 'pulse':(.05,True,1.), 'jump':(.025,False,8.)}
SEEDS = (41,73,101,137,179)
HORIZON = 120.
SWITCH_S = 3.


def identify(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()[:20]


def classify(paths, graph):
    edges = [set(zip(p,p[1:])) for p in paths]
    shared = edges[0] & edges[1]
    reversed_edges = edges[0] & {(b,a) for a,b in edges[1]}
    junction = any(graph.degree[s] >= 3 for s in set(paths[0][1:-1]) & set(paths[1][1:-1]))
    if paths[0][0] != paths[1][0] and (reversed_edges or junction or shared):
        return 'merge'
    return 'follow' if shared or paths[0][0]==paths[1][0] else 'separate'


def candidates(task):
    scene=SceneBuilder(BaseTask(**task))
    try:
        g=VesselGraph(scene.probe)
        ports=sorted(g.release_candidates(scene.root_station))
        targets=list(map(int,scene.targets))
        starts=[min(ports,key=lambda p:(g.dist[p,t],p)) for t in targets]
        options={}
        for pair in itertools.product(ports,repeat=2):
            paths=[g.path(s,t) for s,t in zip(pair,targets)]
            lengths=[float(g.dist[s,t]) for s,t in zip(pair,targets)]
            kind=classify(paths,g)
            natural=list(pair)==starts
            if not natural and kind!='merge':
                continue
            mode='nearest' if natural else 'stress'
            rank=(sum(lengths),pair)
            if (mode,kind) in options and options[mode,kind][0]<=rank:
                continue
            cfg=SimpleNamespace(routes=paths,release_stations=pair,tours=[[0],[1]])
            keys=[p[0] for p in g.key_path_points(cfg,targets)]
            up=[sum(float(g.dist[a,b]) for a,b in zip(p,p[1:]) if g.depth[b]<g.depth[a]) for p in paths]
            options[mode,kind]=(rank,dict(task=task,base=scene.base_task_hash,kind=kind,mode=mode,
                starts=list(map(int,pair)),targets=targets,paths=paths,keys=keys,length_mm=lengths,up_mm=up,
                branch_ids=[int(scene.probe.tree.branch_ids[t]) for t in targets],
                release_s=[0.,max(3.,float(g.dist[pair[0],pair[1]])/2.)],
                particles_mm=scene.particles.tolist(),novel_anatomy=task['anatomy'] not in TRAIN_ANATOMIES))
        return [e[1] for e in options.values()]
    finally:
        scene.close()


def build_staggered_panel():
    all_rows={}
    for split,offset,names in [('train',110000,TRAIN_ANATOMIES),('validation',160000,TRAIN_ANATOMIES[:3]),('test',210000,TEST_ANATOMIES)]:
        tasks=[vars(BaseTask(a,offset+100*k+j,2,'clustered' if j%2 else 'dispersed','weak',split=split))
               for k,a in enumerate(names) for j in range(6)]
        with mp.get_context('fork').Pool(10) as pool:
            poolrows=[r for sets in pool.map(candidates,tasks) for r in sets]
        used=set()
        chosen=[]
        # Cycle three prespecified strata. First try nearby natural releases. A distinct-release
        # shared bottleneck may require an explicitly labelled deployment stress scenario.
        for j,a in enumerate(names):
            kind=('separate','follow','merge')[j%3]
            rows=[r for r in poolrows if r['task']['anatomy']==a]
            opts=[r for r in rows if r['kind']==kind] or [r for r in rows if r['mode']=='nearest']
            # Prefer compact complete routes, not controller outcomes. Include a second, upstream-enriched
            # nearest-release case on this anatomy, even when its route is long or trivial.
            row=min(opts,key=lambda r:(r['mode']!='nearest',max(r['length_mm']),r['task']['seed']))
            chosen.append(row);used.add(row['base'])
            if split!='validation':
                pool2=[r for r in rows if r['mode']=='nearest' and r['base'] not in used]
                row=max(pool2,key=lambda r: (sum(r['up_mm']), -r['task']['seed']))
                chosen.append(row);used.add(row['base'])
        for row in chosen:
            row['id']=identify(row)
        all_rows[split]=chosen
    return all_rows


def separated_row(original, minimum_gap, guidance='original', reward_design='original'):
    scene = SceneBuilder(BaseTask(**original['task']))
    try:
        assert scene.base_task_hash == original['base']
        graph = VesselGraph(scene.probe)
        ports = graph.release_candidates(scene.root_station)
        targets = original['targets']
        feasible = []
        for pair in itertools.permutations(ports, 2):
            a, b = pair
            gap = float(np.linalg.norm(scene.geometry[a]-scene.geometry[b]))
            if gap >= minimum_gap:
                lengths = [float(graph.dist[start,target]) for start,target in zip(pair,targets)]
                feasible.append((sum(lengths), max(lengths), pair, gap, lengths))
        if not feasible:
            return None
        _, _, starts, gap, lengths = min(feasible)
        paths = [graph.path(start,target) for start,target in zip(starts,targets)]
        cfg = SimpleNamespace(routes=paths,release_stations=starts,tours=[[0],[1]])
        a, b = original['starts']
        row = dict(original, source_task=original['id'],source_mode=original['mode'],
                   source_gap_mm=float(np.linalg.norm(scene.geometry[a]-scene.geometry[b])),
                   starts=list(starts),release_s=[0.,0.],release_protocol='simultaneous',
                   paired_deadline_s=min(HORIZON,max(15.,8.+2.*(sum(original['length_mm'])+original['release_s'][1]))),
                   min_start_gap_mm=minimum_gap, start_gap_mm=gap, mode='nearest',
                   paths=paths, keys=[legs[0] for legs in graph.key_path_points(cfg,targets)],
                   kind=classify(paths,graph),length_mm=lengths,
                   up_mm=[sum(float(graph.dist[a,b]) for a,b in zip(p,p[1:])
                              if graph.depth[b]<graph.depth[a]) for p in paths])
        if guidance=='junction':
            guides=[stage_guides(graph,path) for path in paths]
            row.update(keys=[plan for plan,_ in guides],exit_stations=[exits for _,exits in guides],
                       guidance=guidance,reward_design=reward_design)
        elif reward_design!='original':
            raise ValueError('stage reward requires the junction plan')
        del row['id']
        row['id'] = identify(row)
        return row
    finally:
        scene.close()


def build_panel(source, minimum_gap=MIN_START_GAP_MM, guidance='original', reward_design='original'):
    if not np.isfinite(minimum_gap) or minimum_gap <= 0:
        raise ValueError("release separation must be positive and finite")
    panel = {}
    excluded = []
    for split,rows in source.items():
        panel[split] = []
        for original in rows:
            row = separated_row(original, minimum_gap, guidance, reward_design)
            if row is None:
                excluded.append(dict(split=split,task=original['id'],anatomy=original['task']['anatomy'],
                                     reason="no admissible pair of release stations"))
            else:
                panel[split].append(row)
    return panel, excluded


def write_start_audit(source, panel):
    columns = ['split','anatomy','source_task','source_mode','old_station_1','old_station_2','old_gap_mm',
               'new_station_1','new_station_2','new_gap_mm','old_planned_release_2_s','new_release_1_s',
               'new_release_2_s','old_route_1_mm','old_route_2_mm','new_route_1_mm','new_route_2_mm']
    with (OUT/'start_audit.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        for split,rows in panel.items():
            previous = {r['id']:r for r in source[split]}
            for r in rows:
                old = previous[r['source_task']]
                writer.writerow([split,r['task']['anatomy'],old['id'],old['mode'],*old['starts'],
                                 r['source_gap_mm'],*r['starts'],r['start_gap_mm'],old['release_s'][1],
                                 *r['release_s'],*old['length_mm'],*r['length_mm']])


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--legacy-staggered',action='store_true')
    parser.add_argument('--min-start-gap-mm',type=float,default=MIN_START_GAP_MM)
    parser.add_argument('--guidance',choices=['original','junction'],default='original')
    parser.add_argument('--reward-design',choices=['original','stage_stable','current_preview','safety_preview'],default='original')
    args = parser.parse_args()
    if args.legacy_staggered and (args.guidance!='original' or args.reward_design!='original'):
        parser.error('junction experiments use the simultaneous-release protocol')
    if args.legacy_staggered:
        panel, excluded = build_staggered_panel(), []
    else:
        source = json.loads((LEGACY/'panel.json').read_text())
        panel, excluded = build_panel(source,args.min_start_gap_mm,args.guidance,args.reward_design)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'panel.json').open('x') as f:
        json.dump(panel,f,indent=1)
    if not args.legacy_staggered:
        write_start_audit(source,panel)
    if excluded:
        (OUT/'excluded.json').write_text(json.dumps(excluded,indent=2))
