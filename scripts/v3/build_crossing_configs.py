"""Generate the Phase C crossing-conflict configurations (N = min(3, m)) for a task set."""
import argparse, json, multiprocessing as mp, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def one(t):
    from marl.v3.scene import BaseTask, SceneBuilder
    from marl.v3.vessel_graph import VesselGraph
    from marl.v3.configuration import Planner, crossing_configuration
    sb = SceneBuilder(BaseTask(**t['task'])); g = VesselGraph(sb.probe)
    pl = Planner(g, sb.targets, sb.root_station)
    k = min(3, t['task']['n_targets'])
    cfg, log = crossing_configuration(pl, k)
    out = dict(base_task_hash=t['base_task_hash'], task=t['task'], anatomy_group=t['anatomy_group'], arm='crossing', log=log)
    if cfg is not None:
        out.update(configuration=cfg.to_dict(), configuration_hash=cfg.hash(sb.base_task_hash))
    sb.close()
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--tasks', type=Path, required=True); ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    from marl.v3.configuration import jsonable
    tasks = json.loads(a.tasks.read_text())['tasks']
    with mp.get_context('spawn').Pool(a.workers) as pool, open(a.out, 'w') as fh:
        for r in pool.imap_unordered(one, tasks):
            fh.write(json.dumps(r, default=jsonable) + '\n')
    rows = [json.loads(l) for l in a.out.read_text().splitlines()]
    print(len(rows), 'tasks', sum(r['log']['found'] for r in rows), 'with a crossing configuration')


if __name__ == '__main__':
    main()
