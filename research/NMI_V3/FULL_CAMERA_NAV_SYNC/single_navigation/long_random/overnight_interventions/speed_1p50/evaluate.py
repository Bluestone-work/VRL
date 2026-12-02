"""From the repository root, run with navrl Python and BLAS threads set to one."""
import json
import sys
from multiprocessing import get_context
from pathlib import Path

import torch

sys.path.insert(0, str(Path.cwd()))
from scripts.v3 import overnight_intervention_dqn as exp

MAX_SPEED = 1.5
ARMS = ('rule', 'optical', 'risk_aware')
OUT = Path(__file__).resolve().parent


def run_case(job):
    arm, checkpoint, case = job
    row, _ = exp.rollout((arm, case['index'], 'test', checkpoint, 0., 0),
                         active_speed_mm_s=MAX_SPEED)
    assert all(row[key] == value for key, value in case.items())
    return arm, row


def main():
    torch.set_num_threads(1)
    panel = json.loads((exp.OUT / 'panels.json').read_text())['confirm']
    assert len(panel) == len({case['index'] for case in panel}) == 768
    selection = json.loads((exp.OUT / 'selection.json').read_text())
    weights = {'rule': '', **{arm: str(exp.OUT / f'{arm}_{step}.pt') for arm, step in selection.items()}}
    jobs = [(arm, weights[arm], case) for case in panel for arm in ARMS]
    results = {arm: {} for arm in ARMS}
    with get_context('fork').Pool(18) as pool:
        for number, (arm, row) in enumerate(pool.imap_unordered(run_case, jobs, chunksize=3), 1):
            results[arm][row['index']] = row
            if number % 192 == 0:
                print(f'{number}/{len(jobs)} completed', flush=True)
    summary, paired = [], []
    for arm in ARMS:
        rows = [results[arm][r['index']] for r in panel]
        stem = Path(weights[arm]).stem
        baseline = json.loads((exp.OUT / f'confirm_{arm}_{stem}.json').read_text())
        assert len(rows) == len(baseline) == len(panel)
        for case, old, new in zip(panel, baseline, rows):
            assert all(old[key] == value for key, value in case.items())
            paired.append(dict(method=arm, **case, ending_1p00=old['ending'],
                               ending_1p50=new['ending'], wall_1p50=new['wall'],
                               particle_1p50=new['particle'], scored_time_1p50_s=new['time_s']))
        summary.append(exp.scores(arm, selection.get(arm, 0), baseline, rows))
    # In this table the comparison strategy is the same method at 1.00 mm/s.
    for row in summary:
        row['safe_1p00'] = row.pop('rule_safe')
        row['safe_1p50'] = row.pop('safe')
    exp.table(OUT / 'paired_routes.csv', paired)
    exp.table(OUT / 'summary.csv', summary)


if __name__ == '__main__':
    main()
