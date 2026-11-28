"""Phase C: temporal coordination arms on fixed configurations taken from the Phase B test run.

Configuration sources (frozen, from CONFIGURATION_RESULTS/test_runs.jsonl):
  ordinary  the proposed configuration of each task (optimised release, few shared segments)
  shared    the fixed root-release configuration (N = min(3, m), every cluster through the trunk):
            the pre-defined high-conflict condition
Only the coordination layer and hold mode differ between arms; local controller = pure pursuit.
"""
from __future__ import annotations

import argparse, json, multiprocessing as mp, subprocess, sys, time, traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from marl.v3.configuration import jsonable  # noqa: E402

ARMS = {'none': ('none', 'zero'), 'tpg_zero_hold': ('tpg', 'zero'), 'tpg': ('tpg', 'station'),
        'stpg': ('stpg', 'station'), 'ccbs': ('ccbs', 'station'), 'proposed': ('proposed', 'station'),
        'proposed_no_headway': ('proposed_no_headway', 'station'),
        'abl_hw_exempt': ('proposed:exempt', 'station'),
        'abl_hw_one_band': ('proposed:one_band', 'station'),
        'abl_hw_instant': ('proposed:instant', 'station'),
        'abl_hw_sticky': ('proposed:sticky', 'station'),
        'abl_hw_swap_only': ('proposed:swap_only', 'station'),
        'abl_hw_unbounded': ('proposed:unbounded', 'station'),
        'pilot_v2_v3': ('proposed:one_band,instant', 'station')}
SOURCE_ARM = {'ordinary': 'proposed', 'shared': 'fixedN_root'}


def run_job(job):
    task_doc, config_row, source, arms, commit = job
    rows = []
    try:
        from marl.v3.scene import BaseTask, SceneBuilder
        from marl.v3.execute import run_configuration
        from scripts.make_nmi_figures_v3 import config_from
        sb = SceneBuilder(BaseTask(**task_doc['task']))
        assert sb.base_task_hash == task_doc['base_task_hash']
        cfg = config_from(config_row)
    except Exception:
        return [dict(base_task_hash=task_doc['base_task_hash'], source=source, arm=a, error=traceback.format_exc()) for a in arms]
    for arm in arms:
        t0 = time.monotonic()
        try:
            kind, hold = ARMS[arm]
            summary, _ = run_configuration(sb, cfg, coordination=kind, hold_mode=hold)
            rows.append(dict(task=task_doc['task'], anatomy_group=task_doc['anatomy_group'], base_task_hash=sb.base_task_hash,
                             source=source, arm=arm, configuration_hash=config_row['configuration_hash'],
                             n=cfg.n, executed=summary, wall_seconds=float(time.monotonic() - t0), commit=commit))
        except Exception:
            rows.append(dict(task=task_doc['task'], base_task_hash=task_doc['base_task_hash'], source=source, arm=arm,
                             error=traceback.format_exc(), commit=commit))
    sb.close()
    return rows


def _child(job, conn):
    try:
        conn.send(run_job(job))
    finally:
        conn.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tasks', type=Path, required=True)
    ap.add_argument('--phase-b-runs', type=Path, required=True)
    ap.add_argument('--plan', required=True, help='source:arm1,arm2;source:arm...')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=18)
    ap.add_argument('--timeout', type=float, default=2400.)
    ap.add_argument('--source-arm', default='', help='override, e.g. shared=fixedN3_root')
    a = ap.parse_args()
    tasks = json.loads(a.tasks.read_text())['tasks']
    for kv in filter(None, a.source_arm.split(',')):
        k_, v_ = kv.split('='); SOURCE_ARM[k_] = v_
    cfgs = {}
    for l in a.phase_b_runs.read_text().splitlines():
        r = json.loads(l)
        if 'error' not in r:
            cfgs[(r['base_task_hash'], r['arm'])] = r
    done = set()
    if a.out.exists():
        for l in a.out.read_text().splitlines():
            r = json.loads(l)
            if 'error' not in r:
                done.add((r['base_task_hash'], r['source'], r['arm']))
    commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    jobs = []
    for part in a.plan.split(';'):
        source, arms = part.split(':'); arms = arms.split(',')
        for t in tasks:
            todo = [x for x in arms if (t['base_task_hash'], source, x) not in done]
            if todo:
                jobs.append((t, cfgs[(t['base_task_hash'], SOURCE_ARM[source])], source, todo, commit))
    print(f'{len(jobs)} jobs, {sum(len(j[3]) for j in jobs)} episodes, commit {commit}', flush=True)
    ctx = mp.get_context('spawn'); running = {}; pending = list(jobs); k = 0
    while pending or running:
        while pending and len(running) < a.workers:
            job = pending.pop(0); recv, send = ctx.Pipe(duplex=False)
            proc = ctx.Process(target=_child, args=(job, send), daemon=True); proc.start(); send.close()
            running[proc] = (job, recv, time.monotonic())
        time.sleep(.5)
        for proc in list(running):
            job, recv, t0 = running[proc]; rows = None
            if recv.poll():
                try:
                    rows = recv.recv()
                except EOFError:
                    rows = None
                proc.join(5)
            elif not proc.is_alive():
                rows = [dict(base_task_hash=job[0]['base_task_hash'], source=job[2], arm=x, error=f'exit {proc.exitcode}') for x in job[3]]
            elif time.monotonic() - t0 > a.timeout:
                proc.kill(); proc.join(5)
                rows = [dict(base_task_hash=job[0]['base_task_hash'], source=job[2], arm=x, error='timeout') for x in job[3]]
            if rows is not None:
                running.pop(proc); recv.close(); k += 1
                with open(a.out, 'a') as fh:
                    for r in rows:
                        fh.write(json.dumps(r, default=jsonable) + '\n')
                print(f'[{k}/{len(jobs)}] {job[2]} {job[0]["task"]["anatomy"]} errors={sum("error" in r for r in rows)}', flush=True)


if __name__ == '__main__':
    main()
