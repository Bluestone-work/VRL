"""Counterfactual with two independent commands, using the original visual policies."""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.v3.full_navigation_episode import episode
from scripts.v3.full_navigation_panel import OUT


def run(job):
    row, flow, method = job
    torch.set_num_threads(1)
    result, _, _ = episode(row,flow,"pair",method,12,None,0,ablation="independent",diagnostics=True)
    return result


if __name__ == "__main__":
    tested = {r["id"]: r for r in json.loads((OUT/"panel.json").read_text())["test"]}
    pairs = [json.loads(l) for l in (OUT/"classic_pair_diagnostics.jsonl").read_text().splitlines()]
    jobs = [(tested[r["task"]],r["flow"],r["method"]) for r in pairs]
    with Pool(6) as pool:
        results = pool.map(run, jobs)
    (OUT/"independent_drive.jsonl").write_text("".join(json.dumps(r)+"\n" for r in results))
