"""Replay both classical methods on all paired routes to locate contact exposure."""
from multiprocessing import Pool
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.v3.full_navigation_panel import OUT
from scripts.v3.full_navigation_episode import episode


def replay(job):
    row, original = job
    torch.set_num_threads(1)
    result, _, _ = episode(row, original["flow"], "pair", original["method"], 12, None,
                           0, diagnostics=True)
    for key in ("wall_s", "success", "time_s", "release_s", "arrival_s", "action_counts", "safe"):
        assert result[key] == original[key], (key,original["task"])
    assert np.isclose(sum(result["wall_by_cluster_s"]), result["wall_s"])
    return result


def summarize_contacts(result):
    details = pd.DataFrame(result)
    for name in ("post_arrival_wall_s","finished_with_peer_command_wall_s"):
        details[name] = details[name].map(sum)
    details["unreleased_second"] = details.release_s.map(lambda times: times[1] is None)
    cols = ["success","safe","wall_s","post_arrival_wall_s","finished_with_peer_command_wall_s",
            "dual_active_s","incompatible_requests_s","unreleased_second","lost"]
    details.groupby(["method","deployment"])[cols].sum().to_csv(OUT/"classic_contact_totals.csv")


if __name__ == "__main__":
    tasks = {r["id"]:r for r in json.loads((OUT/"panel.json").read_text())["test"]}
    rows = [json.loads(s) for s in (OUT/"classical.jsonl").read_text().splitlines()]
    jobs = [(tasks[r["task"]],r) for r in rows if r["team"]=="pair"]
    with Pool(4) as pool:
        result = pool.map(replay,jobs)
    (OUT/"classic_pair_diagnostics.jsonl").write_text("".join(json.dumps(r)+"\n" for r in result))
    summarize_contacts(result)
