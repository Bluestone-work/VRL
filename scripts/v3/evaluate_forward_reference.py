"""Fixed action zero with the regular camera, stage switching, tracking, and common actuator."""
import argparse
import json
from multiprocessing import get_context
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.v3.full_navigation_episode import episode
from scripts.v3.train_junction_guidance import DEST
from scripts.v3.full_navigation_panel import PROFILES


class StandardForward(torch.nn.Module):
    def forward(self, history, mask):
        scores = torch.zeros_like(mask, dtype=torch.float32)
        scores[:, 0] = 1.
        return scores


def run(job):
    row, flow = job
    result, _, _ = episode(row, flow, 'pair', 'dqn', 12, StandardForward(), 41)
    assert all(sum(counts[1:]) == 0 for counts in result['action_counts'])
    result['method'] = 'forward'
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(1)
    folder = DEST / 'current_preview'
    rows = json.loads((folder / 'panels.json').read_text())['fork_current']['test']
    with get_context('fork').Pool(args.workers) as pool, (folder / 'forward.jsonl').open('w') as out:
        for result in pool.imap(run, [(row, flow) for row in rows for flow in PROFILES]):
            out.write(json.dumps(result) + '\n')
            out.flush()
