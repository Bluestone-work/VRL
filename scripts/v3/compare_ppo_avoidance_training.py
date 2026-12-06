"""Compare independent continuations of the same continuous PPO checkpoint."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from scripts.v3 import refine_continuous_obstacle_avoidance as exp


VARIANTS = {
    'small_noise': (.05, 0., (28, 48)),
    'risk_weighted': (.08, 3., (28, 48)),
    'dense_curriculum': (.08, 0., (28, 48, 48, 48)),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parent', type=Path)
    parser.add_argument('variant', choices=VARIANTS)
    parser.add_argument('--workers', type=int, default=5)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    parent = args.parent.resolve()
    out = parent / 'parallel' / args.variant
    out.mkdir(parents=True, exist_ok=True)
    std, boost, counts = VARIANTS[args.variant]
    panel = exp.rp.exp.load(exp.previous.PANEL)
    protocol = exp.rp.exp.load(parent / 'protocol.json')
    used = set(protocol['demo']) | {index for stage in protocol['stages'] for index in stage['routes']}
    rng = np.random.default_rng(77209)
    unused = [c for c in panel['train'] if c['index'] not in used]
    train = [unused[i] for i in rng.permutation(len(unused))[:128]]
    val_by_id = {c['index']: c for c in panel['validation']}
    validation = [val_by_id[index] for index in protocol['validation']]
    source = parent / 'history_safety_04.pt'
    weights = out / 'actor.pt'
    exp.rp.cam.fix_json(out / 'protocol.json', dict(variant=args.variant, source=exp.rp.cam.digest(source),
        routes=[c['index'] for c in train], noise=std, risk_weight=boost, counts=counts,
        validation=protocol['validation'], code=exp.rp.cam.digest(__file__),
        training_code=exp.rp.cam.digest(exp.__file__), device=args.device))
    exp.rp.cam.single_thread()
    torch.manual_seed(77209)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=exp.rp.cam.single_thread) as pool:
        if not weights.exists():
            jobs = [(case, 'train', counts[i % len(counts)], 'sample', 'history_safety', source, 5, std)
                    for i, case in enumerate(train)]
            rows, batch = exp.collect(pool, jobs)
            model = exp.ActorCritic(True).to(args.device)
            model.load_state_dict(torch.load(source, map_location=args.device, weights_only=True))
            anchor = exp.ActorCritic(True).to(args.device)
            anchor.load_state_dict(torch.load(parent / 'history_safety_00.pt',
                                              map_location=args.device, weights_only=True))
            anchor.eval()
            exp.fit(model, batch, args.device, anchor, risk_weight=boost)
            torch.save(model.state_dict(), weights.with_suffix('.tmp'))
            exp.rp.exp.save(out / 'training.json', dict(decisions=len(batch['action']),
                           risk_decisions=int(batch['risk'].sum()), records=rows))
            weights.with_suffix('.tmp').replace(weights)
        rows = exp.evaluate(pool, validation, out, 'validation', 'history_safety', weights)
        scores = {c: exp.previous.summary(records, records) for c, records in rows.items()}
        score = exp.old.validation_score(rows)
        exp.rp.exp.save(out / 'validation_summary.json', dict(score=score, by_density=scores))
        print(args.variant, score, flush=True)


if __name__ == '__main__':
    main()
