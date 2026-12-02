"""Evaluate intermediate junction centres under the same biplane protocol as evaluate.py."""
import json
from multiprocessing import get_context

from evaluate import ARMS, MODELS, OUT, exp, torch


def run_route(case):
    records=[]
    for arm in ARMS:
        weights='' if arm=='rule' else str(exp.OUT/f'{arm}_{MODELS[arm]}.pt')
        row,_=exp.rollout((arm,case['index'],'test',weights,0.,0),
                          active_speed_mm_s=1.5,image_guidance='forks')
        assert all(row[k]==v for k,v in case.items())
        records.append(dict(method=arm,guidance='forks',**row))
    return records


def main():
    torch.set_num_threads(1)
    panel=json.loads((exp.OUT/'panels.json').read_text())['confirm']
    assert len(panel)==len({r['index'] for r in panel})==768
    journal=OUT/'forks_progress.jsonl'
    finished={}
    if journal.exists():
        for line in journal.read_text().splitlines():
            batch=json.loads(line)
            finished[batch[0]['index']]=batch
    with get_context('fork').Pool(18) as pool, journal.open('a') as f:
        for batch in pool.imap_unordered(run_route,[c for c in panel if c['index'] not in finished]):
            finished[batch[0]['index']]=batch
            f.write(json.dumps(batch)+'\n')
            f.flush()
            if len(finished)%96==0:
                print(len(finished),'of 768 routes, all three methods',flush=True)
    rows=[]
    for c in panel:
        batch=finished[c['index']]
        assert [r['method'] for r in batch]==list(ARMS)
        assert all(all(r[k]==v for k,v in c.items()) for r in batch)
        rows.extend(batch)
    exp.table(OUT/'forks_routes.csv',rows)
    journal.unlink()


if __name__=='__main__':
    main()
