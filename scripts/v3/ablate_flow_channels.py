"""Keep selected network weights fixed and blank only their four added inputs at evaluation."""
import json
from multiprocessing import get_context
from pathlib import Path
import sys
import time
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.v3.eval_flow_arms import OUT,MODES,weights,nav,read
from scripts.v3.eval_dqn_10000 import write_csv


def replay(job):
    arm,k,index=job
    return nav.rollout(('dqn',weights(arm,k),index,False,0.,None,'test','none'))[0]


def main():
    while not (OUT/'by_flow.csv').exists():
        for fname in ['evaluation.log','confirmation.log']:
            if 'Traceback' in (OUT/fname).read_text():
                raise RuntimeError((OUT/fname).read_text()[-900:])
        time.sleep(4)
    selected=json.loads((OUT/'selected.json').read_text())
    panel=json.loads((OUT/'new_routes.json').read_text())
    data=[]
    with get_context('fork').Pool(20) as pool:
        for arm in MODES[1:]:
            k=selected[arm]
            path=OUT/f'blank_{arm}_{k}.jsonl'
            if not path.exists():
                blank=pool.map(replay,[(arm,k,r['index']) for r in panel],chunksize=1)
                tmp=path.with_suffix('.tmp')
                tmp.write_text(''.join(json.dumps(r)+'\n' for r in blank))
                tmp.replace(path)
            blank=read(path)
            full=read(OUT/f'confirm_{arm}_{k}.jsonl')
            assert len(blank)==len(full)==192 and [r['index'] for r in full]==[r['index'] for r in blank]
            data.append(dict(arm=arm,checkpoint=k,n=192,with_channels=sum(r['safe'] for r in full),
              blank_channels=sum(r['safe'] for r in blank),
              gained_by_input=sum(r['safe'] and not b['safe'] for r,b in zip(full,blank)),
              lost_by_input=sum(b['safe'] and not r['safe'] for r,b in zip(full,blank))))
            print(data[-1],flush=True)
    write_csv(OUT/'blank_channels.csv',data)


if __name__=='__main__':
    torch.set_num_threads(1)
    main()
