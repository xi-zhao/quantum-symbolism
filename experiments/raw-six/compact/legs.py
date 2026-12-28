"""Mixed actuator budgets. Rank by completion, forward distance and lateral drift."""
import itertools
import numpy as np
from multiprocessing import Pool
from paths import record, save_json, archive
import robot
from bots import go2


def search(pool):
    params=archive('go2')['params']
    threshold=record('go2')['trained']['distance']
    variants=[''.join(x)*4 for x in itertools.product('123',repeat=3)]
    validation=[]
    def screen(variants):
        for spec in variants:
            v=np.array(pool.map(go2,[(spec,params,i) for i in [5447,5549]]))
            n=int((v[:,0]==800).sum())
            rank=float(v[:,1].mean()-.75*abs(v[:,2]).mean())
            validation.append((spec,sum(map(int,spec)),n,rank))
    screen(variants)
    # Also let front and hind joints make different choices.
    best=sorted(validation,key=lambda a:a[2:],reverse=True)[:5]
    screen(sorted({a[0][:6]+b[0][6:] for a in best for b in best if a!=b}))
    save_json('legs_validation',validation)
    rows=[]
    for d in sorted(set(v[1] for v in validation)):
        spec,total,n,rank=max((v for v in validation if v[1]==d),key=lambda a:a[2:])
        if rank<10 or n<2 or d>=36:
            continue
        scores=pool.map(go2,[(spec,params,seed) for seed in range(20)])
        steps,m,y=np.array(scores).T
        success=int((steps==800).sum())
        passed=success==20 and m.mean()>=threshold
        rows.append(dict(spec=spec,total=total,max_gates=int(max(spec)),success=success,
                         distance=m.mean(),lateral=abs(y).mean(),passed=bool(passed),values=scores))
        print(spec,total,success,m.mean(),abs(y).mean(),passed,flush=True)
    save_json('legs',rows)


if __name__=='__main__':
    robot.model('go2')
    with Pool(2) as workers:
        search(workers)
