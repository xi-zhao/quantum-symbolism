"""Full MuJoCo evaluation on seeds excluded from optimization and selection."""
import json
import os
from multiprocessing import Pool
from pathlib import Path
import sys
import numpy as np
from robot import HERE, simulate, dog_init, hand_init, model


def job(args):
    task,p,steps,seed,mode = args
    return simulate(task,p,steps,seed,mode)[0]


def evaluate(folder,task,workers):
    folder.mkdir(exist_ok=True, parents=True)
    model(task)
    dog = task == 'go2'
    models = Path(os.environ.get('RAW6_MODELS',HERE/'models'))
    params = np.load(models/(task+'.npz'))['params']
    init = (dog_init() if dog else hand_init())[0]
    steps, count = (800,20) if dog else (10000,10)
    out = {}
    with Pool(workers) as pool:
        for mode in ['trained','no_body','no_clock','initial'] + (['frozen_sensors'] if dog else []):
            p = init if mode=='initial' else params
            a = np.array(pool.map(job,[(task,p,steps,i,mode) for i in range(count)]))
            report = dict(success=int((a[:,0]==steps).sum()),episodes=count,
                          mean_steps=float(a[:,0].mean()),values=a.tolist())
            if dog:
                report.update(distance=float(a[:,1].mean()),lateral=float(abs(a[:,2]).mean()))
            else:
                report.update(path=float(a[:,1].mean()),
                              integrated=float(np.linalg.norm(a[:,2:5],axis=1).mean()))
            print(task,mode,{k:v for k,v in report.items() if k!='values'},flush=True)
            out[mode] = report
    demo,trace = simulate(task,params,steps,capture=True)
    out['unperturbed'] = demo.tolist()
    (folder/(task+'.json')).write_text(json.dumps(out,indent=2)+'\n')
    np.savez_compressed(folder/(task+'_demo.npz'),trace=trace)


if __name__ == '__main__':
    for task in ['go2','revo3']:
        evaluate(Path(sys.argv[1]),task,int(sys.argv[2]))
