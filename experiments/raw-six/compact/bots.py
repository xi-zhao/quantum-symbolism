"""Evaluate closed-loop budgets using the original MuJoCo scenes and initial-state protocol."""
import sys
from multiprocessing import Pool
import numpy as np
from paths import MODELS, archive, save_json, record
import robot, hands


def program(spec,params,t,q,v):
    a,b,_,_,_,_,h,k = robot.dog_policy(params,'no_body')[0](t,q,v)
    if len(spec)==12:
        return [[('y',h[i])] if mode=='1' else
                [('y',k[i]),('y',h[i])] if mode=='2' else
                [('y',k[i]-a[i]),('z',b[i]),('y',h[i])] for i,mode in enumerate(spec)]
    if spec=='3-no-rate':
        return [[('y',-a[i]),('z',b[i]),('y',h[i])] for i in range(12)]
    if spec=='3-rate':
        return [[('y',k[i]-a[i]),('z',b[i]),('y',h[i])] for i in range(12)]
    if spec=='2':
        return [[('y',h[i]),('y',k[i])] for i in range(12)]
    return [([('y',-a[i]),('z',b[i])] if spec[i%3]=='1' else [])+
            [('y',h[i]),('y',k[i])] for i in range(12)]


def dog_stepper(spec,p):
    angles,scale,_ = robot.dog_policy(p,'no_body')
    mask = np.tile([c=='1' for c in spec],4) if len(spec)==3 else 1
    if spec=='2':
        mask = 0
    if len(spec)==12:
        take=np.array([int(v) for v in spec])
        def mixed(t,q,v):
            a,b,_,_,_,_,h,k = angles(t,q,v)
            a = np.where(take==3,a,0.)-np.where(take==1,0.,k)
            b = np.where(take==3,b,0.)
            return scale*(np.cos(a)*np.cos(h)+np.sin(a)*np.cos(b)*np.sin(h))
        return mixed
    def act(t,q,v):
        a,b,_,_,_,_,h,k = angles(t,q,v)
        a = a*mask
        if spec=='3-rate':
            a = a-k
        if not spec.startswith('3-'):
            h = h+k
        return scale*(np.cos(a)*np.cos(h)+np.sin(a)*np.cos(b)*np.sin(h))
    return act


def go2(job):
    import mujoco as mj
    spec,params,seed = job
    control = dog_stepper(spec,params)
    m = robot.model('go2')
    d = mj.MjData(m)
    mj.mj_resetDataKeyframe(m,d,0)
    rng = np.random.default_rng(seed)
    d.qpos[7:] += rng.uniform(-.02,.02,12)
    d.qvel[:6] += rng.uniform(-.08,.08,6)
    mj.mj_forward(m,d)
    for i in range(800):
        d.ctrl[:] = control(d.time,d.qpos,d.qvel)
        mj.mj_step(m,d,nstep=5)
        q = d.qpos
        if q[2]<.15 or q[4]**2+q[5]**2>.18:
            break
    return [i+1, float(q[0]),float(q[1])]


def evaluate_hand(pool):
    ref = record('revo3')['trained']
    table = []
    for depth in (1,2,3):
        p = np.load(MODELS/f'hand{depth}.npy')
        values = pool.map(hands.run,[(p,depth,10000,seed) for seed in range(10)])
        steps,path,vec = np.array(values).T
        count = int((steps==10000).sum())
        ok = count==10 and path.mean()>=ref['path'] and vec.mean()>=ref['integrated']
        lengths = list(map(len,hands.schedules(p,0.,np.zeros(28),depth)))
        row = dict(model=f'hand{depth}',max_gates=max(lengths),total=sum(lengths),success=count,path=path.mean(),
                   integrated=vec.mean(),passed=bool(ok),values=values)
        table.append(row)
        print('revo3',depth,count,path.mean(),vec.mean(),ok,flush=True)
        save_json('revo3',table)


def evaluate_dog(pool):
    p = archive('go2')['params']
    threshold = record('go2')['trained']['distance']
    specs = ['2','3-no-rate','3-rate','001','010','100','011','101','110','111']
    choices = []
    for spec in specs:
        val = pool.map(go2,[(spec,p,i) for i in range(5300,5304)])
        tmp = np.array(val)
        n = [len(g) for g in program(spec,p,0,np.zeros(19),np.zeros(18))]
        choices.append((spec,max(n),sum(n),int((tmp[:,0]==800).sum()),float(tmp[:,1].mean())))
    save_json('go2_validation',choices)
    table = []
    for cost in sorted(set(t[2] for t in choices)):
        spec,depth,total,_,_ = max((v for v in choices if v[2]==cost),key=lambda v:v[3:])
        values = pool.map(go2,[(spec,p,i) for i in range(20)])
        steps,m,y = np.array(values).T
        count = int((steps==800).sum())
        ok = count==20 and m.mean()>=threshold
        row = dict(spec=spec,max_gates=depth,total=total,success=count,distance=m.mean(),
                   lateral=abs(y).mean(),passed=bool(ok),values=values)
        table.append(row)
        print('go2',spec,total,count,m.mean(),abs(y).mean(),ok,flush=True)
        save_json('go2',table)


if __name__=='__main__':
    robot.model('go2')
    robot.model('revo3')
    with Pool(2) as workers:
        evaluate_dog(workers)
        evaluate_hand(workers)
