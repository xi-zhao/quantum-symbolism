"""Second family: assign gates per actuator instead of shortening them all alike."""
import numpy as np
from multiprocessing import Pool
from paths import MODELS, save_json, record
import robot


def initial(depth):
    p = np.load(MODELS/'hand3.npy')
    base,amp,phase = p[1:64].reshape(3,-1)
    tilt = np.arccos(base-.62)
    rest = np.arccos(np.cos(amp)*np.cos(tilt))
    gain = np.arccos(np.sin(amp)*np.sin(tilt))
    mask = (abs(base-.62)<.25) & (abs(amp)>.22)
    return np.r_[p[0],-.1,p[65],rest,gain,phase,mask]


def unpack(p):
    biases,scales,phases,mask = p[3:].reshape(4,-1)
    return biases,scales,phases,mask>.5


def schedules(p,depth,t,q):
    biases,scales,phases,mask = unpack(p)
    return [([('y',p[0]*t+phases[j])] +
             ([('x',scales[j]+p[2]*(q[22]-.003))] if depth==2 else []))
            if mask[j] else [('y',biases[j]+p[1]*q[j])] for j in range(21)]


def run(job):
    import mujoco as mj
    p,depth,n,seed = job
    m = robot.model('revo3')
    d = mj.MjData(m)
    mj.mj_resetData(m,d)
    d.qpos[21:23] += np.random.default_rng(seed).uniform(-.001,.001,2)
    mj.mj_forward(m,d)
    bias,gain,phase,mask = unpack(p)
    vel = np.empty((n,3))
    for i in range(n):
        q = d.qpos
        periodic = np.cos(p[0]*d.time+phase)
        if depth==2:
            periodic *= np.cos(gain+p[2]*(q[22]-.003))
        hold = np.cos(bias+p[1]*q[:21])
        d.ctrl[:] = .62+np.where(mask,periodic,hold)
        mj.mj_step(m,d)
        vel[i] = d.qvel[24:27]
        if q[23]<.012 or abs(q[21]+.092)>.075 or abs(q[22]-.003)>.075:
            break
    vel = vel[:i+1]*.002/(2*np.pi)
    return [i+1,float(np.linalg.norm(vel,axis=1).sum()),float(np.linalg.norm(vel.sum(0)))]


def score(v,steps):
    n,path,vec = np.asarray(v).T
    return np.minimum(path/4.99,vec/3.27) + .01*vec + 5*(n/steps-1)


def search(depth,pool):
    rng = np.random.default_rng(12050+depth)
    mu = initial(depth)
    sigma = np.r_[.96,.075,8.,np.full(21,.104),np.full(21,.105),np.full(21,.3),np.zeros(21)]
    best = []
    for it in range(10):
        n=1600
        trials = mu + rng.normal(size=(12,len(mu)))*sigma
        trials[:,0] = trials[:,0].clip(6.,22.)
        trials[:,1] = trials[:,1].clip(-.45,.45)
        trials[0]=mu
        for j in range(1,len(trials)):
            if it==0 and depth==1:
                trials[j,-21:]=0
                trials[j,-21+rng.choice(21,size=1+j%4,replace=False)]=1
            else:
                pos=rng.choice(21,size=j%4,replace=False)
                trials[j,-21+pos]=1-trials[j,-21+pos]
        vals=pool.map(run,[(p,depth,n,7300+it) for p in trials])
        index=score(vals,n).argmax()
        mu=trials[index]
        best.append(mu.copy())
        print('gener',depth,it,np.round(vals[index],4),int(mu[-21:].sum()),flush=True)
    valid=pool.map(run,[(p,depth,10000,s) for p in best for s in (7411,7412)])
    ix=score(valid,10000).reshape(-1,2).min(1).argmax()
    print('validation',depth,ix,valid[2*ix:2*ix+2],flush=True)
    return best[ix],dict(index=int(ix),validation=valid)


if __name__=='__main__':
    robot.model('revo3')
    rows=[]
    target=record('revo3')['trained']
    with Pool(2) as pool:
        for depth in (1,2):
            p,log=search(depth,pool)
            np.save(MODELS/f'fingers{depth}.npy',p)
            save_json(f'fingers{depth}_validation',log)
            v=pool.map(run,[(p,depth,10000,seed) for seed in range(10)])
            n,path,vec=np.array(v).T
            total=21+int((depth-1)*p[-21:].sum())
            ok=bool((n==10000).all() and path.mean()>=target['path'] and vec.mean()>=target['integrated'])
            rows.append(dict(total=total,max_gates=depth,success=int((n==10000).sum()),path=path.mean(),
                             integrated=vec.mean(),passed=ok,values=v))
            save_json('fingers',rows)
            print('test',depth,total,(n==10000).sum(),path.mean(),vec.mean(),ok,flush=True)
