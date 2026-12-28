"""Revo3 pulse search. Use the same integrated angular speed and vector metrics."""
from multiprocessing import Pool
import numpy as np
from paths import archive, MODELS, save_json
import robot


def angles(p,t,q,depth):
    freq = p[0]
    base,amp,phase = p[1:64].reshape(3,21)
    mode = int(p[64])
    gain = p[67]
    delta = q[:21]-base
    theta = freq*t+phase
    tilt = np.arccos(base-.62)
    if depth==3:
        if mode==0:
            return -amp, theta, tilt+gain*delta
        if mode==1:
            return -amp+gain*delta, theta, tilt
        if mode==2:
            return -amp, theta+gain*delta, tilt
        return -amp, theta+p[65]*(q[22]-.003), tilt
    if depth==2:
        return theta, tilt+gain*delta
    return (theta,)


def schedules(p,t,q,depth):
    """Actual rotations. The fast propagator fuses two Rz terms for modes 2 and 3."""
    if depth == 3 and int(p[64]) in (2,3):
        base,amp,phase = p[1:64].reshape(3,21)
        feedback = (p[67]*(q[:21]-base) if int(p[64])==2 else
                    np.full(21,p[65]*(q[22]-.003)))
        terms = (-amp,p[0]*t+phase,feedback,np.arccos(base-.62))
        axes = 'yzzy'
    else:
        terms = angles(p,t,q,depth)
        axes = {1:'y',2:'yx',3:'yzy'}[depth]
    return [list(zip(axes,values)) for values in zip(*terms)]


def policy(p,t,q,depth):
    g = angles(p,t,q,depth)
    if depth==3:
        a,b,c = g
        z = np.cos(a)*np.cos(c)-np.sin(a)*np.cos(b)*np.sin(c)
    elif depth==2:
        z = np.cos(g[0])*np.cos(g[1])
    else:
        z = np.cos(g[0])
    return .62+z


def run(job):
    import mujoco as mj
    p,depth,steps,seed = job
    m = robot.model('revo3')
    d = mj.MjData(m)
    mj.mj_resetData(m,d)
    d.qpos[21:23] += np.random.default_rng(seed).uniform(-.001,.001,2)
    mj.mj_forward(m,d)
    vel = np.empty((steps,3))
    for i in range(steps):
        q = d.qpos
        d.ctrl[:] = policy(p,d.time,q,depth)
        mj.mj_step(m,d)
        vel[i] = d.qvel[24:27]
        if q[23]<.012 or abs(q[21]+.092)>.075 or abs(q[22]-.003)>.075:
            break
    vel = vel[:i+1]*.002/(2*np.pi)
    return [i+1, float(np.linalg.norm(vel,axis=1).sum()),
            float(np.linalg.norm(vel.sum(0)))]


def merit(values,steps):
    n,path,vec = np.asarray(values).T
    return vec + .1*path + (n/steps - 1)*2


def search(depth,pool):
    rng = np.random.default_rng(912+depth)
    p = archive('revo3')['params']
    p[64] = 0
    sigma = np.r_[1.,np.full(21,.08),np.full(21,.08),np.full(21,.25),
                  0.,9.,0.,.18,0.]
    low,high = robot.hand_init()[2:]
    low[67],high[67] = -1.8,1.8
    if depth==2:
        sigma[1:22] = .27
        p[67] = .45
    take = []
    for g in range(10 if depth>1 else 4):
        candidates = (p + rng.normal(size=(14,len(p)))*sigma*.92**g).clip(low,high)
        candidates[0] = p
        if depth==3 and g<3:
            candidates[1:,64] = np.arange(13)%4
        lengths = 1000
        vals = pool.map(run,[(u,depth,lengths,4050+g) for u in candidates])
        scores = merit(vals,lengths)
        p = candidates[scores.argmax()]
        take.append(p.copy())
        print('hand',depth,g,np.round(vals[scores.argmax()],4),int(p[64]),flush=True)
    # Rank on fresh perturbations, independent of final seeds 0...9.
    scores = pool.map(run,[(u,depth,4000,5201) for u in take])
    ix = int(merit(scores,4000).argmax())
    return take[ix],scores


if __name__=='__main__':
    robot.model('revo3')
    validation = {}
    with Pool(2) as pool:
        for d in (3,2,1):
            p,v = search(d,pool)
            validation[d] = v
            np.save(MODELS/f'hand{d}.npy',p)
            save_json('hand_validation',validation)
            print('selected',d,v[int(merit(v,4000).argmax())],flush=True)
