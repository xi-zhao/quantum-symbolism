"""One wire per setting. Each sensor goes to its own gate. No external PD controller."""
import json
import os
from pathlib import Path
from functools import lru_cache
import numpy as np

HERE = Path(__file__).resolve().parent
TAU = 2 * np.pi


def z_output(angles):
    # Ry(-a), Rz(b), Rz(c), Rx(d), Rz(e), Rz(f), Ry(h), Ry(k).
    # Exact Bloch propagation, fusing adjacent gates on the same axis.
    a, b, c, d, e, f, h, k = angles
    x, z = -np.sin(a), np.cos(a)
    x, y = x*np.cos(b+c), x*np.sin(b+c)
    y, z = np.cos(d)*y - np.sin(d)*z, np.sin(d)*y + np.cos(d)*z
    x = np.cos(e+f)*x - np.sin(e+f)*y
    return z*np.cos(h+k) - x*np.sin(h+k)


@lru_cache()
def model(task):
    import mujoco as mj
    path = 'go2/scene.xml' if task == 'go2' else 'hand/revo3_ball_scene.xml'
    return mj.MjModel.from_xml_path(str(Path(os.environ.get('SCENES','.')) / path))


def dog_init():
    # Frequency, two oscillation magnitudes and lag, resting angles,
    # front tilt, stance, abduction swing, torso gains, local sensor gains.
    return (np.array([2.45,.21,-1.05,.18,.87,-1.74,0,.04,.01,.5,.014,.42,.016,61.,2.]),
            np.array([.38,.056,.49,.065,.065,.11,.05,.04,.045,.4,.025,.34,.027,10.,.4]),
            np.array([1.8,.08,-2.2,.06,.68,-2.,-.18,-.09,-.12,-1.,-.1,-1.,-.1,42,1.2]),
            np.array([4.1,.46,.25,.56,1.09,-1.42,.18,.15,.12,2.,.12,2.,.12,94,3.6]))


def dog_policy(p, mode='trained'):
    freq, hip, lag, calf, hip0, calf0, lean, spread, swing, torso, rx, yaw, spin, kp, kd = p
    side = np.array([1,-1,1,-1])
    front = np.array([1,1,-1,-1])
    scale = np.tile([23.7,23.7,45.43],4)
    bias = np.column_stack([side*spread, hip0+front*lean, np.full(4,calf0)]).ravel()
    amp = np.column_stack([swing*side, np.full(4,hip), np.full(4,calf)]).ravel()*kp/scale
    phase = (np.array([0,np.pi,np.pi,0])[:,None] + [-1,lag,0]).ravel()
    mirror = np.column_stack([side,front,side]).ravel()
    select = np.tile([4,5,4],4)
    sign = np.repeat(side,3)
    if mode == 'no_body':
        torso = rx = yaw = spin = 0
    if mode == 'no_clock':
        freq = 0
    k = kp / scale
    v_gain = kd / scale
    def angles(t,q,v):
        return (amp, (TAU*freq)*t + phase, 2*torso*mirror*q[select],
                rx*mirror*v[select-1], 2*yaw*sign*q[6], spin*sign*v[5],
                k*q[7:] + (np.pi/2 - k*bias), v_gain*v[6:])
    return angles, scale, 0.


def hand_init():
    # No ASCII controller seed or trajectory imitation. A static grasp, a wave
    # moving across the fingers, and randomly searched feedback couplings.
    base = np.array([.22,.64,1.,1.,1.,.24,.94,.68,.61,.10,.95,.7,.62,
                     .0,.95,.7,.62,-.12,.95,.7,.62])
    phase = np.repeat(np.arange(5)*1.25,[5,4,4,4,4])
    mu = np.r_[9.,base,np.full(21,.22),phase,5.,5.,5.,.1,.003]
    sigma = np.r_[2.,np.full(21,.19),np.full(21,.14),np.full(21,.91),16,14,14,.15,.006]
    lo = np.r_[3.,np.full(21,-.24),np.full(21,-.45),np.full(21,-6.),-75,-75,-75,-.45,-.02]
    hi = np.r_[19.,np.full(21,1.49),np.full(21,.64),np.full(21,12.),75,75,75,.45,.02]
    return mu, sigma, lo, hi


def hand_policy(p, mode='trained'):
    freq = p[0]
    base, amp, phase = p[1:64].reshape(3,21)
    gx, gy, gz, kp, kd = p[64:]
    # Only biases of static gates depend on the initial scene convention.
    if mode == 'no_body':
        gx = gy = gz = kp = kd = 0
    if mode == 'no_clock':
        freq = 0
    bias = np.arccos(base-.62) - kp*base
    signs = np.tile([1.,-1.,1.],7)
    def angles(t,q,v):
        return (amp, freq*t+phase, gx*(q[21]+.092), gy*(q[22]-.003)*signs,
                gz*(q[23]-.062)*signs, kd*v[24], kp*q[:21]+bias, kd*v[:21])
    return angles, 1., .62


def simulate(task, params, steps, seed=None, mode='trained', capture=False):
    import mujoco as mj
    m = model(task)
    d = mj.MjData(m)
    rng = np.random.default_rng(seed)
    dog = task == 'go2'
    if dog:
        mj.mj_resetDataKeyframe(m,d,0)
        if seed is not None:
            d.qpos[7:] += rng.uniform(-.02,.02,12)
            d.qvel[:6] += rng.uniform(-.08,.08,6)
        angles, scale, offset = dog_policy(params, mode)
    else:
        mj.mj_resetData(m,d)
        if seed is not None:
            d.qpos[21:23] += rng.uniform(-.001,.001,2)
        angles, scale, offset = hand_policy(params, mode)
    mj.mj_forward(m,d)
    states, snapshots = [], []
    for i in range(steps):
        q,v = d.qpos,d.qvel
        if mode == 'frozen_sensors':
            a = angles(d.time, m.key_qpos[0], np.zeros_like(v))
        else:
            a = angles(d.time,q,v)
        d.ctrl[:] = offset + scale*z_output(a)
        if capture and i % 5 == 0:
            snapshots.append(np.r_[d.time, q, v, d.ctrl])
        mj.mj_step(m,d,nstep=5 if dog else 1)
        if dog:
            states.append(q[:7].copy())
            if q[2] < .15 or q[4]**2 + q[5]**2 > .18:
                break
        else:
            states.append(np.r_[q[21:24],v[24:27]])
            if q[23] < .012 or abs(q[21]+.092) > .075 or abs(q[22]-.003) > .075:
                break
    tr = np.array(states)
    if dog:
        report = [len(tr), *tr[-1,:3], np.max(abs(tr[:,6]))]
    else:
        omega = tr[:,3:]
        report = [len(tr), np.linalg.norm(omega,axis=1).sum()*.002/TAU,
                  *list(omega.sum(0)*.002/TAU), tr[:,2].min()]
    return np.asarray(report), np.array(snapshots)


def merit(job):
    task, p, length, seed = job
    a = simulate(task,p,length,seed)[0]
    fraction = a[0]/length
    if task == 'go2':
        return a[1]-1.5*abs(a[2])-.95*a[4]+fraction*2-.7*abs(a[3]-.27)
    return np.linalg.norm(a[2:5]) + fraction*.7 - (fraction < 1)*1.5


def fit(task, folder, workers=2):
    from multiprocessing import Pool
    model(task)
    dog = task == 'go2'
    mu, sigma, low, high = dog_init() if dog else hand_init()
    rng = np.random.default_rng(906 if dog else 575)
    history = []
    with Pool(workers) as pool:
        for g in range(17 if dog else 11):
            samples = (mu + rng.normal(size=(22 if dog else 14, len(mu))) *
                       sigma*.936**g).clip(low, high)
            samples[0] = mu
            scores = pool.map(merit, [(task,p,260 if dog else 940,1000+g) for p in samples])
            elite = np.argsort(scores)[::-1][:5 if dog else 4]
            mu = .5*samples[elite].mean(0) + .5*samples[elite[0]]
            history.append(samples[elite[0]])
            print(task,g,round(max(scores),4),flush=True)
        seed_list = [3001,3002] if dog else [3001]
        trial = [*history,mu]
        tests = [(task,p,680 if dog else 2950,seed) for p in trial for seed in seed_list]
        val = np.array(pool.map(merit,tests)).reshape(len(trial),-1).mean(1)
        best = trial[val.argmax()]
        print('chosen',int(val.argmax()),val.max(),flush=True)
        np.savez_compressed(folder/(task+'.npz'),params=best,validation=val)


if __name__ == '__main__':
    import sys
    fit(sys.argv[1],Path(sys.argv[2]),int(sys.argv[3]))
