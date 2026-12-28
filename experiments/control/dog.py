"""Single-qubit gait policy for Unitree Go2. Run from the directory containing go2/."""
import numpy as np
from pathlib import Path
from functools import lru_cache
@lru_cache(None)
def model():
    import mujoco as mj
    return mj.MjModel.from_xml_path('go2/scene.xml')
side=np.array([1.,-1,1,-1])
front=np.array([1.,1,-1,-1])
diag=np.array([0.,np.pi,np.pi,0.])
# Hz, hip oscillation, relative phase, calf oscillation, hip centre,
# calf centre, fore/aft shift, shoulder stance, shoulder oscillation, feedback, kp, kd
init=np.array([2.6,.265,-2.1,.23,.845,-1.69,0.,.05,0.,0.55,77.,2.4])
def target(t,q,v,p,gate=False):
    freq,h,phi,k,h0,k0,f,spread,ab,g,kp,kd=p
    # q[3:7] = root unit quaternion. Classical sensor scaling and angle encoding.
    tilt=2*q[5]+.035*v[4]
    roll=2*q[4]+.035*v[3]
    yaw=2*q[6]+.04*v[5]
    w=2*np.pi*freq*t+diag
    ang=np.stack((w-1.0+side*g*roll,w+phi+g*(front*tilt+side*yaw),w+g*side*roll),axis=1)
    if gate:
        amp=np.stack((np.cos(ang/2),np.sin(ang/2)),axis=-1)
        z=amp[...,0]**2-amp[...,1]**2
    else:z=np.cos(ang)
    act=np.stack((side*(spread+ab*z[:,0]),h0+front*f+h*z[:,1],k0+k*z[:,2]),axis=1)
    return act.ravel()
def run(p,seconds=3.,seed=None,gate=False,push=0.):
    import mujoco as mj
    m=model();d=mj.MjData(m); mj.mj_resetDataKeyframe(m,d,0)
    if seed is not None:
        rng=np.random.default_rng(seed)
        d.qpos[7:]+=rng.uniform(-.02,.02,12);d.qvel[:6]+=rng.uniform(-.08,.08,6)
    mj.mj_forward(m,d);out=[]
    for i in range(int(seconds*100)):
        t=i*.01
        if i==200:d.qvel[1]+=push
        v=d.qvel;q=d.qpos
        tar=target(t,q,v,p,gate)
        u=min(t*3,1)
        d.ctrl[:]=p[-2]*(u*tar+(1-u)*m.key_ctrl[0]-q[7:])-p[-1]*v[6:]
        mj.mj_step(m,d,nstep=5)
        out.append(d.qpos.copy())
        if q[2]<.15 or q[4]**2+q[5]**2>.18:break
    return np.array(out)
def score(p):
    a=run(p,2.6)
    return a[-1,0]+.005*len(a)-1.4*abs(a[-1,1])-.8*np.abs(a[:,6]).max()-2*np.abs(a[:,4:6]).mean()-.8*abs(a[-1,2]-.29)
if __name__=='__main__':
    import time
    t=time.time()
    for ph in [-2.6,-2.1,-1.6,-1,-.4,.4,1,1.6,2,2.4,2.8]:
        p=init.copy();p[2]=ph
        a=run(p,4)
        print(ph,len(a),a[-1,:7].round(3))
    print('time',time.time()-t)
