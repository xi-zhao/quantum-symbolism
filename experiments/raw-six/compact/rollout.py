"""Independent unperturbed trajectories. Export only the first 8 s of each for playback."""
import os
os.environ.setdefault('MUJOCO_GL','egl')
os.environ.setdefault('MESA_SHADER_CACHE_DISABLE','true')
import sys
import numpy as np
from paths import HERE, MODELS, RESULTS, archive
import robot, bots, fingers


def collect(task):
    import mujoco as mj
    dog=task=='go2'
    m=robot.model(task)
    d=mj.MjData(m)
    if dog:
        mj.mj_resetDataKeyframe(m,d,0)
        control=bots.dog_stepper('133'*4,archive('go2')['params'])
    else:
        mj.mj_resetData(m,d)
        p=np.load(MODELS/'fingers1.npy')
        bias,gain,phase,mask=fingers.unpack(p)
        def control(t,q,v):
            return .62+np.where(mask,np.cos(p[0]*t+phase),np.cos(bias+p[1]*q[:21]))
    mj.mj_forward(m,d)
    trace=[]
    for i in range(800 if dog else 4000):
        d.ctrl[:]=control(d.time,d.qpos,d.qvel)
        if i%5==0:
            trace.append(np.r_[d.time,d.qpos,d.qvel,d.ctrl])
        mj.mj_step(m,d,nstep=5 if dog else 1)
        q=d.qpos
        if dog:
            assert q[2]>=.15 and q[4]**2+q[5]**2<=.18
        else:
            assert q[23]>=.012 and abs(q[21]+.092)<=.075 and abs(q[22]-.003)<=.075
    print(task,len(trace),d.time,flush=True)
    np.savez_compressed(RESULTS/f'{task}_demo.npz',trace=trace)


if __name__=='__main__':
    for task in ('go2','revo3'):
        collect(task)
    if '--render' in sys.argv:
        import render
        render.HERE=HERE
        for task in ('go2','revo3'):
            render.encode(HERE/(task+'.mp4'),'560x336',20,render.scene(task))
