"""Revo3 comparison. Uses DavidLXu's model seed (MIT, see LICENSE-revo3)."""
import numpy as np
B=np.array(list(b'8go.7,;GG[LI)|W^U{+ip'),dtype=np.int64)**np.arange(15,18)[:,None]
def original(t):
 return .5+np.array([3,np.sin(8*t),np.cos(8*t)])@B*3e-20
def quantum(t):
 a,b=np.cos(4*t),np.sin(4*t)
 return .5+np.array([3,2*a*b,a*a-b*b])@B*3e-20
if __name__=='__main__':
 import mujoco as mj,json
 m=mj.MjModel.from_xml_path('hand/revo3_ball_scene.xml')
 j=m.joint('ball_joint');print('id',j.id,j.dofadr)
 idx=int(j.dofadr[0])+3
 rec={}
 for name,func in zip(['source','qubit'],[original,quantum]):
    d=mj.MjData(m);mj.mj_resetData(m,d);q=[];v=[];errs=[]
    for i in range(10000):
        d.ctrl[:]=func(d.time);errs.append(np.abs(d.ctrl-original(d.time)).max())
        mj.mj_step(m,d);v.append(d.qvel[idx:idx+3].copy())
        if i%20==0:q.append(d.qpos.copy())
    a=np.array(v)
    total=np.linalg.norm(a,axis=1).sum()*m.opt.timestep/(2*np.pi)
    rec[name]=dict(control_error=float(max(errs)),time=d.time,path_turns=total,vector=(a.sum(0)*m.opt.timestep/(2*np.pi)).tolist(),position=d.qpos[j.qposadr[0]:j.qposadr[0]+3].tolist())
    print(name,rec[name],flush=True)
    if name=='qubit':np.save('fingers.npy',q)
 open('hand_eval.json','w').write(json.dumps(rec,indent=1))
