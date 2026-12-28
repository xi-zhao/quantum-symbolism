import os
os.environ.setdefault('MUJOCO_GL','egl')
os.environ.setdefault('MESA_SHADER_CACHE_DISABLE','true')
from dog import *
import json, subprocess as sp
def test():
    p=np.load('gait.npy')
    out={}
    for f in ['trained','no_feedback','initial']:
        u=p.copy()
        if f=='no_feedback':u[9]=0
        if f=='initial':u=init.copy()
        values=[]
        for seed in range(20):
            q=run(u,8,seed,True)
            values.append([len(q),*q[-1,:3],q[:,2].min()])
        a=np.array(values)
        out[f]={'completion':int((a[:,0]==800).sum()),'mean_m':a[:,1].mean(),'sd_m':a[:,1].std(),'mean_abs_lateral':abs(a[:,2]).mean(),'values':values}
        print(f,{k:v for k,v in out[f].items() if k!='values'},flush=True)
    q=run(p,8,gate=True);np.save('stride.npy',q)
    out['demo']=q[-1,:3].tolist()
    Path('robot_eval.json').write_text(json.dumps(out,indent=1))
def render():
    import mujoco as mj
    m=model();d=mj.MjData(m)
    m.vis.global_.offwidth=784;m.vis.global_.offheight=448
    m.vis.quality.offsamples=3
    m.vis.headlight.ambient[:]=.47
    m.vis.headlight.diffuse[:]=.67
    cam=mj.MjvCamera();cam.type=mj.mjtCamera.mjCAMERA_FREE
    W,H=768,432
    process=sp.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-framerate','25','-i','-','-pix_fmt','yuv420p','-c:v','libx264','-threads','2','-crf','19','-movflags','+faststart','go2.mp4'],stdin=sp.PIPE)
    q=np.load('stride.npy')
    with mj.Renderer(m,H,W) as r:
        for i in range(0,len(q),4):
            d.qpos[:]=q[i]; mj.mj_forward(m,d)
            cam.lookat[:]=[q[i,0]+.15,.75*q[i,1],.27]
            cam.distance=1.42+.28*np.sin(i/181)**2
            cam.azimuth=123+26*np.sin(i/131);cam.elevation=-17-11*np.cos(i/198)**2
            r.update_scene(d,camera=cam)
            for ii in range(-3,4):
                x=round(q[i,0])+ii
                a=r.scene.geoms[r.scene.ngeom]
                mj.mjv_initGeom(a,mj.mjtGeom.mjGEOM_BOX,np.array([.012,1.2,.001]),np.array([x,0,.001]),np.eye(3).ravel(),np.array([.95,.7,.18,1],np.float32))
                r.scene.ngeom+=1
            process.stdin.write(r.render().tobytes())
    process.stdin.close()
    assert process.wait()==0
if __name__=='__main__':
    import sys
    test()
    if '--render' in sys.argv or os.environ.get('RENDER_GO2')=='yes':render()
