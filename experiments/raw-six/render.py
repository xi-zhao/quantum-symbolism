"""Optional small silent clips from archived trajectories and freshly predicted frames."""
import os
from pathlib import Path
import subprocess
import sys
import numpy as np

HERE = Path(__file__).resolve().parent


def encode(path, size, rate, frames):
    args = ['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
            '-s',size,'-framerate',str(rate),'-i','-','-pix_fmt','yuv420p',
            '-c:v','libx264','-threads','2','-crf','22','-movflags','+faststart',str(path)]
    with subprocess.Popen(args,stdin=subprocess.PIPE) as proc:
        for frame in frames:
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        assert proc.wait() == 0


def scene(task):
    os.environ.setdefault('MUJOCO_GL','egl')
    os.environ.setdefault('MESA_SHADER_CACHE_DISABLE','true')
    import mujoco as mj
    from robot import model
    m = model(task)
    d = mj.MjData(m)
    w,h = 560,336
    m.vis.global_.offwidth = w
    m.vis.global_.offheight = h
    m.vis.quality.offsamples = 2
    cam = mj.MjvCamera()
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    go2 = task=='go2'
    if go2:
        cam.azimuth,cam.elevation,cam.distance = 112,-15,1.62
        m.vis.headlight.ambient[:] = .47
    else:
        cam.lookat[:] = [-.09,0,.035]
        cam.azimuth,cam.elevation,cam.distance = 128,-43,.293
        m.vis.headlight.ambient[:] = .24
        m.vis.headlight.diffuse[:] = .31
        m.light_diffuse[:] *= .72
        m.vis.headlight.specular[:] = .15
    trace = np.load(HERE/'results'/(task+'_demo.npz'))['trace']
    with mj.Renderer(m,h,w) as renderer:
        for row in trace[::1 if go2 else 5]:
            d.qpos[:] = row[1:1+m.nq]
            mj.mj_forward(m,d)
            if go2:
                cam.lookat[:] = [d.qpos[0]+.14,d.qpos[1],.28]
            renderer.update_scene(d,camera=cam)
            if go2:
                for i in range(-3,4):
                    obj = renderer.scene.geoms[renderer.scene.ngeom]
                    mj.mjv_initGeom(obj,mj.mjtGeom.mjGEOM_BOX,np.array([.012,1.2,.001]),
                                   np.array([round(d.qpos[0])+i,0.,.001]),np.eye(3).ravel(),
                                   np.array([.95,.7,.18,1],np.float32))
                    renderer.scene.ngeom += 1
            yield renderer.render()


def comparison(folder):
    with np.load(folder/'movie_preview.npz') as src:
        # Each column plays only the 48 held-out frames, in the same time order.
        for ref,p in zip(src['test'],src['odd']):
            yield np.uint8(np.clip(np.hstack([ref,p]),0,1)*255+.5)


if __name__=='__main__':
    folder = Path(sys.argv[1])
    encode(folder/'movie.mp4','512x144',12,comparison(folder))
    for name in ('go2','revo3'):
        encode(folder/(name+'.mp4'),'560x336',20,scene(name))
