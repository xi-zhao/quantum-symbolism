"""Sparse echo proposals on training PCM. The original pulse grids stay fixed."""
import ctypes as ct
import sys,subprocess
import numpy as np
from paths import HERE, archive, Path


def inputs(cache,mode):
    pcm=np.load(cache/'pcm.npz')
    x=np.load(cache/f'axes{mode}.npy',mmap_mode='r')
    matrix=(1-x[:,:,2,:]).reshape(len(x),10,10,-1).sum(2)
    return matrix.reshape(len(x),-1), pcm['y'][pcm['split']==mode].astype('i')


def compile_kernel(cache):
    lib=cache/'sparse.so'
    subprocess.run(['g++','-std=c++17','-O3','-march=native','-ffast-math',
                    '-fopenmp-simd','-fPIC','-shared',str(HERE/'prune.cpp'),'-o',lib],check=True)
    update=ct.CDLL(str(lib)).sparse
    f=np.ctypeslib.ndpointer('f',flags='C_CONTIGUOUS')
    i=np.ctypeslib.ndpointer('i',flags='C_CONTIGUOUS')
    update.argtypes=[ct.c_int,ct.c_int,f,i,i,f,f,f,ct.c_float]
    return update


def fit(cache,out):
    update=compile_kernel(cache)
    X,y=inputs(cache,0)
    V,t=inputs(cache,1)
    n,d=X.shape
    start=archive('voice')
    old=start['angles'].reshape(10,-1)*128/start['scale']
    rng=np.random.default_rng(1614)
    X=np.ascontiguousarray(X.T)
    size=1/np.maximum(.25,X.std(1))
    for restart in (False,True):
        w=np.zeros_like(old,'f') if restart else old.astype('f')
        logits=np.ascontiguousarray(w@X)
        plan=[(0.,.06)]*3 + [(.3,.035)]*3 + [(1.,.022)]*3 + [(3.,.019)]*3
        plan+=[(6.,.019)]*3+[(12.,.014)]*3+[(24.,.012)]*3 + [(50.,.009)]*3
        if not restart:
            plan=plan[3:]
        for epoch,(l0,step) in enumerate(plan):
            order=np.r_[rng.permutation(10),rng.permutation(d)].astype('i')
            count=update(n,d,X,y,order,w,logits,size*step,l0)
            tag=f'w{int(restart)}_{epoch:02}'
            valid=V@w.T
            np.save(out/(tag+'.npy'),w)
            print(tag,l0,count,np.count_nonzero(w),int((valid.argmax(1)==t).sum()),
                  round(float(np.max(abs(w))),4),flush=True)


def refine(cache,out):
    # Supplement the large penalty jump with smaller steps at low budgets.
    update=compile_kernel(cache)
    X,y=inputs(cache,0)
    V,t=inputs(cache,1)
    n,d=X.shape
    X=np.ascontiguousarray(X.T)
    rng=np.random.default_rng(2106)
    size=1/np.maximum(.25,X.std(1))
    w=np.load(out/'w1_11.npy')
    logits=np.ascontiguousarray(w@X)
    for epoch,penalty in enumerate([4,4,5,5,6,6,7,7,8,8,9,10,11,12]):
        order=np.r_[rng.permutation(10),rng.permutation(d)].astype('i')
        update(n,d,X,y,order,w,logits,size*.009,penalty)
        tag=f'w2_{epoch:02}'
        np.save(out/(tag+'.npy'),w)
        print(tag,penalty,np.count_nonzero(w),int(((V@w.T).argmax(1)==t).sum()),flush=True)


if __name__=='__main__':
    cache,folder=Path(sys.argv[1]).resolve(),Path(sys.argv[2])
    if '--refine-only' not in sys.argv:
        fit(cache,folder)
    refine(cache,folder)
