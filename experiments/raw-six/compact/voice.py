"""One conjugation per nonzero pulse plus compensation. Exact validation after pruning."""
import ctypes as ct
import sys
import subprocess
import numpy as np
from paths import HERE, MODELS, RESULTS, Path, record, save_json
import speech
from report import shots

SCALES=(.5,1.5,3.,5.,7.)


def simulator(cache):
    so=cache/'short_echo.so'
    subprocess.run(['g++','-std=c++17','-O3','-march=native','-fopenmp',
                    '-fPIC','-shared',str(HERE/'echo.cpp'),'-o',so],check=True)
    fn=ct.CDLL(str(so)).short_echo
    f=np.ctypeslib.ndpointer('d',flags='C_CONTIGUOUS')
    fn.restype=None
    fn.argtypes=[ct.c_int]*3+[f]*3
    def compute(u,w):
        assert u.shape[1:] == (100,3,144) and w.shape==(10,10,144)
        p=np.empty((len(u),10))
        fn(len(u),144,10,u,np.ascontiguousarray(w,'d'),p)
        assert p.min()>=-1e-8 and p.max()<=1+1e-8
        return np.clip(p,0,1)
    return compute


def counts(w):
    # The final Rz of U commutes with the inserted Rz and cancels. 319
    # gates forward and 319 back, plus two rotations about Z.
    return 2+6400*np.count_nonzero(w,axis=(1,2))


def lock(cache,folder):
    from propose import inputs
    X,y=inputs(cache,1)
    axes=np.load(cache/'axes1.npy').astype(float)
    axes/=np.linalg.norm(axes,axis=2,keepdims=True)
    compute=simulator(cache)
    proposed=[]
    for file in sorted(folder.glob('w*.npy')):
        w=np.load(file)
        hits=int(((X@w.T).argmax(1)==y).sum())
        proposed.append([int(np.count_nonzero(w)),hits,file.stem])
    save_json('voice_proposals',proposed)
    # Select by validation, not by test labels. Each ceiling has a single finalist.
    history={}
    for cap in [400,800,1000,1200,1400,1500,1600,1700,1800,1900,2000,2250,2700,2800,3200,4000,6000,9200]:
        size,hits,tag=max((r for r in proposed if r[0]<=cap),key=lambda r:(r[1],-r[0]))
        if tag in history:
            continue
        base=np.load(folder/(tag+'.npy')).reshape(10,10,-1).astype(float)/64
        cal=[]
        for scale in SCALES:
            prob=compute(axes,base*scale)
            n=int((prob.argmax(1)==y).sum())
            finite=shots(prob,y,1000,trials=4)['mean']
            cal.append([scale,n,finite])
        pool=[r for r in cal if r[1]>=max(x[1] for x in cal)-12]
        scale=max(pool,key=lambda r:r[2])[0]
        w=base*scale
        history[tag]=dict(cap=cap,blocks=size,validation=cal,scale=scale)
        np.savez_compressed(MODELS/f'voice_{tag}.npz',w=w)
        print(tag,cap,size,hits,scale,[(a[1],round(a[2],3)) for a in cal],flush=True)
    save_json('voice_validation',history)


def test(cache):
    import json
    history=json.loads((RESULTS/'voice_validation.json').read_text())
    pcm=np.load(cache/'pcm.npz')
    sel=pcm['split']==2
    y=pcm['y'][sel]
    axes=speech.encode(speech.library(cache,high=True),pcm['x'][sel])
    compute=simulator(cache)
    table=[]
    info={}
    for tag,stats in history.items():
        w=np.load(MODELS/f'voice_{tag}.npz')['w']
        p=compute(axes,w)
        counts_by_class=counts(w)
        correct=int((p.argmax(1)==y).sum())
        info[tag]=p
        row=dict(tag=tag,total=int(counts_by_class.sum()),max_gates=int(counts_by_class.max()),
                 by_class=counts_by_class.tolist(),correct=correct,passed=correct>=record('voice')['correct'],
                 shots=shots(p,y,1000))
        table.append(row)
        print(tag,row['total'],correct,row['shots']['mean'],flush=True)
    save_json('voice',table)
    np.savez_compressed(RESULTS/'voice.npz',**info)


if __name__=='__main__':
    cache=Path(sys.argv[2]).resolve()
    if sys.argv[1]=='lock':
        lock(cache,Path(sys.argv[3]))
    elif sys.argv[1]=='test':
        test(cache)
