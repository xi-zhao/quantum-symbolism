"""Loss-only discrete search on MNIST. The trainer sees only x_train, y_train."""
from data import load,pairs,shift
from pathlib import Path
import argparse,ctypes as ct,json,time
import numpy as np

def phases(x,pix):
    # Cache the effect of consecutive commuting Z gates for efficient trial evaluation.
    t=np.ascontiguousarray(x.T,dtype='f')*(2./255)
    co=np.empty((pix.shape[1],len(x)),dtype='f')
    sn=np.empty_like(co)
    for j in range(0,len(co),96):
        k=slice(j,j+96)
        a=t[pix[0,k]]-t[pix[1,k]]
        np.cos(a,out=co[k]);np.sin(a,out=sn[k])
    return co,sn

class PairSearch:
    def __init__(self,path='./pairs.so'):
        self.lib=ct.CDLL(str(Path(path).resolve()))
        F=np.ctypeslib.ndpointer(dtype='f',flags='C_CONTIGUOUS')
        I=np.ctypeslib.ndpointer(dtype='i',flags='C_CONTIGUOUS')
        self.lib.batchZ.argtypes=[ct.c_int]*3+[I]+[F]*4
        self.lib.sweep.argtypes=[ct.c_int]*2+[I,F,F,I,I,F,F]+[ct.c_float]*3+[I,F]
        self.lib.sweep.restype=self.lib.batchZ.restype=None
    def full(self,T,w,ids):
        n=T[0].shape[1]
        assert T[0].shape==T[1].shape==(2808,n) and w.shape==ids.shape
        assert ids.min()>=0 and ids.max()<2808
        rows=np.empty((len(w),3,n),'f')
        self.lib.batchZ(n,w.shape[1],len(w),ids,*T,w,rows)
        return rows
    def cycle(self,T,y,w,ids,order,beta,step,cap):
        rows=self.full(T,w,ids)
        before=rows[:,2].copy()
        ev=np.zeros(w.shape,'i');gains=np.zeros_like(w)
        assert w.shape[0]==10 and len(y)==T[0].shape[1] and sorted(order)==list(range(10))
        self.lib.sweep(len(y),w.shape[1],ids,*T,y,order,w,rows,beta,step,cap,ev,gains)
        return before,rows[:,2].copy(),ev,gains

def objective(z,y,beta):
    l=-beta*z.astype('d')
    return (np.log(np.exp(l).sum(0))-l[y,np.arange(len(y))]).sum()
def acc(z,y):return int((z.argmin(0)==y).sum())

def compress(a):
    rng=np.random.default_rng(a.seed)
    ds=load(a.data)
    x=ds['x_train'].reshape(-1,784);y=ds['y_train'].astype('i')
    pix=pairs()
    with np.load(a.source) as f:
        w=f['weights'].astype('f')
        assert np.array_equal(pix,f['pixels'])
        assert np.array_equal(np.arange(2808)%2,f['axes'])
    valid=phases(x[54000:],pix)
    ids=np.tile(np.arange(2808,dtype='i'),(10,1))
    eng=PairSearch()
    def val():return acc(eng.full(valid,w,ids)[:,2],y[54000:])
    print(json.dumps(vars(a)),flush=True)
    print('source',val(),flush=True)
    strength=np.zeros(2808)
    for j in range(0,12288,2048):
        c,s=phases(x[j:j+2048],pix)
        strength+=(1-c).sum(1)
    strength=(strength/12288)**a.power
    best={};t=time.monotonic();it=0
    for size,reps,n,step in a.stages:
        if size<w.shape[1]:
            effect=abs(w)*strength[ids]
            top=np.argsort(effect,axis=1,kind='stable')[:,-size:]
            top.sort(axis=1)
            ids,w=(np.take_along_axis(k,top,axis=1) for k in (ids,w))
        for rep in range(reps):
            it+=1
            ii=rng.permutation(54000)[:n]
            u=x[ii]
            if a.rate:u=shift(u,rng,a.rate)
            T=phases(u,pix)
            classes=rng.permutation(10).astype('i')
            z0,z1,ev,gains=eng.cycle(T,y[ii],w,ids,classes,8.,step/1024,.5)
            del T
            l0=objective(z0,y[ii],8)/n;l1=objective(z1,y[ii],8)/n
            assert l1<=l0+2e-4
            nv=val()
            if nv>best.get(size,0):
                best[size]=nv
                info=dict(epoch=it,val=nv,options=vars(a))
                np.savez_compressed(f'{a.name}-{size}.npz',ids=ids,w=w,info=json.dumps(info))
            print(it,size,round(l0,4),round(l1,4),'val',nv,'best',best[size],'t',round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('data');p.add_argument('source');p.add_argument('name')
    p.add_argument('--seed',default=46,type=int);p.add_argument('--power',default=.5,type=float)
    p.add_argument('--rate',default=.3,type=float)
    p.add_argument('--stages',type=json.loads,required=True)
    compress(p.parse_args())
