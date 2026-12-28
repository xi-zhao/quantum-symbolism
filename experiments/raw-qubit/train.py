"""Train 1 qubit with gates that each read one raw pixel, on MNIST train only."""
from pathlib import Path
import hashlib, io, sys, ctypes as ct, time, json, argparse
import numpy as np
SHA='731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1'
def load(path):
    raw=Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=SHA:raise ValueError('MNIST checksum mismatch')
    return np.load(io.BytesIO(raw),allow_pickle=False)
def layout(passes,order):
    ids=np.arange(784).reshape(28,28)
    idx=[]; axes=[]
    rng=np.random.default_rng(871)
    for j in range(passes):
        if order=='raster':v=ids
        elif order=='rowcol':v=ids if j%2==0 else ids.T
        elif order=='random':v=rng.permutation(784)
        elif order=='turn':v=np.rot90(ids,j)
        elif order in ('block','xyz','xz','same'):v=ids
        elif order=='snake':
            v=ids.copy() if j%2==0 else ids.T.copy()
            v[1::2]=v[1::2,::-1]
        else:raise ValueError(order)
        idx.extend(v.ravel())
        axis=(np.arange(784)+j)%2 if order!='block' else np.zeros(784)+j%2
        if order=='same':axis=np.zeros(784)
        if order=='xyz':axis=(np.arange(784)+j)%3
        if order=='xz':axis=axis*2
        axes.extend(axis)
    return np.array(idx,'i'),np.array(axes,'i')
class Sim:
    def __init__(self,lib,idx,axes):
        self.lib=ct.CDLL(str(Path(lib).absolute()))
        self.idx=idx;self.axes=axes
        F=np.ctypeslib.ndpointer(dtype='f',flags='C_CONTIGUOUS')
        I=np.ctypeslib.ndpointer(dtype='i',flags='C_CONTIGUOUS')
        args=[ct.c_int]*3+[I,I,F,F,F]
        self.lib.forward.argtypes=args;self.lib.forward.restype=None
        self.lib.adjoint.argtypes=args+[F,F];self.lib.adjoint.restype=None
    def call(self,X,w):
        c,d=w.shape;n=X.shape[1]
        assert X.shape==(784,n) and d==len(self.idx)==len(self.axes)
        z=np.empty((c,3,n),'f')
        args=(n,d,c,self.idx,self.axes,X,w,z)
        self.lib.forward(*args)
        def backward(g):
            grad=np.empty_like(w)
            self.lib.adjoint(*args,np.ascontiguousarray(g,dtype='f'),grad)
            return grad
        return z[:,2],backward

def jitter(x,rng):
    # Training-only random offset, never used for evaluation.
    n=len(x)
    k=rng.integers(-1,2,size=(n,2))*(rng.random((n,1))<.45)
    a=np.pad(x.reshape(-1,28,28),((0,0),(1,1),(1,1)))
    ids=np.arange(1,29)
    return a[np.arange(n)[:,None,None],ids[None,:,None]+k[:,0,None,None],ids[None,None,:]+k[:,1,None,None]].reshape(-1,784)
def fit(ds,options):
    x=ds['x_train'].reshape(-1,784).astype('f')/255
    y=ds['y_train']
    n=54000
    if options.pairs:
        from edge import Phase,pairs
        pix=pairs(options.pairs)
        axis=(np.arange(pix.shape[1],dtype='i')%2)*int(options.dual)
        sim=Phase(options.lib,pix,options.scale,options.dual)
    else:
        pix,axis=layout(options.passes,options.order)
        sim=Sim(options.lib,pix,axis)
    rng=np.random.default_rng(options.seed)
    w=(rng.normal(size=(10,len(axis)))*options.init).astype('f')
    m=np.zeros_like(w);v=np.zeros_like(w)
    start=time.monotonic();t=0;best=0
    B=options.batch
    info=vars(options).copy()
    print(json.dumps(info),flush=True)
    for e in range(options.epochs):
        lr=float(options.lr*(.05+.95*(1+np.cos(np.pi*e/options.epochs))*.5))
        inds=rng.permutation(n)
        correct=0
        for i in range(0,n,B):
            ix=inds[i:i+B];X=x[ix]
            if options.aug:X=jitter(X,rng)
            xb=np.ascontiguousarray(X.T)
            z,bp=sim.call(xb,w)
            correct+=np.sum(z.argmin(0)==y[ix])
            L=-options.beta*z
            p=np.exp(L-L.max(0,keepdims=True))
            p/=p.sum(0,keepdims=True)
            p[y[ix],np.arange(len(ix))]-=1
            grad=bp(p*(-options.beta/len(ix)))+options.decay*w
            t+=1
            m=.9*m+.1*grad
            v=.999*v+.001*grad**2
            w-=lr*m/(1-.9**t)/(np.sqrt(v/(1-.999**t))+1e-8)
            np.clip(w,-1,1,out=w)
        pred=np.concatenate([sim.call(np.ascontiguousarray(x[i:i+B].T),w)[0].argmin(0) for i in range(n,len(y),B)])
        nv=int(np.sum(pred==y[n:]))
        print(e+1,'train',round(correct/n,5),'val',nv,round(nv/6000,5),'std',round(float(w.std()),4),'max',round(float(abs(w).max()),3),'time',round(time.monotonic()-start,2),flush=True)
        if nv>best:
            best=nv
            np.savez(options.out,weights=w,pixels=pix,axes=axis,epoch=e+1,val=nv,settings=json.dumps(info))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data')
    p.add_argument('out')
    p.add_argument('--lib',default='./spin.so')
    p.add_argument('--passes',type=int,default=1)
    p.add_argument('--seed',type=int,default=45)
    p.add_argument('--epochs',type=int,default=30)
    p.add_argument('--batch',type=int,default=512)
    p.add_argument('--order',default='rowcol')
    p.add_argument('--init',type=float,default=.02)
    p.add_argument('--lr',type=float,default=.0015)
    p.add_argument('--beta',type=float,default=12.)
    p.add_argument('--pairs',default='')
    p.add_argument('--scale',type=float,default=2.)
    p.add_argument('--dual',action='store_true')
    p.add_argument('--aug',action='store_true')
    p.add_argument('--decay',type=float,default=0.)
    args=p.parse_args()
    fit(load(args.data),args)
