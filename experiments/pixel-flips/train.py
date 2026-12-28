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

class Search:
    def __init__(self,path='./search.so'):
        self.lib=ct.CDLL(str(Path(path).resolve()))
        F=np.ctypeslib.ndpointer(dtype='f',flags='C_CONTIGUOUS')
        I=np.ctypeslib.ndpointer(dtype='i',flags='C_CONTIGUOUS')
        self.lib.batchZ.argtypes=[ct.c_int]*3+[F]*4
        self.lib.sweep.argtypes=[ct.c_int]*2+[F,F,I,I,F,F]+[ct.c_float]*3+[I,F]
        self.lib.sweep.restype=self.lib.batchZ.restype=None
    def full(self,T,w):
        n=T[0].shape[1]
        assert T[0].shape==T[1].shape==(w.shape[1],n)
        rows=np.empty((len(w),3,n),'f')
        self.lib.batchZ(n,w.shape[1],len(w),*T,w,rows)
        return rows
    def cycle(self,T,y,w,order,beta,step,cap):
        rows=self.full(T,w)
        before=rows[:,2].copy()
        ev=np.zeros(w.shape,'i');gains=np.zeros_like(w)
        assert w.shape[0]==10 and len(y)==T[0].shape[1] and sorted(order)==list(range(10))
        self.lib.sweep(len(y),w.shape[1],*T,y,order,w,rows,beta,step,cap,ev,gains)
        return before,rows[:,2].copy(),ev,gains

def objective(z,y,beta):
    l=-beta*z.astype('d')
    return (np.log(np.exp(l).sum(0))-l[y,np.arange(len(y))]).sum()
def acc(z,y):return int((z.argmin(0)==y).sum())
def fit(opt):
    ds=load(opt.data)
    x=ds['x_train'].reshape(-1,784);y=ds['y_train'].astype('i')
    pix=pairs();ax=np.arange(pix.shape[1],dtype='i')%2
    engine=Search(opt.lib)
    rng=np.random.default_rng(opt.seed)
    w=rng.choice(np.array([-1.,1.],dtype='f'),(10,len(ax)))*opt.scale
    init=w.copy()
    valid=phases(x[54000:],pix)
    def val():return acc(engine.full(valid,w)[:,2],y[54000:])
    ts=time.monotonic();best=-1;events=[];orders=[];hist=[]
    settings=dict(vars(opt),pairs='HVDR',dual=True,scale=2.,init_scale=opt.scale)
    print(json.dumps(settings),flush=True)
    print('init val',val(),flush=True)
    for epoch,(n,beta,step,rate) in enumerate(opt.plan):
        assert n<=54000
        ids=rng.permutation(54000)[:n]
        u=x[ids]
        if rate>0:u=shift(u,rng,rate)
        T=phases(u,pix);t=y[ids];order=rng.permutation(10).astype('i')
        before,after,ev,gains=engine.cycle(T,t,w,order,beta,step,opt.cap)
        del T
        l0=objective(before,t,beta);l1=objective(after,t,beta)
        nv=val();accepted=int(np.count_nonzero(ev))
        hist.append([l0,l1,accepted,nv])
        events.append(ev.astype('i1'));orders.append(order.copy())
        print(epoch+1,n,beta,step,rate,'flips',accepted,'meanLoss',round(l0/n,5),round(l1/n,5),'diff',round(float(gains.sum()-(l0-l1)),4),'train',round(acc(after,t)/n,4),'val',nv,round(nv/6000,5),'t',round(time.monotonic()-ts,2),flush=True)
        assert l1<l0+.0001*n
        if nv>best:
            best=nv
            np.savez(opt.out,weights=w,pixels=pix,axes=ax,epoch=epoch+1,val=nv,settings=json.dumps(settings))
    np.savez_compressed(Path(opt.out).with_suffix('.trace.npz'),initial=init,events=events,orders=orders,stats=hist)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('data');a.add_argument('out')
    a.add_argument('--lib',default='./search.so');a.add_argument('--seed',type=int,default=45)
    a.add_argument('--scale',type=float,default=.016);a.add_argument('--cap',type=float,default=.15)
    a.add_argument('--plan',type=json.loads)
    opt=a.parse_args()
    if not opt.plan:
        opt.plan=[[4096,6,0,0]]*2+[[8192,9,0,0]]*2+[[16384,12,0,0]]*3
    fit(opt)
