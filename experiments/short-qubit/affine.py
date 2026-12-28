"""MNIST single-qubit discrete coordinate search. Reads training data only."""
import ctypes as ct
import argparse, json, time
from pathlib import Path
import numpy as np
from data import load,shift

def image_matrix(x):
    return np.ascontiguousarray(x.reshape(-1,784).T,dtype='f')/255

def ce(z,y,beta):
    v=-beta*z.astype('d')
    return np.mean(np.log(np.exp(v).sum(0))-v[y,np.arange(len(y))])

class Model:
    def __init__(self,idx,axes,w,b=None):
        self.p=np.ascontiguousarray(idx,dtype='i')
        self.a=np.ascontiguousarray(axes,dtype='i')
        self.w=np.ascontiguousarray(w,dtype='f')
        self.b=np.ascontiguousarray(b,dtype='f') if b is not None else np.zeros_like(self.w)
        assert self.b.shape==self.w.shape and np.abs(self.b).max()<=.241
        self.check()
    def check(self):
        assert self.p.shape==self.a.shape==self.w.shape and self.p.shape[0]==10
        assert 0<=self.p.min() and self.p.max()<784 and 0<=self.a.min() and self.a.max()<3
        assert np.abs(self.w).max()<=1.5
    @property
    def d(self):return self.p.shape[1]
    def save(self,path,info):
        np.savez_compressed(path,p=self.p,a=self.a,w=self.w,b=self.b,info=json.dumps(info))
    @staticmethod
    def read(path):
        with np.load(path) as f:return Model(f['p'],f['a'],f['w'],f.get('b')),json.loads(str(f['info']))
    def copy(self):return Model(self.p.copy(),self.a.copy(),self.w.copy(),self.b.copy())
    def cut(self,cost,m):
        if m>=self.d:return
        ix=np.argsort(cost,axis=1,kind='stable')[:,self.d-m:]
        ix.sort(axis=1)
        self.p,self.a,self.w,self.b=(np.take_along_axis(arr,ix,axis=1) for arr in (self.p,self.a,self.w,self.b))

class Kernel:
    def __init__(self,path='./affine.so'):
        self.lib=ct.CDLL(str(Path(path).resolve()))
        F=np.ctypeslib.ndpointer(dtype='f',flags='C_CONTIGUOUS')
        I=np.ctypeslib.ndpointer(dtype='i',flags='C_CONTIGUOUS')
        self.lib.read_z.argtypes=[ct.c_int,ct.c_int,F,I,I,F,F,F]
        self.lib.search.argtypes=[ct.c_int,ct.c_int,F,I,I,I,I,F,F,F]+[ct.c_float]*3+[ct.c_int,I,I,F,F,ct.c_float]
        self.lib.read_z.restype=self.lib.search.restype=None
    def rows(self,X,m):
        assert X.shape[0]==784 and X.ndim==2
        n=X.shape[1]
        r=np.empty((10,3,n),'f')
        self.lib.read_z(n,m.d,X,m.p,m.a,m.w,m.b,r)
        return r
    def sweep(self,X,y,m,rng,beta,step,move=0.,prune=False,cap=1.2490234375,axes=True,target=None,bs=0.):
        assert len(y)==X.shape[1] and cap<=1.5
        order=rng.permutation(10).astype('i')
        r=self.rows(X,m)
        delta=np.zeros((10,len(y)),dtype='f')
        if target is not None:
            delta+=target
            delta[y,np.arange(len(y))]-=1
            delta*=beta
        def loss():return ce(r[:,2],y,beta)+np.sum(delta*r[:,2],dtype='d')/len(y)
        l0=loss()
        pp=m.p;aa=m.a
        mode=2*int(prune)
        if move:
            mode+=1+4*int(move>1)
            pp,aa=propose(m,rng,min(1,move),axes)
        cost=np.zeros_like(m.w)
        self.lib.search(len(y),m.d,X,y,order,m.p,m.a,m.w,m.b,r,beta,step,cap,mode,pp,aa,cost,delta,bs)
        l1=loss()
        assert l1<l0+2e-4,(l0,l1)
        return cost,(l0,l1)

def propose(m,rng,prob,axes=True):
    mask=rng.random(m.p.shape)<prob
    change=(rng.random(m.p.shape)<.25)&mask&axes
    a=np.where(change,(m.a+rng.integers(1,3,size=m.a.shape))%3,m.a)
    v=m.p
    jump=np.where(rng.random(v.shape)<.80,1,3)
    row,col=[np.clip(pos+jump*rng.integers(-1,2,size=v.shape),0,27) for pos in (v//28,v%28)]
    p=np.where(mask&~change,28*row+col,v)
    return p.astype('i'),a.astype('i')

def start(rng,size,kind,init):
    grid=np.arange(784).reshape(28,28)
    if kind in ('crop','random','shared'):
        side=int(np.ceil(np.sqrt(size)))
        left=(28-side)//2
        ids=grid[left:left+side,left:left+side].ravel()[:size]
        pix=np.tile(ids,(10,1))
        if kind=='random':pix=np.array([rng.permutation(ids) for _ in range(10)])
        if kind=='shared':pix=np.tile(rng.permutation(ids),(10,1))
    if kind in ('spread','uniform'):
        ids=grid[4:-4,4:-4].ravel()
        if kind=='spread':pix=np.sort([rng.choice(ids,size,replace=False) for _ in range(10)],axis=1)
        else:pix=np.array([rng.choice(ids,size,replace=False) for _ in range(10)])
    ax=np.tile(np.arange(size)%3,(10,1))
    ax[:,-1]%=2
    w=np.rint(rng.normal(0,init,(10,size))*512)*2+1
    return Model(pix,ax,w/1024)

def fit(opt):
    ds=load(opt.data)
    x=ds['x_train'].reshape(-1,784); y=ds['y_train'].astype('i')
    vx=image_matrix(x[54000:]);vy=y[54000:]
    rng=np.random.default_rng(opt.seed)
    m=Model.read(opt.source)[0] if opt.source else start(rng,opt.size,opt.kind,opt.init)
    ker=Kernel(opt.lib)
    if opt.teacher:
        q=np.exp(-opt.temp*np.load(opt.teacher))
        assert q.shape==(10,54000)
        q*=opt.mix/q.sum(0)
        q[y[:54000],np.arange(54000)]+=1-opt.mix
    def nv():return int((ker.rows(vx,m)[:,2].argmin(0)==vy).sum())
    print(json.dumps(vars(opt)),flush=True)
    best={};t0=time.monotonic()
    print('initial',nv(),flush=True)
    for epoch,(n,step,beta,jitter,move,depth) in enumerate(opt.plan,1):
        assert n<=54000
        ix=rng.permutation(54000)[:n]
        u=x[ix]
        if jitter:u=shift(u,rng,jitter)
        cost,loss=ker.sweep(image_matrix(u),y[ix],m,rng,beta,step/512,move,depth>0,target=q[:,ix] if opt.teacher else None,bs=step/512*opt.bias)
        if depth:m.cut(cost,depth)
        count=nv()
        if count>best.get(m.d,0):
            best[m.d]=count
            m.save(f'{opt.name}-{m.d}.npz',dict(epoch=epoch,val=count,options=vars(opt)))
        print(epoch,m.d,n,step,round(loss[0],4),round(loss[1],4),'val',count,'best',best[m.d],
              's',round(time.monotonic()-t0,2),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('data');a.add_argument('name')
    a.add_argument('--size',type=int,default=784)
    a.add_argument('--init',type=float,default=.03)
    a.add_argument('--seed',type=int,default=45)
    a.add_argument('--lib',default='./affine.so')
    a.add_argument('--kind',default='crop')
    a.add_argument('--source')
    a.add_argument('--teacher')
    a.add_argument('--mix',default=.85,type=float)
    a.add_argument('--temp',default=5.,type=float)
    a.add_argument('--bias',default=.25,type=float)
    a.add_argument('--plan',type=json.loads)
    opt=a.parse_args()
    if not opt.plan:
        opt.plan=[]
        for reps,n,s in [(6,2048,24),(8,3072,16),(10,4096,10),(8,8192,6),(6,12288,3)]:
            opt.plan+=[[n,s,9,0,0,0]]*reps
    fit(opt)
