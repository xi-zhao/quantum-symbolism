"""A small raw-pixel ReLU control with similar parameter count to HVDR."""
from train import load,jitter
import numpy as np
import sys
def mlp(x,w):
    a,b,c,d=w
    h=np.maximum(x@a+c,0)
    return h@b+d,h

def fit(data,seed,aug,out,epochs=24,width=35):
    x=data['x_train'].reshape(-1,784).astype('f')/255
    y=data['y_train']
    rng=np.random.default_rng(seed)
    w=[(rng.standard_normal((784,width))*np.sqrt(2/784)).astype('f'),
       (rng.standard_normal((width,10))*np.sqrt(2/width)).astype('f'),
       np.zeros(width,dtype='f'),np.zeros(10,dtype='f')]
    m=[np.zeros_like(p) for p in w];v=[p.copy() for p in m]
    k=best=0
    for e in range(epochs):
        lr=.0003+.006*float((1+np.cos(np.pi*e/epochs))/2)
        inds=rng.permutation(54000)
        for i in range(0,54000,512):
            ii=inds[i:i+512]
            a=x[ii]
            if aug:a=jitter(a,rng)
            L,h=mlp(a,w)
            r=np.exp(L-L.max(1,keepdims=True))
            r/=r.sum(1,keepdims=True)
            r[np.arange(len(ii)),y[ii]]-=1
            r/=len(ii)
            t=(r@w[1].T)*(h>0)
            grad=[a.T@t,h.T@r,t.sum(0),r.sum(0)]
            k+=1
            for j,g in enumerate(grad):
                m[j]=.9*m[j]+.1*g;v[j]=.999*v[j]+.001*g*g
                w[j]-=lr*(m[j]/(1-.9**k))/(np.sqrt(v[j]/(1-.999**k))+1.e-8)
        acc=int((mlp(x[54000:],w)[0].argmax(1)==y[54000:]).sum())
        print(seed,aug,e+1,'validation',acc,flush=True)
        if acc>best:
            np.savez(out,a=w[0],b=w[1],c=w[2],d=w[3],val=acc,epoch=e+1,seed=seed,aug=aug)
            best=acc
if __name__=='__main__':
    fit(load(sys.argv[1]),int(sys.argv[2]),bool(int(sys.argv[3])),sys.argv[4])
