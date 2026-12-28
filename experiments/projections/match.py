"""Matched MLP and 7 qubit classifier, using exactly the same input representation."""
import os,sys,json
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import numpy as np
from verify import dataset,HERE
from train import features,normalized
SEEDS=[0,42,45,2026]
def polar(a):
    s,u=np.linalg.eigh(a@a.T)
    return ((u*s**(-.5))@u.T)@a
def neural(x,params):
    A,B,b,d=params
    h=np.maximum(x@A+b,0)
    return h@B+d,h
def quantum(x,w):
    c=x@w.T
    return np.sum(c.reshape(-1,10,2)**2,axis=-1),c
def fit(x,y,tx,ty,seed,model,epochs=46,width=18):
    f=x.shape[1]
    rng=np.random.default_rng(seed)
    q=model=='q7'
    if q:
        params=[polar(rng.normal(size=(20,f)).astype('f'))]
    else:
        params=[(rng.standard_normal((f,width))*np.sqrt(2/f)).astype('f'),
                (rng.standard_normal((width,10))*np.sqrt(2/width)).astype('f'),
                np.zeros(width,dtype='f'),np.zeros(10,dtype='f')]
    m=[np.zeros_like(p) for p in params]; v=[z.copy() for z in m]; k=0
    for e in range(epochs):
        scale=float((1+np.cos(np.pi*e/epochs))/2)
        lr=(.00012+.0025*scale) if q else (.0003+.006*scale)
        ix=rng.permutation(len(y))
        for j in range(0,len(y),512):
            ii=ix[j:j+512]; a=x[ii]
            if q:
                score,h=quantum(a,params[0])
                L=55*score
            else:
                L,h=neural(a,params)
            r=np.exp(L-L.max(1,keepdims=True))
            r/=r.sum(1,keepdims=True)
            r[np.arange(len(ii)),y[ii]]-=1
            r/=len(ii)
            if q:
                w=params[0]
                # Positive rescaling of the NLL gradient by 1/110.
                g=(r[:,:,None]*h.reshape(-1,10,2)).reshape(h.shape).T@a
                u=g@w.T
                grad=[g-.5*(u+u.T)@w]
            else:
                t=(r@params[1].T)*(h>0)
                grad=[a.T@t,h.T@r,t.sum(0),r.sum(0)]
            k+=1
            for i,g in enumerate(grad):
                m[i]=.9*m[i]+.1*g; v[i]=.999*v[i]+.001*g*g
                params[i]-=lr*(m[i]/(1-.9**k))/(np.sqrt(v[i]/(1-.999**k))+1e-8)
            if q: params[0]=polar(params[0])
    if q: params[0]=polar(params[0].astype(float))
    val=(quantum(tx,params[0]) if q else neural(tx,params))[0]
    return params,int(np.sum(val.argmax(1)==ty))
def select(x,y,model):
    choices=[]
    for seed in SEEDS:
        params,n=fit(x[:54000],y[:54000],x[54000:],y[54000:],seed,model)
        choices.append((params,n))
        print(model,seed,'val',n,'/ 6000',flush=True)
    selected=int(np.argmax([a[1] for a in choices]))
    print(model,'selected seed',SEEDS[selected],flush=True)
    return choices[selected][0],[a[1] for a in choices]
def batch(x):
    return np.concatenate([features(x[i:i+200]) for i in range(0,len(x),200)])
if __name__=='__main__':
    data=dataset(sys.argv[1] if len(sys.argv)>1 else None)
    X=normalized(batch(data['x_train']))
    Y=data['y_train']
    mlp,mv=select(X,Y,'mlp')
    q7,qv=select(X,Y,'q7')
    target=Path(sys.argv[2]) if len(sys.argv)>2 else Path('refit.npz')
    np.savez(target,A=mlp[0],B=mlp[1],b=mlp[2],d=mlp[3],w=q7[0],mlp_val=mv,q7_val=qv)
