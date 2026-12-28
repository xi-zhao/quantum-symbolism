"""Train without backprop. Only the official training split is accessed.
The initial bit string and all accepted flips are saved optionally for replay.
"""
import os, sys, json
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import numpy as np
from verify import dataset, source
from pack import pack

def features(x):
    # Batch equivalent of single-image gradient(gradient(x))
    a=np.stack(np.gradient(x,axis=(-2,-1)),axis=1)
    b=np.stack(np.gradient(a,axis=(-3,-2,-1)),axis=1)
    f=np.fft.irfftn(x[:,None,None]*b,axes=(-4,-3,-2,-1))
    return f.transpose(0,4,3,2,1)[:,:,:3].reshape(len(x),-1)[:,:102]

def normalized(X):
    x=X.astype('f')
    return x/np.linalg.norm(x,axis=1,keepdims=True)

def prob(x,w):
    a,b=np.split(x@w,2,axis=1)
    return (1.-np.cos(a)*np.cos(b))*.5
def polish(x,y,w,passes=6,seed=17,beta=8.,log=lambda *a:None, events=None):
    # Discrete full-batch cross-entropy descent by single sign flips.
    rng=np.random.default_rng(seed)
    w=w.copy(); step=float(abs(w[0,0]))*2
    c=np.cos(x*step).T.copy();s=np.sin(x*step).T.copy()
    theta=(x@w).T.copy()
    co=np.cos(theta);si=np.sin(theta)
    logits=-beta*co[:10]*co[10:]
    p=np.exp(logits)
    u=p.sum(0)
    mask=y[None,:]==np.arange(10)[:,None]
    for sweep in range(passes):
        changes=0
        for k in rng.permutation(20):
            j=k%10
            alt=co[(k+10)%20]
            base=(u-p[j])
            use=mask[j]
            current=np.log(base+p[j]).sum(dtype='d')-logits[j,use].sum(dtype='d')
            for i in rng.permutation(len(w)):
                ss=s[i]*np.sign(w[i,k])
                cc=co[k]*c[i]+si[k]*ss
                score=-beta*cc*alt
                new=np.exp(score)
                value=np.log(base+new).sum(dtype='d')-score[use].sum(dtype='d')
                if value<current-1e-4:
                    changes+=1
                    current=value
                    w[i,k]*=-1
                    if events is not None:
                        events.append(int(k*len(w)+i))
                    si[k]=si[k]*c[i]-co[k]*ss
                    co[k]=cc
                    p[j]=new
                    logits[j]=score
            u=p.sum(0)
        log(sweep,changes,w)
        if changes==0:break
    return w



def train(x,y,seed=0):
    init=np.random.default_rng(seed).choice(np.array([-.5,.5],dtype='f'),size=(102,20))
    w=init.copy()
    events=[]
    history=[]
    def stats(j,changes,w):
        correct=int((prob(x[54000:],w).argmax(1)==y[54000:]).sum())
        history.append(dict(accepted=len(events),val_correct=correct))
        print(f'{len(events):5d} flips   validation {correct}/6000',flush=True)
    stats(-1,0,w)
    for order_seed,beta,passes,rows in [(17,8.,5,18000),(55,16.,7,54000),(108,22.,5,54000)]:
        w=polish(x[:rows],y[:rows],w,passes,order_seed,beta,stats,events)
    trace=dict(seed=seed,initial_signs=''.join(str(int(b)) for b in (init.T.ravel()>0)),
               accepted_flip_indices=events,validation=history)
    return w,trace

if __name__=='__main__':
    d=dataset(sys.argv[1] if len(sys.argv)>1 else None)
    x,y=d['x_train'],d['y_train']
    x=normalized(np.concatenate([features(x[i:i+200]) for i in range(0,len(x),200)]))
    w,trace=train(x,y)
    raw=pack(w)
    print('exact byte match',source()==raw)
    if len(sys.argv)>2:
        out=Path(sys.argv[2])
        out.mkdir(exist_ok=True,parents=True)
        (out/'retrained.py').write_bytes(raw)
        (out/'trace.json').write_text(json.dumps(trace))
