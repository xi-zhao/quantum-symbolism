"""Test locked models on all 10,000 official MNIST test images."""
from pathlib import Path
import json, sys, time, hashlib
import numpy as np
from data import load
from circuit import read,predict,export
HERE=Path(__file__).resolve().parent
def assess(name,modeldir,out,x,y):
    modelpath=modeldir/(name+'.npz')
    item={'name':name,'sha256':hashlib.sha256(modelpath.read_bytes()).hexdigest()}
    t=time.monotonic()
    m=read(modelpath)
    depth=len(m['axis'])*(6 if m['pix'].ndim==2 else 1)
    P,err=predict(m,x)
    assert np.min(P)>-1e-10 and np.max(P)<1+1e-10
    P=np.clip(P,0,1)
    pred=P.argmax(1)
    np.savez_compressed(out/(name+'_scores.npz'),P=P,pred=pred,y=y)
    item.update(epoch=m['epoch'],val=m['val'],parameters=m['w'].size,depth_per_setting=depth,
                max_norm_error=err,aug=any(s[3]>0 for s in m['opts']['plan']),
                angle_values=len(np.unique(m['w'])),
                unique_pixels=len(np.unique(m['pix'])),settings=10)
    assert item['unique_pixels']==784
    rng=np.random.default_rng(701)
    stats={}
    for k in [1,32,100,256,1000,4096]:
        vals=[]
        for rep in range(40):
            v=rng.binomial(k,P)+rng.random(P.shape)
            vals.append(float(100*np.mean(v.argmax(1)==y)))
        stats[k]={'reps':40,'percent':float(np.mean(vals)),'sd_pp':float(np.std(vals))}
    item['shots_per_setting']=stats
    folder=out/'qasm'/name
    folder.mkdir(parents=True,exist_ok=True)
    for c in range(10):export(m,x[0],c,folder/f'c{c}.qasm')
    item.update(n=len(y),correct=int((pred==y).sum()),confusion=np.bincount(y*10+pred,minlength=100).reshape(10,10).tolist())
    print(name,item['correct'],'/',len(y),'time',round(time.monotonic()-t,2),'s',flush=True)
    (out/(name+'.json')).write_text(json.dumps(item,indent=2))
    return item
if __name__=='__main__':
    d=load(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(exist_ok=True,parents=True)
    names=sys.argv[3:] or ['gridaug','binaug','grid','bin']
    for name in names:assess(name,HERE/'models',out,d['x_test'],d['y_test'].astype(int))
