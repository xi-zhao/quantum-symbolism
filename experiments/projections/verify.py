"""Run all 10,000 MNIST test digits through both source and complex gates."""
from pathlib import Path
import hashlib, io, json, sys, urllib.request
import numpy as np

HERE=Path(__file__).resolve().parent
DIGEST='731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1'
MODEL='f5e8147198d6e4946c76aeb6d0fdf246aa2ca884b8e75a1b4e97db9c3285a69a'

def dataset(path=None):
    path=Path(path) if path else HERE/'mnist.npz'
    if path.is_file():
        raw=path.read_bytes()
    else:
        url='https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz'
        with urllib.request.urlopen(url,timeout=90) as handle:
            raw=handle.read()
    if hashlib.sha256(raw).hexdigest()!=DIGEST:
        raise ValueError("MNIST checksum mismatch")
    return np.load(io.BytesIO(raw),allow_pickle=False)

def source():
    raw=(HERE/'mnist500.py').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=MODEL:
        raise ValueError("Expect the published 500-byte source with LF endings.")
    assert len(raw)==500 and all(b==10 or 32<=b<=126 for b in raw)
    return raw

def binary_weights():
    key=source().split(b'"')[1]
    assert len(key)==340
    bits=np.unpackbits(np.frombuffer(key,dtype=np.uint8)[:,None],axis=-1,bitorder='little')[:,:6]
    return bits.T.reshape(2,10,102).astype(float)-.5

def statevector(theta):
    # One independent |0> per trial. Shape (N, 10, 2) batches settings.
    a,b=theta/2
    rx=np.empty((*a.shape,2,2),complex)
    rx[...,0,0]=rx[...,1,1]=np.cos(a)
    rx[...,0,1]=rx[...,1,0]=-1j*np.sin(a)
    ry=np.empty_like(rx)
    ry[...,0,0]=ry[...,1,1]=np.cos(b)
    ry[...,0,1]=-np.sin(b)
    ry[...,1,0]=np.sin(b)
    state=ry@(rx@np.array([1.,0.],complex))[...,None]
    state=state[...,0]
    assert np.max(abs(np.sum(abs(state)**2,axis=-1)-1))<1e-12
    return abs(state[...,1])**2

def evaluate(images,labels):
    src=source()
    code=compile(src,"mnist500.py","exec")
    weights=binary_weights()
    features=[]; pred=[]
    for im in images:
        env={'X':im}
        exec(code,env)
        assert np.array_equal(env['w'],weights)
        pred.append(int(env['p']))
        features.append(env['x'])
    F=np.stack(features)
    assert np.min(np.linalg.norm(F,axis=1))>0
    theta=np.einsum('ijk,bk->ibj',weights,F/np.linalg.norm(F,axis=1,keepdims=True))
    prob=statevector(theta)
    exact=(1.-np.cos(theta).prod(0))/2
    err=float(np.max(abs(prob-exact)))
    assert err<1e-12
    digit=prob.argmax(1)
    assert np.array_equal(digit,pred)
    def ncorrect(scores):return int((scores.argmax(1)==labels).sum())
    report=dict(images=len(images),correct=ncorrect(prob),accuracy_percent=ncorrect(prob)/len(images)*100,
                program_bytes=len(src),weight_characters=340,binary_weights=2040,model_sha256=MODEL,
                matching_predictions=int((digit==pred).sum()),max_probability_discrepancy=err,
                x_only_correct=ncorrect(-np.cos(theta[0])),y_only_correct=ncorrect(-np.cos(theta[1])),
                both_same_axis_correct=ncorrect(-np.cos(theta.sum(0))),
                histogram=np.bincount(labels*10+digit,minlength=100).reshape(10,10).tolist(),
                shots_per_class={})
    rng=np.random.default_rng(645)
    for k in (1,10,32,100,256,1024):
        vals=[]
        for _ in range(40):
            counts=rng.binomial(k,prob)
            vals.append(ncorrect(counts+rng.random(prob.shape))*100./len(labels))
        report['shots_per_class'][str(k)]=dict(trials=len(vals),mean_percent=float(np.mean(vals)),sd_pp=float(np.std(vals)))
    return report,theta,prob,digit

if __name__=='__main__':
    data=dataset(sys.argv[1] if len(sys.argv)>1 else None)
    report,theta,prob,digit=evaluate(data['x_test'],data['y_test'])
    if len(sys.argv)>2:
        np.savez_compressed(sys.argv[2],theta=theta,P=prob,pred=digit,y=data['y_test'])
    print(json.dumps(report,indent=2))
