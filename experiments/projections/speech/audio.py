"""A second matched experiment, using disjoint speakers in Google Speech Commands."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from match import fit, neural, quantum, SEEDS
from train import normalized
from compare import qasm
from speech.gates8 import prepare, phase, inverse, apply
import json, numpy as np
from collections import Counter

def train_heads(x,y,v,t,mode):
    rows=[]
    for seed in SEEDS:
        params,correct=fit(x,y,v,t,seed,mode,width=19)
        rows.append((params,correct))
        print(mode,seed,'validation',correct,'/',len(t),flush=True)
    i=int(np.argmax([r[1] for r in rows]))
    return rows[i][0],[r[1] for r in rows]
def compile8(w):
    a=w.T.copy();g=[]
    for i in range(20):
        v=a[:,i].copy();v[i]+=np.copysign(1.,v[i]);v/=np.linalg.norm(v)
        a-=2*v[:,None]*(v@a)[None,:]
        u=prepare(np.pad(v,(0,73)))
        g+=inverse(u)+phase()+u
    return g
def build(raw,out):
    out.mkdir(parents=True,exist_ok=True)
    data=np.load(raw)
    words=data['y'];split=data['mode']
    def get(k):
        ix=(words<10)&(split==k)
        return data['M'][ix],words[ix],data['ids'][ix]
    x,y,train_ids=get(0);v,t,val_ids=get(1)
    x=normalized(x);v=normalized(v)
    net,mv=train_heads(x,y,v,t,'mlp')
    # Same projection training as for 7 qubits. 183 features require an 8-qubit register.
    q,qv=train_heads(x,y,v,t,'q7')
    w=q[0]
    np.savez(out/'heads8.npz',A=net[0],B=net[1],b=net[2],d=net[3],w=w)
    xx,yy,ids=get(2)
    def speakers(names):return {i.split('/')[1].split('_nohash_')[0] for i in names}
    assert not speakers(train_ids).intersection(speakers(ids))
    assert not speakers(val_ids).intersection(speakers(ids))
    xx=xx/np.linalg.norm(xx,axis=1,keepdims=True)
    ref=quantum(xx,w)[0]
    inputs=np.pad(xx,((0,0),(0,73)))
    g=compile8(w)
    op=apply(np.eye(256,dtype=complex),g)
    z=abs(inputs@op.T)**2
    p=z[:,:20].reshape(-1,10,2).sum(2)
    err=float(np.max(abs(p-ref)))
    assert err<1e-10
    full=prepare(inputs[0])+g
    (out/'eight.qasm').write_text(qasm(8,full))
    logits=neural(xx,net)[0];a=logits.argmax(1);b=p.argmax(1)
    rng=np.random.default_rng(515)
    outcomes=np.column_stack([p,1-p.sum(1)])
    trials=[((rng.multinomial(1000,outcomes)[:,:10]+rng.random(p.shape)).argmax(1)==yy).mean() for _ in range(40)]
    result=dict(train=len(y),validation=len(t),test=len(yy),words='yes no up down left right on off stop go'.split(),
                models=['ReLU19','Q8'],seeds=SEEDS,mlp_val=mv,q8_val=qv,
                coefficients=[sum(i.size for i in net),w.size],correct=[int((s==yy).sum()) for s in [a,b]],
                both=int(((a==yy)&(b==yy)).sum()),mlp_only=int(((a==yy)&(b!=yy)).sum()),
                q8_only=int(((a!=yy)&(b==yy)).sum()),neither=int(((a!=yy)&(b!=yy)).sum()),
                q8_gates=dict(Counter(k[0] for k in full)),q8_shots1000_mean=float(np.mean(trials)),
                q8_prob_error=err)
    np.savez_compressed(out/'heard.npz',mlp=logits,q8=p,truth=yy,ids=ids)
    (out/'speech.json').write_text(json.dumps(result,indent=2))
    print(result)
if __name__=='__main__':
    build(sys.argv[1],Path(sys.argv[2]) if len(sys.argv)>2 else Path('audio-results'))
