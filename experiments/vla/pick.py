"""An 8x8 RGB observation and a discrete text instruction -> one of 64 reach-and-grip actions."""
import numpy as np,json,math
from pathlib import Path
verbs=['取红块','取绿块','取蓝块']
def scene(rng):
    # Overlapping square targets are rejected. No coordinates are provided to predict().
    rgb=np.zeros((8,8,3));places=[];targets=np.empty(3,dtype=int)
    for c in rng.permutation(3):
        while True:
            x,y=rng.integers(1,7,2)
            if all(max(abs(x-u),abs(y-v))>=3 for u,v in places):break
        places.append((x,y));targets[c]=y*8+x
        base=rng.uniform(.65,1)
        paint=rng.uniform(.01,.2,3);paint[c]=base
        rgb[y-1:y+2,x-1:x+2]=np.outer([.25,1,.25],[.25,1,.25])[:,:,None]*paint
    return np.clip(rgb+rng.normal(0,.028,rgb.shape),0,1),targets
def label(rgb):return rgb.reshape(64,3).argmax(0)
def fit(rng):
    # Supervised reach actions. Each action is the centre of one coloured tile.
    # The command-specific colour filter is the leading eigenvector of the
    # uncentred visual covariance at the demonstrated action pixels.
    summ=np.zeros((3,3,3));train=set()
    for _ in range(350):
        frame,act=scene(rng);train.add(tuple(act))
        x=frame.reshape(-1,3)[act];summ+=x[:,:,None]*x[:,None,:]
    # orthonormalise the three output channels into a single 2-qubit rotation
    P=np.linalg.eigh(summ)[1][:,:,-1]
    P*=np.sign(P.diagonal())[:,None]
    a,_,b=np.linalg.svd(P)
    return a@b,train
def predict(rgb,caption,U):
    # two language qubits, two colour qubits and six location qubits
    text=np.eye(4)[verbs.index(caption)]
    amp=np.pad(rgb.reshape(64,3),((0,0),(0,1)))
    amp/=np.linalg.norm(amp)
    ket=text[:,None,None]*amp.T[None,:,:]
    gate=np.eye(4);gate[:3,:3]=U
    v=gate@ket
    # bitwise CNOT from command to colour, then read the colour=00 sector
    out=np.stack([v[k,np.arange(4)^k] for k in range(4)])
    assert abs((out*out).sum()-1)<1.e-9
    probs=(out[:,0,:]**2).sum(0)
    return probs
if __name__=='__main__':
    gate,used=fit(np.random.default_rng(59))
    rng=np.random.default_rng(815);rows=[];stats=[];srng=np.random.default_rng(121)
    for i in range(1000):
        while True:
            frame,act=scene(rng)
            if tuple(act) not in used:break
        used.add(tuple(act))
        if i<8:rows.append({'rgb':frame.tolist(),'targets':act.tolist()})
        for c,cmd in enumerate(verbs):
            p=predict(frame,cmd,gate)
            draws=srng.multinomial(256,np.r_[p,1-p.sum()])[:64]
            stats.append([p.argmax()==act[c],draws.argmax()==act[c],p.sum(),p.argmax()==act[(c+1)%3],p.argmax()==act[0],label(frame)[c]==act[c]])
    a=np.array(stats)
    report=dict(tabletops=1000,targets=3000,correct=int(sum(a[:,0])),finite=int(sum(a[:,1])),branch=np.mean(a[:,2]),swapped=int(sum(a[:,3])),fixed=int(sum(a[:,4])),rgb_rule=int(sum(a[:,5])),gate=gate.tolist())
    print(report)
    Path('pick_eval.json').write_text(json.dumps(report))
    Path('tabletops.json').write_text(json.dumps(rows))
