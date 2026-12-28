"""Short shared circuits for three fixed tokens and three raw channels."""
import itertools
import numpy as np
from paths import MODELS, save_json
import wire
import reach


def solve():
    rng = np.random.default_rng(708)
    rgb, y = reach.train_data()
    x, targets = reach.raw(rgb[:300]), y[:300].ravel()
    val, truth = reach.raw(rgb[300:]), y[300:].ravel()
    # Hard mining only changes the loss evaluation on the training set.
    hard = []
    for i in range(3):
        p = rgb[:300].reshape(300,64,3)
        hard.append(p[np.arange(300), y[:300,i]])
    p = rgb[:300].reshape(-1,3)
    samples = np.concatenate([h[::6] for h in hard]+[p[rng.choice(len(p),150)]])
    atoms = np.repeat(samples[None],3,axis=0)
    small = np.vstack([atoms.reshape(-1,3).T,np.repeat(np.arange(3),len(samples))])
    def rank(probs):
        v = probs.reshape(3,-1)
        loss = 0.
        for k in range(3):
            pos = v[k,50*k:50*k+50]
            neg = v[k,np.r_[0:k*50,k*50+50:150]]
            loss += (np.log(np.exp(24*neg).mean())+np.log(np.exp(-24*pos).mean()))/24
        return loss
    history = {}
    for size in [4,5,6]:
        candidates = []
        for m in range(96):
            idx = list(rng.permutation([0,1,2,3]+[3]*(size-4)))
            axes = [1]+[rng.integers(3) for _ in range(size-2)]+[rng.integers(2)]
            if any(a==b for a,b in zip(axes,axes[1:])):
                for i in range(1,size):
                    if axes[i]==axes[i-1]:
                        axes[i] = (axes[i]+1)%(3 if i<size-1 else 2)
            gates = np.column_stack([axes,idx,rng.choice([-1.,1.],size)*rng.uniform(1.,3.,size),
                                     rng.uniform(-np.pi,np.pi,size)])
            for delta in [1.2,.9,.7,.5,.3,.2,.1,.07,.04,.03]:
                loss = wire.sweep(gates,small,rank,delta,rng,False)
            candidates.append((loss,gates))
        candidates.sort(key=lambda item:item[0])
        records = []
        for _,g in candidates[:8]:
            for j,delta in enumerate([.35,.23,.16,.11,.07,.04,.02,.01,.005]*2):
                rows = rng.choice(len(targets),120,replace=False)
                tx = x.reshape(4,-1,64)[:,rows].reshape(4,-1)
                def ce(p):
                    logits = 32*p.reshape(-1,64)
                    return (np.log(np.exp(logits).sum(1))-logits[np.arange(len(rows)),targets[rows]]).mean()
                wire.sweep(g,tx,ce,delta,rng,False)
            pred = wire.predict(g,val).reshape(-1,64)
            diff = pred[np.arange(len(truth)),truth]
            pred[np.arange(len(truth)),truth] = -1
            margin = diff - pred.max(1)
            records.append((int((margin>0).sum()),float(margin.min()),float(margin.mean()),g.copy()))
        best = max(records,key=lambda s:s[:3])
        history[size] = [a[:3] for a in records]
        print(size,best[:3],flush=True)
        np.save(MODELS/f'reach{size}.npy',best[3])
    save_json('reach_validation',history)


if __name__=='__main__':
    solve()
