"""Twelve sequential binary measurements of a one-qubit conditional character model."""
from pathlib import Path
import sys
import numpy as np
from wire import step, initial

HERE = Path(__file__).resolve().parent
Z = (.65,-1.30,1.30,-1.30)
N = 4096
BITS = 12
UNIT = .10


def corpus():
    sys.path.insert(0,str(HERE.parents[0]/'language'))
    from verse import data
    with np.load(HERE.parents[0]/'language/verse_model.npz') as old:
        vocab = str(old['vocab'])  # identical tokenizer only, no counts
    index = {ch:i for i,ch in enumerate(vocab)}
    train, test = data()
    def encode(lines):
        return np.array([[index.get(ch,0) for ch in x] for x in lines],dtype='i')
    return vocab, encode(train), encode(test)


def examples(lines):
    padded = np.pad(lines,((0,0),(3,0)),constant_values=N)
    ctx = np.stack([padded[:,3-i:7-i].ravel() for i in range(4)])
    return ctx, lines[:,1:].ravel()


def keys(ctx, prefix, depth, lag):
    # The first two gates are addressed by the current output branch and ONE
    # input token. Older gates share their angles across deeper subtrees.
    cap = (11,8,5,3)[lag]
    branch = prefix >> max(0,depth-cap)
    return (branch*(N+1)+ctx).astype('i')


def choose(ids, target, a, b, c, choices, penalty=0., frozen=None):
    # For fixed surrounding gates Z_out = a*cos(t)+b*sin(t)+c.
    # Each parameter has disjoint occurrences. Compare all finite moves directly.
    best_loss = np.full(ids.max()+1,np.inf)
    best = np.zeros(len(best_loss))
    sign = 1.-2.*target
    for t in choices:
        z = (a*np.cos(t)+b*np.sin(t)+c)
        if np.ndim(t):
            z = z[ids]
        loss = -np.log(np.maximum(.5+.5*sign*z,1e-9))
        costs = np.bincount(ids,weights=loss)+penalty*np.square(t)
        move = costs < best_loss
        np.copyto(best,t,where=move)
        np.minimum(best_loss,costs,out=best_loss)
    if frozen is not None:
        best[frozen] = 0.
    return best


def fit_level(ctx, truth, depth):
    prefix = truth >> (BITS-depth)
    target = truth >> (BITS-depth-1) & 1
    b = np.full(2**depth,np.pi/2)
    for s in np.pi/2**np.arange(2,9):
        b = choose(prefix,target,1.,0.,0.,[b,b-s,b+s])
    # Grow a small noncommuting circuit, freezing the accepted gates.
    v = step(initial(len(truth)),1,b[prefix])
    model = {f'b{depth}':b}
    for lag, phase in enumerate(Z):
        v = step(v,2,phase)
        key = keys(ctx[lag],prefix,depth,lag)
        unique, ids = np.unique(key,return_inverse=True)
        grid = np.array([0,1,-1,2,-2,3,-3,5,-5,7,-7,10,-10,13,-13])*UNIT
        t = choose(ids,target,v[2],-v[0],0.,grid,
                   penalty=(.68,2.4,5.,9.)[lag],frozen=unique%(N+1)==N)
        keep = t!=0
        model[f'k{depth}_{lag}'] = unique[keep]
        model[f't{depth}_{lag}'] = np.rint(t[keep]/UNIT).astype('i1')
        v = step(v,1,t[ids])
    return model


def fit(folder):
    vocab, train, _ = corpus()
    ctx,y = examples(train)
    model = {'vocab':vocab}
    for d in range(BITS):
        part = fit_level(ctx,y,d)
        model.update(part)
        print('level',d+1,'angles',sum(len(v) for k,v in part.items() if k[0]!='k'),flush=True)
    np.savez_compressed(folder/'text.npz',**model)


def pulse(model,ctx,prefix,depth,lag):
    k = model[f'k{depth}_{lag}']
    t = model[f't{depth}_{lag}']
    if not len(k):
        return np.zeros(len(prefix))
    key = keys(ctx,prefix,depth,lag)
    ix = np.minimum(np.searchsorted(k,key),len(k)-1)
    return np.where(k[ix]==key,t[ix]*UNIT,0.)


def bit(model,ctx,prefix,depth,lags=4,phase=True):
    v = step(initial(len(prefix)),1,model[f'b{depth}'][prefix])
    for lag in range(lags):
        if phase:
            v = step(v,2,Z[lag])
        v = step(v,1,pulse(model,ctx[lag],prefix,depth,lag))
    return (.5-.5*v[2]).clip(0.,1.)


def likelihood(model,lines,lags=4,phase=True):
    ctx,truth = examples(lines)
    logp = np.zeros(len(truth))
    for d in range(BITS):
        p = bit(model,ctx,truth>>(BITS-d),d,lags,phase)
        y = (truth>>(BITS-d-1)) & 1
        logp += np.log(np.maximum(np.where(y,p,1-p),1e-15))
    return logp


def distribution(model,text):
    vocab = str(model['vocab'])
    ids = [max(0,vocab.find(ch)) for ch in text[::-1][:4]]
    ids = np.array(ids+[N]*(4-len(ids)),dtype='i')
    mass = np.ones(1)
    for d in range(BITS):
        prefix = np.arange(1<<d)
        p = bit(model,np.broadcast_to(ids[:,None],(4,len(prefix))),prefix,d)
        mass = np.column_stack([mass*(1-p),mass*p]).ravel()
    return mass


def complete(model,start,seed=33):
    rng = np.random.default_rng(seed)
    vocab = str(model['vocab'])
    text = start
    while len(text)<5:
        p = distribution(model,text)
        p[0] = 0
        for ch in text:
            p[max(vocab.find(ch),0)] = 0
        top = np.argsort(-p)[:28]
        weights = p[top]**1.23
        text += vocab[rng.choice(top,p=weights/weights.sum())]
    return text


if __name__ == '__main__':
    if sys.argv[1:] and sys.argv[1] == 'fit':
        fit(Path(sys.argv[2]))
    else:
        with np.load(HERE/'models'/'text.npz') as pack:
            model = dict(pack)
        start = sys.argv[1] if sys.argv[1:] else '明月'
        for seed in range(33,39):
            print(complete(model,start,seed))
