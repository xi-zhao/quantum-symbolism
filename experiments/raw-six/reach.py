"""A shared pixel/command circuit scores each of 64 actions from raw RGB and one token."""
import sys
from pathlib import Path
import numpy as np
from wire import predict, sweep, simplify

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'vla'))
from pick import scene, verbs


def train_data():
    rng = np.random.default_rng(59)
    images, targets = zip(*(scene(rng) for _ in range(350)))
    return np.array(images), np.array(targets)


def test_data():
    used = set(map(tuple,train_data()[1]))
    rng = np.random.default_rng(815)
    images, targets = [], []
    while len(images) < 1000:
        rgb, act = scene(rng)
        if tuple(act) in used:
            continue
        used.add(tuple(act))
        images.append(rgb)
        targets.append(act)
    return np.array(images), np.array(targets)


def raw(images, tokens=(0,1,2)):
    # Match the same one-of-three vocabulary as the original benchmark.
    # Commands are token IDs. No data-dependent channel routing.
    rgb = np.repeat(images.reshape(-1,1,64,3),len(tokens),axis=1)
    tok = np.broadcast_to(np.asarray(tokens)[None,:,None],rgb.shape[:-1])
    return np.vstack([rgb.reshape(-1,3).T,tok.ravel()])


def fit(folder):
    images,y = train_data()
    rng = np.random.default_rng(192)
    xval = raw(images[300:])
    val_y = y[300:].ravel()
    best = np.inf
    for seed in range(3):
        gates = []
        for i in range(2):
            for col in range(3):
                gates.append([1,col,rng.uniform(.3,1.3),rng.normal()])
                gates.append([2,3,rng.choice([-1,1])*2*np.pi/3,rng.normal()])
        gates.append([1,0,0.,rng.normal()])
        gates = np.array(gates)
        for k,delta in enumerate([.9,.7,.55,.4,.3,.25,.2,.15,.1,.08,.06,.04,.025,.01]):
            ix = rng.choice(300,80,replace=False)
            x, truth = raw(images[ix]), y[ix].ravel()
            def loss(p):
                p = p.reshape(-1,64)*18
                return np.mean(np.log(np.exp(p).sum(1))-p[np.arange(len(truth)),truth])
            sweep(gates,x,loss,delta,rng)
            p = predict(gates,xval).reshape(-1,64)
            val = np.mean(np.log(np.exp(18*p).sum(1))-18*p[np.arange(len(val_y)),val_y])
            if val < best:
                best = val
                np.savez_compressed(folder/'reach.npz',gates=simplify(gates),val=val)
        print(seed,best,flush=True)


if __name__ == '__main__':
    fit(Path(sys.argv[1]))
