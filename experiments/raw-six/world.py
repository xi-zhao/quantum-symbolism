"""Learn an action-conditioned one-wire encoder by comparing circuit fidelities."""
from pathlib import Path
import sys
import numpy as np
from wire import predict, step, initial, angle

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'jepa'))
from predict import image, directions, D


def frames():
    return np.array([image(np.array([r,c])) for r in range(D) for c in range(D)])


def encoder(h, k, gain):
    # Rotate the drive axis by a fixed amount between pixel addresses.
    # Fuse adjacent Rz gates. This uses no position or centroid of the input.
    r,c = np.indices((D,D)).reshape(2,-1)
    phi = (h*r + k*c)*2*np.pi/D
    gates = []
    for j in range(D*D):
        if j and phi[j-1] != phi[j]:
            gates.append([2,0,0.,phi[j-1]-phi[j]])
        gates.append([1,j,gain,0.])
    if phi[-1]:
        gates.append([2,0,0.,phi[-1]])
    return np.array(gates)


def embed(gates, raw):
    x = raw.reshape(-1,D*D).T
    v = initial(len(raw))
    for g in gates:
        v = step(v,g[0],angle(g,x))
    return v.T


def fit(folder):
    # Only frame pairs and discrete action numbers enter the objective.
    raw = frames()
    start = np.random.default_rng(647).permutation(len(raw))[:128]
    pos = np.stack(np.unravel_index(start,(D,D)),axis=1)
    dest = (pos[None]+directions[:,None])%D
    dest = dest[:,:,0]*D + dest[:,:,1]
    trial = np.linspace(-np.pi,np.pi,128,endpoint=False)
    candidates = []
    for h in range(4):
        for k in range(-3 if h else 1,4):
            for gain in (.6,1.,1.4,1.6,1.8,2.2,2.6):
                state = embed(encoder(h,k,gain),raw)
                x,y = state[start], state[dest]
                turn = []
                positive = []
                for target in y:
                    # <0| U(target)^dagger Rz(trial) U(source) |0> squared
                    u = np.mean(x[:,0]*target[:,0] + x[:,1]*target[:,1])
                    v = np.mean(x[:,0]*target[:,1] - x[:,1]*target[:,0])
                    scores = u*np.cos(trial)+v*np.sin(trial)+np.mean(x[:,2]*target[:,2])
                    turn.append(trial[scores.argmax()])
                    positive.append(scores.max())
                # Penalize identical states, rapid changes and redundant copies.
                collapse = np.sum(x.mean(0)**2)
                slow = 1 - (x*y).sum(2).mean()
                objective = 1-np.mean(positive) + .25*collapse + .1*slow
                candidates.append((objective,h,k,gain,turn,x))
    one = min(candidates,key=lambda z:z[0])
    def joint(z):
        return z[0] + np.sum((one[-1].T@z[-1]/len(start))**2)
    two = min(candidates,key=joint)
    modes = np.array([m[1:4] for m in (one,two)])
    turns = np.array([m[4] for m in (one,two)])
    print(modes,turns)
    np.savez(folder/'world.npz',modes=modes,turns=turns,train_start=start)


def episodes(n=1000):
    rng = np.random.default_rng(481)
    starts,actions,targets = [],[],[]
    for _ in range(n):
        pos = rng.integers(D,size=2)
        starts.append(pos[0]*D + pos[1])
        act = rng.integers(4,size=12)
        actions.append(act)
        end = (pos+directions[act].sum(0))%D
        targets.append(end[0]*D+end[1])
    return np.array(starts),np.array(actions),np.array(targets)


def predict_end(raw, actions, modes, turns):
    # Two independent settings for each reference, each an uninterrupted circuit.
    # No position labels or intermediate measurements are fed back.
    scores = []
    for mode,table in zip(modes,turns):
        gates = encoder(*mode)
        v = embed(gates,raw).T
        for act in actions.T:
            v = step(v,2,table[act])
        references = embed(gates,frames())
        scores.append(.5 + .5*(v.T @ references.T))
    return np.stack(scores)


if __name__ == '__main__':
    fit(Path(sys.argv[1]))
