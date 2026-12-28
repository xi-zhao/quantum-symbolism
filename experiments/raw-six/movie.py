"""Odd-frame reconstruction from raw even RGB samples. No Fourier transform or optical flow."""
import sys
from pathlib import Path
import numpy as np
from wire import sweep, predict, simplify, check_gate_table

# Raw addresses (time, row, column), shared across RGB. No differences or averages.
TAPS = np.array([(s,i,j) for s in (-1,1) for i,j in
                 [(0,0),(1,0),(-1,0),(0,1),(0,-1),(2,0),(-2,0),(0,2),(0,-2)]]
                + [(-3,0,0),(3,0,0)])


def frames(phase):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'video'))
    from light import source
    return np.stack([source(i) for i in range(phase,96,2)])


def rows(even, t, i, j, c, scale):
    # t is an absolute frame number. Inputs must always be even.
    x = []
    for dt, di, dj in TAPS:
        frame = (t+dt*scale) % 96
        assert not (frame%2).any()
        x.append(even[frame//2,(i+di)%144,(j+dj)%256,c])
    return np.array(x)


def fit(folder):
    even = frames(0)
    np.save(folder/'even.npy',even)
    rng = np.random.default_rng(994)
    # Centers 2,6,...,94 use only frames divisible by 4 as inputs.
    # The six last centers are reserved for validation at training stride.
    def examples(n, start, stop):
        t = 4*rng.integers(start,stop,n)+2
        i,j,c = rng.integers([144,256,3],size=(n,3)).T
        return rows(even,t,i,j,c,2), even[t//2,i,j,c]
    xval,yval = examples(36000,18,24)
    best = np.inf
    for size in (8, 24, 48):
        # A single rotation for each nearest frame initializes a smooth response.
        gates = np.zeros((size,4))
        gates[:,0] = rng.integers(3,size=size)
        gates[:,1] = rng.choice([0,0,9,9,18,19,*range(len(TAPS))],size=size)
        gates[:,2] = rng.normal(0,.035,size)
        gates[0] = [1,0,1.15,.31]
        gates[-1] = [1,9,1.15,0.]
        for k,delta in enumerate([.25,.16,.12,.08,.05,.035,.025,.015,.01,.006,.004,.002]*2):
            x,y = examples(9000,0,18)
            sweep(gates,x,lambda p:np.mean((p-y)**2),delta,rng)
            mse = np.mean((predict(gates,xval)-yval)**2)
            if mse < best:
                best = mse
                chosen = gates.copy()
                np.savez_compressed(folder/'movie.npz',gates=simplify(chosen),val=best)
            if k%6==5:
                print(size,k,-10*np.log10(mse),-10*np.log10(best),flush=True)


def odd_frames(even, gates):
    check_gate_table(gates, len(TAPS))
    i,j,c = np.indices((144,256,3)).reshape(3,-1)
    for t in range(1,96,2):
        x = rows(even,t,i,j,c,1)
        yield predict(gates,x).reshape(144,256,3)


if __name__ == '__main__':
    fit(Path(sys.argv[1]))
