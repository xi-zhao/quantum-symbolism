"""Generate candidate angles by discrete coordinate trials, select with complete echoes."""
from pathlib import Path
import sys
import numpy as np
import ctypes as ct
import subprocess
from speech import D, GROUPS, HERE, library, read


def fit(folder):
    dll = library(folder)
    path = folder.resolve() / 'proposal.so'
    subprocess.run(['g++','-std=c++17','-O3','-ffast-math','-march=native','-fopenmp-simd',
                    '-fPIC','-shared',str(HERE/'proposal.cpp'),'-o',str(path)], check=True)
    change = ct.CDLL(str(path)).proposals
    f32 = np.ctypeslib.ndpointer('f', flags='C_CONTIGUOUS')
    i32 = np.ctypeslib.ndpointer('i', flags='C_CONTIGUOUS')
    change.argtypes = [ct.c_int, ct.c_int, f32, i32, i32, f32, f32, ct.c_float]
    with np.load(folder/'pcm.npz') as pcm:
        y, split = pcm['y'], pcm['split']
    train, val = y[split == 0].astype('i'), y[split == 1]
    axes = np.load(folder/'axes0.npy', mmap_mode='r')
    hold = np.load(folder/'axes1.npy')
    n = len(train)
    # Linear phase of symmetric pulses in the weak-echo limit. No target statistics.
    a = (1 - axes[:,:,2,:]).reshape(n, GROUPS, -1, D).sum(2).reshape(n,-1)
    X = np.ascontiguousarray(a.T, 'f')
    d = len(X)
    # Apply the coordinate search to a fixed, binary-scaled phase parameter.
    rng = np.random.default_rng(567)
    w = np.zeros((10,d), 'f')
    logits = np.zeros((10,n), 'f')
    best = -1
    history = []
    for epoch, step in enumerate([.04]*4 + [.02]*6 + [.01]*10 + [.005]*12 + [.0025]*12):
        order = np.r_[rng.permutation(10), rng.permutation(d)].astype('i')
        moves = change(n,d,X,train,order,w,logits,step)
        if epoch in [0,3,6,9,14,19,25,31,37,43]:
            angles = w.reshape(10,GROUPS,D).astype(float)/128
            prob = read(dll, hold, angles)
            correct = int((prob.argmax(1) == val).sum())
            history.append([epoch,correct])
            print(epoch, moves, float(abs(w).max()), (logits.argmax(0)==train).mean(),
                  correct, correct/len(val), flush=True)
            if correct > best:
                best = correct
                np.savez_compressed(folder/'speech.npz', angles=angles, epoch=epoch, valid=correct)
    np.savetxt(folder/'speech-log.txt', history, fmt='%d')


def calibrate(folder):
    """Pick a global scale on validation only, including sampling sensitivity."""
    dll = library(folder)
    with np.load(folder/'pcm.npz') as data:
        val = data['y'][data['split']==1]
    hold = np.load(folder/'axes1.npy', mmap_mode='r')
    with np.load(folder/'speech.npz') as pack:
        base,epoch = pack['angles'],int(pack['epoch'])
    trials = []
    for scale in [1,3,6,12,18,24,32]:
        p = read(dll,hold,base*scale)
        rng = np.random.default_rng(418)
        correct = int((p.argmax(1)==val).sum())
        finite = np.mean([((rng.binomial(1000,p)+rng.random(p.shape)).argmax(1)==val).mean()
                          for _ in range(8)])
        trials.append([scale,correct,finite])
        print(scale,correct,finite,flush=True)
    # Keep validation accuracy within half a percentage point of the first scale.
    viable = [v for v in trials if v[1]>=trials[0][1]-.005*len(val)]
    s = max(viable,key=lambda t:t[2])[0]
    np.savez_compressed(folder/'voice.npz',angles=base*s,scale=s,epoch=epoch,trials=trials)


if __name__ == '__main__':
    if '--calibrate-only' not in sys.argv:
        fit(Path(sys.argv[1]))
    calibrate(Path(sys.argv[1]))
