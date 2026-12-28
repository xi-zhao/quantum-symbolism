"""One physical wire reused for the ten classes. No time alignment or spectral transform."""
import ctypes as ct
from pathlib import Path
import subprocess
import numpy as np

HERE = Path(__file__).resolve().parent
LENGTH = 160
FREQ = np.geomspace(95, 6750, 48)
PHASE = 2 * np.pi * FREQ / 16000
GAIN = np.array([.5, 2.5, 12.5])
GROUPS = 10
D = len(PHASE) * len(GAIN)


def library(folder, high=False):
    lib = Path(folder).resolve() / ('precise.so' if high else 'pulse.so')
    src = HERE / 'pulse.cpp'
    if not lib.exists() or lib.stat().st_mtime < src.stat().st_mtime:
        subprocess.run(['g++', '-std=c++17', '-O3', '-ffast-math', '-march=native',
                        *(['-DPULSE_DOUBLE'] if high else []), '-fopenmp', '-fPIC', '-shared', str(src), '-o', str(lib)], check=True)
    dll = ct.CDLL(str(lib))
    def ptr(dtype):
        return np.ctypeslib.ndpointer(dtype, flags='C_CONTIGUOUS')
    dll.dtype = 'd' if high else 'f'
    dll.pulses.argtypes = [ct.c_int]*4 + [ptr('int16')] + [ptr(dll.dtype)]*3
    dll.echoes.argtypes = [ct.c_int]*5 + [ptr(dll.dtype)] + [ptr('d')]*2
    dll.pulses.restype = dll.echoes.restype = None
    return dll


def encode(dll, x):
    out = np.empty((len(x), 16000 // LENGTH, 3, D), dll.dtype)
    assert x.shape[1:] == (16000,)
    dll.pulses(len(x) * out.shape[1], LENGTH, len(PHASE), len(GAIN),
               np.ascontiguousarray(x), PHASE.astype(dll.dtype), GAIN.astype(dll.dtype), out)
    return out


def read(dll, u, w):
    assert w.shape[1:] == (GROUPS, D) and u.shape[1:] == (16000 // LENGTH, 3, D)
    out = np.empty((len(u), len(w)), 'd')
    dll.echoes(len(u), u.shape[1], D, GROUPS, len(w), u, np.ascontiguousarray(w, 'd'), out)
    return out


def cache(path):
    dll = library(path)
    with np.load(path / 'pcm.npz') as raw:
        splits = raw['split']
        x = raw['x']
    for mode in (0, 1):
        u = encode(dll, x[splits == mode])
        np.save(path / f'axes{mode}.npy', u)
        print('training cache', mode, u.shape, flush=True)
        del u

if __name__ == '__main__':
    import sys
    cache(Path(sys.argv[1]))
