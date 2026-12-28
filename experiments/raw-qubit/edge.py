"""Single-wire phase-pair rotation simulator, optimized for training."""
import numpy as np, ctypes as ct
from pathlib import Path

def pairs(config):
    ids=np.arange(784).reshape(28,28)
    res=[]
    for coord in config:
        a,b={'h':(0,1),'v':(1,0),'H':(0,2),'V':(2,0),'d':(1,1),'r':(1,-1),'D':(2,2),'R':(2,-2)}[coord]
        left=ids[:28-a,max(-b,0):28-max(b,0)]
        right=ids[a:,max(0,b):28-max(-b,0)]
        res.append(np.stack([left.ravel(),right.ravel()]))
    return np.ascontiguousarray(np.column_stack(res),dtype='i')

class Phase:
    def __init__(self,lib,idx,scale,dual=False):
        self.lib=ct.CDLL(str(Path(lib).absolute()))
        self.ij=idx;self.scale=scale;self.dual=int(dual)
        F=np.ctypeslib.ndpointer(dtype='f',flags='C_CONTIGUOUS')
        self.lib.pair_step.argtypes=[ct.c_int]*4+[F]*6+[ct.c_int]
        self.lib.pair_step.restype=None
    def call(self,X,w):
        c,d=w.shape;n=X.shape[1]
        assert X.shape==(784,n) and d==self.ij.shape[1]
        # Equivalent to successive Rz phases, computed once for all ten settings.
        # Evaluation also runs an unfused complex statevector simulation.
        a=(X[self.ij[0]]-X[self.ij[1]])*self.scale
        s=np.sin(a);co=np.cos(a)
        z=np.empty((c,3,n),'f')
        args=(n,d,c,self.dual,co,s,w,z)
        grad=np.empty_like(w)
        self.lib.pair_step(*args,grad,grad,0)
        def backward(g):
            self.lib.pair_step(*args,np.ascontiguousarray(g,dtype='f'),grad,1)
            return grad
        return z[:,2],backward
