"""A gate is (axis, pixel index, coefficient, constant), in execution order.
Only the affine map of a single raw gray level is evaluated outside the gate.
"""
from pathlib import Path
import json
import numpy as np
from data import pairs

def read(path):
    with np.load(path,allow_pickle=False) as f:
        info=json.loads(str(f['info']))
        w=f['w'].astype('d')
        if 'ids' not in f:
            typ='scan'
            p=f['p'].astype(int);ax=f['a'].astype(int)
            b=f['b'].astype('d') if 'b' in f else np.zeros_like(w)
            assert p.shape==ax.shape==w.shape==b.shape
            wires=[list(zip(ax[c],p[c],w[c],b[c])) for c in range(10)]
        else:
            typ='pair'
            px=pairs()
            wires=[]
            for idx,wc in zip(f['ids'],w):
                wire=[]
                for k,t in zip(idx,wc):
                    a=k%2
                    i,j=px[:,k][::1-2*a]
                    wire.extend([(2,i,-2,0),(2,j,2,0),(a,-1,0,t),
                                 (2,j,-2,0),(2,i,2,0),(a,-1,0,-t)])
                wires.append(wire)
    assert len(wires)==10
    assert all(0<=a<3 and -1<=i<784 and (i!=-1 or w==0)
               for wire in wires for a,i,w,b in wire)
    return typ,wires,info

def compact(wire):
    # Preserve the single-pixel rule even when two adjacent gates share an axis.
    out=[]
    for a,i,w,b in wire:
        if not w:i=-1
        if out and out[-1][0]==a and (out[-1][1]==i or i==-1 or out[-1][1]==-1):
            _,j,u,v=out.pop()
            i=max(i,j);w+=u;b+=v
        if (w or b) and (out or a!=2):
            out.append((a,i,w,b))
    while out and out[-1][0]==2:out.pop()
    return out

def pixels(wire):
    return {int(i) for _,i,w,_ in wire if i>=0 and w}

def gate_stream(wire,raw):
    x=np.asarray(raw,dtype='d').reshape(784)/255
    for axis,i,w,b in wire:
        yield 'xyz'[axis],float(b+w*x[i] if i>=0 else b)

def qasm(wire,raw):
    return '\n'.join(['OPENQASM 2.0;','include "qelib1.inc";','qreg q[1];','creg m[1];']+
                     [f'r{a}({t:.17f}) q[0];' for a,t in gate_stream(wire,raw)]+
                     ['measure q[0] -> m[0];',''])

def state_prob(wire,x):
    # Batch size is the number of images, not the number of classes.
    u=np.ones(x.shape[1],np.complex128);v=np.zeros_like(u)
    for axis,i,w,b in wire:
        theta=.5*(w*x[i]+b) if i>=0 else .5*b
        c,s=np.cos(theta),np.sin(theta)
        if axis==0:
            u,v=c*u-1j*s*v,c*v-1j*s*u
        elif axis==1:
            u,v=c*u-s*v,c*v+s*u
        elif axis==2:
            u,v=(c-1j*s)*u,(c+1j*s)*v
    return u,v

def predict(wires,raw):
    scores=[];err=0.
    x=raw.reshape(-1,784).T.astype('d',order='C')/255
    for wire in wires:
        u,v=state_prob(wire,x)
        p=abs(v)**2
        err=max(err,float(abs(abs(u)**2+p-1).max()))
        scores.append(p)
    assert err<1e-10
    return np.stack(scores,axis=1),err

def dimensions(wires):
    counts=[len(g) for g in wires]
    px=[pixels(g) for g in wires]
    return dict(max_gates=max(counts),gates=sum(counts),by_class=counts,
                distinct_pixels=[len(s) for s in px],union=len(set.union(*px)))
