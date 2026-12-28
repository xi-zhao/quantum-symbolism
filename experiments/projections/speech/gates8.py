# Real, signed amplitude preparation by uniformly controlled R_y; multiplexed R_z for a reflection.
import numpy as np
def hadamard(k,dtype):
    h=np.ones((1,1),dtype=dtype)
    while len(h)<k: h=np.block([[h,h],[h,-h]])
    return h
import math
n=8
def gray(k):return k^(k>>1)
tables=[]
for j in range(n):
    g=gray(np.arange(1<<j))
    t=n-1-j
    vals=hadamard(1<<j,dtype=np.int8)[g].astype(float)/(1<<j)
    inds=[]
    for k in range(len(g)):
        flip=int(g[k]^g[(k+1)%len(g)])
        inds.append(t+flip.bit_length() if flip else -1)
    tables.append((t, vals, inds))
def multiplex(axis,j,theta):
    t,vals,inds=tables[j]
    out=[]
    angles=vals@theta
    for a,b in zip(angles,inds):
        out.append((axis,t,float(a)))
        if b>=0:out.append(('cx',t,b))
    return out
def prepare(x):
    v=x.copy()
    layers=[]
    for j in reversed(range(n)):
        a,b=v[::2],v[1::2]
        layers.append(multiplex('y',j,2*np.arctan2(b,a)))
        v=np.hypot(a,b)
    return [g for ls in reversed(layers) for g in ls]
def inverse(gates):
    return [(s,t,a if s=='cx' else -a) for s,t,a in reversed(gates)]
def phase():
    out=[]
    for j in range(n):
        theta=np.zeros(1<<j)
        theta[0]=-2*np.pi/(1<<(n-j))
        out+=multiplex('z',j,theta)
    return out
def apply(states,gates):
    c=states.shape[1]
    for axis,t,a in gates:
        k=1<<t
        if axis=='cx':
            u=1<<(a-t-1)
            v=states.reshape(-1,2,u,2,k,c)[:,1]
            l,r=v[:,:,0],v[:,:,1]
            old=l.copy()
            l[:]=r
            r[:]=old
        else:
            v=states.reshape(-1,2,k,c)
            l,r=v[:,0],v[:,1]
            if axis=='y':
                co,si=math.cos(a*.5),math.sin(a*.5)
                new_l=co*l-si*r
                r[:]=si*l+co*r
                l[:]=new_l
            else:
                e=complex(math.cos(a*.5),math.sin(a*.5))
                l*=e.conjugate()
                r*=e
    return states
