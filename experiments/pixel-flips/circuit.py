"""Exact complex statevector simulator and OpenQASM export.
Every input-dependent gate angle depends on a single uint8 pixel; no image
normalization, convolution, feature vector, intermediate readout or learned head.
"""
from pathlib import Path
import numpy as np
import json

def read(path):
    with np.load(path,allow_pickle=False) as d:
        return dict(w=d['weights'].astype(np.float64),pix=d['pixels'],axis=d['axes'],
                    opts=json.loads(str(d['settings'])),epoch=int(d['epoch']),val=int(d['val']))

def instructions(model,raw,c):
    """Gate stream in temporal order. Only input operations read img[i]."""
    img=np.asarray(raw).reshape(784)
    for k,axis in enumerate(model['axis']):
        w=model['w'][c,k]
        gate='xyz'[axis]
        if model['pix'].ndim==1:
            i=model['pix'][k]
            yield gate,w*(float(img[i])/255.)
        else:
            i,j=model['pix'][:,k]
            scale=model['opts']['scale']*(1 if axis==0 else -1)
            a=scale*float(img[i])/255.
            b=scale*float(img[j])/255.
            yield 'z',-a
            yield 'z', b
            yield gate, w
            yield 'z',-b
            yield 'z', a
            yield gate,-w

def export(model,raw,c,out):
    lines=['OPENQASM 2.0;','include "qelib1.inc";','qreg q[1];','creg m[1];']
    for g,a in instructions(model,raw,c):
        lines.append(f'r{g}({a:.17f}) q[0];')
    lines.append('measure q[0] -> m[0];')
    Path(out).write_text('\n'.join(lines)+'\n')

def xy(u,v,co,si,axis):
    if axis==0:
        s=-1j*si
        return co*u+s*v,co*v+s*u
    return co*u-si*v,co*v+si*u

def exact_batch(model,raw):
    """Float64 arithmetic. Run all ten settings independently, vectorized.
    No subtraction of the two pixels, no fusion of consecutive phase gates.
    """
    x=np.asarray(raw,dtype=np.float64).reshape(-1,784).T.copy()/255.
    w,pix,axis=model['w'],model['pix'],model['axis']
    u=np.ones((w.shape[0],x.shape[1]),dtype=np.complex128)
    v=np.zeros_like(u)
    if pix.ndim==1:
        for k,ax in enumerate(axis):
            a=.5*w[:,k,None]*x[pix[k]]
            if ax==2:
                phase=np.exp(1j*a)
                u*=phase.conj();v*=phase
            else:
                u,v=xy(u,v,np.cos(a),np.sin(a),ax)
    else:
        # Reuse e^(i*scale*pixel/2) for a given pixel. Each is a separate Rz.
        ph=np.exp(.5j*model['opts']['scale']*x)
        neg=ph.conj()
        for k,ax in enumerate(axis):
            i,j=pix[:,k]
            if ax==1:i,j=j,i
            co=np.cos(.5*w[:,k,None]);si=np.sin(.5*w[:,k,None])
            u*=ph[i];v*=neg[i]
            u*=neg[j];v*=ph[j]
            u,v=xy(u,v,co,si,ax)
            u*=ph[j];v*=neg[j]
            u*=neg[i];v*=ph[i]
            u,v=xy(u,v,co,-si,ax)
    p=np.abs(v)**2
    err=float(np.max(np.abs(np.abs(u)**2+p-1)))
    if err>1e-10:raise ArithmeticError(f'state norm error {err}')
    return p.T,err

def predict(model,raw,batch=1000):
    p,err=zip(*(exact_batch(model,raw[i:i+batch]) for i in range(0,len(raw),batch)))
    return np.vstack(p),max(err)

