"""Shared input rules from the raw-qubit experiment. No feature extractor."""
import hashlib,io
from pathlib import Path
import numpy as np
SHA='731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1'
def load(path):
    raw=Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=SHA:raise ValueError('MNIST checksum mismatch')
    return np.load(io.BytesIO(raw),allow_pickle=False)
def pairs(config='HVDR'):
    ids=np.arange(784).reshape(28,28)
    res=[]
    for coord in config:
        a,b={'H':(0,2),'V':(2,0),'D':(2,2),'R':(2,-2)}[coord]
        left=ids[:28-a,max(-b,0):28-max(b,0)]
        right=ids[a:,max(0,b):28-max(-b,0)]
        res.append(np.stack([left.ravel(),right.ravel()]))
    return np.ascontiguousarray(np.column_stack(res),dtype='i')
def shift(x,rng,rate=.45):
    n=len(x)
    k=rng.integers(-1,2,size=(n,2))*(rng.random((n,1))<rate)
    a=np.pad(x.reshape(-1,28,28),((0,0),(1,1),(1,1)))
    ids=np.arange(1,29)
    return a[np.arange(n)[:,None,None],ids[None,:,None]+k[:,0,None,None],ids[None,None,:]+k[:,1,None,None]].reshape(-1,784)

