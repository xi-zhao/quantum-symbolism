"""Serialize two banks of binary angle weights to NumPy source."""
import numpy as np

def pack(weights):
    assert weights.shape == (102,20) and np.all(np.abs(weights)==.5)
    bits=(weights.T.reshape(6,340)>0).astype(np.uint8)
    letters=((1<<np.arange(6))@bits-48)%64+48
    # An odd terminal backslash in a raw string can be avoided by
    # inverting the signs of a whole row (the cosines are even).
    if letters[-1]==92:
        weights=weights.copy()
        weights[:,-1]*=-1
        return pack(weights)
    key=bytes(letters.astype(np.uint8)).decode("ascii")
    src=f'''from numpy import*
d=gradient
x=fft.irfftn(X*d(d(X))).T[:,:3].flat[:102]
w=([*rb"{key}"]>>c_[:6]&1).reshape(2,10,102)-0.5
p=cos(w@x/linalg.norm(x)).prod(0).argmin()
'''
    return src.encode('ascii')
