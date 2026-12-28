"""Encode the 28,080 signs as printable ASCII inside a NumPy-only classifier."""
from pathlib import Path
import sys
here=Path(__file__).resolve().parent

def pack(raw):
    assert len(raw)==3510
    chars=bytes(b for b in range(33,127) if b not in (39,92))
    n=int.from_bytes(raw,'big')
    code=bytearray()
    while n:
        n,r=divmod(n,len(chars))
        code.append(chars[r])
    return ("""from numpy import *
n=k=0
for b in b'%s':n=n*92+b-33-(b>39)-(b>92)
w=unpackbits(frombuffer(n.to_bytes(3510),uint8),bitorder='little').reshape(10,-1)
t=float(float32(.009))/2
c=cos(t)
a=exp(1j*array(X).reshape(-1,784).T/255)
u,v=1,0
d=arange(784).reshape(28,28)
A,B=d[:-2],d[2:]
for l,r in [(d[:,:-2],d[:,2:]),(A,B),(A[:,:-2],B[:,2:]),(A[:,2:],B[:,:-2])]:
 for i,j in zip(l.flat,r.flat):
  x,y=a[i],a[j]
  if k%%2:x,y=y,x
  h=1j**(3-k%%2)*(2.*w[:,k,None]-1)*sin(t)
  u,v=u*x*y.conj(),v*x.conj()*y
  u,v=c*u+h*v,c*v-h.conj()*u
  u,v=u*y*x.conj(),v*y.conj()*x
  u,v=c*u-h*v,c*v+h.conj()*u
  k+=1
p=abs(v).argmax(0).squeeze()
""" % code[::-1].decode('ascii')).encode('ascii')
if __name__=='__main__':
    name=sys.argv[1] if len(sys.argv)>1 else 'bin'
    payload=pack((here/'models'/(name+'.bin')).read_bytes())
    assert all(c==10 or 32<=c<127 for c in payload)
    print(name,len(payload),'bytes')
    assert name in ('bin','binaug')
    (here/('mnist_1q.py' if name=='bin' else 'mnist_1q_aug.py')).write_bytes(payload)
