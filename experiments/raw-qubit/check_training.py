"""Independent checks of vectorized forward and gradient kernels on train data."""
import numpy as np
import sys
from train import Sim,load,layout
from edge import Phase,pairs
from circuit import read,exact_batch
def test(path,x):
    m=read(path)
    e=m['opts']
    if e.get('pairs'):
        np.testing.assert_array_equal(m['pix'],pairs(e['pairs']))
        sim=Phase('edge.so',m['pix'],e['scale'],e['dual'])
    else:
        pix,ax=layout(e['passes'],e['order'])
        np.testing.assert_array_equal(m['pix'],pix)
        np.testing.assert_array_equal(m['axis'],ax)
        sim=Sim('spin.so',pix,ax)
    rng=np.random.default_rng(557)
    state,vjp=sim.call(np.ascontiguousarray(x.T,dtype='f')/255,m['w'].astype('f'))
    target=rng.normal(size=state.shape)
    grad=vjp(target)
    p,err=exact_batch(m,x)
    diff=np.max(abs(state-(1-2*p.T)))
    assert diff<3e-4
    v=rng.normal(size=grad.shape);v/=np.sqrt(v.shape[1])
    h=1.e-5
    f=lambda s:((1-2*exact_batch(dict(m,w=m['w']+s*v),x)[0].T)*target).sum()
    numeric=(f(h)-f(-h))/(2*h)
    deriv=np.sum(grad*v)
    rel=abs(deriv-numeric)/max(1.,abs(numeric))
    print(path,'state discrepancy',diff,'directional derivative',numeric,'adjoint',deriv,'relative error',rel,flush=True)
    assert rel<.001
if __name__=='__main__':
    x=load(sys.argv[1])['x_train'][:21].reshape(-1,784)
    for path in sys.argv[2:]:test(path,x)
