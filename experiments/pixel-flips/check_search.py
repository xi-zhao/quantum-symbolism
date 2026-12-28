"""Compare the fast gate search with re-running each candidate from |0>."""
import sys
import numpy as np
from data import pairs
from train import Search,phases,objective
from circuit import exact_batch

engine=Search(sys.argv[1] if len(sys.argv)>1 else './search.so')
rng=np.random.default_rng(203)
x=rng.integers(0,256,size=(64,784),dtype=np.uint8)
y=rng.integers(0,10,len(x),dtype='i')
pix=pairs()[:,rng.choice(2808,20,replace=False)]
order=rng.permutation(10).astype('i')
for step in [0.,.015625]:
    base=rng.choice(np.array([-.0546875,.0546875],'f'),(10,len(pix[0])))
    T=phases(x,pix)
    w=base.copy()
    beta=7.
    cap=.0625
    before,after,events,gains=engine.cycle(T,y,w,order,beta,step,cap)
    def complete():
        p,_=exact_batch(dict(w=base.astype('d'),pix=pix,axis=np.arange(len(pix[0]))%2,
                             opts=dict(scale=2)),x)
        return 1-2*p.T
    z0=complete()
    np.testing.assert_allclose(z0,before,atol=1e-6)
    losses=[]
    for c in order:
        for j in range(len(pix[0])):
            a=base[c,j]
            cand=[a, -a] if step==0 else [a, min(cap,a+step),max(-cap,a-step)]
            vals=[]
            for b in cand:
                base[c,j]=b
                vals.append(objective(complete(),y,beta))
            k=int(np.argmin(vals))
            if vals[0]-vals[k]<=.0003:k=0
            base[c,j]=cand[k]
            losses.append(vals[0]-vals[k])
            assert events[c,j]==np.sign(cand[k]-a), (c,j,events[c,j],a,vals)
    assert np.array_equal(w,base)
    z1=complete()
    np.testing.assert_allclose(after,z1,atol=1e-5)
    np.testing.assert_allclose(gains[order].ravel(),losses,atol=1e-4)
    print('step',step,'coordinates',base.size,'all choices agree. max |delta Z|',
          abs(after-z1).max(),'nonzero changes',np.count_nonzero(events))
