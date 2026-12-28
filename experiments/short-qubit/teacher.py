"""Optional soft labels on the training pool, from the old gradient-free circuit only."""
import sys
import numpy as np
from compress import load,phases,PairSearch,pairs
def teach(data,model,out):
    x=load(data)['x_train'][:54000].reshape(-1,784)
    with np.load(model) as f:
        w=f['weights']
        assert np.array_equal(pairs(),f['pixels']) and np.array_equal(f['axes'],np.arange(2808)%2)
    engine=PairSearch()
    ids=np.tile(np.arange(2808,dtype='i'),(10,1))
    z=np.concatenate([engine.full(phases(x[i:i+3000],pairs()),w,ids)[:,2] for i in range(0,54000,3000)],axis=1)
    np.save(out,z)
if __name__=='__main__':teach(*sys.argv[1:])
