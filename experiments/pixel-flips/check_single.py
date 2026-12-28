"""Run the printable NumPy file itself on all examples and compare probabilities."""
from pathlib import Path
import sys
import numpy as np
from verify import test_set
from data import load
from pack import pack
here=Path(__file__).resolve().parent
if len(sys.argv)>1:
    d=load(sys.argv[1]);x,y=d['x_test'],d['y_test']
else:
    x,y=test_set()
for name,file in [('bin','mnist_1q.py'),('binaug','mnist_1q_aug.py')]:
    buf=(here/file).read_bytes()
    assert pack((here/'models'/(name+'.bin')).read_bytes())==buf
    assert all(i==10 or 32<=i<=126 for i in buf)
    code=compile(buf,file,'exec')
    scores=np.load(here/'results'/(name+'_scores.npz'))
    def run(image):
        g=dict(X=image)
        exec(code,g)
        return g['p'],abs(g['v'].T)**2
    assert int(run(x[0])[0])==scores['pred'][0]
    pred,P=zip(*(run(x[j:j+1000]) for j in range(0,len(x),1000)))
    pred=np.concatenate(pred);P=np.vstack(P)
    np.testing.assert_array_equal(pred,scores['pred'])
    np.testing.assert_allclose(P,scores['P'],rtol=0,atol=1e-10)
    assert np.array_equal(y,scores['y'])
    print(name,len(buf),'bytes; correct',int((pred==y).sum()),'of',len(x),'max |delta P|',np.max(abs(P-scores['P'])))
