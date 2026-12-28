"""Compare predictions on identical rows. Previous models are frozen outputs only."""
import numpy as np
from pathlib import Path
from math import comb

folder=Path(__file__).resolve().parent/'results'
old=np.load(folder/'previous.npz')
y=old['y']
hit={name:old[name]==y for name in ['e4','e4a','net0','net1']}
for name in ['bin','binaug','grid','gridaug']:
    r=np.load(folder/(name+'_scores.npz'))
    assert np.array_equal(y,r['y'])
    hit[name]=r['pred']==y
print('model ref model_correct ref_correct model_only ref_only delta_pp McNemar_exact_p')
for left,right in [('bin','e4'),('bin','net0'),('binaug','e4a'),('binaug','net1'),
                   ('grid','e4'),('grid','net0'),('gridaug','e4a'),('gridaug','net1'),
                   ('binaug','bin'),('gridaug','grid')]:
    a,b=hit[left],hit[right]
    n,m=int((a&~b).sum()),int((b&~a).sum())
    p=min(1,2*sum(comb(n+m,i) for i in range(min(n,m)+1))/(2**(n+m)))
    print(left,right,a.sum(),b.sum(),n,m,(n-m)/100,format(p,'.5g'))
