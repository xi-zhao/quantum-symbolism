"""Replay previously frozen bit flips on the complete test split.
No replay result is used by the training program.
"""
import json,sys
from pathlib import Path
import numpy as np
from verify import HERE,dataset,binary_weights
from train import features

def replay():
    trace=json.loads((HERE/'trace.json').read_text())
    w=np.fromiter((int(b)-.5 for b in trace['initial_signs']),dtype=float).reshape(20,102)
    assert len(trace['accepted_flip_indices'])==1639
    return w,trace['accepted_flip_indices']

def curve(x,y):
    w,events=replay()
    x=x/np.linalg.norm(x,axis=1,keepdims=True)
    a=w@x.T
    z=np.cos(a)
    count=[int(((z[:10]*z[10:]).argmin(0)==y).sum())]
    for index in events:
        k,j=divmod(index,102)
        w[k,j]*=-1
        a[k]+=2*w[k,j]*x[:,j]
        z[k]=np.cos(a[k])
        count.append(int(((z[:10]*z[10:]).argmin(0)==y).sum()))
    assert np.array_equal(w.reshape(2,10,102),binary_weights())
    assert count[-1]==9653
    return count

if __name__=='__main__':
    d=dataset(sys.argv[1] if len(sys.argv)>1 else None)
    x=d['x_test']
    F=np.concatenate([features(x[i:i+200]) for i in range(0,len(x),200)])
    score=curve(F,d['y_test'])
    print('initial',score[0],'final',score[-1],'steps',len(score)-1)
    if len(sys.argv)>2:
        Path(sys.argv[2]).write_text(json.dumps(score))
