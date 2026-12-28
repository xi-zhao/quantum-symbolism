"""Supplemental three-gate candidates with far-frame phase control, using even frames only."""
import sys
from scipy.optimize import minimize
import numpy as np
from paths import MODELS,save_json
from symmetric import pairs
from video_fit import decode,score_model
from sweep_video import evaluate
import movie,wire


def fit(even):
    rng=np.random.default_rng(1975)
    x,y=pairs(even,0,18,24000,rng)
    x[:,:18000]=y[:18000]
    u,v=pairs(even,18,24,80000,rng)
    u[:,:60000]=v[:60000]
    trials=[]
    for axis in ('yzy','yxy','yzx'):
        for i in (18,19):
            spec=(axis,[9,i,0])
            for start in ([1.3,-.15,1.3,.55,.65,-.15],[-2.6,-.5,4.1,3.,.79,-2.8],
                          [4.1,-.5,-2.6,-2.8,.79,3.]):
                q=np.array(start)
                for n in [2000,24000]:
                    idx=rng.choice(len(y),n,replace=False)
                    pred=score_model(spec,x[:,idx])
                    truth=y[idx]
                    def loss(t):
                        r=truth-pred(t)
                        return r@r
                    q=minimize(loss,q,method='Nelder-Mead',options={'adaptive':True,
                               'maxiter':450 if n==2000 else 120}).x
                g=decode(*spec,q)
                trials.append((float(np.mean((wire.predict(g,u)-v)**2)),g))
    best=min(trials,key=lambda t:t[0])[1]
    save_json('boundary_validation',[t[0] for t in trials])
    np.save(MODELS/'phasevideo3.npy',best)
    evaluate({'phasevideo3':best},'boundary')


if __name__=='__main__':
    fit(np.load(sys.argv[1]) if len(sys.argv)>1 else movie.frames(0))
