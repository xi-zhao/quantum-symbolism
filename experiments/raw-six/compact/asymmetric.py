"""Check if one farther tap or phase modulation can replace two far taps."""
import sys
import numpy as np
from paths import MODELS, save_json
import wire, movie
from symmetric import pairs
from video_fit import score_model,decode
from sweep_video import evaluate


def train(even):
    from scipy.optimize import minimize
    rng = np.random.default_rng(32819)
    x,y = pairs(even,0,18,25000,rng)
    u,v = pairs(even,18,24,80000,rng)
    # Same 3:1 stationary / moving objective as in the symmetric family.
    x[:,:18750] = y[:18750]
    u[:,:60000] = v[:60000]
    valid={}
    for d in (5,6):
        trials=[]
        for side in (0,9,18,19):
            for reverse in (False,True):
                init = np.load(MODELS/'sym5_static.npy').copy()
                if reverse:
                    init[[0,1,3,4]]=init[[3,4,0,1]]
                taps = [0,9,side,0,9]
                if d==6:
                    taps.append(18)
                spec = ('yyzyy'+'y'*(d-5),taps)
                q = np.r_[init[:,2],[-.10]*(d-5),init[[0,2,3],3]]
                q[2] = -.05
                for n in (3800,len(y)):
                    sub = np.arange(n)*7%len(y) if n<len(y) else np.arange(n)
                    pred = score_model(spec,x[:,sub])
                    t=y[sub]
                    def loss(p):
                        e=pred(p)-t
                        return e@e
                    q = minimize(loss,q,method='Nelder-Mead',options={
                        'maxiter':360 if n<len(y) else 175,'adaptive':True}).x
                g=decode(*spec,q)
                trials.append((float(np.mean((wire.predict(g,u)-v)**2)),g))
        err,g=min(trials,key=lambda z:z[0])
        valid[d]=[t[0] for t in trials]
        np.save(MODELS/f'offset{d}.npy',g)
        print(d,err,flush=True)
    save_json('offset_validation',valid)


if __name__=='__main__':
    train(np.load(sys.argv[1]) if len(sys.argv)>1 else movie.frames(0))
    evaluate({f'offset{d}':np.load(MODELS/f'offset{d}.npy') for d in (5,6)},'offset')
