"""Final tied-response family: move the outer tap to the phase gate."""
import sys
import numpy as np
from scipy.optimize import minimize
from paths import MODELS, save_json
from sweep_video import evaluate
from symmetric import pairs
from video_fit import score_model, decode
import wire, movie


def train(even):
    rng=np.random.default_rng(22142)
    x,y=pairs(even,0,18,32000,rng)
    u,v=pairs(even,18,24,120000,rng)
    x[:,:24000]=y[:24000]
    u[:,:90000]=v[:90000]
    base=np.load(MODELS/'offset5.npy')
    trials={}
    for d in (4,5):
        models=[]
        for z in (19,18):
            for flip in (False,True):
                b=base.copy()
                if flip:
                    b[[0,1,3,4]]=b[[3,4,0,1]]
                for keep in (0,1):
                    if d==4:
                        spec=('yzyy',[9,z,0,9])
                        slope=[b[1,2]+b[0,2],b[2,2],b[3,2],b[4,2]]
                    else:
                        spec=('yzzyy',[9,z,37-z,0,9])
                        slope=[b[1,2]+b[0,2],b[2,2]/2,b[2,2]/2,b[3,2],b[4,2]]
                    q=np.r_[slope,b[[0,2,3],3]]
                    if keep:
                        q[1]*=2
                    for n in [5100,32000]:
                        idx=rng.choice(len(y),n,replace=False)
                        predictor=score_model(spec,x[:,idx])
                        target=y[idx]
                        def loss(p):
                            e=predictor(p)-target
                            return e@e
                        q=minimize(loss,q,method='Nelder-Mead',
                                   options={'maxiter':500 if n==5100 else 220,'adaptive':True}).x
                    g=decode(*spec,q)
                    models.append((float(np.mean((wire.predict(g,u)-v)**2)),g))
        trials[d]=[v[0] for v in models]
        s,best=min(models,key=lambda m:m[0])
        print('valid',d,s,flush=True)
        np.save(MODELS/f'phasevideo{d}.npy',best)
    save_json('sideband_validation',trials)


if __name__=='__main__':
    train(np.load(sys.argv[1]) if len(sys.argv)>1 else movie.frames(0))
    evaluate({f'phasevideo{d}':np.load(MODELS/f'phasevideo{d}.npy') for d in (4,5)},'sideband')
