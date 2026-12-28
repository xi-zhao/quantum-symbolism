"""Small interpolation wires. Optimize exclusively on the 48 available even frames."""
import sys
import numpy as np
from paths import MODELS, Path, save_json
import movie, wire


def design():
    # Axis choices and temporal offsets. Nearest pair 0,9. Outer pair 18,19.
    return {
        1: [('y',[0])],
        2: [('yy',[0,9]),('yx',[0,9])],
        3: [('yxy',[0,9,0]),('yzy',[0,9,9]),('yxx',[0,9,0]),('yxy',[0,0,9]),
            ('yyx',[0,9,0]),('yyy',[0,9,18])],
        4: [('yxxy',[0,0,9,9]),('yyxx',[0,9,0,9]),('yzyx',[0,9,9,0]),
            ('yxyx',[0,9,0,9]),('yyyy',[0,9,18,19])],
        5: [('yyzyy',[0,9,-1,0,9]),('yyxyy',[0,9,0,18,19]),('yzyxy',[0,9,18,19,0])],
        6: [('yyxxyy',[0,9,0,9,18,19]),('yxxyyy',[0,0,9,9,18,19])],
        7: [('yyzyyyy',[0,9,-1,0,9,18,19]),('yyyzyyy',[0,9,18,-1,0,9,19])],
        8: [('yyyyzyyy',[0,9,18,19,0,0,9,0])],
    }


def decode(axes,taps,params):
    # One slope per input gate. All consecutive equal axes share one bias.
    bias = params[len(taps):].tolist()
    rows = []
    for i,(a,j) in enumerate(zip(axes,taps)):
        b = bias.pop(0) if not i or a!=axes[i-1] else 0.
        rows.append(['xyz'.index(a),max(0,j),params[i] if j>=0 else 0.,b])
    return np.array(rows)


def score_model(spec,x):
    # Same Bloch rotations as wire.predict, merging runs only for simulation.
    # A gate address of -1 means a constant rotation.
    axes,taps = spec
    segments=[]
    for j,a in enumerate(axes):
        if not j or a!=axes[j-1]:
            segments.append((('xyz'.index(a)+1)%3,('xyz'.index(a)+2)%3,[]))
        if taps[j]>=0:
            segments[-1][2].append((j,x[taps[j]]))
    def predict(p):
        v = [0.,0.,1.]
        for k,(i,j,terms) in enumerate(segments):
            angle = p[len(taps)+k]
            for idx,z in terms:
                angle = angle+p[idx]*z
            c,s = np.cos(angle),np.sin(angle)
            v[i],v[j] = c*v[i]-s*v[j],s*v[i]+c*v[j]
        return .5-.5*v[2]
    return predict


def examples(even,rng,n,start,stop):
    t = 4*rng.integers(start,stop,n)+2
    i,j,c = rng.integers([144,256,3],size=(n,3)).T
    x = movie.rows(even,t,i,j,c,2)
    y = even[t//2,i,j,c]
    # A mixture of stationary frames and stride-two interpolation proxies
    # for the smaller displacement at test stride. Never load odd frames.
    x[:,:3*n//4] = y[None,:3*n//4]
    return x,y


def train(even):
    from scipy.optimize import minimize
    rng=np.random.default_rng(9306)
    x,y = examples(even,rng,1300,0,18)
    val,target = examples(even,rng,90000,18,24)
    history=[]
    for depth,specs in design().items():
        pool=[]
        for spec in specs:
            axes,taps = spec
            pred = score_model(spec,x)
            def objective(params):
                r = pred(params)-y
                return r@r
            for repeat in range(3):
                count = depth + 1 + sum(a!=b for a,b in zip(axes,axes[1:]))
                p = rng.normal(0.,[.12,.75,1.65][repeat],size=count)
                p[depth] += .37
                for j,tap in enumerate(taps):
                    if tap in (0,9):
                        p[j] += 1.22/taps.count(tap)
                    elif tap>=0:
                        p[j] -= .12
                fit = minimize(objective,p,method='Nelder-Mead',
                               options={'adaptive':True,'maxiter':950,'fatol':1.e-10})
                g = decode(*spec,fit.x)
                v = wire.predict(g,val)
                np.testing.assert_allclose(wire.predict(g,x),pred(fit.x),atol=1e-12,rtol=0)
                pool.append((float(np.mean((v-target)**2)),g))
        mse,best = min(pool,key=lambda z:z[0])
        history.append([depth,mse])
        np.save(MODELS/f'movie{depth}.npy',best)
        print(depth,mse,flush=True)
    save_json('video_validation',history)


if __name__=='__main__':
    even = np.load(sys.argv[1]) if len(sys.argv)>1 else movie.frames(0)
    train(even)
