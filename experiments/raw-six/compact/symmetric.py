"""Second family. Tie the forward/backward tap weights, keeping separate raw gates."""
import sys
from paths import Path, MODELS, save_json
import movie, wire
import numpy as np


def pairs(even,start,end,n,rng):
    t = 4*rng.integers(start,end,n)+2
    i,j,c=rng.integers([144,256,3],size=(n,3)).T
    return movie.rows(even,t,i,j,c,2), even[t//2,i,j,c]


def emit(params,n):
    a,b,c,d,e,h=params
    # P(1) is the complement of a weighted pair of cosines on the Bloch sphere.
    g = [[1,0,(a+c)/4,(b+d)/2],[1,9,(a+c)/4,0]]
    if n==9:
        g.extend([[1,18,h,0],[1,19,h,0]])
    g.extend([[2,0,0,e],[1,0,(a-c)/4,(b-d)/2],[1,9,(a-c)/4,0]])
    if n==7:
        g.extend([[1,18,h,0],[1,19,h,0]])
    if n==9:
        g[2][2],g[3][2]=h*(1+c/a)/2,h*(1+c/a)/2
        g.extend([[1,18,h*(1-c/a)/2,0],[1,19,h*(1-c/a)/2,0]])
    return np.array(g,dtype=float)


def train(even):
    from scipy.optimize import minimize
    rng = np.random.default_rng(1445)
    xx,yy=pairs(even,0,18,50000,rng)
    vx,vy=pairs(even,18,24,110000,rng)
    # Coupled samples from both zero displacement and stride two. Share
    # time reversal weights and fit the stationary response explicitly.
    def reduced(x,y):
        mean = .5*(x[0]+x[9])
        outer = .5*(x[18]+x[19])
        return np.r_[mean,y],np.r_[outer,y],np.r_[y,y]
    def objective(params,args,weight,depth):
        z,outer,target=args
        a,b,c,d,e,h=params
        if depth==5:
            h=0
        if depth==9:
            z=z+2*h/a*outer
            h=0
        p=(1+np.cos(e))/2
        prediction=.5-.5*(p*np.cos(z*a+b+2*h*outer)+(1-p)*np.cos(z*c+d-2*h*outer))
        r=prediction-target
        mid=len(target)//2
        return ((r[:mid]@r[:mid])+(r[mid:]@r[mid:])*weight)/(1+weight)/mid

    sub=reduced(xx[:,:3000],yy[:3000])
    full=reduced(xx,yy)
    valid=reduced(vx,vy)
    rows={}
    for depth in (5,7,9):
        for label,weight in [('mixed',3),('static',25)]:
            candidates = []
            for sign in (1,-1):
                for high in (7.,10.,14.):
                    init=np.array([2.95,.08,high*sign,(np.pi-high)*.5*sign,.67,
                                   0. if depth==5 else -.09])
                    r=minimize(objective,init,args=(sub,weight,depth),method='Nelder-Mead',
                               options={'maxiter':500,'adaptive':True})
                    candidates.append(r.x)
            p=min(candidates,key=lambda r:objective(r,full,weight,depth))
            p=minimize(objective,p,args=(full,weight,depth),method='Nelder-Mead',
                       options={'maxiter':180,'adaptive':True}).x
            g=emit(p,depth)
            err=objective(p,valid,weight,depth)
            # Explicit table must agree both on the moving and the stationary samples.
            z = wire.predict(g,vx)
            stationary = wire.predict(g,np.broadcast_to(vy,vx.shape))
            np.testing.assert_allclose((np.mean((z-vy)**2)+weight*np.mean((stationary-vy)**2))/
                                       (1+weight),err,atol=1e-11)
            tag=f'sym{depth}_{label}'
            np.save(MODELS/(tag+'.npy'),g)
            rows[tag]=[err,float(np.mean((z-vy)**2)),float(np.mean((stationary-vy)**2))]
            print(tag,rows[tag],p.round(3),flush=True)
    save_json('symmetric_validation',rows)


if __name__=='__main__':
    train(np.load(sys.argv[1]) if len(sys.argv)>1 else movie.frames(0))
