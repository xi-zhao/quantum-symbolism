"""Compile the learned periodic modes into sparse, low-bit-first phase readouts."""
import numpy as np
from paths import archive, MODELS, save_json
import world
import wire

STEP = np.pi/8


def stripe(bit, tolerance):
    """Search the entire 16-level cyclic stripe family with at least one blank stripe.

    Fix stripe 0 at zero. Any shorter-than-dense solution has an empty stripe
    and can be cyclically shifted here, absorbing the shift in the readout bias.
    The DP keeps (last stripe, previous stripe, current stripe) to close the ring.
    """
    r = np.arange(16)
    a,b,c = np.indices((16,16,16))
    stencil = a+12*b+c
    goal = r*(8>>bit)
    # Cost counts nonzeros first. Sum of squared residuals breaks ties.
    active = 4096*(r!=0)
    inf = 10**7
    best = inf
    solution = None
    for shift in range(16):
        cost = np.full((16,16,16),inf)
        cost[r,r,0] = 0
        trace = []
        for j in range(16):
            err = (stencil-goal[j]-shift+8)%16-8
            term = np.where(abs(err)<=tolerance,err*err,inf)
            # result axes: (last, current, next)
            v = cost[:,:,:,None]+term[None]+active[None,None,:,None]
            trace.append(v.argmin(1))
            cost = np.minimum(v.min(1),inf)
        key = cost[r,r,0]
        if key.min()>=best:
            continue
        best = key.min()
        last = int(key.argmin())
        line = [last,0]
        for parents in trace[:0:-1]:
            line.insert(0,int(parents[last,line[0],line[1]]))
        line = np.array(line[:-1])
        err = (np.roll(line,1)+12*line+np.roll(line,-1)-goal-shift+8)%16-8
        assert line[0]==0 and abs(err).max()<=tolerance
        assert best==4096*np.count_nonzero(line)+err@err
        solution = (line,shift,err)
    return solution


def fit():
    history = {}
    for tol in (1,2,3):
        cases = [stripe(bit,tol) for bit in range(4)]
        if any(c is None for c in cases):
            continue
        m,b,err = map(np.asarray,zip(*cases))
        history[tol] = dict(stripes=np.count_nonzero(m,axis=1).tolist(),
                            residual=err.tolist(),shift=b.tolist())
        np.savez(MODELS/f'phase{tol}.npz',m=m,b=b)
        print(tol,history[tol]['stripes'],flush=True)
    save_json('phase_search',history)


def settings(tol):
    old = archive('world')
    with np.load(MODELS/f'phase{tol}.npz') as data:
        m,b = data['m'],data['b']
    grid = np.indices((16,16)).reshape(2,-1)
    # Use the archived two spatial modes and only their learned action angles.
    for mode,turns in zip(old['modes'],old['turns']):
        axis = int(np.argmax(abs(mode[:2])))
        assert np.array_equal(mode[:2],np.eye(2)[axis])
        for bit in range(4):
            stripe_id = grid[axis]
            weights = (m[bit,stripe_id]+8)%16-8
            idx = np.flatnonzero(weights)
            yield axis,bit,idx,14*STEP*weights[idx],-STEP*b[bit],(8>>bit)*turns


def schedule(setting,frame,actions,prefix):
    _,bit,indices,w,b,turn = setting
    angles = frame.ravel()[indices]*w
    angles[0] += b-np.pi*prefix/(1<<bit)
    return [('y',v) for v in angles]+[('y',turn[a]) for a in actions if turn[a]]


def infer(raw,actions,tol,shots=None,seed=0):
    """Eight sequential settings, no centroid calculation or position in the input."""
    n = len(actions)
    rng = np.random.default_rng(seed)
    digits = np.zeros((2,n),dtype=int)
    probs = []
    counts = []
    x = raw.reshape(n,256)
    for axis,bit,idx,w,b,turn in settings(tol):
        v = wire.initial(n)
        for i,(col,coef) in enumerate(zip(idx,w)):
            angle = coef*x[:,col]
            if i==0:
                angle = angle+b-np.pi*digits[axis]/(1<<bit)
            v = wire.step(v,1,angle)
        for move in actions.T:
            v = wire.step(v,1,turn[move])
        p = ((1-v[2])*.5).clip(0,1)
        probs.append(p)
        counts.append(len(idx)+np.count_nonzero(turn[actions],axis=1))
        one = p>.5 if not shots else rng.binomial(shots,p)+rng.random(n)>shots/2+.5
        digits[axis] += one.astype(int)<<bit
    return 16*digits[0]+digits[1],np.array(probs),np.array(counts)


def assess():
    start,act,target=world.episodes()
    images=world.frames()
    rows=[]
    for tol in (1,2,3):
        if not (MODELS/f'phase{tol}.npz').exists():
            continue
        pred,p,cost = infer(images[start],act,tol)
        trial = [int((infer(images[start],act,tol,256,k)[0]==target).sum()) for k in range(10)]
        # All starts and displacements, independent of the sampled sequences.
        u = np.arange(65536)
        col0,row0 = (u//256)%16,u//4096
        dr,dc = (u//16)%16,u%16
        # Analytical audit of the residual at every grid point after any translation.
        for axis,bit,idx,w,b,turn in settings(tol):
            v = images.reshape(256,-1)[:,idx]@w+b
            z = v[u//256]+turn[0]*dc+turn[1]*dr
            goal = ((row0+dr) if axis==0 else (col0+dc))%16
            z -= np.pi*(goal%(1<<bit))/(1<<bit)
            assert np.array_equal(np.cos(z)<0,((goal>>bit)&1).astype(bool))
        assert cost.sum(0).min()==cost.sum(0).max()
        row=dict(tol=tol,total=int(cost.sum(0)[0]),max_gates=int(cost.max()),
                 correct=int((pred==target).sum()),min_margin=float(abs(p-.5).min()),
                 sampled_correct=trial)
        rows.append(row)
        print(row,flush=True)
    save_json('world',rows)


if __name__=='__main__':
    fit()
    assess()
