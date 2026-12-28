"""Action-conditioned joint-embedding prediction on a 16x16 wrapped world.
No position targets in the fit. Learn a slow, whitened latent from image pairs,
then predict target-encoder outputs with action-dependent Ry rotations.
"""
import json,numpy as np
from pathlib import Path
D=16; directions=np.array([[0,1],[1,0],[0,-1],[-1,0]])
def image(p):
    a=np.zeros((D,D));a[tuple(p)]=1
    for d in directions:a[tuple((p+d)%D)]=.10
    return a/a.sum()
def encode(frame,angle):
    # amp[xy] = sqrt(I[xy]); append two ancillas and apply position-controlled Ry.
    # trace out xy. Return two pairs of <Z>,<X>.
    v=np.exp(1j*angle)
    return np.array([frame.sum(axis=1)@v[0],frame.sum(axis=0)@v[1]])
def encode_gate(frame,angles):
    a,b=[np.stack([np.cos(t/2),np.sin(t/2)],axis=1) for t in angles]
    psi=np.sqrt(frame)[:,:,None,None]*a[:,None,:,None]*b[None,:,None,:]
    def z(x):return np.sum(x[...,0]**2-x[...,1]**2)+2j*np.sum(x[...,0]*x[...,1])
    return np.array([z(psi.swapaxes(-1,-2)),z(psi)])
def fit():
    x=[];y=[];a=[]
    for i in range(D):
        for j in range(D):
            for action,d in enumerate(directions):
                p=np.array([i,j])
                x.append(image(p));y.append(image((p+d)%D));a.append(action)
    x,y,a=map(np.array,(x,y,a))
    angles=[]
    # Learn two nonconstant slow modes per axis by a whitened lag-covariance eigenproblem.
    for axis in [2,1]:
        u=x.sum(axis);v=y.sum(axis)
        u-=u.mean(0);v-=v.mean(0)
        eig,R=np.linalg.eigh(u.T@u)
        H=R[:,1:]/np.sqrt(eig[1:])
        C=H.T@(u.T@v+v.T@u)@H
        E=H@np.linalg.eigh(C)[1][:,-2:]
        angles.append(np.angle(E[:,0]+1j*E[:,1]))
    angles=np.array(angles)
    X=np.array([encode(z,angles) for z in x])
    Y=np.array([encode(z,angles) for z in y])
    # Orthogonal Procrustes on each Bloch circle, shared context/target encoder.
    phi=np.array([np.angle((Y[a==i]*X[a==i].conj()).sum(0)) for i in range(4)])
    return angles,phi
def advance(z,th):
    a,b=np.cos(th/2),np.sin(th/2)
    return (a+1j*b)**2*z
if __name__=='__main__':
    angle,phi=fit();candidates=np.array([encode_gate(image(np.array([i,j])),angle) for i in range(D) for j in range(D)])
    r=np.random.default_rng(481);scores=[];eps=[];traces=[]
    for i in range(1000):
        pos=r.integers(D,size=2);z=encode_gate(image(pos),angle);start=z.copy()
        act=r.integers(4,size=12)
        hist=[pos.tolist()]
        for k in act:
            z=advance(z,phi[k]);pos=(pos+directions[k])%D;hist.append(pos.tolist())
        target=encode_gate(image(pos),angle);eps.append(np.mean(abs(z-target)**2))
        nearest=lambda h:np.argmin(np.sum(abs(candidates-h)**2,axis=1))
        truth=pos@np.array([D,1])
        scores.append([nearest(z)==truth,nearest(start)==truth])
        if i<12:traces.append(dict(path=hist,actions=act.tolist(),prediction=int(nearest(z))))
    stats=dict(correct=int(np.sum(scores,axis=0)[0]),still=int(np.sum(scores,axis=0)[1]),episodes=1000,error=float(np.mean(eps)),action_angles=phi.tolist(),encoder_angles=angle.tolist(),examples=traces)
    print(stats['correct'],stats['still'],stats['error'])
    Path('future.json').write_text(json.dumps(stats))
