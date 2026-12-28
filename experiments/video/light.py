"""Original loop of orbiting filaments. Fit sparse 3D Fourier quantum field on even frames."""
import numpy as np,subprocess as sp,json
from pathlib import Path
h,w,n=144,256,96
def source(t):
    from scipy.ndimage import gaussian_filter
    # Project a bundle of luminous 3D torus knots. This function is for supervision only.
    v=np.arange(2400)/2400*2*np.pi
    A=np.zeros((h,w,3),float);a=2*np.pi*t/n
    for i in range(27):
        p=i*2*np.pi/27
        b=3*v+1.7*np.sin(a)+.43*np.cos(p+a)
        radius=1+.38*np.cos(b)+.035*np.cos(p)
        x=radius*np.cos(2*v);y=radius*np.sin(2*v);z=.46*np.sin(b)+.105*np.sin(p+a)
        u=.52*np.sin(a);x,y=x*np.cos(u)+y*np.sin(u),-x*np.sin(u)+y*np.cos(u)
        u=.48+.22*np.cos(a)
        y,z=y*np.sin(u)+z*np.cos(u),-y*np.cos(u)+z*np.sin(u)
        u=.1+.19*np.cos(a)
        x,y=x*np.cos(u)-y*np.sin(u),x*np.sin(u)+y*np.cos(u)
        f=67/(1-.1*z)
        col=.5+.5*np.cos(2*v+1.1*np.cos(a)+p*.08)
        rgb=np.c_[.08+.97*col**2,.14+.65*(1-col)**2+.28*col**6,1.-.84*col**5]
        gain=(.4+.6*(z+1.6)/3.2)*(1+3*(.5+.5*np.cos(5*v+p-.6*np.cos(a)-2*a))**12)
        px=f*x+w/2;py=f*y+h/2
        for j in [0,1]:
            for k in [0,1]:
                ix=px.astype(int)+j;iy=py.astype(int)+k
                weights=(1-abs(ix-px))*(1-abs(iy-py))*gain
                np.add.at(A,(iy.clip(0,h-1),ix.clip(0,w-1)),rgb*weights[:,None])
    B=.096*gaussian_filter(A,(.86,.86,0))+.05*gaussian_filter(A,(3,3,0))+.043*gaussian_filter(A,(9,9,0))
    return 1-np.exp(-B-np.array([.018,.026,.082]))
def fit(train,k):
    from scipy import fft
    # Keep one copy per conjugate pair. Skip unidentifiable temporal Nyquist.
    spec=fft.fftn(train,axes=(0,1,2),norm='forward')
    f=np.array(np.meshgrid(*[fft.fftfreq(d,1/d) for d in train.shape[:-1]],indexing='ij'),int)
    t,y,x=f;unique=((t>0)|((t==0)&((y>0)|((y==0)&(x>=0)))))&(abs(y)<h//2)&(abs(x)<w//2)
    omega=f[:,unique].T;S=spec[unique]
    strength=np.sum(abs(S)**2,axis=1);idx=np.argpartition(strength,-k)[-k:]
    S=S[idx];om=omega[idx]
    S=S*np.where((om==0).all(1),1,2)[:,None]
    return om,np.abs(S),np.angle(S)
def predict(om,mass,phase):
    from scipy import fft
    # Efficient summation of commuting phase terms on the full pixel lattice.
    z=np.zeros((n,h,w,3),np.complex128)
    z[tuple(om.T)]=mass*np.exp(1j*phase)
    return fft.ifftn(z,axes=(0,1,2),norm='forward').real
def statevector(pts,om,mass,phase):
    # Per channel: prepare sqrt(normalised spectrum) on 14 or 16 address qubits.
    # Four multiplexed Ry: one bias and three coordinate rotations on one readout.
    scale=mass.sum(0)
    root=np.sqrt(mass/scale);values=[]
    for point in pts:
        v0=root.copy();v1=np.zeros_like(root)
        for angle in [phase]+[2*np.pi*om[:,j,None]*point[j]/size for j,size in enumerate([n,h,w])]:
            c,s=np.cos(angle*.5),np.sin(angle*.5)
            v0,v1=v0*c-v1*s,v1*c+v0*s
        assert np.max(abs((v0*v0+v1*v1).sum(0)-1))<1e-10
        values.append(((v0*v0-v1*v1).sum(0))*scale)
    return np.array(values)
def export(name,F):
    P=sp.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}','-r','24','-i','-','-vf','scale=1024:576:flags=lanczos','-pix_fmt','yuv420p','-c:v','libx264','-threads','2','-crf','14','-movflags','+faststart',name],stdin=sp.PIPE)
    P.stdin.write(np.uint8(255*np.clip(F,0,1)+.5).tobytes());P.stdin.close();assert P.wait()==0
if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bits', type=int, choices=(14, 16), default=16)
    parser.add_argument('--render', action='store_true', help='write a preview and a 4-second movie')
    args = parser.parse_args()
    suffix = '14' if args.bits == 14 else ''
    train=np.array([source(i) for i in range(0,n,2)])
    om,mass,phase=fit(train,2**args.bits)
    np.savez_compressed(f'loop{suffix}_parameters.npz',omega=om.astype('i1'),weight=mass,phase=phase)
    pred=predict(om,mass,phase)
    rng=np.random.default_rng(30);pts=rng.integers([0,0,0],[n,h,w],(128,3));pts[:,0]|=1
    sv=statevector(pts,om,mass,phase);error=np.max(np.abs(sv-pred[tuple(pts.T)]))
    test=np.array([source(i) for i in range(1,n,2)])
    def psnr(v):return float(-10*np.log10(np.mean((np.clip(v,0,1)-test)**2)))
    stats={'holdout_db':psnr(pred[1::2]),'repeat_db':psnr(train),'interp_db':psnr(.5*(train+np.roll(train,-1,axis=0))),'err':float(error),'scales':mass.sum(0).tolist()}
    print(stats);Path(f'video{suffix}_eval.json').write_text(json.dumps(stats,indent=1))
    if args.render:
        from PIL import Image
        export(f'orbit{suffix}.mp4',pred)
        Image.fromarray(np.uint8(255*np.clip(np.vstack([pred[1],pred[23],pred[71]]),0,1))).save(f'orbit{suffix}.png')
