"""Apply the frozen short gate tables to the original test layouts and odd frames."""
import sys
import numpy as np
from paths import record, MODELS, RESULTS, save_json
import wire, reach, movie
from report import shots


def vla():
    rgb,target=reach.test_data()
    x=reach.raw(rgb)
    y=target.ravel()
    saved={}
    rows=[]
    for d in (4,5,6):
        g=np.load(MODELS/f'reach{d}.npy')
        assert set(g[:,1])=={0,1,2,3}
        p=wire.predict(g,x).reshape(-1,64)
        saved[str(d)]=p.argmax(1)
        wins=int((p.argmax(1)==y).sum())
        fixed=int((np.repeat(p[::3].argmax(1),3)==y).sum())
        rows.append(dict(total=64*d,max_gates=d,correct=wins,passed=wins>=record('reach')['correct'],
                         fixed=fixed,shots=shots(p,y,256)))
        print(rows[-1],flush=True)
    save_json('reach',rows)
    np.savez_compressed(RESULTS/'reach.npz',**saved)


def video():
    even=movie.frames(0)
    test=movie.frames(1)
    target=record('movie')['circuit']
    rows=[]
    mse={}
    for d in range(1,9):
        g=np.load(MODELS/f'movie{d}.npy')
        e=np.array([np.mean((a-b)**2) for a,b in zip(movie.odd_frames(even,g),test)])
        psnr=float(-10*np.log10(e.mean()))
        mse[str(d)]=e
        rows.append(dict(total=144*256*3*d,max_gates=d,psnr=psnr,passed=bool(psnr>=target)))
        print(rows[-1],flush=True)
    save_json('movie',rows)
    np.savez_compressed(RESULTS/'movie.npz',**mse)


if __name__=='__main__':
    vla()
    video()
