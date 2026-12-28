"""Evaluate supplemental interpolation families on all 5,308,416 held-out values."""
import numpy as np
from paths import MODELS, RESULTS, record, save_json
import movie, wire


def evaluate(candidates,group):
    even = movie.frames(0)
    truth = movie.frames(1)
    i,j,c = np.indices((144,256,3)).reshape(3,-1)
    losses = {name:[] for name in candidates}
    for t in range(48):
        x = movie.rows(even,t*2+1,i,j,c,1)
        for name,g in candidates.items():
            y = wire.predict(g,x)
            losses[name].append(np.mean((y-truth[t].ravel())**2))
    rows=[]
    for name,g in candidates.items():
        psnr=float(-10*np.log10(np.mean(losses[name])))
        row=dict(name=name,total=len(g)*144*256*3,max_gates=len(g),psnr=psnr,
                 passed=psnr>=record('movie')['circuit'])
        rows.append(row)
        print(row,flush=True)
    save_json(group,rows)
    np.savez_compressed(RESULTS/f'{group}.npz',**losses)


if __name__=='__main__':
    gs={p.stem:np.load(p) for p in sorted(MODELS.glob('sym*.npy'))}
    assert len(gs)==6
    evaluate(gs,'symmetric')
