"""Compile the frozen, single-predecessor ablation to one Ry per branch."""
import numpy as np
from paths import MODELS, RESULTS, archive, record, save_json
import text


def compile_model():
    model=archive('text')
    compact={'vocab':model['vocab']}
    for depth in range(12):
        # The original Ry(b), Rz(phi), Ry(t) has z = cos(b) cos(t)
        # - sin(b) cos(phi) sin(t). Each t has just one raw token address.
        key=model[f'k{depth}_0']
        prefix=key//(text.N+1)
        base=model[f'b{depth}']
        t=model[f't{depth}_0']*text.UNIT
        b=base[prefix]
        z=np.cos(b)*np.cos(t)-np.sin(b)*np.cos(text.Z[0])*np.sin(t)
        compact[f'b{depth}']=base
        compact[f'k{depth}']=key
        compact[f'a{depth}']=np.arccos(z.clip(-1,1))
    np.savez_compressed(MODELS/'character.npz',**compact)


def load():
    with np.load(MODELS/'character.npz') as model:
        return dict(model)


def angles(m,last,prefix,d):
    keys=m[f'k{d}']
    query=prefix*(text.N+1)+last
    j=np.minimum(np.searchsorted(keys,query),len(keys)-1)
    return np.where(keys[j]==query,m[f'a{d}'][j],m[f'b{d}'][prefix])


def score(m,words,save=False):
    last,truth=words[:,:-1].ravel(),words[:,1:].ravel()
    logp=np.zeros(len(last))
    for d in range(text.BITS):
        prefix=truth>>(12-d)
        t=angles(m,last,prefix,d)
        bit=(truth>>(11-d))&1
        p=np.where(bit,np.sin(t*.5)**2,np.cos(t*.5)**2)
        logp+=np.log(np.maximum(p,1e-15))
    with np.load(RESULTS.parent.parent/'results'/'text.npz') as ref:
        np.testing.assert_allclose(logp,ref['one_token'],atol=1e-10,rtol=0)
    row=dict(total=12,max_gates=1,ppl=float(np.exp(-logp.mean())),
             angles=sum(len(v) for k,v in m.items() if k.startswith(('b','a'))),
             targets=len(last),passed=bool(np.exp(-logp.mean())<=record('text')['all']))
    if save:
        save_json('character',row)
    return row


def sample(m,context,seed=42):
    # A single ancestral draw. No enumeration, top-k mask or post-selection.
    rng=np.random.default_rng(seed)
    vocab=str(m['vocab'])
    while len(context)<5:
        token=max(0,vocab.find(context[-1]))
        code=0
        for d in range(12):
            t=angles(m,token,code,d)
            code=2*code+int(rng.random()<np.sin(.5*t)**2)
        context+=vocab[code]
    return context


if __name__=='__main__':
    compile_model()
    m=load()
    print(score(m,text.corpus()[2],True))
    for seed in range(3):
        print(sample(m,'明月',seed))
