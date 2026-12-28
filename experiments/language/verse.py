"""Twelve-qubit autoregressive character model. Binary-tree Ry gates fitted to Tang verse."""
import json, re, math, collections as c, numpy as np, random
from pathlib import Path
N=4096
def extract(directory):
    lines=[]
    for k in range(20):
        for poem in json.loads((directory / f'{k}.json').read_text(encoding='utf-8')):
            for paragraph in poem['paragraphs']:
                for part in re.split('[，。？！；]',paragraph):
                    if re.fullmatch('[一-鿿]{5}',part):lines.append(part)
    return sorted(set(lines))

def data():
    import gzip
    with gzip.open(Path(__file__).with_name('tang5.txt.gz'), 'rt', encoding='utf-8') as f:
        lines = f.read().splitlines()
    random.Random(2026).shuffle(lines)
    return lines[5000:],lines[:5000]
def fit(lines):
    vocab='□'+''.join(t[0] for t in c.Counter(''.join(lines)).most_common(N-1))
    idx={ch:i for i,ch in enumerate(vocab)}
    assert len(vocab)==N
    enc=np.asarray([[idx.get(ch,0) for ch in x] for x in lines],np.int32)
    prior=np.bincount(enc.ravel(),minlength=N)+.05
    # Train controlled rotation angles for the most recent character.
    prev=enc[:,:-1].flatten();nxt=enc[:,1:].flatten()
    hist=np.bincount(prev*N+nxt,minlength=N*N).reshape(N,N).astype('f')
    # Only retain contexts that occur often enough for a third-order tree.
    ctx=(enc[:,:-2]*N+enc[:,1:-1]).ravel()
    ids,cts=np.unique(ctx,return_counts=True); repeated=ids[cts>=16]
    bi={int(v):i for i,v in enumerate(repeated)}
    sel=np.isin(ctx,repeated)
    rows=np.searchsorted(repeated,ctx[sel])
    h=np.bincount(rows*N+enc[:,2:].ravel()[sel],minlength=len(repeated)*N).reshape(-1,N).astype('f')
    return vocab,idx,hist,h,bi,prior
def next_angles(counts,prior,beta):
    # Each level uses MLE Bernoulli rotation with a parent-context pseudocount.
    trace=[]
    a,b=counts,prior/prior.sum(axis=-1,keepdims=True)
    for j in range(12):
        s=a+beta*b
        trace.append(2*np.arctan2(np.sqrt(s[...,1::2]),np.sqrt(s[...,::2])))
        a=a[...,::2]+a[...,1::2];b=b[...,::2]+b[...,1::2]
    return trace[::-1]
def state(angles):
    v=np.ones(angles[0].shape,dtype=np.float64)
    for angle in angles:
        v=np.stack((v*np.cos(angle/2),v*np.sin(angle/2)),-1).reshape(*angle.shape[:-1],-1)
    return v
def train():
    train,test=data();vocab,idx,hist,h,bi,prior=fit(train)
    def ids(word):return [idx.get(ch,0) for ch in word]
    probs=np.empty((N,N),dtype='f')
    for i in range(0,N,256):
        probs[i:i+256]=state(next_angles(hist[i:i+256],prior,34.))**2
    rows=np.array(list(bi))%N
    specific=state(next_angles(h,probs[rows],18.))**2
    def forecast(x):
        v=ids(x)
        if len(v)>1 and (k:=v[-2]*N+v[-1]) in bi:return specific[bi[k]]
        return probs[v[-1]]
    truth=[];pred=[];normerror=0
    for line in test:
        for t in range(1,len(line)):
            p=forecast(line[:t]);ix=ids(line[t])[0]
            truth.append(ix);pred.append(p[ix])
            normerror=max(normerror,abs(float(p.sum())-1))
    ppl=lambda v:float(np.exp(-np.log(np.asarray(v,dtype=float)).mean()))
    base=prior/prior.sum()
    result=dict(training=len(train),test=len(test),vocab=N,unknown=truth.count(0)/len(truth),ppl=ppl(pred),unigram=ppl(base[truth]),normerr=normerror,used_contexts=len(bi))
    examples={};all_l=set(train+test)
    for seed in ['明月','春風','千山','一夜','孤舟','白雲','故人','星河','江上','秋雨','長安','落日']:
        rng=np.random.default_rng(len(examples)+33)
        samples=[]
        for _ in range(200):
            x=seed
            while len(x)<5:
                p=forecast(x).astype(float)
                p[0]=0
                # Restrict display samples to the 28 most likely next characters, with a repetition mask.
                p[ids(x)]=0
                top=np.argsort(-p)[:28];p=p[top]**1.23
                x+=vocab[rng.choice(top,p=p/p.sum())]
            if x not in all_l and x not in samples:samples.append(x)
            if len(samples)==16:break
        examples[seed]=samples
    result['examples']=examples
    Path('verse.json').write_text(json.dumps(result,ensure_ascii=False,indent=1))
    np.savez_compressed('verse_model.npz',vocab=vocab,counts=hist.astype(np.uint32),triples=h.astype(np.uint32),keys=np.array(list(bi)),prior=prior)
    print({k:v for k,v in result.items() if k!='examples'})
    print('\n'.join(' '.join(a[:6]) for a in examples.values()))
if __name__=='__main__':train()
