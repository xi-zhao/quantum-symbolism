"""Evaluate locked gate schedules. The test labels only enter the statistics."""
from pathlib import Path
import os
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
MODELS = Path(os.environ.get('RAW6_MODELS',HERE/'models'))


def save(out,name,summary,**arrays):
    (out/(name+'.json')).write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    if arrays:
        np.savez_compressed(out/(name+'.npz'),**arrays)
    print(name,summary,flush=True)


def shots(p, y, count, settings=1, trials=20):
    rng = np.random.default_rng(713)
    p = np.clip(p,0,1)
    def trial():
        votes = rng.binomial(count,p)
        if settings>1:
            votes = votes.sum(0)
        return ((votes+rng.random(votes.shape)).argmax(1)==y).mean()
    acc = [trial() for _ in range(trials)]
    return dict(count=count,trials=trials,mean=float(np.mean(acc)),sd=float(np.std(acc)))


def voice(out,cache):
    import speech
    from pcm import WORDS
    dll = speech.library(cache,high=True)
    with np.load(cache/'pcm.npz') as pcm:
        mask = pcm['split']==2
        y = pcm['y'][mask]
        x = pcm['x'][mask]
        ids = pcm['ids'][mask]
    model = np.load(MODELS/'voice.npz')
    angles = model['angles']
    u = speech.encode(dll,x)
    p = speech.read(dll,u,angles)
    # Only remove the fixed phase between PCM samples, keep the learned echoes.
    no_phase = np.empty_like(u)
    dll.pulses(len(x)*100,160,len(speech.PHASE),len(speech.GAIN),
               x,np.zeros(len(speech.PHASE),dll.dtype),speech.GAIN.astype(dll.dtype),no_phase)
    q = speech.read(dll,no_phase,angles)
    counts = np.count_nonzero(angles,axis=(1,2))*10*(12*speech.LENGTH+7)+2
    pred = p.argmax(1)
    cm = np.bincount(y*10+pred,minlength=100).reshape(10,10)
    with np.load(HERE.parent/'projections/speech/heard.npz') as baseline:
        assert np.array_equal(ids,baseline['ids']) and np.array_equal(y,baseline['truth'])
        old = int((baseline['q8'].argmax(1)==y).sum())
    summary = dict(total=len(y),correct=int((pred==y).sum()),without_phase=int((q.argmax(1)==y).sum()),
                   scale=int(model['scale']),selected_epoch=int(model['epoch'])+1,
                   validation=model['trials'].tolist(),old=old,words=WORDS,confusion=cm.tolist(),
                   gates=counts.tolist(),total_gates=int(sum(counts)),shots=shots(p,y,1000))
    save(out,'voice',summary,ids=ids,truth=y,p=p,no_phase=q)


def language(out):
    import text
    vocab,_,test = text.corpus()
    with np.load(MODELS/'text.npz') as archive:
        model = dict(archive)
    assert str(model['vocab'])==vocab
    cases = {'all':(4,True),'one_token':(1,True),'unconditional':(0,True),
             'no_z':(4,False),'two_tokens':(2,True)}
    runs = {name:text.likelihood(model,test,*args) for name,args in cases.items()}
    report = {name:float(np.exp(-logp.mean())) for name,logp in runs.items()}
    example = {seed:[text.complete(model,seed,i) for i in range(33,36)]
               for seed in ['明月','孤舟','長安','白雲']}
    report.update(lines=len(test),predictions=int(runs['all'].size),samples=example,
                  angles=sum(len(v) for k,v in model.items() if k.startswith(('t','b'))))
    save(out,'text',report,**runs)


def vla(out):
    import reach
    from wire import predict
    images,actions = reach.test_data()
    x = reach.raw(images)
    y = actions.ravel()
    gates = np.load(MODELS/'reach.npz')['gates']
    p = predict(gates,x).reshape(-1,64)
    correct = lambda a:int((a.argmax(1)==y).sum())
    rgb = images.reshape(-1,64,3).argmax(1).ravel()
    # Clamp the command token and, independently, remove its noncommuting rotations.
    fixed = predict(gates,reach.raw(images,(0,0,0))).reshape(-1,64)
    commuting = gates.copy()
    commuting[:,0] = 1
    q = predict(commuting,x).reshape(-1,64)
    report = dict(total=len(y),correct=correct(p),fixed=correct(fixed),commuting=correct(q),
                  rgb_correct=int((rgb==y).sum()),gates=len(gates),shots=shots(p,y,256))
    save(out,'reach',report,truth=y,p=p,fixed=fixed.argmax(1),commuting=q.argmax(1))


def jepa(out):
    import world
    with np.load(MODELS/'world.npz') as pack:
        modes,turns,train = pack['modes'],pack['turns'],pack['train_start']
    starts,actions,y = world.episodes()
    raw = world.frames()[starts]
    p = world.predict_end(raw,actions,modes,turns)
    pred = p.sum(0).argmax(1)
    unseen = ~np.isin(starts,train)
    sizes = [len(world.encoder(*mode)) for mode in modes]
    report = dict(total=len(y),correct=int((pred==y).sum()),still=int((starts==y).sum()),
                  unseen=int(unseen.sum()),unseen_correct=int((pred[unseen]==y[unseen]).sum()),
                  first_mode=int((p[0].argmax(1)==y).sum()),encoder_gates=sizes,
                  total_gates=256*sum(2*t+12 for t in sizes),shots=shots(p,y,256,2,10))
    save(out,'world',report,initial=starts,actions=actions,truth=y,pred=pred,
         overlaps=p.max(2),scores=p[:3,:8,:])


def video(out,cache):
    import movie
    gates = np.load(MODELS/'movie.npz')['gates']
    even = movie.frames(0)
    # Construct the entire prediction before rendering any odd ground truth.
    prediction = np.stack(list(movie.odd_frames(even,gates)))
    test = movie.frames(1)
    nxt = np.roll(even,-1,axis=0)
    shifted = np.roll(even,1,axis=0)+np.roll(even,-2,axis=0)
    comparisons = dict(circuit=prediction,repeat=even,linear=.5*(even+nxt),
                       cubic=(9*(even+nxt)-shifted)/16)
    mse = {name:np.mean((np.clip(v,0,1)-test)**2,axis=(1,2,3)) for name,v in comparisons.items()}
    report = {key:float(-10*np.log10(v.mean())) for key,v in mse.items()}
    report.update(gates=len(gates),frames=len(test),pixels_per_frame=144*256,
                  psnr_at_expected_mse_1000=float(-10*np.log10(mse['circuit'].mean()+
                                                        np.mean(prediction*(1-prediction))/1000)))
    save(out,'movie',report,**mse)
    t,i,j,c = np.random.default_rng(62).integers([48,144,256,3],size=(500,4)).T
    taps = movie.rows(even,2*t+1,i,j,c,1)
    np.savez_compressed(out/'probes.npz',indices=np.stack([2*t+1,i,j,c]),
                        taps=taps,p=prediction[t,i,j,c])
    np.savez(cache/'movie_preview.npz',even=even,odd=prediction,test=test)


if __name__ == '__main__':
    out = Path(sys.argv[1])
    out.mkdir(parents=True,exist_ok=True)
    cache = Path(sys.argv[2])
    for name in sys.argv[3:] or ['vla','jepa','language','voice','video']:
        if name in ('voice','video'):
            {'voice':voice, 'video':video}[name](out,cache)
        else:
            {'vla':vla, 'jepa':jepa, 'language':language}[name](out)
