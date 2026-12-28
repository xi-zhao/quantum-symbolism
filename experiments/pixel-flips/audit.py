"""Rebuild all chosen weights with their discrete search records. No test data."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
from circuit import read
from data import pairs

def replay(folder,name):
    path=folder/(name+'.npz')
    m=read(path);opts=m['opts'];epoch=m['epoch'];plan=opts['plan']
    np.testing.assert_array_equal(pairs(),m['pix'])
    np.testing.assert_array_equal(m['axis'],np.arange(2808)%2)
    log=np.load(folder/(name+'.trace.npz'))
    events=log['events'];stats=log['stats']
    assert len(events)==len(plan)==len(stats)
    assert (np.sort(log['orders'],axis=1)==np.arange(10)).all()
    assert np.abs(events).max()<=1 and np.all(stats[:,0]>=stats[:,1])
    assert np.array_equal(stats[:,2],(events!=0).sum(axis=(1,2)))
    assert stats[:,3].argmax()+1==epoch and stats[epoch-1,3]==m['val']
    rng=np.random.default_rng(opts['seed'])
    init=np.float32(opts['init_scale'])
    w=rng.choice(np.array([-1.,1.],dtype='f'),(10,2808))*init
    np.testing.assert_array_equal(w,log['initial'])
    tests=0; cap=np.float32(opts['cap'])
    for ev,(n,beta,step,rate) in zip(events[:epoch],plan):
        if step==0:
            w[ev!=0]*=-1
            assert (np.sign(w[ev!=0])==ev[ev!=0]).all()
            tests+=w.size
        else:
            w=np.clip(w+ev*np.float32(step),-cap,cap)
            tests+=2*w.size
    np.testing.assert_array_equal(w,m['w'])
    if all(row[2]==0 for row in plan):
        bits=np.packbits(w>0,bitorder='little')
        assert len(bits)==3510
        recovered=np.where(np.unpackbits(bits,bitorder='little'),init,-init)
    else:
        bits=np.rint(w.ravel()*1024).astype('i1')
        recovered=bits.astype('f')/1024
    np.testing.assert_array_equal(recovered.reshape(w.shape),w)
    b=bits.tobytes()
    summary=dict(name=name,epoch=epoch,val=m['val'],accepted=int(stats[:epoch,2].sum()),
                 candidates=tests,angles=len(np.unique(w)),packed_bytes=len(b),
                 sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                 weight_sha256=hashlib.sha256(b).hexdigest())
    return summary,b

if __name__=='__main__':
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent/'models'
    for file in sorted(folder.glob('*.trace.npz')):
        name=file.name.split('.')[0]
        info,b=replay(folder,name)
        target=folder/(name+'.bin')
        if '--pack' in sys.argv:target.write_bytes(b)
        else:assert target.read_bytes()==b
        print(json.dumps(info))
