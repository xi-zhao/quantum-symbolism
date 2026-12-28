"""Offline replay and complex state-vector checks. No training data or physics engine required."""
import json
import sys
import numpy as np
from paths import HERE, PARENT, MODELS, RESULTS, archive, record
import phase, character, bots, fingers, voice
import gates, wire, text, world, speech, reach
from pcm import decode


def rows(name):
    return json.loads((RESULTS/f'{name}.json').read_text())


def speech_example(raw,w):
    """Directly compose the actual 2x2 rotations for all classes of one recording."""
    x=raw.reshape(100,160)
    u=np.eye(2,dtype=complex)
    rz=gates.unit('z',speech.PHASE)
    for i,sample in enumerate(x.T):
        u=gates.unit('x',sample[:,None,None]*speech.GAIN[None,:,None]/32768) @ u
        if i<159:
            u=rz @ u
    u=u.reshape(100,144,2,2)
    ud=u.conj().swapaxes(-1,-2)
    p=[]
    for weights in w:
        angles=weights.repeat(10,axis=0)
        take=angles!=0
        a=angles[take]
        matrices=gates.unit('z',-a) @ ud[take] @ gates.unit('z',a) @ u[take]
        while len(matrices)>1:
            if len(matrices)%2:
                matrices=np.concatenate((matrices,np.eye(2)[None]))
            matrices=matrices[1::2] @ matrices[::2]
        result=gates.unit('x',np.pi/2) @ matrices[0] @ gates.unit('y',np.pi/2)
        assert abs(np.linalg.norm(result[:,0])-1)<1e-8
        p.append(abs(result[1,0])**2)
    return np.array(p)


def waveform():
    ref=np.load(PARENT/'results'/'voice.npz')
    with np.load(RESULTS/'voice.npz') as saved:
        y=ref['truth']
        assert len(y)==2567 and set(saved.files)==set(rows('voice_validation'))
        for row in rows('voice'):
            tag=row['tag']
            w=np.load(MODELS/f'voice_{tag}.npz')['w']
            assert voice.counts(w).tolist()==row['by_class']
            assert int(voice.counts(w).sum())==row['total']
            assert row['correct']==int((saved[tag].argmax(1)==y).sum())
        old,new=ref['p'].argmax(1),saved['w1_14'].argmax(1)
        print('Speech: changed predictions, gained, lost:',int((old!=new).sum()),
              int(((old!=y)&(new==y)).sum()),int(((old==y)&(new!=y)).sum()))
        clips=PARENT.parent/'projections/speech/clips'
        errors=[]
        for ex in json.loads((clips/'manifest.json').read_text()):
            i=ex['test_index']
            assert ex['path']==ref['ids'][i]
            raw=decode((clips/f'{i}.wav').read_bytes())
            for tag in ['w1_14','w2_01']:
                w=np.load(MODELS/f'voice_{tag}.npz')['w']
                p=speech_example(raw,w)
                errors.append(abs(saved[tag][i]-p).max())
        assert max(errors)<1e-8
    print('Speech: 11 full score tables and 20 raw-WAV passes, max probability error',max(errors))
    # Export one nonzero echo. The complete class can have over a million gates.
    w=np.load(MODELS/'voice_w1_14.npz')['w']
    c,t,b=np.argwhere(w!=0)[0]
    i=258
    raw=decode((clips/f'{i}.wav').read_bytes())
    g,f=divmod(int(b),48)
    u=[]
    for j,value in enumerate(raw[1600*t:1600*t+160]):
        u.append(('x',speech.GAIN[g]*float(value)/32768))
        if j<159:
            u.append(('z',speech.PHASE[f]))
    a=w[c,t,b]
    return {'voice_block':u+[('z',a)]+gates.inverse(u)+[('z',-a)]}


def verse():
    m=character.load()
    _,_,lines=text.corpus()
    metrics=character.score(m,lines)
    for key,value in rows('character').items():
        np.testing.assert_allclose(metrics[key],value,rtol=1e-12,atol=0)
    vocab=str(m['vocab'])
    last,truth=vocab.index('月'),vocab.index('照')
    result={}
    for d in range(12):
        theta=character.angles(m,last,truth>>(12-d),d)
        result[f'text_{d:02}']=[('y',theta)]
    print('Language: 20000 target log probabilities match the frozen one-token ablation.')
    return result


def tabletop():
    images,targets=reach.test_data()
    x=reach.raw(images)
    tab=np.load(MODELS/'reach4.npy')
    v=wire.predict(tab,x).reshape(-1,64)
    assert (v.argmax(1)==targets.ravel()).all()
    assert len(tab)==len(set(tab[:,1]))==4
    for col in range(0,x.shape[1],289):
        seq=gates.bind(tab,x[:,col])
        np.testing.assert_allclose(gates.run(seq),v.ravel()[col],atol=1e-11,rtol=0)
    print('VLA: all 3000 actions correct.')
    return {'reach':gates.bind(tab,x[:,targets[0,0]])}


def endpoints():
    s,a,y=world.episodes()
    raw=world.frames()[s]
    pred,p,cost=phase.infer(raw,a,3)
    assert np.array_equal(pred,y) and np.all(cost.sum(0)==592)
    assert cost.max()==108
    circuits={}
    for i in [0,1,2,10,100,345,890]:
        digits=[0,0]
        for k,setting in enumerate(phase.settings(3)):
            axis,bit=setting[:2]
            program=phase.schedule(setting,raw[i],a[i],digits[axis])
            value=gates.run(program)
            assert len(program)==cost[k,i] and abs(value-p[k,i])<1e-11
            digits[axis]+=int(value>.5)<<bit
            if i==0:
                circuits[f'world_{k}']=program
        assert digits[0]*16+digits[1]==y[i]
    print('World: 1000 endpoints, 592 rotations per path, eight sequential settings.')
    return circuits


def control():
    programs={}
    for task in ('go2','revo3'):
        dog=task=='go2'
        trace=np.load(RESULTS/f'{task}_demo.npz')['trace']
        params=archive('go2')['params'] if dog else np.load(MODELS/'fingers1.npy')
        for j,row in enumerate(trace):
            q,v,act=np.split(row[1:],[19,37] if dog else [28,55])
            if dog:
                seq=bots.program('133'*4,params,row[0],q,v)
                scale,offset=np.tile([23.7,23.7,45.43],4),0.
            else:
                seq=fingers.schedules(params,1,row[0],q)
                scale,offset=1.,.62
            assert sum(map(len,seq))==(28 if dog else 21)
            got=scale*(1-2*np.array([gates.run(u) for u in seq]))+offset
            np.testing.assert_allclose(got,act,atol=1e-11,rtol=0)
            if j==20:
                programs[task]=seq[1]
        print('Controls:',task,len(trace),'archived time steps.')
    for depth,row in enumerate(rows('revo3'),1):
        p=np.load(MODELS/f'hand{depth}.npy')
        for t in (0.,.7,1.3):
            seq=bots.hands.schedules(p,t,q,depth)
            assert sum(map(len,seq))==row['total']
            got=.62+1-2*np.array([gates.run(u) for u in seq])
            np.testing.assert_allclose(got,bots.hands.policy(p,t,q,depth),atol=1e-12,rtol=0)
    return programs


def interpolation():
    for name in ['movie','symmetric','offset','sideband','boundary']:
        with np.load(RESULTS/(name+'.npz')) as saved:
            for row in rows(name):
                mses=saved[row.get('name',str(row['max_gates']))]
                assert len(mses)==48
                assert abs(-10*np.log10(mses.mean())-row['psnr'])<1.e-10
    g=np.load(MODELS/'phasevideo4.npy')
    x=np.load(PARENT/'results/probes.npz')['taps']
    actual=[gates.run(gates.bind(g,col)) for col in x.T]
    np.testing.assert_allclose(actual,wire.predict(g,x),atol=1e-11,rtol=0)
    print('Video: per-frame PSNR audit and 500 raw-value probes.')
    return {'movie':gates.bind(g,x[:,0])}


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Run Python without -O.')
    examples={}
    for fn in (waveform,verse,tabletop,endpoints,control,interpolation):
        examples.update(fn())
    out=HERE/'qasm'
    if '--export' in sys.argv:
        out.mkdir(exist_ok=True)
    errors=[]
    for label,program in examples.items():
        file=out/f'{label}.qasm'
        if '--export' in sys.argv:
            file.write_text(gates.qasm(program))
        # Allow the last few ulps of constants to vary across math libraries.
        def parse(source):
            lines=source.splitlines()
            return [x.split('(')[0] for x in lines], [float(x.split('(')[1].split(')')[0])
                                                      for x in lines if '(' in x]
        saved,theta=parse(file.read_text())
        expected,angles=parse(gates.qasm(program))
        assert saved==expected
        np.testing.assert_allclose(theta,angles,rtol=1e-13,atol=1e-13)
        if '--qiskit' in sys.argv:
            from qiskit import qasm2
            from qiskit.quantum_info import Statevector
            qc=qasm2.load(str(file)).remove_final_measurements(inplace=False)
            assert qc.num_qubits==1 and qc.size()==len(program)
            errors.append(abs(gates.run(program)-Statevector.from_instruction(qc).probabilities()[1]))
    if errors:
        assert max(errors)<1e-10
        print('Qiskit max probability error',max(errors))
    print('OK:',len(examples),'OpenQASM examples.')
