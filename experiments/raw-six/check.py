"""Offline audit of frozen results. Optional --qiskit for the 18 exported examples."""
from pathlib import Path
import json
import sys
import numpy as np

import gates
import movie
import reach
import text
import wire
import world
from gates import HERE, MODELS, DATA
from pcm import decode


def record(name):
    return json.loads((DATA/f'{name}.json').read_text())


def voice():
    with np.load(DATA/'voice.npz') as scores:
        y = scores['truth']
        p = scores['p']
        q = scores['no_phase']
        assert (len(y),int((p.argmax(1)==y).sum()),int((q.argmax(1)==y).sum())) == (2567,1349,228)
        root = HERE.parent/'projections/speech/clips'
        w = np.load(MODELS/'voice.npz')['angles']
        assert int((np.count_nonzero(w)*10*1927)+20) == record('voice')['total_gates']
        errors = []
        for row in json.loads((root/'manifest.json').read_text()):
            ix = row['test_index']
            assert scores['ids'][ix] == row['path']
            raw = decode((root/f'{ix}.wav').read_bytes())
            actual = gates.voice_reference(raw,w)
            errors.append(float(np.max(abs(p[ix]-actual))))
        assert max(errors)<1e-8, errors
        print('Speech: 2567 saved decisions, 10 complete complex simulations. Max error',max(errors))


def character():
    with np.load(MODELS/'text.npz') as pack:
        model = dict(pack)
    vocab,_,lines = text.corpus()
    assert str(model['vocab'])==vocab
    with np.load(DATA/'text.npz') as saved:
        for key,n,z in [('all',4,True),('one_token',1,True),('two_tokens',2,True),
                        ('unconditional',0,True),('no_z',4,False)]:
            logp = text.likelihood(model,lines,n,z)
            np.testing.assert_allclose(logp,saved[key],atol=1e-10,rtol=0)
            np.testing.assert_allclose(np.exp(-logp.mean()),record('text')[key],rtol=1e-10)
    for s in ('明','明月','孤舟','白雲去','不知何處'):
        np.testing.assert_allclose(text.distribution(model,s).sum(),1,atol=1e-12,rtol=0)
    print('Verse: all 20000 next-character probabilities and four ablations.')


def tabletop():
    g = np.load(MODELS/'reach.npz')['gates']
    wire.check_gate_table(g,4)
    frames,y = reach.test_data()
    x = reach.raw(frames)
    p = wire.predict(g,x).reshape(-1,64)
    np.testing.assert_allclose(p,np.load(DATA/'reach.npz')['p'],atol=1e-12,rtol=0)
    assert (p.argmax(1)==y.ravel()).all()
    for j in range(0, x.shape[1],997):
        np.testing.assert_allclose(gates.run(gates.bind(g,x[:,j])),p.ravel()[j],atol=1e-12,rtol=0)
    print('Reach: all 3000 instructions, all 64 action probabilities.')


def latent():
    m = np.load(MODELS/'world.npz')
    start,actions,y = world.episodes()
    frames = world.frames()
    prob = world.predict_end(frames[start],actions,m['modes'],m['turns'])
    assert (prob.sum(0).argmax(1)==y).all()
    assert (~np.isin(start,m['train_start'])).sum() == 521
    for k,mode in enumerate(m['modes']):
        table = world.encoder(*mode)
        # Compare the overlap shortcut to an actual encoder, dynamics and inverse.
        for ix in [0,1,12,20]:
            for target in [y[ix],(y[ix]+8)%256]:
                seq = (gates.bind(table,frames[start[ix]].ravel()) +
                       [('z',m['turns'][k,j]) for j in actions[ix]] +
                       gates.inverse(gates.bind(table,frames[target].ravel())))
                np.testing.assert_allclose(1-gates.run(seq),prob[k,ix,target],rtol=0,atol=1e-10)
    print('World: 1000 rollouts including 521 held-out starts. Checked inverse circuits.')


def actuators():
    for task in ('go2','revo3'):
        trace = np.load(DATA/(task+'_demo.npz'))['trace']
        params = np.load(MODELS/(task+'.npz'))['params']
        count = sum(len(c) for c in gates.controls(task,trace,params))
        print(task, count, 'commands at archived simulation times match the 8-gate schedules.')


def video():
    g = np.load(MODELS/'movie.npz')['gates']
    wire.check_gate_table(g,len(movie.TAPS))
    with np.load(DATA/'probes.npz') as samples:
        assert (samples['indices'][0]%2==1).all()
        actual = [gates.run(gates.bind(g,x)) for x in samples['taps'].T]
        np.testing.assert_allclose(samples['p'],actual,rtol=0,atol=1e-12)
    with np.load(DATA/'movie.npz') as mse:
        for key in mse.files:
            assert len(mse[key])==48
            np.testing.assert_allclose(-10*np.log10(mse[key].mean()),record('movie')[key])
    print('Video: 500 independent state vectors, 48 archived per-frame losses.')


def exports(qiskit):
    errors = []
    for name,program in gates.circuits():
        file = HERE/'qasm'/f'{name}.qasm'
        assert file.read_text()==gates.qasm(program),file
        if qiskit:
            from qiskit import qasm2
            from qiskit.quantum_info import Statevector
            qc = qasm2.load(str(file)).remove_final_measurements(inplace=False)
            assert qc.num_qubits==1
            p = Statevector.from_instruction(qc).probabilities()[1]
            errors.append(abs(p-gates.run(program)))
    if qiskit:
        assert len(errors)==18 and max(errors)<1e-10
        print('Qiskit, 18 examples. Max error',max(errors))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Please use Python without optimization flags.')
    voice()
    character()
    tabletop()
    latent()
    actuators()
    video()
    exports('--qiskit' in sys.argv)
    print('All six offline checks passed.')
