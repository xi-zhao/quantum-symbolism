"""Independent complex amplitudes and OpenQASM 2 examples for every task."""
import numpy as np
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = HERE/'models'
DATA = HERE/'results'


def unit(axis, theta):
    a = np.asarray(theta,dtype=float)/2
    c,s = np.cos(a),np.sin(a)
    zero = np.zeros_like(c)
    if axis == 'x':
        entries = (c,-1j*s,-1j*s,c)
    elif axis == 'y':
        entries = (c,-s,s,c)
    elif axis == 'z':
        entries = (c-1j*s,zero,zero,c+1j*s)
    else:
        raise ValueError(axis)
    return np.stack(entries,-1).reshape(a.shape+(2,2))


def run(schedule):
    v = np.array([1.,0.],complex)
    for axis,theta in schedule:
        v = unit(axis,theta) @ v
    assert abs(np.linalg.norm(v)-1)<1e-10
    return abs(v[1])**2


def qasm(gates):
    lines = ['OPENQASM 2.0;', 'include "qelib1.inc";', 'qreg q[1];', 'creg m[1];']
    lines.extend(f'r{a}({theta:.17g}) q[0];' for a,theta in gates)
    return '\n'.join(lines+['measure q[0] -> m[0];',''])


def bind(table,x):
    return [('xyz'[int(a)],float(w)*float(x[int(i)])+float(b)) for a,i,w,b in table]


def inverse(gates):
    return [(a,-theta) for a,theta in reversed(gates)]


def echo_gate(samples,phase,gain,angle):
    u = []
    for x in samples:
        u += [('x',gain*float(x)/32768),('z',phase)]
    def f(a):
        return u+[('z',a)]+inverse(u)
    return ([('z',-angle)]+f(angle/2)+[('z',np.pi)]+f(angle)+
            [('z',-np.pi)]+f(angle/2)+[('z',-angle)])


def voice_reference(samples,angles):
    """All raw sample rotations, then batched complex 2x2 products. No pulse.cpp."""
    from speech import GAIN, PHASE, LENGTH, GROUPS, D
    raw = samples.reshape(-1,LENGTH)
    u = np.eye(2,dtype=complex)
    rz = unit('z',PHASE)
    for x in raw.T:
        rx = unit('x',x[:,None,None]*GAIN[None,:,None]/32768)
        u = (rz @ rx) @ u
    u = u.reshape(-1,D,2,2)
    ud = u.conj().swapaxes(-1,-2)
    result = []
    for row in angles:
        a = row.repeat(len(raw)//GROUPS,axis=0)
        outer = unit('z',-a)
        half = ud @ unit('z',a/2) @ u
        whole = ud @ unit('z',a) @ u
        blocks = (outer @ half @ unit('z',-np.pi) @ whole @
                  unit('z',np.pi) @ half @ outer).reshape(-1,2,2)
        # Balanced product in chronological order.
        while len(blocks)>1:
            if len(blocks)%2:
                blocks = np.concatenate((blocks,np.eye(2)[None]))
            blocks = blocks[1::2] @ blocks[::2]
        full = unit('x',np.pi/2) @ blocks[0] @ unit('y',np.pi/2)
        assert abs(np.linalg.norm(full[:,0])-1)<1e-8
        result.append(abs(full[1,0])**2)
    return np.array(result)


def controls(task,trace,params):
    from robot import hand_policy,dog_policy
    qdim,vdim = (19,18) if task=='go2' else (28,27)
    policy,scale,offset = (dog_policy if task=='go2' else hand_policy)(params)
    for row in trace:
        t = row[0]
        q,v,actual = np.split(row[1:],[qdim,qdim+vdim])
        a,b,c,d,e,f,h,k = policy(t,q,v)
        seq = np.broadcast_arrays(-a,b,c,d,e,f,h,k)
        circuits = [list(zip('yzzxzzyy',angles)) for angles in zip(*seq)]
        measured = np.array([run(g) for g in circuits])
        np.testing.assert_allclose(offset+scale*(1-2*measured),actual,rtol=0,atol=2e-12)
        yield circuits


def language_path(model,prompt,char):
    import text
    vocab = str(model['vocab'])
    ctx = np.array([vocab.index(c) for c in prompt[::-1]] + [text.N]*(4-len(prompt)))
    idx = vocab.index(char)
    prob = 1.
    paths = []
    for d in range(text.BITS):
        prefix = idx >> (text.BITS-d)
        gates = [('y',model[f'b{d}'][prefix])]
        for lag,phi in enumerate(text.Z):
            theta = text.pulse(model,ctx[lag:lag+1],np.array([prefix]),d,lag)[0]
            gates.extend([('z',phi),('y',theta)])
        p = run(gates)
        prob *= p if (idx>>(text.BITS-d-1))&1 else 1-p
        paths.append(gates)
    np.testing.assert_allclose(prob,text.distribution(model,prompt)[idx],atol=1e-13)
    return paths


def circuits():
    import movie, reach, world, speech
    from pcm import decode
    g = np.load(MODELS/'reach.npz')['gates']
    rgb,actions = reach.test_data()
    ix = actions[0,2]
    yield 'reach_blue',bind(g,[*rgb[0].reshape(64,3)[ix],2])
    with np.load(MODELS/'text.npz') as pack:
        for d, path in enumerate(language_path(dict(pack),'明月','照')):
            yield f'text_{d:02}',path
    for task in ['go2','revo3']:
        trace = np.load(DATA/(task+'_demo.npz'))['trace']
        params = np.load(MODELS/(task+'.npz'))['params']
        yield task,next(controls(task,trace[20:21],params))[1]
    with np.load(MODELS/'world.npz') as pack:
        mode,turns = pack['modes'][0],pack['turns'][0]
    start,actions,truth = world.episodes(1)
    table = world.encoder(*mode)
    raw = world.frames().reshape(256,-1)
    yield 'world', (bind(table,raw[start[0]]) + [('z',turns[k]) for k in actions[0]]
                    + inverse(bind(table,raw[truth[0]])))
    # A full voice class uses millions of rotations. Export one nonzero echo.
    clip = HERE.parent/'projections/speech/clips/258.wav'
    x = decode(clip.read_bytes())
    weights = np.load(MODELS/'voice.npz')['angles']
    k = np.flatnonzero(weights[1,5])[0]
    g,f = divmod(k,len(speech.PHASE))
    yield 'voice_echo',echo_gate(x[8000:8160],speech.PHASE[f],speech.GAIN[g],weights[1,5,k])
    table = np.load(MODELS/'movie.npz')['gates']
    x = np.load(DATA/'probes.npz')['taps'][:,0]
    yield 'movie',bind(table,x)


if __name__=='__main__':
    import sys
    out = Path(sys.argv[1])
    out.mkdir(exist_ok=True,parents=True)
    for name,program in circuits():
        (out/f'{name}.qasm').write_text(qasm(program))
        print(name,len(program),run(program))
