"""Offline checks for the archive. Only NumPy is needed."""
from pathlib import Path
import numpy as np,json,wave
from verify import HERE,source,binary_weights
from replay import replay
from pack import pack
from speech.voice_data import features
from match import neural,quantum
def compare(ref,a,b):
    def score(x):
        return int((x.argmax(1)==ref).sum())
    return score(a),score(b)
t=np.load(HERE/'answers.npz')
assert compare(t['y'],t['mlp'],t['q7'])==(9815,9794)
assert int((t['q1'].argmax(1)==t['y']).sum())==9653
assert len(source())==500
w,e=replay()
for k in e:
    i,j=divmod(k,102)
    w[i,j]*=-1
assert pack(w.T)==source()
assert np.array_equal(w.reshape(2,10,102),binary_weights())
assert json.loads((HERE/'curve.json').read_text())[-1]==9653
print('MNIST OK, 10,000 labels, 1,639 bit flips, 500-byte source.')
f=HERE/'speech'
a=np.load(f/'heard.npz')
assert compare(a['truth'],a['mlp'],a['q8'])==(2174,2190)
head=np.load(f/'heads8.npz')
for row in json.loads((f/'clips'/'manifest.json').read_text()):
    i=row['test_index']
    assert a['ids'][i]==row['path']
    with wave.open(str(f/'clips'/f'{i}.wav'),'rb') as w:
        x=features(np.frombuffer(w.readframes(16000),'<i2')/32768.)
    x=x[None,:]/np.linalg.norm(x)
    np.testing.assert_allclose(neural(x,[head[k] for k in ('A','B','b','d')])[0][0],a['mlp'][i],atol=1e-10)
    np.testing.assert_allclose(quantum(x,head['w'])[0][0],a['q8'][i],atol=1e-10)
print('Speech Commands OK, 2,567 labels. Both models match for all 10 original recordings.')
