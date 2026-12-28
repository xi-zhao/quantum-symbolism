"""Export the two featured cases as OpenQASM 2.0 and independently replay them."""
import sys,wave
from pathlib import Path
from compare import compile7,prepare,qasm,features,dataset,HERE
from speech.audio import compile8
from speech.voice_data import features as acoustic,words
from speech import gates8
from qiskit import qasm2
from qiskit.quantum_info import Statevector
import numpy as np

def run(out,width,feat,w,expected):
    x=np.pad(feat/np.linalg.norm(feat),(0,2**width-len(feat)))
    instructions=prepare(x)+compile7(w) if width==7 else gates8.prepare(x)+compile8(w)
    out.write_text(qasm(width,instructions))
    q=qasm2.load(str(out)).remove_final_measurements(inplace=False)
    scores=Statevector.from_instruction(q).probabilities()[:20].reshape(10,2).sum(1)
    print(out.name,len(instructions),'gates','maximum error',abs(scores-expected).max())
    assert abs(scores-expected).max()<1e-10
    return int(np.argmax(scores))

d=dataset(sys.argv[1] if len(sys.argv)>1 else None)
speech=HERE/'speech'
f=features(d['x_test'][1319:1320])[0]
image=run(HERE/'qasm'/'digit8.qasm',7,f,np.load(HERE/'heads.npz')['w'],np.load(HERE/'answers.npz')['q7'][1319])
with wave.open(str(speech/'clips'/'258.wav'),'rb') as stream:
    raw=np.frombuffer(stream.readframes(16000),'<i2')/32768.
heard=run(HERE/'qasm'/'no.qasm',8,acoustic(raw),np.load(speech/'heads8.npz')['w'],np.load(speech/'heard.npz')['q8'][258])
print('digit',image,'spoken word',words[heard])
assert image==8 and words[heard]=='no'
