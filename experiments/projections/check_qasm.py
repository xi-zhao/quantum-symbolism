"""Optional independent Qiskit replay of all 12 exported OpenQASM programs."""
from pathlib import Path
import numpy as np
from qiskit import qasm2, __version__
from qiskit.quantum_info import Statevector
d=Path(__file__).resolve().parent
ref=np.load(d/'answers.npz')
def run(name):
    circuit=qasm2.load(str(d/'qasm'/name))
    clean=circuit.remove_final_measurements(inplace=False)
    return Statevector.from_instruction(clean).probabilities()
p1=np.array([run(f'one_{k}.qasm')[1] for k in range(10)])
p7=run('seven.qasm').reshape(64,2).sum(1)[:10]
print('Qiskit',__version__,'label',ref['y'][0])
for name,p in [('q1',p1),('q7',p7)]:
    diff=abs(p-ref[name][0]).max()
    print(name,'prediction',p.argmax(),'max probability error',diff)
    assert diff<1e-10
speech=d/'speech'
e=qasm2.load(str(speech/'eight.qasm')).remove_final_measurements(inplace=False)
p=Statevector.from_instruction(e).probabilities()[:20].reshape(10,2).sum(1)
truth=np.load(speech/'heard.npz')
diff=abs(p-truth['q8'][0]).max()
print('q8 voice label',truth['truth'][0],'prediction',p.argmax(),'max probability error',diff)
assert diff<1e-10
