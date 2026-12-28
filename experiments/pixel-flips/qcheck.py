"""Optional independent Qiskit verification for the first test image."""
import numpy as np
from pathlib import Path
from qiskit import qasm2,__version__
from qiskit.quantum_info import Statevector
import sys
d=Path(__file__).resolve().parent/'results'
print('qiskit',__version__)
for name in sys.argv[1:] or ['gridaug','binaug','grid','bin']:
    ref=np.load(d/(name+'_scores.npz'))
    vals=[]
    for c in range(10):
        cir=qasm2.load(str(d/'qasm'/name/f'c{c}.qasm')).remove_final_measurements(inplace=False)
        assert cir.num_qubits==1 and set(cir.count_ops())<={'rx','ry','rz'}
        vals.append(float(Statevector.from_instruction(cir).probabilities()[1]))
    err=abs(ref['P'][0]-vals).max()
    print(name,'qubits',cir.num_qubits,'gates per setting',cir.size(),'max_error',err,'pred',np.argmax(vals),'label',ref['y'][0],flush=True)
    assert err<1e-10
