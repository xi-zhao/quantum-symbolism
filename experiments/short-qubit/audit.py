"""Detailed checks for the circuits quoted in the report. All gates are RX/RY/RZ."""
from pathlib import Path
import json,sys,csv,math
import numpy as np
from evaluate import test_set,catalog,wires,HERE
from circuit import qasm,predict,compact,dimensions

def interval(correct,n):
    z=1.95996398
    p=correct/n;d=1+z*z/n
    center=(p+z*z/(2*n))/d
    r=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [100*(center-r),100*(center+r)]
def landmarks():
    with open(HERE/'results/scores.csv') as f:records=list(csv.DictReader(f))
    def best(typ):
        return min([r for r in records if r['name'].startswith(typ) and int(r['correct'])>9500],
                   key=lambda r:int(r['per_class']))['name']
    return list(dict.fromkeys([best('scan'),best('pair'),'scan128','scan256','scan400','scan784','plain784']))
def check(name,x,y,qiskit=False):
    m=catalog()[name]
    w=wires(name,m)
    r=HERE/'results'; out=r/'qasm'/name
    out.mkdir(exist_ok=True,parents=True)
    P,err=predict(w,x)
    s=np.load(r/'predictions.npz')
    assert np.array_equal(y,s['y'])
    pred=P.argmax(axis=1)
    assert np.array_equal(pred,s[name])
    new=[compact(u) for u in w]
    C,_=predict(new,x) if new!=w else (P,None)
    assert abs(C-P).max()<1e-10 and np.array_equal(C.argmax(1),pred)
    correct=int((pred==y).sum())
    detail=dict(name=name,correct=correct,ci95=interval(correct,len(y)),compiled=dimensions(new),
                max_norm_error=err,max_compact_probability_error=float(abs(P-C).max()))
    for c in range(10):
        (out/f'c{c}.qasm').write_text(qasm(new[c],x[0]))
    if qiskit:
        from qiskit import qasm2,__version__
        from qiskit.quantum_info import Statevector
        vals=[]
        for c in range(10):
            qc=qasm2.load(str(out/f'c{c}.qasm')).remove_final_measurements(inplace=False)
            assert qc.num_qubits==1 and set(qc.count_ops())<={'rx','ry','rz'}
            assert qc.size()==len(new[c])
            vals.append(float(Statevector.from_instruction(qc).probabilities()[1]))
        diff=float(np.max(abs(P[0]-vals)))
        assert diff<1e-10
        detail.update(qiskit=__version__,qiskit_max_error=diff)
    rng=np.random.default_rng(701)
    samples={}
    for n in [100,256,1000,4096]:
        scores=[]
        for _ in range(40):
            counts=rng.binomial(n,np.clip(P,0,1))+rng.random(P.shape)
            scores.append(float(100*np.mean(counts.argmax(1)==y)))
        samples[n]=dict(mean=float(np.mean(scores)),sd=float(np.std(scores)),trials=40)
    detail['shots']=samples
    (r/(name+'.json')).write_text(json.dumps(detail,indent=2))
    print(name,correct,detail['compiled'],detail.get('qiskit_max_error'),[round(t['mean'],3) for t in samples.values()],flush=True)
if __name__=='__main__':
    x,y=test_set(sys.argv[1] if len(sys.argv)>1 and sys.argv[1].endswith('.npz') else None)
    names=[s for s in sys.argv[1:] if not (s.endswith('.npz') or s.startswith('--'))]
    for name in names or landmarks():check(name,x,y,'--qiskit' in sys.argv)
