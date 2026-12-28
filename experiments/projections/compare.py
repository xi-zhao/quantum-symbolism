"""Compare three classifiers and compile real elementary gates. No ML framework required."""
from match import *
from gates import prepare, inverse, apply, phase
from verify import binary_weights, statevector
from collections import Counter

def compile7(w):
    assert np.max(abs(w@w.T-np.eye(20)))<1e-10
    A=w.T.copy()
    gates=[]
    for i in range(20):
        h=A[:,i].copy()
        h[i]+=np.copysign(1.,h[i])
        h/=np.linalg.norm(h)
        A-=2*h[:,None]*(h@A)[None,:]
        U=prepare(np.pad(h,(0,26)))
        gates+=inverse(U)+phase()+U
    assert np.max(abs(abs(A)-np.eye(102,20)))<1e-10
    return gates

def qasm(qubits,gates):
    out=['OPENQASM 2.0;','include "qelib1.inc";',f'qreg q[{qubits}];',f'creg c[{qubits}];']
    for gate,t,a in gates:
        # CX tuple stores target first, OpenQASM writes control first.
        if gate=='cx':
            out.append(f'cx q[{a}],q[{t}];')
        else:
            out.append(f'r{gate}({a:.17f}) q[{t}];')
    out.append('measure q -> c;')
    return '\n'.join(out)+'\n'

def one_register(x,signs):
    # Each input component is a rotation, with no class score outside the circuit.
    # Vectorize over images and over ten independent settings of the same wire.
    u=np.ones((len(x),10),complex); v=np.zeros_like(u)
    for bank in range(2):
        for i in range(102):
            a=x[:,i,None]*signs[bank,:,i]/2
            co,si=np.cos(a),np.sin(a)
            if bank==0:
                u,v=co*u-1j*si*v,co*v-1j*si*u
            else:
                u,v=co*u-si*v,co*v+si*u
    assert np.max(abs(abs(u)**2+abs(v)**2-1))<1e-11
    return abs(v)**2

def eval_all(d,heads,out):
    out.mkdir(exist_ok=True,parents=True)
    F=batch(d['x_test'])
    x=F/np.linalg.norm(F,axis=1,keepdims=True)
    y=d['y_test'].astype(int)
    net=[heads[k] for k in ('A','B','b','d')]; w=heads['w']
    logits,hidden=neural(x,net)
    assert np.array_equal(logits.argmax(1),neural(normalized(F),net)[0].argmax(1))
    xx=np.pad(x,((0,0),(0,26)))
    circuit=compile7(w)
    op=apply(np.eye(128,dtype=complex),circuit)
    psi=xx@op.T
    p7=(abs(psi)**2).reshape(-1,64,2).sum(2)[:,:10]
    err7=float(np.max(abs(p7-quantum(x,w)[0])))
    assert err7<1e-10
    prep=prepare(xx[0])
    u=apply(np.eye(128,1,dtype=complex),prep+circuit)[:,0]
    assert np.max(abs(abs(u)**2-abs(psi[0])**2))<1e-10
    signs=binary_weights()
    p1=one_register(x,signs)
    theta=np.einsum('ijk,bk->ibj',signs,x)
    err1=float(abs(p1-statevector(theta)).max())
    assert err1<1e-10
    assert int((p1.argmax(1)==y).sum())==9653
    folder=out/'qasm'
    folder.mkdir(exist_ok=True)
    (folder/'seven.qasm').write_text(qasm(7,prep+circuit))
    for j in range(10):
        one=[(g,0,float(a)) for bank,g in enumerate('xy') for a in signs[bank,j]*x[0]]
        (folder/f'one_{j}.qasm').write_text(qasm(1,one))
    allscores=[logits,p7,p1]
    results=[s.argmax(1) for s in allscores]
    def compare(a,b):
        return dict(both_right=int(((a==y)&(b==y)).sum()),
                    mlp_only=int(((a==y)&(b!=y)).sum()),
                    circuit_only=int(((a!=y)&(b==y)).sum()),
                    both_wrong=int(((a!=y)&(b!=y)).sum()),
                    same_prediction=int((a==b).sum()))
    r=dict(total=len(y),models=['mlp','q7','q1'],
           correct=[int((z==y).sum()) for z in results],
           coefficient_counts=[sum(t.size for t in net),w.size,signs.size],
           mlp_q7=compare(*results[:2]),mlp_q1=compare(results[0],results[2]),
           q7_gates=dict(Counter(k[0] for k in circuit+prep)),q7_max_error=err7,q1_max_error=err1,
           q7_shots_per_image={},seed_order=SEEDS,
           mlp_val=heads['mlp_val'].tolist(),q7_val=heads['q7_val'].tolist())
    rng=np.random.default_rng(515)
    for n in (100,256,1000,4096):
        measures=np.column_stack([p7,1-p7.sum(1)])
        a=[((rng.multinomial(n,measures)[:,:10]+rng.random(p7.shape)).argmax(1)==y).mean() for _ in range(40)]
        r['q7_shots_per_image'][n]=[float(np.mean(a)),float(np.std(a))]
    np.savez_compressed(out/'answers.npz',y=y,mlp=logits,q7=p7,q1=p1)
    (out/'comparison.json').write_text(json.dumps(r,indent=2))
    print(json.dumps(r,indent=2))
if __name__=='__main__':
    d=dataset(sys.argv[1] if len(sys.argv)>1 else None)
    heads=np.load(sys.argv[2] if len(sys.argv)>2 else HERE/'heads.npz')
    eval_all(d,heads,Path(sys.argv[3]) if len(sys.argv)>3 else Path('comparison'))
