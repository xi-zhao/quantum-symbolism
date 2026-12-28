"""Rebuild the self-contained offline comparison."""
import numpy as np, sys,gzip,base64,json
from verify import HERE,dataset,source
d=dataset(sys.argv[1] if len(sys.argv)>1 else None)
t=np.load(HERE/'answers.npz')
h=np.load(HERE/'heads.npz')
A=h['w'].T.copy()
H=[]
for i in range(20):
    v=A[:,i].copy()
    v[i]+=np.copysign(1,v[i])
    v/=np.linalg.norm(v)
    A-=2*v[:,None]*(v@A)[None,:]
    H.append(np.pad(v,(0,26)).tolist())
payload={k:h[k].ravel().tolist() for k in ['A','B','b','d']}
payload['H']=H
payload['curve']=json.loads((HERE/'curve.json').read_text())
payload['trace']=json.loads((HERE/'trace.json').read_text())
payload['src']=source().decode()
raw=b''.join([v.astype(np.uint8).tobytes() for v in [d['x_test'],t['y'],t['mlp'].argmax(1),t['q7'].argmax(1),t['q1'].argmax(1)]])
code=base64.b64encode(gzip.compress(raw,compresslevel=7,mtime=0)).decode()
page=(HERE/'template.html').read_text().replace('__PAYLOAD__',json.dumps(payload,separators=(',',':')).replace('</','<\\/')).replace('__TEST__',code)
(HERE/'challenge.html').write_text(page)
