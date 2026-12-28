"""Pick one winner per width using only the previously logged validation count."""
from pathlib import Path
import hashlib,shutil,sys,json
import numpy as np
from circuit import read,dimensions
def freeze(src,out,extra=False):
    dst=out/'models'
    dst.mkdir(exist_ok=True,parents=True)
    all_runs={}
    for path in sorted(src.glob('*-*.npz')):
        if path.name.startswith('fill') and not extra:continue
        with np.load(path) as d:
            info=json.loads(str(d['info']))
            key=('pair' if 'ids' in d else 'scan',d['w'].shape[1])
            all_runs.setdefault(key,[]).append((info['val'],path))
    assert all(('scan',k) in all_runs for k in range(50,129 if extra else 101))
    if extra:
        assert all(('pair',k) in all_runs for k in range(88,113))
    first=json.loads((out/'results/first/locked.json').read_text()) if extra else {}
    fixed={}
    for (typ,k),runs in sorted(all_runs.items()):
        if typ=='pair' and k>160:continue
        if typ=='scan' and k>(128 if extra else 100) and k not in [104,108,112,116,120,128,160,192,224,256,400,784]:continue
        # A second pass fills only gaps, preserving all previously frozen runs.
        if typ+str(k) in first:
            fixed[typ+str(k)]=src/first[typ+str(k)]['source']
            continue
        v,f=max(runs,key=lambda z:z[0])
        fixed[typ+str(k)]=f
    fixed['plain784']=src/'slow784-784.npz'
    fixed['plain256']=src/'tune256-256.npz'
    doc={}
    for key,p in fixed.items():
        typ,wires,info=read(p)
        file=dst/(key+'.npz')
        shutil.copyfile(p,file)
        dim=dimensions(wires)
        doc[key]=dict(kind=typ,source=p.name,validation=info['val'],epoch=info['epoch'],
                      sha256=hashlib.sha256(file.read_bytes()).hexdigest(),**dim)
        print(key,p.name,info['val'],dim['max_gates'])
    assert all(doc[name]==entry for name,entry in first.items())
    (out/'locked.json').write_text(json.dumps(doc,indent=2))
if __name__=='__main__':freeze(Path(sys.argv[1]),Path(sys.argv[2]),'--extra' in sys.argv)
