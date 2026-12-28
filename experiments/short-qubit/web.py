"""Offline interface: embed the selected gates and original test images, not a prediction lookup."""
import csv,json,gzip,base64,sys
from pathlib import Path
import numpy as np
from evaluate import HERE,test_set,catalog,wires,raw_bytes
from circuit import compact,dimensions

def enc(b):return base64.b64encode(b).decode()
x,y=test_set(sys.argv[1])
rows={r['name']:int(r['correct']) for r in csv.DictReader((HERE/'results/scores.csv').open())}
curves={i:rows['scan'+str(i)] for i in range(50,129)}
models={}
for key,obj in catalog().items():
    if key not in ['pair97','scan256','scan400','scan784','plain784'] and key not in ['scan'+str(i) for i in curves]:continue
    w=[compact(g) for g in wires(key,obj)]
    data=np.array([r for g in w for r in g],dtype='<f8')
    models[key]=dict(stats=dimensions(w),correct=rows[key],data=enc(gzip.compress(data.tobytes(),mtime=0)))
blob=(HERE/'screen.html').read_text().replace('__MODELS__',json.dumps(models,separators=(',',':'))).replace('__RAW__',enc(gzip.compress(raw_bytes(x,y),mtime=0)))
(HERE/'demo.html').write_text(blob)
