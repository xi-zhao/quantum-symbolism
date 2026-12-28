"""Embed MNIST test images, three sets of weights and their frozen predictions."""
import numpy as np, gzip, base64, json, sys
from pathlib import Path
from train import load
from circuit import read
HERE=Path(__file__).resolve().parent
def code(b):
    return base64.b64encode(b).decode()
d=load(sys.argv[1])
raw=d['x_test'].tobytes()+d['y_test'].tobytes()
models={}
for name in ['e4a','e4','xyz']:
    m=read(HERE/'models'/(name+'.npz'))
    result=np.load(HERE/'results'/(name+'_scores.npz'))
    models[name]={'w':code(m['w'].astype('<f4').tobytes()),'p':m['pix'].tolist(),
                  'a':m['axis'].tolist(),'correct':int((result['pred']==d['y_test']).sum()),
                  'pred':code(result['pred'].astype('u1').tobytes())}
s=(HERE/'screen.html').read_text().replace('__RAW__',code(gzip.compress(raw,mtime=0))).replace('__MODELS__',json.dumps(models,separators=(',',':')))
(HERE/'demo.html').write_text(s)
