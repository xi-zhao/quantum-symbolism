"""Embed the official test pixels and four trained circuits for offline use."""
import numpy as np,gzip,base64,json,sys
from pathlib import Path
from data import load
from circuit import read
from audit import replay
here=Path(__file__).resolve().parent
def code(b):return base64.b64encode(b).decode()
d=load(sys.argv[1])
raw=d['x_test'].tobytes()+d['y_test'].tobytes()
models={}
choices=[]
for name,label in [('bin','只翻符号'),('binaug','只翻符号 · 平移'),('grid','多档角度'),('gridaug','多档角度 · 平移')]:
    m=read(here/'models'/(name+'.npz'))
    result=np.load(here/'results'/(name+'_scores.npz'))
    correct=int((result['pred']==d['y_test']).sum())
    choices.append(f'<option value="{name}">{label}　{correct/100:.2f}%</option>')
    info,packed=replay(here/'models',name)
    rec=models[name]=dict(w=code(packed),p=m['pix'].tolist(),a=m['axis'].tolist(),correct=correct,
        angles=info['angles'],updates=info['accepted'],epoch=m['epoch'],pred=code(result['pred'].astype('u1').tobytes()))
    if name.startswith('bin'):
        # Restore every checkpoint solely from the initial signs and accepted flips.
        log=np.load(here/'models'/(name+'.trace.npz'))
        w=log['initial'].copy()
        start=int((here/'logs'/(name+'.log')).read_text().splitlines()[1].split()[-1])
        history=[]
        def add(flips,val):
            history.append(dict(flips=int(flips),val=int(val),w=code(np.packbits(w>0,bitorder='little').tobytes())))
        add(0,start)
        count=0
        for ev,s in zip(log['events'][:m['epoch']],log['stats']):
            w[ev!=0]*=-1
            count+=np.count_nonzero(ev)
            add(count,s[3])
        assert history[-1]['w']==rec['w'] and count==rec['updates']
        rec['hist']=history
s=(here/'screen.html').read_text().replace('__RAW__',code(gzip.compress(raw,mtime=0))).replace('__OPTIONS__',''.join(choices)).replace('__MODELS__',json.dumps(models,separators=(',',':')))
(here/'demo.html').write_text(s)
