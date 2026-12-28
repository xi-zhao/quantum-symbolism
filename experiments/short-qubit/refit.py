"""Refit a named circuit using its original training schedule. No test labels used for selection."""
import sys,os,subprocess,json
from pathlib import Path
import numpy as np
from data import load
from circuit import read,predict
from evaluate import HERE,catalog

def main(data,out,name):
    runs=HERE/'logs'/'training'
    out.mkdir(parents=True,exist_ok=False)
    prev=HERE/'inputs'/'gridaug.npz'
    os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    def run(*args):
        cmd=[str(x) for x in args]
        subprocess.run(cmd,cwd=out,check=True)
    def build(src):
        if (out/(src+'.so')).exists():return
        run('g++','-O3','-march=native','-mprefer-vector-width=512','-ffast-math','-fopenmp-simd',
            '-fPIC','-shared',HERE/(src+'.cpp'),'-o',src+'.so')
    def train(file):
        runname=file.rsplit('-',1)[0]
        s=json.loads((runs/(runname+'.log')).read_text().splitlines()[0])
        source=s.get('source')
        if 'stages' in s:
            build('pairs')
            run(sys.executable,HERE/'compress.py',data,prev,runname,'--stages',json.dumps(s['stages']),
                '--rate',s['rate'],'--power',s['power'],'--seed',s['seed'])
        else:
            if source:train(source)
            aff='bias' in s
            build('affine' if aff else 'rot')
            cmd=[sys.executable,HERE/('affine.py' if aff else 'learn.py'),data,runname,
                 '--plan',json.dumps(s['plan']),'--init',s['init'],'--seed',s['seed'],'--size',s['size'],'--kind',s['kind']]
            if source:cmd.extend(['--source',source])
            if aff:cmd.extend(['--temp',s['temp'],'--bias',s['bias'],'--mix',s['mix']])
            if s.get('teacher'):
                if not (out/'teach.npy').exists():
                    build('pairs')
                    run(sys.executable,HERE/'teacher.py',data,prev,'teach.npy')
                cmd.extend(['--teacher','teach.npy'])
            run(*cmd)
    file=catalog()[name]['source']
    train(file)
    _,w,info=read(out/file)
    _,wref,_=read(HERE/'models'/(name+'.npz'))
    print('exact same gate parameters',w==wref,'validation',info['val'])
    d=load(data)
    pred=predict(w,d['x_test'])[0].argmax(1)
    print('correct',int((pred==d['y_test']).sum()),'of',len(pred))
if __name__=='__main__':
    main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),sys.argv[3] if len(sys.argv)>3 else 'scan110')
