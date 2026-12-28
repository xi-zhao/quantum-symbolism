"""Freeze each discrete model by validation accuracy only, before its test."""
from pathlib import Path
from circuit import read
import hashlib,shutil,sys
groups={'bin':['bin'],'binaug':['binaug'],'grid':['grid','fine','slow'],
        'gridaug':['gridaug','fineaug','mini','slowaug']}
def select(runs,models,name):
    candidates=groups[name]
    scores=[read(runs/(j+'.npz'))['val'] for j in candidates]
    j=candidates[scores.index(max(scores))]
    print(name,dict(zip(candidates,scores)),'->',j)
    models.mkdir(exist_ok=True,parents=True)
    for ext in ['.npz','.trace.npz']:
        shutil.copyfile(runs/(j+ext),models/(name+ext))
    return hashlib.sha256((models/(name+'.npz')).read_bytes()).hexdigest()
if __name__=='__main__':
    for name in sys.argv[3:] or groups:
        print(select(Path(sys.argv[1]),Path(sys.argv[2]),name))
