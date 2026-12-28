"""Re-evaluate every frozen circuit with independent double-precision state vectors."""
import json,gzip,base64,sys,hashlib,csv
from pathlib import Path
import numpy as np
from circuit import read,compact,dimensions,predict
from data import load
HERE=Path(__file__).resolve().parent

def raw_bytes(x,y):
    return x.astype('u1').tobytes()+y.astype('u1').tobytes()
def test_set(path=None):
    if path:
        d=load(path)
        return d['x_test'],d['y_test']
    text=(HERE/'demo.html').read_text()
    buf=base64.b64decode(text.split("zipped=unpack('")[1].split("'")[0])
    data=np.frombuffer(gzip.decompress(buf),dtype='u1')
    assert data.size==7850000
    return data[:7840000].reshape(-1,28,28),data[7840000:]
def catalog():
    return json.loads((HERE/'locked.json').read_text())
def wires(name,item):
    path=HERE/'models'/(name+'.npz')
    assert hashlib.sha256(path.read_bytes()).hexdigest()==item['sha256']
    kind,w,info=read(path)
    assert info['val']==item['validation'] and dimensions(w)['max_gates']==item['max_gates']
    return w
def evaluate(x,y,name,item):
    w=wires(name,item)
    P,err=predict(w,x)
    pred=P.argmax(1).astype('u1')
    compacted=dimensions([compact(g) for g in w])
    info=dict(name=name,per_class=item['max_gates'],total=item['gates'],
              pixels=item['union'],validation=item['validation'],correct=int((pred==y).sum()),
              max_after_simplifying=compacted['max_gates'],norm_error=err)
    return info,pred,P
if __name__=='__main__':
    if len(sys.argv)>=4 and sys.argv[1]=='batch':
        data,out=Path(sys.argv[2]),Path(sys.argv[3])
        split,num=map(int,sys.argv[4:6])
        out.mkdir(exist_ok=True,parents=True)
        x,y=test_set(data)
        for i,(name,obj) in enumerate(catalog().items()):
            if i%num!=split:continue
            if '--extra' in sys.argv and name in json.loads((HERE/'results/first/locked.json').read_text()):continue
            info,pred,P=evaluate(x,y,name,obj)
            print(name,info['correct'],flush=True)
            np.savez(out/(name+'.npz'),P=P,y=y,pred=pred,info=json.dumps(info))
    elif sys.argv[1:2]==['merge']:
        out=Path(sys.argv[2])
        report=[];pred={}
        for key in catalog():
            with np.load(out/(key+'.npz')) as d:
                if 'y' not in pred:pred['y']=d['y']
                assert np.array_equal(pred['y'],d['y'])
                pred[key]=d['pred']
                report.append(json.loads(str(d['info'])))
        results=HERE/'results'
        with open(results/'scores.csv','w') as f:
            writer=csv.DictWriter(f,fieldnames=list(report[0]))
            writer.writeheader();writer.writerows(report)
        np.savez_compressed(results/'predictions.npz',**pred)
    else:
        ref=np.load(HERE/'results/predictions.npz')
        x,y=test_set()
        assert np.array_equal(ref['y'],y)
        for name in sys.argv[1:] or catalog().keys():
            info,pred,P=evaluate(x,y,name,catalog()[name])
            assert np.array_equal(pred,ref[name])
            print(name,info['correct'],'/ 10000',flush=True)
