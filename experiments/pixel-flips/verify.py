"""Re-run full inference offline from the exact raw images embedded in demo.html."""
import numpy as np
import json, gzip, base64, hashlib,sys,time
from circuit import read,predict
from pathlib import Path
HERE=Path(__file__).resolve().parent

def test_set():
    compressed=(HERE/'demo.html').read_text().split("let zipped=unpack('")[1].split("'")[0]
    b=np.frombuffer(gzip.decompress(base64.b64decode(compressed)),dtype='u1')
    assert len(b)==7850000
    return b[:7840000].reshape(10000,28,28),b[7840000:]

def verify(name,x,y):
    ref=np.load(HERE/'results'/(name+'_scores.npz'))
    report=json.loads((HERE/'results'/(name+'.json')).read_text())
    path=HERE/'models'/(name+'.npz')
    assert hashlib.sha256(path.read_bytes()).hexdigest()==report['sha256']
    assert np.array_equal(y,ref['y'])
    p,err=predict(read(path),x)
    np.testing.assert_allclose(p,ref['P'],atol=1e-10,rtol=1e-10)
    pred=p.argmax(1)
    assert np.array_equal(pred,ref['pred'])
    correct=int(np.sum(pred==y))
    assert correct==report['correct']
    print(name,correct,'/',len(y),flush=True)
if __name__=='__main__':
    x,y=test_set()
    for name in sys.argv[1:] or ['gridaug','binaug','grid','bin']:
        verify(name,x,y)
