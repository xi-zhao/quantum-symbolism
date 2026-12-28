"""Fixed extraction. Inspired by the LotusDecoder energy-quantile rule in the provided article."""
import tarfile,wave,io,pathlib,numpy as np
from pathlib import Path
words='yes no up down left right on off stop go silence unknown'.split()
def features(X):
 x=np.array(X,'d');x.resize(50,320,refcheck=False)
 a=np.add.reduceat(abs(np.fft.rfft(x*np.hanning(320))),np.arange(3,21)**2//3,axis=1)
 e=a.sum(1)+.01;e/=e.mean()
 h=np.exp(-((np.arange(2,50,5)[:,None]+e/2-e.cumsum())/5)**2)*e**.6@np.log(a+.003)
 h-=h.mean(1)[:,None];h-=h.mean(0)/2
 return np.r_[h.ravel(),6,e.max(),9/e.max()]
def readfile(z,m):
 with wave.open(io.BytesIO(z.extractfile(m).read()),'rb') as f:
  assert f.getframerate()==16000
  return np.frombuffer(f.readframes(f.getnframes()),'<i2')/32768.
def parse():
 z=tarfile.open(__import__('sys').argv[1],'r:gz')
 keys=[];M=[];y=[];bg=[];spk=[];splits={};samples={}
 for m in z:
  key=m.name.removeprefix('./');label=key.split('/')[0]
  if key.endswith('_list.txt'):
   splits[key]=set(z.extractfile(m).read().decode().splitlines())
  if not key.endswith('.wav'):continue
  if label=='_background_noise_':bg.append((key,readfile(z,m)));continue
  c=words.index(label) if label in words[:10] else 11
  x=readfile(z,m); M.append(features(x));keys.append(key);y.append(c);spk.append(Path(key).name.split('_nohash_')[0])
  if len(y)%10000==0:print(len(y),flush=True)
 mode=[2 if k in splits['testing_list.txt'] else 1 if k in splits['validation_list.txt'] else 0 for k in keys]
 print('testing',np.sum(np.array(mode)==2),len(keys))
 assert not {spk[j] for j,s in enumerate(mode) if s==0}&{spk[j] for j,s in enumerate(mode) if s==2}
 for i,(name,x) in enumerate(sorted(bg)):
  for k in range(len(x)//16000):
   mode.append(0 if i<4 else i-3);keys.append(name+'#'+str(k));y.append(10);M.append(features(x[k*16000:(k+1)*16000]))
 np.savez('speech.npz',M=np.array(M),ids=keys,y=y,mode=mode)
 print('totals by split',[np.bincount(np.array(y)[np.array(mode)==s]) for s in range(3)])
if __name__=='__main__':parse()
